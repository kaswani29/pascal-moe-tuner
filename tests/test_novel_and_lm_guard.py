import contextlib
import io
import json
import statistics
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from pascal_moe_tuner import (NOVEL_PROMPTS, LlamaServerRunner, MockLlamaServerRunner,
                              ModelSpec, SearchSpaceConfig, TelemetrySample, generate_candidates,
                              load_json_report, mock_hardware, plan_candidates_with_warnings,
                              render_markdown_report)
from pascal_moe_tuner.cli import main
from tests.test_runner import FakeProcess


class PromptAndGuardTests(unittest.TestCase):
    def setUp(self):
        self.hw = replace(mock_hardware(), cpu_cores=4)
        self.model = ModelSpec("moe", "model.gguf", True, draft_model_path="draft.gguf")
        self.plan = generate_candidates(self.hw, self.model)

    def measure(self, **options):
        requests = []
        def http(url, payload, timeout):
            if payload is None:
                return {"status": "ok"}
            requests.append(payload)
            rate = 25 if payload["prompt"].startswith("Explain how a GPU") else 20
            return {"timings": {"predicted_per_second": rate}}
        runner = LlamaServerRunner(self.hw, process_launcher=lambda argv: FakeProcess(), http_client=http,
                                   telemetry_sampler=lambda: TelemetrySample(None, None), **options)
        row = runner.run_candidate(self.model, self.plan[0])
        self.assertEqual(row.status, "ok", row.error_message)
        self.assertTrue(all(not p["cache_prompt"] for p in requests))
        return row, [p["prompt"] for p in requests]

    def test_exact_default_novel_requests(self):
        self.assertEqual(len(set(NOVEL_PROMPTS)), 3)
        for runs in (1, 2, 3, 11):
            row, prompts = self.measure(runs=runs)
            self.assertEqual(row.prompt_mode, "novel")
            self.assertEqual(tuple(prompts[1:4]), NOVEL_PROMPTS[:runs])
            self.assertEqual(len(set(prompts)), runs + 1)
            self.assertEqual(prompts, self.measure(runs=runs)[1])
            self.assertEqual(row.tg_tok_s_runs, row.novel_tg_tok_s_runs)
            self.assertEqual(row.tg_tok_s_median, row.novel_tg_tok_s_median)
            self.assertIsNone(row.cache_inflation_ratio)
            self.assertFalse(row.repeat_tg_tok_s_runs)

    def test_repeat_and_both_threshold(self):
        row, prompts = self.measure(prompt_mode="repeat")
        self.assertEqual(len(set(prompts)), 1)
        self.assertEqual(row.tg_tok_s_runs, row.repeat_tg_tok_s_runs)
        self.assertEqual(row.tg_tok_s_median, 25)
        self.assertIsNone(row.novel_tg_tok_s_median)
        row, both = self.measure(prompt_mode="both")
        self.assertEqual(tuple(both[1:4]), NOVEL_PROMPTS)
        self.assertEqual(both[4:], prompts)
        self.assertEqual(row.tg_tok_s_median, 20)
        self.assertEqual(row.cache_inflation_ratio, 1.25)
        self.assertTrue(row.cache_warning)

    def test_mock_both_and_winner(self):
        runner = MockLlamaServerRunner(self.hw, prompt_mode="both", runs=5)
        stacked = next(c for c in self.plan if c.moe_cache_mib and "ngram-cache" in (c.spec_type or ""))
        report = runner.run(self.model, [self.plan[0], stacked])
        baseline, row = report.results
        self.assertFalse(baseline.cache_warning)
        self.assertTrue(row.cache_warning)
        self.assertEqual(row.tg_tok_s_runs, row.novel_tg_tok_s_runs)
        self.assertEqual(row.cache_inflation_ratio, statistics.median(row.repeat_tg_tok_s_runs) /
                         statistics.median(row.novel_tg_tok_s_runs))
        self.assertEqual(report.winner.tg_tok_s_median, max(r.novel_tg_tok_s_median for r in report.results))
        text = render_markdown_report(report)
        for part in ("both", "Cache inflation warning", f"{row.cache_inflation_ratio:.2f}×"):
            self.assertIn(part, text)

    def test_repeat_speed_cannot_change_winner(self):
        runner = MockLlamaServerRunner(self.hw, prompt_mode="both")
        # A cache-only candidate wins on warmed repeats but loses to the draft
        # on novel tasks. The exported winner must follow the novel series.
        cached = next(c for c in self.plan if c.moe_cache_mib and c.load_mode == "auto")
        draft = next(c for c in self.plan if c.spec_type == "draft-dflash" and not c.moe_cache_mib)
        report = runner.run(self.model, [cached, draft])
        first, second = report.results
        self.assertGreater(first.repeat_tg_tok_s_median, second.repeat_tg_tok_s_median)
        self.assertLess(first.novel_tg_tok_s_median, second.novel_tg_tok_s_median)
        self.assertIs(report.winner, second)

    def test_guard_boundary_and_override(self):
        for cores, override, unsafe in [(4, False, False), (6, False, False), (7, False, True),
                                        (16, False, True), (4, True, True)]:
            hw = replace(self.hw, cpu_cores=cores)
            config = SearchSpaceConfig(allow_unsafe_lm_cpu_share=override)
            plan, warnings = plan_candidates_with_warnings(hw, self.model, config)
            self.assertEqual(plan, generate_candidates(hw, self.model, config))
            self.assertNotIn("-lm", plan[0].args)
            self.assertIsNone(plan[0].load_mode)
            self.assertEqual({c.load_mode for c in plan[1:]}, {"auto", "none"})
            for c in plan[1:]:
                self.assertEqual(c.args[c.args.index("-lm") + 1], c.load_mode)
            shares = {c.moe_cache_cpu_share for c in plan if c.load_mode == "none" and c.moe_cache_mib}
            self.assertEqual(shares, {0.0, 0.5, 0.95} if unsafe else {0.0})
            self.assertEqual(bool(warnings), cores <= 6)
            if warnings:
                self.assertIn("Allowed" if override else "Skipped", warnings[0])
                for part in ("kcompactd0", "libgomp", "--moe-cache-cpu-share 0.0", "cpu_share=0.95",
                             "54.7% -> 37.5% on NemoChonk", "83.6% -> 68.2% on Inkling"):
                    self.assertIn(part, warnings[0])

    def test_simulated_penalty_and_bonus(self):
        runner = MockLlamaServerRunner(self.hw)
        def speed(mode, share):
            candidate = replace(self.plan[1], load_mode=mode, moe_cache_cpu_share=share)
            return runner.run_candidate(self.model, candidate).tg_tok_s_median
        self.assertLess(speed("none", 0.95), speed("auto", 0.95) * 0.5)
        self.assertGreater(speed("none", 0), speed("auto", 0))

    def test_cli_and_saved_guard_warnings(self):
        for extra, action in [([], "Skipped"), (["--allow-unsafe-lm-cpu-share", "--prompt-mode", "both"], "Allowed")]:
            with tempfile.TemporaryDirectory() as tmp, patch("pascal_moe_tuner.cli.mock_hardware", return_value=self.hw):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(main(["tune", "--mock", "--moe", "--model", "a.gguf",
                                           "--out-dir", tmp, *extra]), 0)
                report = load_json_report(Path(tmp) / "report.json")
                self.assertEqual(report.prompt_mode, "both" if extra else "novel")
                self.assertTrue(report.warnings)
                for text in (out.getvalue(), (Path(tmp) / "report.md").read_text()):
                    self.assertIn(action, text)
                    self.assertIn("-lm none", text)
                    if extra:
                        self.assertIn("Cache inflation", text)

    def test_old_schema_v1(self):
        data = asdict(MockLlamaServerRunner(self.hw, prompt_mode="repeat").run(self.model, self.plan[:2]))
        del data["warnings"], data["prompt_mode"]
        for row in data["results"]:
            del row["candidate"]["load_mode"]
            for key in ("prompt_mode", "novel_tg_tok_s_runs", "novel_tg_tok_s_median",
                        "repeat_tg_tok_s_runs", "repeat_tg_tok_s_median", "cache_inflation_ratio"):
                del row[key]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.json"
            path.write_text(json.dumps(data))
            report = load_json_report(path)
        self.assertEqual(report.prompt_mode, "repeat")
        self.assertIsNone(report.winner.candidate.load_mode)
        self.assertIsNone(report.winner.cache_inflation_ratio)
        self.assertIn("Winning llama-server command", render_markdown_report(report))
