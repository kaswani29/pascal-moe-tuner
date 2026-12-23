import json
import shlex
import tempfile
import unittest
from pathlib import Path

from pascal_moe_tuner import (MockLlamaServerRunner, ModelSpec, generate_candidates,
                              generate_llama_swap_yaml, load_json_report, mock_hardware,
                              render_markdown_report, save_json_report)


class ExportTests(unittest.TestCase):
    def setUp(self):
        hw = mock_hardware()
        self.model = ModelSpec('yes: "alias"', "a model's path.gguf", True, "mm file", "draft")
        self.report = MockLlamaServerRunner(hw, pp_tokens=2048).run(
            self.model, generate_candidates(hw, self.model))

    def test_round_trip(self):
        with tempfile.TemporaryDirectory(dir=".") as directory:
            path = Path(directory) / "nested" / "data.json"
            save_json_report(self.report, path)
            self.assertEqual(load_json_report(path), self.report)
            path.write_text('{"schema_version": 999}')
            with self.assertRaisesRegex(ValueError, "schema"):
                load_json_report(path)

    def test_report(self):
        self.report.results[0].tg_tok_s_median = 10
        self.report.winner.tg_tok_s_median = 15
        text = render_markdown_report(self.report)
        for part in ("Hardware & Model", "Before vs. After", "Best Tuned Winner", "+50.0%",
                     "Draft Acceptance %", "Peak VRAM MiB", "Avg Power W", "Max Power W",
                     "Pareto Frontier", "Full Candidate Leaderboard", "**OOM**",
                     "Winning llama-server command", shlex.join(self.report.winner.command)):
            self.assertIn(part, text)
        for row in self.report.results:
            self.assertIn(f"| {row.candidate.candidate_id} |", text)

    def test_yaml_quotes_and_flags(self):
        text = generate_llama_swap_yaml(self.report, proxy="http://localhost:${PORT}", ttl=90,
                                        aliases=['my "model"', "yes", "a\nb"])
        lines = text.splitlines()
        self.assertEqual(lines[:4], ["healthCheckTimeout: 300", "models:", '  "yes: \\"alias\\"":', "    env:"])
        self.assertEqual(lines[4:8], ['      - "CUDA_CACHE_PATH=/var/cache/llama-cuda"',
                                     '      - "CUDA_CACHE_MAXSIZE=2147483648"',
                                     '      - "OMP_WAIT_POLICY=PASSIVE"',
                                     '      - "GOMP_SPINCOUNT=0"'])
        cmd = json.loads(lines[8].removeprefix("    cmd: "))
        self.assertIn("--port ${PORT}", cmd)
        argv = shlex.split(cmd)
        self.assertIn(self.model.model_path, argv)
        self.assertIn("--no-mmproj-offload", argv)
        flags = self.report.winner.candidate.args
        self.assertEqual(argv[-len(flags):], flags)
        self.assertIn("    ttl: 90", lines)
        self.assertIn('    proxy: "http://localhost:${PORT}"', lines)
        self.assertEqual(json.loads(lines[-1][8:]), "a\nb")

    def test_no_winner(self):
        self.report.winner_id = None
        with self.assertRaisesRegex(ValueError, "winner"):
            generate_llama_swap_yaml(self.report)
        self.assertNotIn("Winning llama-server command", render_markdown_report(self.report))
