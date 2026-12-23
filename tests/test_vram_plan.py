import contextlib
import io
import json
import shlex
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from pascal_moe_tuner import (GgufInfo, estimate_kv_cache_mib, kv_bytes_per_token,
                              mock_gguf_info, plan_vram, render_vram_plan)
from pascal_moe_tuner.cli import main
from tests.test_gguf_inspect import DENSE, gguf


class VramTests(unittest.TestCase):
    def cli(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["vram-plan", *args]), 0)
        return output.getvalue()

    def test_mock_cli_and_budget(self):
        for arch in ("gemma4", "qwen4", "nemochonk", "dense"):
            with self.subTest(arch=arch):
                info = mock_gguf_info(arch)
                plan = plan_vram(info, cpu_cores=4)
                self.assertEqual(self.cli("--mock-arch", arch), render_vram_plan(plan) + "\n")
                self.assertEqual(json.loads(self.cli("--mock-arch", arch, "--json")), plan.to_dict())
                self.assertFalse(plan.recommended_load_mode == "none" and
                                 (plan.recommended_cpu_share or 0) >= 0.5)
                self.assertEqual(plan.recommended_moe_cache_mib % 128, 0)
                self.assertLessEqual(plan.recommended_moe_cache_mib, plan.available_for_experts_mib)
                self.assertEqual(info.is_sharded, arch in ("qwen4", "nemochonk"))
                self.assertEqual(plan.non_expert_gpu_mib + plan.kv_cache_mib + plan.compute_overhead_mib
                                 + plan.available_for_experts_mib + plan.safety_margin_mib, 8192)
                if arch == "dense":
                    self.assertEqual(plan.expert_total_mib, 0)
                    self.assertIsNone(plan.recommended_cpu_share)
                    self.assertNotIn("-ncmoe", plan.recommended_flags)
                else:
                    self.assertGreater(plan.recommended_moe_cache_mib, 0)
                    self.assertIn("--moe-cache-mib", plan.recommended_flags)
                    self.assertGreater(plan.recommended_ncmoe, 0)

    def test_real_cli_and_quoting(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a model's file.gguf"
            path.write_bytes(gguf(DENSE, [("embed", (1024, 1024), 0)]))
            result = json.loads(self.cli(str(path), "--ctx", "1024", "--kv-type", "f16", "--json"))
            self.assertEqual(result["non_expert_gpu_mib"], 4)
            self.assertEqual(result["kv_cache_mib"], 6)
            self.assertEqual(shlex.split(result["example_command"]),
                             ["llama-server", "-m", str(path), *result["recommended_flags"]])

    def test_cli_validation(self):
        mock = ["--mock-arch", "dense"]
        for args in [[], ["test.gguf", *mock], [*mock, "--kv-type", "unknown"],
                     *([*mock, arg, "0"] for arg in ("--ctx", "--vram-mib", "--cpu-cores")),
                     *([*mock, arg, "-1"] for arg in ("--mmproj-mib", "--draft-mib"))]:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(["vram-plan", *args])
                self.assertEqual(error.exception.code, 2)

    def test_gqa_window_and_default_head_dim(self):
        info = GgufInfo("hybrid", block_count=3, embedding_length=1024, head_count=16,
                        head_count_kv=[1, 2, 4], sliding_window=[0, 512, 2048])
        self.assertEqual(kv_bytes_per_token(info, "f16"), 7 * 64 * 2 * 2)
        expected = (1024 + 2 * 512 + 4 * 1024) * 64 * 4 / 2**20
        self.assertEqual(estimate_kv_cache_mib(info, 1024, "f16"), expected)
        full = replace(info, sliding_window=0)
        self.assertGreater(estimate_kv_cache_mib(full, 1024, "f16"), expected)
        self.assertGreater(estimate_kv_cache_mib(replace(info, head_count_kv=16), 1024, "f16"), expected)
        self.assertEqual(estimate_kv_cache_mib(info, 256), estimate_kv_cache_mib(full, 256))
        scalar = replace(info, sliding_window=512, sliding_window_pattern=3)
        self.assertEqual(estimate_kv_cache_mib(scalar, 1024),
                         estimate_kv_cache_mib(replace(info, sliding_window=[512, 512, 0]), 1024))
        with self.assertRaises(ValueError):
            estimate_kv_cache_mib(replace(info, head_count_kv=[2]), 1024)

    def test_all_kv_types_and_asymmetric_heads(self):
        info = GgufInfo("test", block_count=2, head_count=4, head_count_kv=[0, 1],
                        key_length=64, value_length=32)
        for kind, size in {"f32": 128, "f16": 64, "bf16": 64, "q8_0": 34, "q4_0": 18,
                           "q4_1": 20, "q5_0": 22, "q5_1": 24}.items():
            self.assertEqual(kv_bytes_per_token(info, kind), 3 * size)
        with self.assertRaises(ValueError):
            kv_bytes_per_token(info, "invalid")

    def test_projector_draft_and_insufficient_room(self):
        info = mock_gguf_info("gemma4")
        for size in (800, 10000):
            plan = plan_vram(info, mmproj_mib=size)
            self.assertTrue(plan.mmproj_on_cpu)
            self.assertIn("--no-mmproj-offload", plan.recommended_flags)
            self.assertIn("--no-mmproj-offload", " ".join(plan.warnings))
        base = plan_vram(info, vram_mib=16384)
        plan = plan_vram(info, mmproj_mib=800, draft_mib=500, vram_mib=16384)
        self.assertFalse(plan.mmproj_on_cpu)
        self.assertEqual(plan.available_for_experts_mib, base.available_for_experts_mib - 1300)
        self.assertEqual(plan.draft_headroom_mib, plan.available_for_experts_mib - plan.recommended_moe_cache_mib)
        tiny = plan_vram(info, vram_mib=128)
        self.assertEqual(tiny.recommended_moe_cache_mib, 0)
        self.assertTrue(tiny.warnings)
        large = plan_vram(info, vram_mib=32768)
        self.assertEqual((large.recommended_ncmoe, large.recommended_moe_cache_mib), (0, 0))
        self.assertEqual(large.draft_headroom_mib, large.available_for_experts_mib - large.expert_total_mib)
