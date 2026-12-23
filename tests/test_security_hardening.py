"""Regression tests for security, parser validation, and deployment hardening."""

from __future__ import annotations

import io
import json
import struct
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from pascal_moe_tuner.cli import main
from pascal_moe_tuner.doctor import run_doctor
from pascal_moe_tuner.exporter import generate_llama_swap_yaml, save_json_report
from pascal_moe_tuner.gguf_inspect import GgufInfo, inspect_gguf, plan_vram
from pascal_moe_tuner.hardware import detect_hardware, mock_hardware
from pascal_moe_tuner.planner import ModelSpec, SearchSpaceConfig, plan_candidates_with_warnings
from pascal_moe_tuner.rco import parse_rco_allocation
from pascal_moe_tuner.runner import (
    BenchmarkResult,
    LlamaServerRunner,
    MockLlamaServerRunner,
    TelemetrySample,
    _http,
)


def _gguf_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _minimal_gguf(kvs: list[tuple[str, int, bytes]]) -> bytes:
    parts = [struct.pack("<4sIQQ", b"GGUF", 3, 1, len(kvs))]
    for key, kind, payload in kvs:
        parts.append(_gguf_str(key) + struct.pack("<I", kind) + payload)
    parts.append(_gguf_str("blk.0.ffn_gate_exps.weight") + struct.pack("<IQQIQ", 2, 128, 128, 42, 0))
    return b"".join(parts)


class SecurityHardeningTests(unittest.TestCase):
    def test_gguf_rejects_malformed_metadata_types_and_supports_q2_0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.gguf"
            bad.write_bytes(_minimal_gguf([
                ("general.architecture", 8, _gguf_str("qwen")),
                ("qwen.block_count", 4, struct.pack("<I", 4)),
                ("qwen.embedding_length", 4, struct.pack("<I", 1024)),
                ("qwen.attention.head_count", 4, struct.pack("<I", 8)),
                ("qwen.expert_count", 4, struct.pack("<I", 8)),
                ("qwen.expert_used_count", 8, _gguf_str("not-an-int")),
            ]))
            with self.assertRaisesRegex(ValueError, "expert_used_count"):
                inspect_gguf(bad)

            good = Path(tmp) / "q2_0.gguf"
            good.write_bytes(_minimal_gguf([
                ("general.architecture", 8, _gguf_str("qwen")),
                ("qwen.block_count", 4, struct.pack("<I", 4)),
                ("qwen.embedding_length", 4, struct.pack("<I", 1024)),
                ("qwen.attention.head_count", 4, struct.pack("<I", 8)),
                ("qwen.expert_count", 4, struct.pack("<I", 8)),
                ("qwen.expert_used_count", 4, struct.pack("<I", 2)),
            ]))
            info = inspect_gguf(good)
            # Q2_0 (ID 42): 128 elements = 36 bytes, 128 rows = 4608 bytes (not F32 65536).
            self.assertEqual(info.expert_bytes, 4608)
            self.assertEqual(info.warnings, [])

        with self.assertRaises(ValueError):
            plan_vram(GgufInfo("qwen", block_count=4, embedding_length=-1024, head_count=8))

    def test_exporter_rejects_llama_swap_macros_and_preserves_utf8(self) -> None:
        hw = mock_hardware()
        model = ModelSpec("model-🚀", "models/${env.SECRET}/m.gguf", is_moe=True)
        plan, _ = plan_candidates_with_warnings(hw, model, SearchSpaceConfig(max_candidates=2))
        report = MockLlamaServerRunner(hw, runs=1).run(model, plan)
        with self.assertRaisesRegex(ValueError, "macro"):
            generate_llama_swap_yaml(report)

        safe_model = ModelSpec("model-🚀", "models/m.gguf", is_moe=True)
        safe_report = MockLlamaServerRunner(hw, runs=1).run(safe_model, plan)
        yaml_text = generate_llama_swap_yaml(safe_report, proxy="http://localhost:${PORT}")
        self.assertIn('"model-🚀":', yaml_text)
        self.assertNotIn("\\ud83d", yaml_text)
        self.assertIn('proxy: "http://localhost:${PORT}"', yaml_text)

    def test_runner_host_validation_health_json_and_recovered_oom(self) -> None:
        hw = mock_hardware()
        for bad_host in ("127.0.0.1/path", "localhost?x=1", "user@127.0.0.1", "bad host"):
            with self.assertRaises(ValueError):
                LlamaServerRunner(hw, host=bad_host)
        ipv6_runner = LlamaServerRunner(hw, host="[::1]", port=8080)
        self.assertEqual(ipv6_runner.url, "http://[::1]:8080")

        # /health returning {"status": "loading"} must not be coerced to {"status": "ok"}.
        resp = io.BytesIO(b'{"status":"loading"}')
        resp.status = 200
        with patch("urllib.request.OpenerDirector.open", return_value=resp):
            self.assertEqual(_http("http://127.0.0.1:8080/health", None, 1.0), {"status": "loading"})

        # A passing candidate with "OOM" in logs (e.g. model name "OOM-free") must stay status=="ok".
        class _OkProc:
            stdout = io.StringIO("loaded model OOM-free successfully\n")
            stderr = None
            stdin = None

            def poll(self):
                return None

            def terminate(self):
                pass

            def kill(self):
                pass

            def wait(self, timeout=None):
                return 0

        model = ModelSpec("OOM-free", "m.gguf")
        plan, _ = plan_candidates_with_warnings(hw, model, SearchSpaceConfig(max_candidates=1))
        runner = LlamaServerRunner(
            hw,
            runs=1,
            process_launcher=lambda argv: _OkProc(),
            http_client=lambda url, body, timeout: (
                {"status": "ok"} if body is None else {"timings": {"predicted_per_second": 20.0}}
            ),
            telemetry_sampler=lambda: TelemetrySample(4000, 90.0),
        )
        row = runner.run_candidate(model, plan[0])
        self.assertEqual(row.status, "ok")

    def test_planner_load_mode_alias_order_and_ncmoe_clamp(self) -> None:
        hw = mock_hardware()
        hw.cpu_cores = 4
        model = ModelSpec(
            "m",
            "m.gguf",
            is_moe=True,
            extra_args=["-lm", "auto", "--load-mode", "none", "--moe-cache-cpu-share", "0.95"],
        )
        with self.assertRaisesRegex(ValueError, "Unsafe baseline"):
            plan_candidates_with_warnings(hw, model, SearchSpaceConfig(max_candidates=2))

        huge_draft = ModelSpec("m", "m.gguf", is_moe=True, draft_model_path="d.gguf", draft_size_mib=10500)
        plan, _ = plan_candidates_with_warnings(hw, huge_draft, SearchSpaceConfig(max_candidates=16))
        self.assertTrue(all(c.estimated_vram_mib >= 10500 for c in plan))

    def test_hardware_cores_doctor_missing_libs_and_rco_down_role(self) -> None:
        def fake_exec(args):
            cmd = args[0]
            if cmd == "hostname":
                return "box"
            if cmd == "uname":
                return "Linux"
            if cmd == "nvidia-smi":
                return ""
            if cmd == "env":
                return "Model name: TestCPU\nCPU(s): 8\nCore(s) per socket: 4\nSocket(s): 1"
            if cmd == "cat":
                return "MemTotal: 16384000 kB\nMemAvailable: 8192000 kB"
            return ""

        hw = detect_hardware(executor=fake_exec)
        self.assertEqual((hw.cpu_cores, hw.cpu_threads), (4, 8))

        def fake_doc_exec(args):
            if args[0] == "ldd":
                return "\tlibggml.so => not found\n"
            return ""

        report = run_doctor(
            llama_server_bin="/usr/bin/llama-server",
            executor=fake_doc_exec,
            which=lambda p: p,
            os_name="Linux",
            hostname="box",
            env={},
            read_file=lambda p: "",
        )
        self.assertEqual(report.checks[0].status, "fail")
        self.assertIn("libggml.so", report.checks[0].details["missing_libraries"])

        profile = parse_rco_allocation(
            "# Quant-type counts: IQ2_S=1, IQ2_XS=1\n"
            "blk.0.experts.3.down.weight: IQ2_S\n"
            "blk.0.experts.3.up.weight: IQ2_XS\n",
            granularity="role",
        )
        self.assertIn("ffn_down_exps", profile.role_quant_counts)
        self.assertIn("ffn_gate_up_exps", profile.role_quant_counts)

    def test_cli_rejects_colliding_output_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            same = Path(tmp) / "same.out"
            rc = main([
                "tune", "--model", "m.gguf", "--mock", "--max-candidates", "1",
                "--json-out", str(same), "--md-out", str(same),
            ])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
