"""Offline routing, deployment quoting and CLI regression tests."""

from __future__ import annotations

import io
import json
import shlex
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from pascal_moe_tuner import (ENGINES, RouteModelSpec, generate_route_yaml, mock_gguf_info,
                              mock_hardware_tier, parse_route_model, plan_routes, plan_vram)
from pascal_moe_tuner.cli import main
from tests.test_gguf_inspect import DENSE, gguf


def route(model, tier="8gb", **options):
    return plan_routes([model], mock_hardware_tier(tier), **options).decisions[0]


class RouteTests(unittest.TestCase):
    def test_hardware_and_dense_routing(self):
        targets = {
            "8gb": ("GTX 1070", "sm_61", 8192, 4, 32768),
            "11gb": ("GTX 1080 Ti", "sm_61", 11264, 8, 65536),
            "24gb": ("Tesla P40", "sm_61", 24576, 16, 131072),
            "non-pascal": ("RTX 3090", "sm_86", 24576, 16, 65536),
        }
        for tier, expected in targets.items():
            hw = mock_hardware_tier(tier)
            gpu = hw.primary_gpu
            self.assertEqual((gpu.name, gpu.arch, gpu.vram_total_mib, hw.cpu_cores, hw.ram_total_mib), expected)
            for model in ("muse-glimmer-8gb", "qwen38-27b-gsq-iq2xs", "dense"):
                with self.subTest(tier=tier, model=model):
                    d = route(model, tier)
                    self.assertEqual(d.engine, "pascal-turbo" if tier in ("8gb", "11gb") else "llama-server")
                    self.assertEqual("GGML_CUDA_PASCAL_GRAPHS=auto" in d.env, d.engine == "pascal-turbo")
                    self.assertNotIn("-ncmoe", d.cmd)
                    self.assertNotIn("--moe-cache", d.cmd)
        with self.assertRaises(ValueError):
            mock_hardware_tier("unknown")

    def test_target_overrides_and_detection(self):
        hw = mock_hardware_tier("non-pascal")
        with patch("pascal_moe_tuner.router.detect_hardware", return_value=hw) as detect:
            explicit = plan_routes(["dense"], gpu_arch="sm_61", vram_mib=12288, cpu_cores=6, ram_mib=32768)
            detect.assert_not_called()
            self.assertEqual(explicit.decisions[0].engine, "pascal-turbo")
            live = plan_routes(["dense"], ssh_host="gpu-box", gpu_arch="sm_61", vram_mib=12289)
            detect.assert_called_once_with("gpu-box")
            self.assertEqual(live.decisions[0].engine, "llama-server")
            self.assertEqual(hw.primary_gpu.arch, "sm_86")
            self.assertNotIn(hw.hostname, json.dumps(live.to_dict()))

    def test_cache_sizes_and_core_guard_match_vram_planner(self):
        for tier in ("8gb", "11gb", "24gb"):
            hw = mock_hardware_tier(tier)
            for model in ("gemma4", "gemma4-gsq-iq2s", "nemochonk", "inkling-gsq-iq2s"):
                with self.subTest(tier=tier, model=model):
                    d = route(model, tier)
                    self.assertEqual(d.engine, "pascal-turbo")
                    self.assertIn("GGML_CUDA_PASCAL_GRAPHS=auto", d.env)
                    budget = plan_vram(mock_gguf_info(model), vram_mib=hw.vram_total_mib, cpu_cores=hw.cpu_cores)
                    self.assertIn(shlex.join(budget.recommended_flags), d.cmd)
                    if model.startswith("gemma"):
                        self.assertIn("LLAMA_MOE_UBATCH=0", d.env)
                        self.assertIn("-ub 512", d.cmd)
                        if tier == "24gb":
                            self.assertIn("-ncmoe 0", d.cmd)
                            self.assertNotIn("--moe-cache-mib", d.cmd)
        for cores in (1, 4, 6, 7):
            for model in ("gemma4", "qwen4-gsq-iq3-xxs"):
                d = route(model, "11gb", cpu_cores=cores)
                self.assertIn("-lm none", d.cmd)
                self.assertIn("--moe-cache-cpu-share " + ("0.0" if cores <= 6 else "0.5"), d.cmd)

    def test_model_signatures_and_engine_override(self):
        for model in ("loyal-6gb", "Loyal.gguf", "rotated-TQ1_0.gguf"):
            self.assertEqual(route(model, "non-pascal").engine, "loyal6gb")
        override = replace(parse_route_model("loyal-6gb"), engine="llama-server")
        self.assertEqual(route(override).engine, "llama-server")
        for model in ("Gemma-4-26B.gguf", "gemma4=plain.gguf", RouteModelSpec("x", "a.gguf", arch="gemma4"),
                      RouteModelSpec("g", "gemma4.gguf", draft_model_path="tandem.gguf", ple_path="p.gguf")):
            d = route(model, "24gb")
            self.assertIn("LLAMA_MOE_UBATCH=0", d.env)
            self.assertIn("-ub 512", d.cmd)
        self.assertEqual(route("other-MoE.gguf", "24gb").engine, "pascal-turbo")
        self.assertEqual(route("nemochonk", "non-pascal").engine, "llama-server")

    def test_local_gguf_inspection_uses_tensor_directory_and_arch(self):
        with tempfile.TemporaryDirectory(dir=".") as directory:
            path = Path(directory) / "anonymous.gguf"
            for meta, name, kind, expected in [
                (DENSE, "output.weight", 34, "loyal6gb"),
                (DENSE, "blk.0.ffn_gate_exps.weight", 12, "pascal-turbo"),
                ({**DENSE, "split.count": (4, 2)}, "blk.0.ngram.weight", 1, "polystrata"),
                (DENSE, "output.weight", 1, "llama-server"),
            ]:
                path.write_bytes(gguf(meta, [(name, (256, 2), kind)]))
                self.assertEqual(route(str(path), "24gb").engine, expected)
            path.write_bytes(gguf({"general.architecture": (8, "gemma4")}))
            self.assertIn("-ub 512", route(str(path), "24gb").cmd)
            path.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                route(str(path))

    def test_ple_threshold_and_fallback(self):
        for model in ("qwen4-gsq-q3k-xxs", "qwen4-gsq-iq3-xxs", "Qwen4-ngram.gguf", "qwen4-PLE.gguf",
                      "split-PLE.gguf", "20B-N-gram.gguf", RouteModelSpec("x", "base.gguf", ple_path="p.gguf")):
            for tier, fallback in (("24gb", "pascal-turbo"), ("non-pascal", "llama-server")):
                with self.subTest(model=model, tier=tier):
                    d = route(model, tier, ram_mib=24576)
                    self.assertEqual(d.engine, "polystrata")
                    self.assertEqual("GGML_CUDA_PASCAL_GRAPHS=auto" in d.env, tier == "24gb")
                    low = route(model, tier, ram_mib=24575, storage="hdd")
                    self.assertEqual(low.engine, fallback)
                    self.assertIn("24576", " ".join(low.warnings))
                    self.assertIsNone(low.prewarm_command)

    def test_guardrails_and_shell_quoted_arguments(self):
        models = [RouteModelSpec(engine, "λ's model.gguf", engine=engine, aliases=(f"別名 {i}",),
                                 mmproj_path="projector 'x'", draft_model_path="draft $(false)")
                  for i, engine in enumerate(ENGINES)]
        binaries = {e.replace("-", "_") + "_bin": f"/opt/bin/{e} 'server'" for e in ENGINES}
        plan = plan_routes(models, mock_hardware_tier("8gb"), cuda_cache_path="/cache/λ",
                           proxy="http://localhost:${PORT}", ttl=0, health_check_timeout=45, **binaries)
        yaml = generate_route_yaml(plan)
        self.assertIn("GGML_OPENMP=OFF", yaml)
        self.assertIn("GTX 1070 (sm_61), 8192 MiB VRAM, 32768 MiB RAM", yaml)
        self.assertIn("healthCheckTimeout: 45", yaml)
        for setting in ("CUDA_CACHE_PATH=/cache/λ", "CUDA_CACHE_MAXSIZE=2147483648",
                        "GOMP_SPINCOUNT=0", "OMP_WAIT_POLICY=PASSIVE", "ttl: 0",
                        'proxy: "http://localhost:${PORT}"'):
            self.assertEqual(yaml.count(setting), 4)
        self.assertIn("別名", yaml)
        self.assertNotIn("\\u", yaml)
        for d, model in zip(plan.decisions, models):
            self.assertIn("--port ${PORT}", d.cmd)
            args = shlex.split(d.cmd)
            self.assertEqual(args[0], f"/opt/bin/{d.engine} 'server'")
            for flag, value in (("-m", model.model_path), ("--mmproj", model.mmproj_path),
                                ("-md", model.draft_model_path)):
                self.assertEqual(args[args.index(flag) + 1], value)
            self.assertIn("--no-mmproj-offload", args)

    def test_hdd_prewarm_inference_and_placeholder(self):
        model = "qwen4-ple=/models/δ model-00001-of-00002.gguf"
        plan = plan_routes([model, "qwen4-gsq-iq3-xxs"], mock_hardware_tier("11gb"), storage="hdd")
        yaml = generate_route_yaml(plan)
        for d, expected in zip(plan.decisions, ("/models/δ model-00002-of-00002.gguf", "<ple-shard2.gguf>")):
            command = f"cat {shlex.quote(expected)} > /dev/null"
            self.assertEqual(d.prewarm_command, command)
            self.assertIn(command, " ".join(d.notes))
            self.assertIn(f"# Prewarm PLE in RAM: {command}\n  \"{d.alias}\":", yaml)
            self.assertNotIn("sh -c", d.cmd)
        self.assertTrue(route(model, storage="hdd", wrap_hdd_prewarm=True).cmd.startswith("sh -c "))
        self.assertNotIn("sh -c", route("qwen4-gsq-iq3-xxs", storage="hdd", wrap_hdd_prewarm=True).cmd)
        for storage in ("ssd", "nvme"):
            self.assertIsNone(route(model, storage=storage, wrap_hdd_prewarm=True).prewarm_command)
        self.assertIsNone(route("gemma4", storage="hdd").prewarm_command)

    def test_wrapped_command_executes_with_exact_arguments_and_requires_successful_cat(self):
        with tempfile.TemporaryDirectory(dir=".") as directory:
            root = Path(directory)
            binary = root / "server's test"
            binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            binary.chmod(0o700)
            shard = root / "it's λ; $(false).gguf"
            shard.write_text("must be discarded")
            model = RouteModelSpec("demo", "a 'quoted' $model-00001-of-00002.gguf", ple_path=str(shard))
            d = route(model, storage="hdd", wrap_hdd_prewarm=True, polystrata_bin=str(binary))
            self.assertEqual(d.prewarm_command, f"cat {shlex.quote(str(shard))} > /dev/null")
            self.assertTrue(d.cmd.endswith(" ${PORT}"))
            cmd = ["sh", "-c", d.cmd.replace("${PORT}", "5678")]
            result = subprocess.run(cmd, text=True, capture_output=True, check=True, timeout=5)
            argv = result.stdout.splitlines()
            self.assertEqual(argv[:2], ["-m", model.model_path])
            self.assertEqual(argv[argv.index("--ple") + 1], str(shard))
            self.assertEqual(argv[-2:], ["--port", "5678"])
            shard.unlink()
            result = subprocess.run(cmd, text=True, capture_output=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")

    def test_rejects_macros_invalid_unicode_and_bad_values(self):
        base = RouteModelSpec("safe", "a.gguf")
        for bad in ("${env.SECRET}", "${PORT}", "${incomplete", "bad\ud800"):
            for key in ("alias", "aliases", "model_path", "ple_path", "mmproj_path", "draft_model_path",
                        "preset", "arch"):
                with self.subTest(key=key, bad=bad), self.assertRaisesRegex(ValueError, "macro|surrogate"):
                    route(replace(base, **{key: (bad,) if key == "aliases" else bad}))
            for key in ("pascal_turbo_bin", "llama_server_bin", "polystrata_bin", "loyal6gb_bin",
                        "cuda_cache_path", "host", "ssh_host", "gpu_arch"):
                with self.subTest(key=key, bad=bad), self.assertRaisesRegex(ValueError, "macro|surrogate"):
                    route(base, **{key: bad})
        for proxy in ("${env.SECRET}", "http://localhost:${PORT}/${bad}", "${port}", "${${PORT}}",
                      "${incomplete${PORT}", "\ud800"):
            with self.assertRaises(ValueError):
                route(base, proxy=proxy)
        for options in ({"ttl": -1}, {"health_check_timeout": 0}, {"ctx_size": 0}, {"cpu_cores": 0},
                        {"kv_type": "bad"}, {"storage": "bad"}, {"ram_mib": -1}, {"vram_mib": 0}):
            with self.assertRaises(ValueError):
                route(base, **options)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plan_routes(["dense", replace(base, aliases=("dense",))], mock_hardware_tier("8gb"))

    def test_rejects_macros_in_replaced_decisions(self):
        plan = plan_routes(["dense"], mock_hardware_tier("24gb"))
        decision = plan.decisions[0]
        for changes in ({"aliases": ("${PORT}",)}, {"cmd": "server ${bad} --port ${PORT}"},
                        {"env": ("CUDA_CACHE_PATH=${bad}",)}, {"notes": ("${bad}",)}):
            with self.assertRaisesRegex(ValueError, "macro"):
                generate_route_yaml(replace(plan, decisions=[replace(decision, **changes)]))

    def test_prewarm_comment_cannot_introduce_yaml_fields(self):
        model = RouteModelSpec("demo", "model.gguf", ple_path="a\nmodels: {}\r#x")
        yaml = generate_route_yaml(plan_routes([model], mock_hardware_tier("8gb"), storage="hdd"))
        self.assertNotIn("\nmodels: {}", yaml)
        self.assertIn("  # models: {}", yaml)


class RouteCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, code=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = main(["route-export", *map(str, args)])
        self.assertEqual(status, code, err.getvalue())
        return err.getvalue() if code else out.getvalue()

    def test_combined_manifest_yaml_json_and_output(self):
        manifest = self.root / "models.json"
        manifest.write_text(json.dumps({"models": [
            {"alias": "查詢🚀", "preset": "qwen4-gsq-iq3-xxs", "model_path": "/models/q.gguf",
             "aliases": ["fast"], "ple_path": "/models/lookup table.gguf"},
            "loyal-6gb", {"name": "custom", "path": "x.gguf", "engine": "llama-server"}]}))
        args = ["--model", "gemma4-gsq-iq2s", "--model", "local=/models/dense.gguf", "--models-file", manifest,
                "--mock-gpu", "11gb", "--cpu-cores", "6", "--ctx-size", "4096", "--kv-type", "f16",
                "--storage", "hdd", "--wrap-hdd-prewarm", "--polystrata-bin", "custom-poly",
                "--proxy", "http://localhost:${PORT}", "--ttl", "30"]
        data = json.loads(self.cli(*args, "--json"))
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(data["hardware"]["cpu_cores"], 6)
        self.assertEqual([d["engine"] for d in data["decisions"]],
                         ["pascal-turbo", "pascal-turbo", "polystrata", "loyal6gb", "llama-server"])
        output = self.root / "nested" / "swap.yaml"
        self.cli(*args, "--out", output)
        yaml = output.read_text(encoding="utf-8")
        self.assertEqual(yaml, self.cli(*args))
        for part in ('"查詢🚀":', '  - "fast"', "custom-poly", "-c 4096 -ctk f16", "sh -c", "ttl: 30"):
            self.assertIn(part, yaml)
        report = self.root / "routes.json"
        self.cli(*args, "--json", "--out", report)
        self.assertEqual(json.loads(report.read_text()), data)

    def test_bad_input_and_symlinks(self):
        self.assertIn("at least one model", self.cli(code=1))
        manifest = self.root / "models.json"
        for invalid in ([], {}, [{"preset": "dense", "aliases": "bad"}], [{"alias": "missing"}],
                        [{"path": "x", "engine": "unknown"}], ["bad-preset"], ["${env.SECRET}=m.gguf"]):
            manifest.write_text(json.dumps(invalid))
            self.cli("--mock-gpu", "24gb", "--models-file", manifest, code=1)
        target = self.root / "existing"
        target.write_text("untouched")
        link = self.root / "output"
        link.symlink_to(target.resolve())
        for extra in ([], ["--json"]):
            error = self.cli("--mock-gpu", "8gb", "--model", "dense", "--out", link, *extra, code=1)
            self.assertIn("symlink", error)
            self.assertEqual(target.read_text(), "untouched")
