import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pascal_moe_tuner.cli import main

SCRIPT = Path("scripts/build_llama_pascal.sh")


class CliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def cli(self, *args, code=0):
        result = subprocess.run([sys.executable, "-m", "pascal_moe_tuner", *args],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, code, result.stderr)
        return result.stdout

    def test_help_and_version(self):
        for cmd in ([], ["detect"], ["tune"], ["report"], ["export-swap"]):
            self.assertIn("usage:", self.cli(*cmd, "--help"))
        self.assertIn("0.1.0", self.cli("--version"))

    def test_detect_and_validation(self):
        self.assertIn("sm_61", self.cli("detect", "--mock"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), patch("subprocess.Popen", side_effect=AssertionError):
            self.assertEqual(main(["detect", "--mock", "--json"]), 0)
        self.assertEqual(json.loads(out.getvalue())["gpus"][0]["compute_cap"], "6.1")
        self.cli("tune", "--model", "model", "--mock", "--runs", "0", code=2)
        self.cli("tune", "--model", "model", "--dense", "--moe", code=2)
        self.cli("report", "--input", self.root / "missing", code=1)

    def test_mock_and_regeneration(self):
        self.assertIn("Winner", self.cli("tune", "--mock", "--moe", "--model", "foo.gguf",
                                         "--draft-model", "bar.gguf", "--draft-size-mib", "1024",
                                         "--pp-tokens", "1024", "--runs", "5",
                                         "--max-candidates", "8", "--out-dir", self.root))
        data = self.root / "report.json"
        report = json.loads(data.read_text())
        self.assertEqual(len(report["results"]), 8)
        self.assertEqual(len(report["results"][0]["tg_tok_s_runs"]), 5)
        self.assertEqual(report["mode"], "mock")
        self.assertEqual(self.cli("report", "--input", data), (self.root / "report.md").read_text())
        self.assertEqual(self.cli("export-swap", "--input", data), (self.root / "llama-swap.yaml").read_text())
        self.cli("report", "--input", data, "--out", self.root / "custom.md")
        self.assertIn("Before vs. After", (self.root / "custom.md").read_text())
        self.cli("export-swap", "--input", data, "--out", self.root / "new.yaml",
                 "--model-alias", "my alias", "--llama-server-bin", "/opt/bin/server",
                 "--cuda-cache-path", "/cache")
        text = (self.root / "new.yaml").read_text()
        for value in ('"my alias":', "CUDA_CACHE_PATH=/cache", "/opt/bin/server"):
            self.assertIn(value, text)

    def test_mock_dense_fit_and_impossible_draft(self):
        for size, expected in [(4096, 0), (12500, 1)]:
            path = self.root / str(size)
            self.cli("tune", "--mock", "--model", "dense", "--draft-model", "draft",
                     "--draft-size-mib", str(size), "--out-dir", path, code=expected)
            data = json.loads((path / "report.json").read_text())
            self.assertEqual((path / "llama-swap.yaml").exists(), expected == 0)
            if expected:
                self.assertTrue(all(row["status"] == "oom" for row in data["results"]))
            else:
                self.assertTrue(data["winner_id"])

    def test_dry_run(self):
        text = self.cli("tune", "--dry-run", "--dense", "--model", "x", "--out-dir", self.root)
        self.assertIn("llama-server", text)
        path = self.root / "report.json"
        data = json.loads(path.read_text())
        self.assertTrue(all(r["status"] == "dry_run" for r in data["results"]))
        self.assertIsNone(data["winner_id"])
        self.assertFalse((self.root / "llama-swap.yaml").exists())
        self.cli("export-swap", "--input", path, code=1)

    def test_main_custom_paths_no_process(self):
        files = [str(self.root / name) for name in ("custom.json", "custom.md", "custom.yaml")]
        with patch("subprocess.Popen", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["tune", "--mock", "--model", "x", "--json-out", files[0],
                                   "--md-out", files[1], "--swap-out", files[2]]), 0)
        self.assertTrue(all(Path(f).is_file() for f in files))

    def test_build_script(self):
        subprocess.run(["bash", "-n", SCRIPT], check=True)
        self.assertTrue(os.access(SCRIPT, os.X_OK))
        for flag in ("-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=61",
                     "-DGGML_CUDA_FA_ALL_QUANTS=ON", "-DGGML_NATIVE=ON", "-DCMAKE_BUILD_TYPE=Release"):
            self.assertIn(flag, SCRIPT.read_text())

    def test_nvcc_guard_and_local_build_arguments(self):
        def tool(name, body):
            file = self.root / name
            file.write_text("#!/usr/bin/env bash\n" + body + "\n")
            file.chmod(0o755)
        tool("nvcc", 'echo "Cuda compilation tools, release $VERSION, V$VERSION.1"')
        tool("git", "exit 90")
        tool("nvidia-smi", "exit 0")
        tool("ninja", "exit 0")
        tool("cmake", 'echo "FAKE cmake $*"')
        (self.root / "CMakeLists.txt").touch()
        env = dict(PATH=f"{self.root}:/usr/bin:/bin", LLAMA_DIR=str(self.root), JOBS="2")
        for version, override, expected in [("13.1", "0", 1), ("14.0", "true", 1),
                                            ("13.0", "1", 0), ("12.8", "0", 0), ("11.7", "0", 0)]:
            proc = subprocess.run(["bash", SCRIPT], text=True, capture_output=True,
                                  env={**env, "VERSION": version, "ALLOW_UNSUPPORTED_CUDA": override})
            self.assertEqual(proc.returncode, expected, proc.stderr)
            if expected:
                self.assertIn("CUDA 13 dropped offline sm_61", proc.stderr)
                self.assertIn("CUDA 12.8", proc.stderr)
                self.assertNotIn("FAKE cmake", proc.stdout)
            else:
                self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=61", proc.stdout)
                self.assertIn("-DGGML_OPENMP=OFF", proc.stdout)
                self.assertIn("--parallel 2", proc.stdout)
            if version == "11.7":
                self.assertIn("Warning", proc.stderr)

        proc = subprocess.run(["bash", SCRIPT, "--with-openmp"], text=True, capture_output=True,
                              env={**env, "VERSION": "12.8"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("-DGGML_OPENMP=ON", proc.stdout)
        self.assertNotIn("-DGGML_OPENMP=OFF", proc.stdout)

    def test_build_rejects_unknown_flag_before_cuda_probe(self):
        proc = subprocess.run(["bash", SCRIPT, "--with-openmp", "--unknown"], text=True,
                              capture_output=True, env={"CUDA_HOME": str(self.root)})
        self.assertEqual(proc.returncode, 1)
        self.assertIn("ERROR: Unknown option: --unknown", proc.stderr)
