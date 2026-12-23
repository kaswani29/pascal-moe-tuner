import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock, patch

from pascal_moe_tuner import (LlamaServerRunner, MockLlamaServerRunner, ModelSpec,
                              TelemetrySample, generate_candidates, mock_hardware)
from pascal_moe_tuner.runner import _host_lock, draft_acceptance, sample_gpu


class FakeProcess:
    def __init__(self, code=None, log="", stubborn=False):
        self.code = code
        self.stderr = io.StringIO(log)
        self.stubborn = stubborn
        self.events = []

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        self.events.append("wait")
        if self.code is None:
            raise subprocess.TimeoutExpired("server", timeout)
        return self.code

    def terminate(self):
        self.events.append("terminate")
        if not self.stubborn:
            self.code = -15

    def kill(self):
        self.events.append("kill")
        self.code = -9


def healthy(url, body, timeout):
    return {"status": "ok", "timings": {"predicted_per_second": 17}}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.hw = mock_hardware()
        self.model = ModelSpec("x", "test file.gguf", True, "proj", "draft", threads=8)
        self.plan = generate_candidates(self.hw, self.model)
        self.proc = FakeProcess()

    def runner(self, **kwargs):
        options = dict(process_launcher=lambda argv: self.proc, http_client=healthy,
                       telemetry_sampler=lambda: TelemetrySample(8934, 134.5), poll_interval=0.001)
        return LlamaServerRunner(self.hw, **{**options, **kwargs})

    def test_openmp_env_on_small_cpus(self):
        for cores in (4, 6, 7, 16):
            with self.subTest(cores=cores):
                runner = LlamaServerRunner(replace(self.hw, cpu_cores=cores))
                command = runner.build_command(self.model, self.plan[0])
                self.assertEqual(command[0], "env")
                for setting in ("OMP_WAIT_POLICY=PASSIVE", "GOMP_SPINCOUNT=0"):
                    if cores <= 6:
                        self.assertIn(setting, command[1:command.index("llama-server")])
                    else:
                        self.assertNotIn(setting, command)

    def test_measurements(self):
        requests = []
        def http(url, payload, timeout):
            if url.endswith("/health"):
                self.assertIsNone(payload)
                return {"status_code": 200}
            self.assertTrue(url.endswith("/completion"))
            requests.append(payload)
            if payload["n_predict"] == 1:
                return {"timings": {"prompt_ms": 10000, "prompt_n": 2049}}
            return {"timings": {"predicted_per_second": [999, 10, 30, 12][len(requests)-1],
                                "draft_n": 20, "draft_n_accepted": 13}}
        result = self.runner(http_client=http, pp_tokens=2048).run_candidate(self.model, self.plan[0])
        self.assertEqual(result.status, "ok")
        self.assertEqual([p["n_predict"] for p in requests], [8, 64, 64, 64, 1])
        self.assertEqual(result.tg_tok_s_runs, [10, 30, 12])
        self.assertEqual((result.tg_tok_s_median, result.pp_tok_s, result.pp_tokens), (12, 204.9, 2049))
        self.assertEqual(result.draft_acceptance_pct, 65)
        self.assertEqual((result.peak_vram_mib, result.avg_power_w, result.max_power_w), (8934, 134.5, 134.5))
        self.assertEqual(self.proc.events, ["terminate", "wait"])
        self.assertIsNotNone(result.startup_time_s)
        for flag, value in [("-m", self.model.model_path), ("--mmproj", "proj"), ("-md", "draft"),
                            ("-c", "8192"), ("--host", "127.0.0.1"), ("--port", "8080"), ("-t", "8")]:
            self.assertEqual(result.command[result.command.index(flag)+1], value)

    def test_early_exit_runtime_oom_and_recovery(self):
        processes = [FakeProcess(1, "CUDA error: out of memory"), FakeProcess(2, "bad flag"),
                     FakeProcess(), FakeProcess()]
        current = iter(processes)
        def launch(argv):
            self.proc = next(current)
            return self.proc
        def http(url, payload, timeout):
            if self.proc is processes[2] and payload:
                return {"error": {"message": "cudaMalloc failed"}}
            return healthy(url, payload, timeout)
        report = self.runner(process_launcher=launch, http_client=http).run(self.model, self.plan[:4])
        self.assertEqual([r.status for r in report.results], ["oom", "error", "oom", "ok"])
        self.assertEqual(report.winner_id, self.plan[3].candidate_id)
        self.assertTrue(all(p.events[-1] == "wait" for p in processes))
        self.assertIn("bad flag", report.results[1].error_message)

    def test_health_timeout_escalates(self):
        self.proc.stubborn = True
        result = self.runner(startup_timeout=0.01, http_client=lambda *a: {"status": "loading"}).run_candidate(
            self.model, self.plan[0])
        self.assertEqual(result.status, "timeout")
        self.assertEqual(self.proc.events, ["terminate", "wait", "kill", "wait"])

    def test_runtime_error_cleanup(self):
        def http(url, payload, timeout):
            if payload:
                raise RuntimeError("broken completion")
            return {"status": "ok"}
        result = self.runner(http_client=http).run_candidate(self.model, self.plan[0])
        self.assertEqual(result.status, "error")
        self.assertIn("broken completion", result.error_message)
        self.assertEqual(self.proc.events, ["terminate", "wait"])

    def test_runtime_log_allocation_failure_and_interruption(self):
        self.proc.stderr = io.StringIO("ggml_backend_cuda_buffer_type_alloc_buffer failed to allocate")
        result = self.runner().run_candidate(self.model, self.plan[0])
        self.assertEqual(result.status, "oom")
        self.proc = FakeProcess()
        with self.assertRaises(KeyboardInterrupt):
            self.runner(http_client=Mock(side_effect=KeyboardInterrupt)).run_candidate(self.model, self.plan[0])
        self.assertEqual(self.proc.events, ["terminate", "wait"])

    def test_concurrent_instances_are_serialized_until_reaped(self):
        active = peak = 0
        lock = threading.Lock()
        barrier = threading.Barrier(4)
        class Tracked(FakeProcess):
            def wait(self, timeout=None):
                nonlocal active
                time.sleep(0.01)
                with lock:
                    active -= 1
                return super().wait(timeout)
        def launch(argv):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(active, peak)
            return Tracked()
        def worker(candidate):
            barrier.wait(timeout=5)
            return self.runner(process_launcher=launch).run_candidate(self.model, candidate)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(worker, self.plan[:4]))
        self.assertEqual([r.status for r in results], ["ok"] * 4)
        self.assertEqual((active, peak), (0, 1))

    def test_remote_quoting_dry_run_does_no_io(self):
        forbidden = Mock(side_effect=AssertionError("unexpected I/O"))
        runner = self.runner(ssh_host="example.invalid", dry_run=True, process_launcher=forbidden,
                             telemetry_sampler=forbidden, http_client=forbidden)
        report = runner.run(self.model, self.plan[:2])
        forbidden.assert_not_called()
        self.assertEqual([r.status for r in report.results], ["dry_run"] * 2)
        argv = report.results[0].command
        self.assertEqual(argv[0], "ssh")
        self.assertIn("-L", argv)
        self.assertIn("test file.gguf", shlex.split(argv[-1]))
        self.assertIsNone(report.winner_id)

    def test_mock_repeats_and_detects_oversubscription(self):
        runner = MockLlamaServerRunner(self.hw, pp_tokens=1024)
        plan = [replace(self.plan[0], estimated_vram_mib=12000), self.plan[3]]
        with patch("subprocess.Popen", side_effect=AssertionError("unexpected subprocess")):
            report = runner.run(self.model, plan)
            self.assertEqual(report.results, runner.run(self.model, plan).results)
        self.assertEqual([r.status for r in report.results], ["oom", "ok"])
        self.assertGreater(report.results[1].pp_tok_s, 0)
        self.assertIsNotNone(report.results[1].draft_acceptance_pct)

    def test_telemetry_query(self):
        with patch("pascal_moe_tuner.runner.execute", return_value="9876, 201.56") as execute:
            self.assertEqual(sample_gpu(2), TelemetrySample(9876, 201.56))
            self.assertIn("--id=2", execute.call_args.args[0])
        result = self.runner(telemetry_sampler=Mock(side_effect=FileNotFoundError)).run_candidate(
            self.model, self.plan[0])
        self.assertEqual(result.status, "ok")
        self.assertIsNone(result.peak_vram_mib)

    def test_acceptance_variants(self):
        self.assertIsNone(draft_acceptance({"timings": {"predicted_n": 200}}))
        self.assertIsNone(draft_acceptance({"draft_n": 0, "draft_n_accepted": 0}))
        self.assertEqual(draft_acceptance({"speculative": {"proposed": 10, "accepted": 4}}), 40)
        self.assertEqual(draft_acceptance({"timings": {"predicted_n": 10,
                                                       "speculative": {"accepted": 3}}}), 30)

    def test_multiple_telemetry_samples(self):
        samples = iter([TelemetrySample(9000, 180), TelemetrySample(8500, 140)])
        result = self.runner(telemetry_sampler=lambda: next(samples)).run_candidate(self.model, self.plan[0])
        self.assertEqual((result.peak_vram_mib, result.avg_power_w, result.max_power_w), (9000, 160, 180))

    @unittest.skipUnless(os.name == "posix", "POSIX advisory lock")
    def test_live_launcher_reaps_local_standin_and_enforces_host_lock(self):
        # Real local child and pipes. Missing HTTP service and GPU are simulated.
        with tempfile.TemporaryDirectory(dir=".") as folder, patch.dict(os.environ, {"HOME": os.path.abspath(folder)}):
            runner = LlamaServerRunner(self.hw, http_client=Mock(side_effect=ConnectionRefusedError),
                                       telemetry_sampler=lambda: TelemetrySample(None, None),
                                       startup_timeout=5, poll_interval=0.01)
            argv = [sys.executable, "-c", "import sys; print('cudaMalloc failed', file=sys.stderr); sys.exit(7)"]
            with patch.object(runner, "build_command", return_value=argv):
                with _host_lock():
                    blocked = runner.run_candidate(self.model, self.plan[0])
                    self.assertIn("another tuner", blocked.error_message)
                row = runner.run_candidate(self.model, self.plan[0])
                self.assertEqual((row.status, row.exit_code), ("oom", 7))
                self.assertIn("cudaMalloc failed", row.error_message)

    def test_http_adapter_health_retry_and_post_timings(self):
        requests = []

        def urlopen(request, timeout):
            requests.append(request)
            if len(requests) == 1:
                raise urllib.error.HTTPError(request.full_url, 503, "loading", {}, io.BytesIO(b"loading"))
            if request.get_method() == "GET":
                response = io.BytesIO(b"")
            else:
                response = io.BytesIO(b'{"timings":{"predicted_n":64,"predicted_ms":4000}}')
            response.status = 200
            return response

        with patch("urllib.request.OpenerDirector.open", side_effect=urlopen):
            runner = LlamaServerRunner(self.hw, runs=1, process_launcher=lambda argv: self.proc,
                                       telemetry_sampler=lambda: TelemetrySample(8900, 150), poll_interval=0.001)
            row = runner.run_candidate(self.model, self.plan[0])
        self.assertEqual(row.tg_tok_s_median, 16)
        self.assertEqual([r.get_method() for r in requests], ["GET", "GET", "POST", "POST"])
        self.assertEqual(json.loads(requests[-1].data)["n_predict"], 64)
        self.assertEqual(self.proc.events, ["terminate", "wait"])

    def test_http_adapter_runtime_oom_body(self):
        def urlopen(request, timeout):
            if request.get_method() == "GET":
                response = io.BytesIO(b"")
                response.status = 200
                return response
            raise urllib.error.HTTPError(request.full_url, 500, "failure", {},
                                         io.BytesIO(b'{"error":"failed to allocate CUDA buffer"}'))

        with patch("urllib.request.OpenerDirector.open", side_effect=urlopen):
            runner = LlamaServerRunner(self.hw, process_launcher=lambda argv: self.proc,
                                       telemetry_sampler=lambda: TelemetrySample(None, None))
            row = runner.run_candidate(self.model, self.plan[0])
        self.assertEqual(row.status, "oom")
        self.assertIn("HTTP 500", row.error_message)
        self.assertEqual(self.proc.events, ["terminate", "wait"])
