"""Run one server at a time, collect measurements, and reap it before advancing."""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Literal, Protocol, TextIO

from .hardware import HardwareProfile, execute, host_command
from .planner import (LOW_CORE_LIMIT, ModelSpec, TuneCandidate, select_pareto_frontier, select_winner,
                      unsafe_lm_cpu_share)

Status = Literal["ok", "oom", "error", "timeout", "dry_run"]
Json = dict[str, Any]
HttpClient = Callable[[str, Json | None, float], Json]
CACHE_PATH = "/var/cache/llama-cuda"
CACHE_SIZE = 2147483648
OPENMP_ENV = ("OMP_WAIT_POLICY=PASSIVE", "GOMP_SPINCOUNT=0")
NOVEL_PROMPTS = (
    "Write a Python function to merge unsorted closed intervals. Explain its complexity "
    "and test nested, touching and disjoint intervals.",
    "Given PostgreSQL events(user_id, occurred_at), calculate daily active users and "
    "a rolling seven-day average of DAU. Include days with no events.",
    "Design a Python asyncio worker pool with a shared rate limit, bounded queue and "
    "graceful shutdown. Show how cancellation avoids losing pending work.",
)
_REPEAT_PROMPT = "Explain how a GPU processes a matrix multiplication."
_WARMUP = "Name two primary colors."


def _novel_prompt(index: int) -> str:
    cycle, task = divmod(index, len(NOVEL_PROMPTS))
    if not cycle:
        return NOVEL_PROMPTS[task]
    return f"Include a worked example with {cycle + 2} input records. " + NOVEL_PROMPTS[task]


@dataclass
class TelemetrySample:
    vram_used_mib: int | None
    power_watts: float | None


@dataclass
class BenchmarkResult:
    candidate: TuneCandidate
    status: Status
    exit_code: int | None = None
    startup_time_s: float | None = None
    tg_tok_s_runs: list[float] = field(default_factory=list)
    tg_tok_s_median: float | None = None
    pp_tok_s: float | None = None
    pp_tokens: int = 0
    draft_acceptance_pct: float | None = None
    peak_vram_mib: int | None = None
    avg_power_w: float | None = None
    max_power_w: float | None = None
    error_message: str | None = None
    command: list[str] = field(default_factory=list)
    prompt_mode: str = "repeat"  # Original schema-v1 reports always repeated the prompt.
    novel_tg_tok_s_runs: list[float] = field(default_factory=list)
    novel_tg_tok_s_median: float | None = None
    repeat_tg_tok_s_runs: list[float] = field(default_factory=list)
    repeat_tg_tok_s_median: float | None = None
    cache_inflation_ratio: float | None = None

    @property
    def cache_warning(self) -> str | None:
        if self.cache_inflation_ratio is not None and self.cache_inflation_ratio >= 1.25:
            return (f"Cache inflation on {self.candidate.candidate_id} — warm repeats ran "
                    f"{self.cache_inflation_ratio:.2f}× as fast as novel prompts.")
        return None


@dataclass
class TuneReport:
    schema_version: int
    created_at: str
    hardware: HardwareProfile
    model: ModelSpec
    results: list[BenchmarkResult]
    baseline_id: str | None
    winner_id: str | None
    pareto_ids: list[str]
    mode: str = "live"
    llama_server_bin: str = "llama-server"
    host: str = "127.0.0.1"
    cuda_cache_path: str = CACHE_PATH
    prompt_mode: str = "repeat"
    warnings: list[str] = field(default_factory=list)

    @property
    def winner(self) -> BenchmarkResult | None:
        return next((r for r in self.results if r.candidate.candidate_id == self.winner_id
                     and r.status == "ok"), None)


class Process(Protocol):
    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    def wait(self, timeout: float | None = None) -> int: ...


def server_command(model: ModelSpec, candidate: TuneCandidate, binary: str,
                   host: str, port: int | str) -> list[str]:
    """Build the same argv for benchmarking and deployment."""
    args = [binary, "-m", model.model_path, "-c", str(model.ctx_size),
            "-ngl", str(model.ngl), "--host", host, "--port", str(port)]
    if model.mmproj_path:
        args.extend(["--mmproj", model.mmproj_path])
    if model.draft_model_path:
        args.extend(["-md", model.draft_model_path])
    if model.threads is not None:
        args.extend(["-t", str(model.threads)])
    return args + model.extra_args + candidate.args


# EOF on the SSH stream is a shutdown request, including on lost connections.
# The supervisor owns the remote child and escalates if graceful shutdown stalls.
_SUPERVISOR = """
import fcntl, pathlib, select, subprocess, sys
directory = pathlib.Path.home() / ".cache" / "pascal-moe-tuner"
directory.mkdir(parents=True, exist_ok=True)
lock = (directory / "runner.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
p = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL)
try:
    while p.poll() is None and not select.select([sys.stdin], [], [], 0.2)[0]:
        pass
finally:
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
    sys.exit(p.wait())
"""


def _launch(argv: list[str]) -> subprocess.Popen[str]:
    return subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")


_OOM = re.compile(r"out of memory|cudaMalloc.*?fail|failed to allocate|"
                  r"ggml_backend_cuda_buffer_type_alloc_buffer|\bOOM(?:[:\s]+(?:error|kill|crash|abort))|"
                  r"cudaErrorMemoryAllocation|cannot allocate memory", re.I)


class _Log:
    """Drain the pipe continuously, keeping bounded diagnostics and an OOM marker."""

    def __init__(self, proc: Process):
        self.tail: deque[str] = deque(maxlen=20)
        self.oom = False
        self.threads = []
        for key in ("stdout", "stderr"):
            stream = getattr(proc, key, None)
            if stream is not None:
                thread = threading.Thread(target=self._read, args=(stream,), daemon=True)
                thread.start()
                self.threads.append(thread)

    def _read(self, stream: TextIO) -> None:
        with stream:
            for line in stream:
                if _OOM.search(line):
                    self.oom = True
                self.tail.append(line.strip()[-500:])

    def finish(self) -> str:
        for thread in self.threads:
            thread.join(timeout=1)
        return " ".join(self.tail)[-1500:]


def _stop(proc: Process, remote: bool) -> int:
    """Close the supervisor's input first, then terminate or kill and always wait."""
    stdin = getattr(proc, "stdin", None)
    if stdin:
        try:
            stdin.close()
        except OSError:
            pass
    if remote and stdin:
        try:
            return proc.wait(timeout=6)
        except subprocess.TimeoutExpired:
            pass
    try:
        if proc.poll() is None:
            proc.terminate()
        return proc.wait(timeout=3)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        return proc.wait()


MAX_HTTP_BYTES = 16 * 1024 * 1024
_HOST_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")


def _normalize_host(host: str) -> str:
    if not isinstance(host, str) or not host or any(ord(c) <= 32 for c in host):
        raise ValueError("invalid bind host")
    bare = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    try:
        return str(ipaddress.ip_address(bare))
    except ValueError:
        if not _HOST_RE.fullmatch(bare):
            raise ValueError(f"invalid bind host {host!r}") from None
        return bare


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(f"refusing HTTP redirect ({code}) from llama-server endpoint")


def _http(url: str, payload: Json | None, timeout: float) -> Json:
    body = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(MAX_HTTP_BYTES + 1)
            if len(raw) > MAX_HTTP_BYTES:
                raise RuntimeError("HTTP response exceeds maximum size limit")
            if payload is None and response.status == 200:
                if not raw.strip():
                    return {"status": "ok"}
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("unexpected non-object /health response")
                return parsed
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("unexpected non-object JSON response")
            return parsed
    except urllib.error.HTTPError as exc:
        with exc:
            raise RuntimeError(f"HTTP {exc.code}: {exc.read(4096).decode(errors='replace')}") from exc


def sample_gpu(index: int, ssh_host: str | None = None) -> TelemetrySample:
    raw = execute(host_command(["nvidia-smi", f"--id={index}",
                                "--query-gpu=memory.used,power.draw",
                                "--format=csv,noheader,nounits"], ssh_host))
    memory, power = raw.split(",")
    return TelemetrySample(int(memory), float(power) if power.strip() not in
                           {"N/A", "[N/A]", "[Not Supported]"} else None)


def draft_acceptance(response: Json) -> float | None:
    """Use accepted/proposed counts, never assume all predicted tokens were drafted."""
    timing = response.get("timings", response)
    for stats in (timing, timing.get("speculative"), response.get("speculative"), response):
        if not isinstance(stats, dict):
            continue
        proposed = stats.get("draft_n", stats.get("drafted", stats.get("proposed")))
        accepted = stats.get("draft_n_accepted", stats.get("accepted", stats.get("accepted_n")))
        if proposed is None and accepted is not None:
            proposed = stats.get("predicted_n", timing.get("predicted_n"))
        if isinstance(proposed, (int, float)) and isinstance(accepted, (int, float)):
            if proposed > 0 and 0 <= accepted <= proposed:
                return 100 * accepted / proposed
    return None


def _rate(response: Json, prefix: str) -> float:
    timing = response.get("timings", response)
    rate = timing.get(prefix + "_per_second")
    if rate is None and timing.get(prefix + "_ms"):
        n_val = timing.get(prefix + "_n", 0)
        ms_val = timing[prefix + "_ms"]
        if isinstance(n_val, bool) or isinstance(ms_val, bool):
            raise ValueError(f"missing or invalid {prefix} timing")
        rate = 1000 * n_val / ms_val
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"missing or invalid {prefix} timing")
    return float(rate)


_lock = threading.Lock()
_active = 0


@contextmanager
def _exclusive() -> Iterator[None]:
    global _active
    with _lock:
        assert _active == 0
        _active += 1
        try:
            yield
        finally:
            _active -= 1


@contextmanager
def _host_lock() -> Iterator[None]:
    """Also exclude other live tuner processes for the same POSIX user."""
    if os.name != "posix":
        yield
        return
    import fcntl

    directory = Path.home() / ".cache" / "pascal-moe-tuner"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another tuner is benchmarking on this host") from exc
        yield


class LlamaServerRunner:
    """Benchmark an ordered plan. The process guard is shared across runner instances."""

    mode = "live"

    def __init__(self, hardware: HardwareProfile, *, llama_server_bin: str = "llama-server",
                 host: str = "127.0.0.1", port: int = 8080, ssh_host: str | None = None,
                 runs: int = 3, pp_tokens: int = 0, dry_run: bool = False,
                 prompt_mode: str = "novel",
                 cuda_cache_path: str = CACHE_PATH, startup_timeout: float = 180,
                 request_timeout: float = 180, poll_interval: float = 0.25,
                 process_launcher: Callable[[list[str]], Process] = _launch,
                 http_client: HttpClient = _http,
                 telemetry_sampler: Callable[[], TelemetrySample] | None = None):
        if runs < 1 or pp_tokens < 0 or not 1 <= port <= 65535:
            raise ValueError("invalid runs, prompt length or port")
        if prompt_mode not in ("novel", "repeat", "both"):
            raise ValueError("prompt mode must be novel, repeat or both")
        self.prompt_mode = prompt_mode
        self.hardware = hardware
        host = _normalize_host(host)
        self.binary, self.host, self.port = llama_server_bin, host, port
        self.ssh_host, self.cuda_cache_path = ssh_host, cuda_cache_path
        self.runs, self.pp_tokens, self.dry_run = runs, pp_tokens, dry_run
        self.startup_timeout, self.request_timeout = startup_timeout, request_timeout
        self.poll_interval = poll_interval
        self.launch, self.http = process_launcher, http_client
        gpu = hardware.primary_gpu
        self.sampler = telemetry_sampler or (lambda: sample_gpu(gpu.index if gpu else 0, ssh_host))
        target = "127.0.0.1" if ssh_host or host in ("0.0.0.0", "::") else host
        if ":" in target:
            target = f"[{target}]"
        self.url = f"http://{target}:{port}"

    def build_command(self, model: ModelSpec, candidate: TuneCandidate) -> list[str]:
        args = server_command(model, candidate, self.binary, self.host, self.port)
        openmp = OPENMP_ENV if self.hardware.cpu_cores <= LOW_CORE_LIMIT else ()
        args = ["env", f"CUDA_CACHE_PATH={self.cuda_cache_path}", f"CUDA_CACHE_MAXSIZE={CACHE_SIZE}",
                *openmp, *args]
        if not self.ssh_host:
            return args
        target = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        if ":" in target:
            target = f"[{target}]"
        forward = f"127.0.0.1:{self.port}:{target}:{self.port}"
        return host_command(["python3", "-c", _SUPERVISOR, *args], self.ssh_host,
                            "-o", "ExitOnForwardFailure=yes", "-L", forward)

    def _ready(self, proc: Process) -> None:
        deadline = time.monotonic() + self.startup_timeout
        last_error = ""
        while (remaining := deadline - time.monotonic()) > 0:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited during startup ({proc.poll()})")
            try:
                reply = self.http(self.url + "/health", None, min(2, remaining))
                if reply.get("status") in ("ok", 200) or reply.get("status_code") == 200:
                    return
            except (OSError, RuntimeError, ValueError) as exc:
                if _OOM.search(str(exc)):
                    raise
                last_error = str(exc)
            time.sleep(min(self.poll_interval, max(0, deadline - time.monotonic())))
        raise TimeoutError("startup health check timed out " + last_error)

    def _measure(self, proc: Process, result: BenchmarkResult) -> None:
        def completion(prompt: str, n: int) -> Json:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited ({proc.poll()})")
            reply = self.http(self.url + "/completion",
                              {"prompt": prompt, "n_predict": n, "temperature": 0,
                               "cache_prompt": False, "stream": False}, self.request_timeout)
            if "error" in reply:
                raise RuntimeError(str(reply["error"]))
            if proc.poll() is not None:
                raise RuntimeError(f"server exited ({proc.poll()})")
            return reply

        # The first series supplies all ranking metrics, including draft acceptance.
        modes = ("novel", "repeat") if self.prompt_mode == "both" else (self.prompt_mode,)
        for mode in modes:
            novel = mode == "novel"
            completion(_WARMUP if novel else _REPEAT_PROMPT, 8)
            runs = result.novel_tg_tok_s_runs if novel else result.repeat_tg_tok_s_runs
            rates = []
            for i in range(self.runs):
                reply = completion(_novel_prompt(i) if novel else _REPEAT_PROMPT, 64)
                runs.append(_rate(reply, "predicted"))
                acceptance = draft_acceptance(reply)
                if acceptance is not None:
                    rates.append(acceptance)
            median = statistics.median(runs)
            if novel:
                result.novel_tg_tok_s_median = median
            else:
                result.repeat_tg_tok_s_median = median
            if mode == modes[0]:
                result.tg_tok_s_runs = runs.copy()
                result.tg_tok_s_median = median
                if rates:
                    result.draft_acceptance_pct = statistics.mean(rates)
        novel_rate = result.novel_tg_tok_s_median
        if novel_rate is not None and novel_rate > 0 and result.repeat_tg_tok_s_median is not None:
            result.cache_inflation_ratio = result.repeat_tg_tok_s_median / novel_rate
        if self.pp_tokens:
            reply = completion(" hello" * self.pp_tokens, 1)
            result.pp_tok_s = _rate(reply, "prompt")
            raw_prompt_n = reply.get("timings", reply).get("prompt_n", self.pp_tokens)
            if isinstance(raw_prompt_n, bool) or not isinstance(raw_prompt_n, int) or raw_prompt_n < 0:
                raise ValueError("invalid prompt_n timing")
            result.pp_tokens = raw_prompt_n

    def _benchmark(self, result: BenchmarkResult) -> None:
        samples: list[TelemetrySample] = []
        stop = threading.Event()

        def sample() -> None:
            try:
                samples.append(self.sampler())
            except (OSError, subprocess.SubprocessError, ValueError):
                pass  # Telemetry is optional, even if the driver disappears.

        def monitor() -> None:
            sample()
            while not stop.wait(0.5):
                sample()

        started = time.monotonic()
        log = None
        thread = threading.Thread(target=monitor, daemon=True)
        proc = self.launch(result.command)
        try:
            log = _Log(proc)
            thread.start()
            self._ready(proc)
            result.startup_time_s = time.monotonic() - started
            self._measure(proc, result)
            stop.set()
            thread.join()
            sample()
            if proc.poll() is not None:
                raise RuntimeError(f"server exited before teardown ({proc.poll()})")
            result.status = "ok"
        finally:
            stop.set()
            result.exit_code = _stop(proc, bool(self.ssh_host))
            if thread.ident is not None:
                thread.join()
            tail = log.finish() if log else ""
            if log and log.oom:
                result.status = "oom"
                result.error_message = tail or "GPU allocation failed"
            elif result.status != "ok" and tail:
                result.error_message = tail
            vram = [s.vram_used_mib for s in samples if s.vram_used_mib is not None]
            power = [s.power_watts for s in samples if s.power_watts is not None]
            result.peak_vram_mib = max(vram, default=None)
            result.avg_power_w = statistics.mean(power) if power else None
            result.max_power_w = max(power, default=None)

    def run_candidate(self, model: ModelSpec, candidate: TuneCandidate) -> BenchmarkResult:
        result = BenchmarkResult(candidate, "error", command=self.build_command(model, candidate),
                                 prompt_mode=self.prompt_mode)
        if self.dry_run:
            result.status = "dry_run"
            return result
        with _exclusive():
            try:
                if self.mode == "live" and self.launch is _launch and not self.ssh_host:
                    with _host_lock():
                        self._benchmark(result)
                else:
                    self._benchmark(result)
            except Exception as exc:
                message = str(exc) or type(exc).__name__
                result.error_message = " ".join(filter(None, (message, result.error_message)))
                if result.status == "oom" or _OOM.search(result.error_message):
                    result.status = "oom"
                elif isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
                    result.status = "timeout"
                else:
                    result.status = "error"
        return result

    def run(self, model: ModelSpec, candidates: Iterable[TuneCandidate], *,
            on_result: Callable[[BenchmarkResult], None] | None = None) -> TuneReport:
        created = datetime.now(timezone.utc).isoformat()
        results = []
        for candidate in candidates:
            result = self.run_candidate(model, candidate)
            results.append(result)
            if on_result:
                on_result(result)
        winner = select_winner(results)
        return TuneReport(1, created, self.hardware, model, results,
                          next((r.candidate.candidate_id for r in results if r.candidate.is_baseline), None),
                          winner.candidate.candidate_id if winner else None,
                          [r.candidate.candidate_id for r in select_pareto_frontier(results)],
                          "dry_run" if self.dry_run else self.mode, self.binary, self.host,
                          self.cuda_cache_path, prompt_mode=self.prompt_mode)


class _SimulatedProcess:
    def __init__(self, oom: bool):
        self.code = 1 if oom else None

    def poll(self) -> int | None:
        return self.code

    def terminate(self) -> None:
        self.code = 0

    def kill(self) -> None:
        self.code = -9

    def wait(self, timeout: float | None = None) -> int:
        assert self.code is not None, "simulated server was not stopped"
        return self.code


class MockLlamaServerRunner(LlamaServerRunner):
    """Deterministic synthetic measurements through the normal benchmark lifecycle."""

    mode = "mock"

    def _benchmark(self, result: BenchmarkResult) -> None:
        c = result.candidate
        free = self.hardware.vram_free_mib
        used = self.hardware.vram_total_mib - free
        memory = c.estimated_vram_mib if c.estimated_vram_mib is not None else int(0.6 * free)
        oom = memory > free
        proc = _SimulatedProcess(oom)
        if oom:
            result.status = "oom"
            result.error_message = "simulated CUDA out of memory"
        ratio = (c.moe_cache_mib or 0) / max(1, free)
        gain = 1 + ratio * (0.8 - 0.4 * (c.moe_cache_cpu_share or 0))
        gain *= {"draft-dflash": 1.35, "draft-dspark": 1.25, "draft-mtp": 1.18,
                 "draft-dflash,ngram-cache": 1.42}.get(c.spec_type, 1)
        gain /= 1 + (c.ncmoe or 0) * 0.004
        if unsafe_lm_cpu_share(self.hardware.cpu_cores, c.load_mode, c.moe_cache_cpu_share):
            gain *= 0.32
        elif c.load_mode == "none" and c.moe_cache_cpu_share == 0:
            gain *= 1.12
        warm_gain = 1.03 + (0.28 if c.moe_cache_mib else 0)
        if "ngram-cache" in (c.spec_type or ""):
            warm_gain += 0.45
        power = round(min(245, 118 + gain * 53), 1)
        requests = 0

        def simulated_http(url: str, payload: Json | None, timeout: float) -> Json:
            nonlocal requests
            if payload is None:
                return {"status": "ok"}
            requests = 0 if payload["n_predict"] == 8 else requests + 1
            jitter = (1, 0.98, 1.02)[(requests - 1) % 3]
            boost = warm_gain if payload["prompt"] == _REPEAT_PROMPT else 1
            timing = {"predicted_per_second": round(13.5 * gain * jitter * boost, 2),
                      "prompt_per_second": round(179 * gain, 2),
                      "prompt_n": self.pp_tokens}
            if c.spec_type:
                timing.update(draft_n=100, draft_n_accepted=round(45 + gain * 12))
            return {"timings": timing}

        self.launch = lambda argv: proc
        self.http = simulated_http
        self.sampler = lambda: TelemetrySample(used + memory, power)
        super()._benchmark(result)
        result.startup_time_s = round(2.5 + memory / 1024, 2)
