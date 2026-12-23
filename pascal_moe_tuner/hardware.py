"""Hardware inventory from small, independently mockable host queries."""

from __future__ import annotations

import csv
import re
import shlex
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

CommandExecutor = Callable[[list[str]], str]


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    compute_cap: str
    arch: str
    vram_total_mib: int
    vram_free_mib: int
    power_limit_w: float | None = None

    @property
    def is_pascal(self) -> bool:
        return self.arch in {"sm_60", "sm_61", "sm_62"}

    @property
    def is_low_vram(self) -> bool:
        return self.vram_total_mib <= 16384

    @property
    def requires_mmproj_cpu_offload(self) -> bool:
        return self.vram_total_mib <= 12288

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GpuInfo:
        return cls(**data)

    @classmethod
    def from_nvidia_smi(cls, index: str, name: str, cap: str, total: str, free: str,
                        power: str = "") -> GpuInfo:
        arch = "sm_" + cap.replace(".", "") if re.fullmatch(r"\d+\.\d+", cap) else "unknown"
        return cls(int(index), name, cap, arch, int(total), int(free),
                   float(power) if re.fullmatch(r"\d+(\.\d+)?", power) else None)


@dataclass
class HardwareProfile:
    hostname: str
    gpus: list[GpuInfo]
    cpu_model: str
    cpu_cores: int
    cpu_threads: int
    ram_total_mib: int
    ram_available_mib: int
    os_name: str
    source: str = "local"

    @property
    def primary_gpu(self) -> GpuInfo | None:
        return self.gpus[0] if self.gpus else None

    @property
    def vram_total_mib(self) -> int:
        return self.primary_gpu.vram_total_mib if self.primary_gpu else 0

    @property
    def vram_free_mib(self) -> int:
        return self.primary_gpu.vram_free_mib if self.primary_gpu else 0

    @property
    def is_pascal(self) -> bool:
        return bool(self.primary_gpu and self.primary_gpu.is_pascal)

    @property
    def is_low_vram(self) -> bool:
        return bool(self.primary_gpu and self.primary_gpu.is_low_vram)

    @property
    def requires_mmproj_cpu_offload(self) -> bool:
        return bool(self.primary_gpu and self.primary_gpu.requires_mmproj_cpu_offload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HardwareProfile:
        return cls(**{**data, "gpus": [GpuInfo.from_dict(g) for g in data["gpus"]]})


def host_command(args: Sequence[str], ssh_host: str | None, *options: str) -> list[str]:
    """Quote the remote shell command exactly once. Local execution bypasses a shell."""
    if ssh_host is None:
        return list(args)
    if not ssh_host or ssh_host.startswith("-") or any(c.isspace() for c in ssh_host):
        raise ValueError("invalid SSH destination")
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            *options, "--", ssh_host, shlex.join(args)]


def execute(args: list[str]) -> str:
    return subprocess.run(args, text=True, capture_output=True, check=True,
                          timeout=15, errors="replace").stdout.strip()


def _gpus(output: str) -> list[GpuInfo]:
    devices = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if not row:
            continue
        index, name, cap, total, free, power = (v.strip() for v in row)
        devices.append(GpuInfo.from_nvidia_smi(index, name, cap, total, free, power))
    return sorted(devices, key=lambda device: device.index)


def parse_fields(output: str) -> dict[str, str]:
    return {key.strip(): value.strip() for key, sep, value in
            (line.partition(":") for line in output.splitlines()) if sep}


def darwin_available_mib(vm_stat: str) -> int | None:
    """Estimate reclaimable memory using the host's reported page size."""
    page = re.search(r"page size of (\d+)", vm_stat)
    fields = parse_fields(vm_stat)
    if not page or "Pages free" not in fields:
        return None
    try:
        pages = sum(int(fields.get(key, "0").rstrip(".")) for key in
                    ("Pages free", "Pages inactive", "Pages speculative"))
    except ValueError:
        return None
    return pages * int(page[1]) // 2**20


def detect_hardware(ssh_host: str | None = None, executor: CommandExecutor = execute) -> HardwareProfile:
    """Detect Linux or macOS host resources, tolerating a missing NVIDIA utility."""
    def query(*args: str, optional: bool = False) -> str:
        try:
            return executor(host_command(args, ssh_host)).strip()
        except (OSError, subprocess.SubprocessError):
            if not optional:
                raise
            return ""

    hostname = query("hostname")
    system = query("uname", "-s")
    devices = _gpus(query("nvidia-smi",
                          "--query-gpu=index,name,compute_cap,memory.total,memory.free,power.limit",
                          "--format=csv,noheader,nounits", optional=True))
    if system == "Darwin":
        info = parse_fields(query("sysctl", "machdep.cpu.brand_string", "hw.physicalcpu",
                                  "hw.logicalcpu", "hw.memsize"))
        model = info.get("machdep.cpu.brand_string", "unknown")
        cores, threads = int(info["hw.physicalcpu"]), int(info["hw.logicalcpu"])
        total = int(info["hw.memsize"]) // 2**20
        available = darwin_available_mib(query("vm_stat", optional=True)) or 0
    else:
        cpu = parse_fields(query("env", "LC_ALL=C", "lscpu"))
        model = cpu.get("Model name", "unknown")
        threads = int(cpu.get("CPU(s)", "1"))
        if "Core(s) per socket" in cpu:
            cores = int(cpu["Core(s) per socket"]) * max(1, int(cpu.get("Socket(s)", "1")))
        else:
            cores = threads // max(1, int(cpu.get("Thread(s) per core", "1")))
        mem = parse_fields(query("cat", "/proc/meminfo"))
        total = int(mem["MemTotal"].split()[0]) // 1024
        available = int(mem.get("MemAvailable", mem.get("MemFree", "0")).split()[0]) // 1024
    return HardwareProfile(hostname, devices, model, cores, threads, total, available,
                           system, f"ssh:{ssh_host}" if ssh_host else "local")


def mock_hardware() -> HardwareProfile:
    """A fixed 11 GiB fixture for simulations and process-free command previews."""
    gpu = GpuInfo(0, "GeForce GTX 1080 Ti", "6.1", "sm_61", 11264, 10240, 250.0)
    return HardwareProfile("simulated-pascal", [gpu], "Simulated CPU", 16, 32,
                           131072, 98304, "Linux")
