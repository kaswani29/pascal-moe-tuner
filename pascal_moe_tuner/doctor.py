"""Read-only local diagnostics for llama.cpp builds and MoE offload."""

from __future__ import annotations

import csv
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

from .hardware import CommandExecutor, GpuInfo, darwin_available_mib, execute, parse_fields

Status = Literal["pass", "warn", "fail"]
BinaryResolver = Callable[[str], str | None]
FileReader = Callable[[str], str]

_REBUILD = "Rebuild with -DGGML_OPENMP=OFF"
_PASSIVE = "export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0"
_GPU_QUERY = ("--query-gpu=index,name,compute_cap,memory.total,memory.free,"
              "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max")


@dataclass(frozen=True)
class DoctorCheck:
    id: str
    name: str
    status: Status
    summary: str
    details: dict[str, Any]
    recommendation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DoctorReport:
    host: dict[str, Any]
    checks: list[DoctorCheck]
    schema_version: int = 1

    @property
    def status(self) -> Status:
        return max((check.status for check in self.checks),
                   key=("pass", "warn", "fail").index, default="pass")

    @property
    def recommendations(self) -> list[str]:
        return list(dict.fromkeys(c.recommendation for c in self.checks if c.recommendation))

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "status": self.status, "host": self.host,
                "checks": [c.to_dict() for c in self.checks], "recommendations": self.recommendations}


def _read_file(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _integer(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _linkage(system: str, executor: CommandExecutor, which: BinaryResolver,
             server: str | None, cli: str | None) -> tuple[DoctorCheck, set[str]]:
    tool = ["otool", "-L"] if system == "Darwin" else ["ldd"]
    binaries = {}
    libraries: set[str] = set()
    missing, unknown, missing_libs = [], [], []
    for name, explicit in (("llama-server", server), ("llama-cli", cli)):
        path = which(explicit if explicit is not None else name)
        if not path:
            if explicit is not None:
                missing.append(explicit)
            continue
        output = executor([*tool, path])
        unresolved = [m.group(1) for m in re.finditer(r"^\s*(\S+)\s*=>\s*not found\b", output, re.MULTILINE)]
        if unresolved:
            missing_libs.extend(unresolved)
        linked = sorted(set(re.findall(r"\b(libgomp|libomp)(?=\.|\s|$)", output)))
        if linked:
            libraries.update(linked)
            result = ", ".join(linked)
        elif unresolved:
            result = "missing shared libraries: " + ", ".join(unresolved)
        elif not output or re.search(r"not a dynamic executable|statically linked|not an object file",
                                     output, re.IGNORECASE):
            result = "linkage unknown"
            unknown.append(path)
        else:
            result = "native ggml_threadpool"
        binaries[name] = {"path": path, "linkage": result}

    details = {"binaries": binaries, "missing": missing, "libraries": sorted(libraries),
               "missing_libraries": sorted(set(missing_libs))}
    issues, advice = [], []
    if missing:
        issues.append("Missing or non-executable: " + ", ".join(missing))
        advice.append("Supply executable paths for the requested llama.cpp binaries.")
    elif not binaries:
        issues.append("Neither llama-server nor llama-cli found on PATH.")
        advice.append("Pass --llama-server-bin PATH or build with -DGGML_OPENMP=OFF.")
    if missing_libs:
        issues.append("Unresolved shared libraries: " + ", ".join(sorted(set(missing_libs))))
        advice.append("Check LD_LIBRARY_PATH or rebuild llama.cpp so all shared libraries resolve.")
    if unknown:
        issues.append(f"{tool[0]} could not determine linkage for " + ", ".join(unknown))
        advice.append("Check the binary format and dynamic dependencies manually.")
    if "libgomp" in libraries:
        issues.append("In 4-core tests with GGML_OPENMP=ON, libgomp spin barriers wasted ~34% "
                      "of CPU cycles and throughput collapsed when kcompactd0 woke up.")
        advice.append(f"{_REBUILD} or run ./scripts/build_llama_pascal.sh.")
    elif "libomp" in libraries:
        issues.append("LLVM OpenMP (libomp) can spin while waiting.")
        advice.append(f"{_REBUILD} or set OMP_WAIT_POLICY=PASSIVE.")
    status: Status = "fail" if (missing or missing_libs) else "warn" if issues else "pass"
    check = DoctorCheck("openmp_linkage", "OpenMP linkage", status,
                        " ".join(issues) or "Native ggml_threadpool, no OpenMP linkage.",
                        details, " ".join(advice) or None)
    return check, libraries


def _openmp_env(env: Mapping[str, str], libraries: set[str], clean: bool) -> DoctorCheck:
    policy = env.get("OMP_WAIT_POLICY")
    spin = env.get("GOMP_SPINCOUNT")
    details = {"OMP_WAIT_POLICY": policy, "GOMP_SPINCOUNT": spin}
    passive = (policy or "").upper() == "PASSIVE"
    status: Status = "pass"
    advice = None
    if libraries:
        if passive and ("libgomp" not in libraries or spin == "0"):
            summary = "Passive waiting mitigates spin. A -DGGML_OPENMP=OFF build is preferred."
        else:
            status, summary, advice = "warn", "OpenMP workers may busy-wait.", _PASSIVE
    elif clean:
        summary = "No OpenMP runtime needs mitigation."
    elif (policy or "").upper() == "ACTIVE" or spin not in (None, "", "0"):
        status, summary, advice = "warn", "Aggressive settings may cause CPU spin.", _PASSIVE
    else:
        summary = "No confirmed OpenMP linkage."
    return DoctorCheck("openmp_env", "OpenMP environment", status, summary, details, advice)


def _cpu(system: str, executor: CommandExecutor, cpu_count: Callable[[], int | None],
         threads: int | None) -> DoctorCheck:
    if system == "Darwin":
        fields = parse_fields(executor(["sysctl", "hw.physicalcpu", "hw.logicalcpu"]))
        cores = _integer(fields.get("hw.physicalcpu"))
        logical = _integer(fields.get("hw.logicalcpu"))
    else:
        fields = parse_fields(executor(["env", "LC_ALL=C", "lscpu"]))
        logical = _integer(fields.get("CPU(s)"))
        cores = _integer(fields.get("Core(s) per socket"))
        if cores:
            cores *= _integer(fields.get("Socket(s)")) or 1
        elif logical and (smt := _integer(fields.get("Thread(s) per core"))):
            cores = logical // smt
    logical = logical or cpu_count() or cores
    estimated = not cores
    cores = cores or logical
    details = {"cpu_cores": cores, "cpu_threads": logical, "planned_threads": threads,
               "estimated_cores": estimated}
    if not cores or not logical:
        return DoctorCheck("cpu_threads", "CPU threads", "warn", "CPU count unavailable.", details,
                           "Check physical core count before choosing -t.")
    small = cores <= 4 or logical <= 6
    summary = f"{cores} physical cores{' (estimated)' if estimated else ''}, {logical} logical threads"
    if threads is not None:
        summary += f", planned -t {threads}"
        if threads > cores:
            summary += " oversubscribes physical cores"
        elif threads == cores and cores <= 4:
            summary += " leaves no spare core"
    advice = None
    if small:
        advice = (f"Use -t <= {max(1, cores - 1)} or -t <= {cores} with --moe-cache-cpu-share 0.0. "
                  "Avoid -lm none with --moe-cache-cpu-share >= 0.5 on small CPUs.")
    elif threads is not None and threads > cores:
        advice = f"Use -t {cores} or fewer threads to avoid oversubscription."
    return DoctorCheck("cpu_threads", "CPU threads", "warn" if advice else "pass", summary, details, advice)


def _nvidia_gpu(output: str) -> DoctorCheck:
    devices, notes, advice = [], [], []
    malformed = False
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if not row:
            continue
        try:
            index, name, cap, total, free, gen, max_gen, width, max_width = (v.strip() for v in row)
            gpu = GpuInfo.from_nvidia_smi(index, name, cap, total, free)
        except ValueError:
            malformed = True
            continue
        current_gen, peak_gen = _integer(gen), _integer(max_gen)
        current_width, peak_width = _integer(width), _integer(max_width)
        devices.append({**gpu.to_dict(), "pcie_gen_current": current_gen, "pcie_gen_max": peak_gen,
                        "pcie_width_current": current_width, "pcie_width_max": peak_width})
        if current_width is not None and peak_width is not None and current_width < peak_width:
            advice.append(f"GPU {index} PCIe x{current_width} instead of x{peak_width} limits hybrid "
                          "CPU/GPU MoE offload bandwidth. Check the physical slot and riser.")
        if current_gen is not None and peak_gen is not None and current_gen < peak_gen:
            notes.append(f"GPU {index} idle P-states can lower PCIe generation. Recheck under load.")
        if gpu.is_pascal:
            notes.append("Use CUDA 12.8 for Pascal. CUDA 13 dropped offline sm_61 compilation.")
            if gpu.requires_mmproj_cpu_offload:
                notes.append("Use --no-mmproj-offload for projectors on cards with <= 12 GiB VRAM.")
    if not devices:
        summary = "No usable NVIDIA GPU data."
        advice.append("Check the NVIDIA driver and run nvidia-smi.")
    else:
        summary = "1 NVIDIA GPU" if len(devices) == 1 else f"{len(devices)} NVIDIA GPUs"
        if advice:
            summary += " with reduced PCIe width"
        if malformed:
            advice.append("Check unrecognized GPU rows in nvidia-smi output.")
    return DoctorCheck("gpu", "GPU and PCIe", "warn" if advice else "pass", summary,
                       {"gpus": devices, "notes": list(dict.fromkeys(notes))}, " ".join(advice) or None)


def _darwin_gpu(executor: CommandExecutor) -> DoctorCheck:
    fields = parse_fields(executor(["sysctl", "iogpu.wired_limit_mb", "hw.memsize"]))
    display = parse_fields(executor(["system_profiler", "SPDisplaysDataType"]))
    name = display.get("Chipset Model", "GPU model unavailable")
    cores = _integer(display.get("Total Number of Cores"))
    metal = display.get("Metal Support") or display.get("Metal")
    limit = _integer(fields.get("iogpu.wired_limit_mb"))
    size = _integer(fields.get("hw.memsize"))
    total = size // 2**20 if size else None
    notes = []
    details = {"name": name, "gpu_cores": cores, "metal": metal,
               "wired_limit_mb": limit, "ram_total_mib": total, "notes": notes}
    summary = name
    if cores:
        summary += f", {cores} GPU cores"
    if metal:
        summary += f", {metal}" if metal.startswith("Metal") else f", Metal {metal}"
    status: Status = "pass"
    advice = None
    if limit is None or not total:
        status = "warn"
        summary += ", wired memory cap unavailable"
        advice = "Check sysctl iogpu.wired_limit_mb hw.memsize."
    elif limit == 0:
        summary += ", default wired GPU cap (~67-75% of unified RAM)"
        notes.append("For large local models, raise the cap with "
                     "sudo sysctl iogpu.wired_limit_mb=<MB> while leaving RAM for macOS.")
        if total < 16384:
            status = "warn"
            advice = "Use a smaller model or context to fit limited unified memory."
    else:
        summary += f", wired GPU cap {limit} MiB ({limit / total:.1%} of RAM)"
        if limit < total * 0.5 or limit > total * 0.9:
            status = "warn"
            summary += " limits model size" if limit < total * 0.5 else " can starve macOS"
            advice = "Restore the default cap with sudo sysctl iogpu.wired_limit_mb=0."
    return DoctorCheck("gpu", "GPU and unified memory", status, summary, details, advice)


def _gpu(system: str, executor: CommandExecutor) -> DoctorCheck:
    nvidia = _nvidia_gpu(executor(["nvidia-smi", _GPU_QUERY, "--format=csv,noheader,nounits"]))
    if system != "Darwin":
        return nvidia
    mac = _darwin_gpu(executor)
    if not nvidia.details["gpus"]:
        return mac
    details = {**mac.details, **nvidia.details, "notes": mac.details["notes"] + nvidia.details["notes"]}
    advice = " ".join(c.recommendation for c in (mac, nvidia) if c.recommendation)
    return DoctorCheck("gpu", "GPU, unified memory and PCIe", "warn" if advice else "pass",
                       f"{mac.summary}. {nvidia.summary}", details, advice or None)


def _linux_memory(read_file: FileReader) -> DoctorCheck:
    def read(path: str) -> str:
        try:
            return read_file(path).strip()
        except OSError:
            return ""

    fields = parse_fields(read("/proc/meminfo"))
    swappiness = _integer(read("/proc/sys/vm/swappiness"))

    def mib(key: str) -> float | None:
        parts = fields.get(key, "").split()
        value = _integer(parts[0]) if parts else None
        return value / 1024 if value is not None else None

    total = mib("MemTotal")
    available = mib("MemAvailable") if "MemAvailable" in fields else mib("MemFree")
    swap, free = mib("SwapTotal"), mib("SwapFree")
    used = swap - free if swap is not None and free is not None else None
    details = {"ram_total_mib": total, "ram_available_mib": available, "swap_total_mib": swap,
               "swap_used_mib": used, "swap_free_mib": free, "swappiness": swappiness,
               "HugePages_Total": _integer(fields.get("HugePages_Total")),
               "HugePages_Free": _integer(fields.get("HugePages_Free")),
               "Hugepagesize": fields.get("Hugepagesize"), "AnonHugePages": fields.get("AnonHugePages")}
    advice = []
    if swappiness is None:
        advice.append("Check /proc/sys/vm/swappiness.")
    elif swappiness >= 60:
        advice.append("Reduce swap thrashing during MoE offload with sudo sysctl -w vm.swappiness=10 or 1.")
    high_swap = used is not None and (used >= 1024 or (swap is not None and 0 < swap <= 4 * used))
    return _memory_check(details, high_swap, advice)


def _swap_mib(output: str, field: str) -> float | None:
    match = re.search(rf"\b{field}\s*=\s*(\d+(?:\.\d+)?)\s*([KMGT])", output, re.IGNORECASE)
    if not match:
        return None
    return float(match[1]) * {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024**2}[match[2].upper()]


def _darwin_memory(executor: CommandExecutor) -> DoctorCheck:
    fields = parse_fields(executor(["sysctl", "hw.memsize", "vm.swapusage"]))
    size = _integer(fields.get("hw.memsize"))
    total = size // 2**20 if size else None
    swap = fields.get("vm.swapusage", "")
    used = _swap_mib(swap, "used")
    details = {"ram_total_mib": total, "ram_available_mib": darwin_available_mib(executor(["vm_stat"])),
               "swap_total_mib": _swap_mib(swap, "total"), "swap_used_mib": used,
               "swap_free_mib": _swap_mib(swap, "free")}
    high_swap = used is not None and (used >= 4096 or (total is not None and used >= total / 4))
    return _memory_check(details, high_swap, [])


def _memory_check(details: dict[str, Any], high_swap: bool, advice: list[str]) -> DoctorCheck:
    available, total = details["ram_available_mib"], details["ram_total_mib"]
    used, swap = details["swap_used_mib"], details["swap_total_mib"]
    if None in (available, total, used, swap, details["swap_free_mib"]):
        advice.append("Check host permissions and memory statistics.")
    if available is not None and available < 4096:
        advice.append("Less than 4096 MiB available. Free RAM or reduce context size.")
    if high_swap:
        advice.append("High swap usage. Reduce the model's RAM footprint before benchmarking.")
    summary = (f"RAM {_display(available)}/{_display(total)} MiB available, "
               f"swap {_display(used)}/{_display(swap)} MiB used ({_display(details['swap_free_mib'])} MiB free)")
    if "swappiness" in details:
        summary += f", vm.swappiness={_display(details['swappiness'])}"
    return DoctorCheck("memory_swap", "Memory and swap", "warn" if advice else "pass",
                       summary, details, " ".join(advice) or None)


def _display(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return "?" if value is None else str(value)


def run_doctor(*, llama_server_bin: str | None = None, llama_cli_bin: str | None = None,
               threads: int | None = None, executor: CommandExecutor = execute,
               env: Mapping[str, str] | None = None, read_file: FileReader = _read_file,
               which: BinaryResolver = shutil.which, os_name: str | None = None,
               hostname: str | None = None, cpu_count: Callable[[], int | None] = os.cpu_count) -> DoctorReport:
    """Diagnose a local deployment. All host queries can be replaced for offline use."""
    if threads is not None and threads < 1:
        raise ValueError("threads must be positive")

    def query(args: list[str]) -> str:
        try:
            return executor(args).strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    system = os_name if os_name is not None else platform.system()
    linkage, libraries = _linkage(system, query, which, llama_server_bin, llama_cli_bin)
    environment = _openmp_env(os.environ if env is None else env, libraries, linkage.status == "pass")
    cpu = _cpu(system, query, cpu_count, threads)
    gpu = _gpu(system, query)
    memory = _darwin_memory(query) if system == "Darwin" else _linux_memory(read_file)
    host = {"os": system, "hostname": hostname if hostname is not None else platform.node(),
            "cpu_cores": cpu.details["cpu_cores"], "cpu_threads": cpu.details["cpu_threads"],
            "ram_total_mib": memory.details["ram_total_mib"]}
    return DoctorReport(host, [linkage, environment, cpu, gpu, memory])


def render_doctor_report(report: DoctorReport) -> str:
    """Format the diagnostic results without repeating recommendations."""
    lines = [f"Doctor — {report.host['hostname']} ({report.host['os']})", ""]
    for check in report.checks:
        lines.append(f"[{check.status.upper()}] {check.name} — {check.summary}")
        data = check.details
        if check.id == "openmp_linkage":
            for binary in data["binaries"].values():
                lines.append(f"  {binary['path']} — {binary['linkage']}")
        elif check.id == "openmp_env":
            lines.append("  " + "  ".join(f"{k}={v if v is not None else 'unset'}" for k, v in data.items()))
        elif check.id == "gpu":
            for gpu in data.get("gpus", []):
                lines.append(f"  GPU {gpu['index']} {gpu['name']} ({gpu['arch']}) — "
                             f"{gpu['vram_free_mib']}/{gpu['vram_total_mib']} MiB free, "
                             f"PCIe Gen{_display(gpu['pcie_gen_current'])} x{_display(gpu['pcie_width_current'])} "
                             f"(max Gen{_display(gpu['pcie_gen_max'])} x{_display(gpu['pcie_width_max'])})")
            lines.extend(f"  {note}" for note in data.get("notes", []))
        elif check.id == "memory_swap" and "HugePages_Total" in data:
            lines.append("  " + "  ".join(f"{k}={_display(data[k])}" for k in
                                         ("HugePages_Total", "HugePages_Free", "Hugepagesize", "AnonHugePages")))
    lines.extend(["", f"Overall: {report.status.upper()}"])
    if report.recommendations:
        lines.extend(["", "Recommendations"])
        lines.extend(f"  {i}. {text}" for i, text in enumerate(report.recommendations, 1))
    return "\n".join(lines)
