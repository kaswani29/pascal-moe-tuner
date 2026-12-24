"""Deterministic, single-GPU routing and multi-model llama-swap export."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

from .exporter import _reject_macro, _validate_proxy, _yaml_quote
from .gguf_inspect import KV_TYPES, MOCK_ARCHES, GgufInfo, inspect_gguf, mock_gguf_info, plan_vram
from .hardware import GpuInfo, HardwareProfile, detect_hardware
from .runner import CACHE_PATH, CACHE_SIZE, OPENMP_ENV, _normalize_host

ENGINES = ("pascal-turbo", "llama-server", "polystrata", "loyal6gb")
_TIERS = {
    "8gb": ("GTX 1070", "sm_61", 8192, 4, 32768),
    "11gb": ("GTX 1080 Ti", "sm_61", 11264, 8, 65536),
    "24gb": ("Tesla P40", "sm_61", 24576, 16, 131072),
    "non-pascal": ("RTX 3090", "sm_86", 24576, 16, 65536),
}
_PLE_RAM_MIB = 24576
_SHARD_ONE = "-00001-of-00002.gguf"


@dataclass(frozen=True)
class RouteModelSpec:
    """Deployment paths belong to the server. A preset supplies offline metadata."""

    alias: str
    model_path: str
    preset: str | None = None
    aliases: tuple[str, ...] = ()
    ple_path: str | None = None
    mmproj_path: str | None = None
    draft_model_path: str | None = None
    engine: str | None = None
    arch: str | None = None
    is_moe: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RouteDecision:
    alias: str
    model_path: str
    engine: str
    cmd: str
    env: tuple[str, ...]
    aliases: tuple[str, ...]
    notes: tuple[str, ...]
    warnings: tuple[str, ...]
    prewarm_command: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoutePlan:
    hardware: HardwareProfile
    decisions: list[RouteDecision]
    storage: str
    health_check_timeout: int = 300
    proxy: str | None = None
    ttl: int | None = None
    schema_version: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        if (type(self.health_check_timeout) is not int or self.health_check_timeout <= 0
                or self.ttl is not None and (type(self.ttl) is not int or self.ttl < 0)):
            raise ValueError("invalid timeout or TTL")
        if self.proxy is not None:
            _validate_proxy(self.proxy)
            _yaml_quote(self.proxy)

    def to_dict(self) -> dict[str, Any]:
        # Exclude the inventory hostname, SSH destination and other host identifiers.
        gpu = self.hardware.primary_gpu
        target = {"gpu_name": gpu.name if gpu else None, "gpu_arch": gpu.arch if gpu else None,
                  "vram_mib": self.hardware.vram_total_mib, "ram_mib": self.hardware.ram_total_mib,
                  "cpu_cores": self.hardware.cpu_cores}
        return {"schema_version": self.schema_version, "hardware": target, "storage": self.storage,
                "health_check_timeout": self.health_check_timeout, "proxy": self.proxy, "ttl": self.ttl,
                "decisions": [d.to_dict() for d in self.decisions]}


def _text(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"invalid {name}")
    _yaml_quote(value)  # Require valid UTF-8 even for JSON-only plans.
    return _reject_macro(name, value)


def _gpu(name: str, arch: str, vram: int) -> GpuInfo:
    _text("gpu_arch", arch)
    digits = arch.removeprefix("sm_")
    cap = f"{digits[:-1]}.{digits[-1]}" if digits.isdigit() and len(digits) >= 2 else "unknown"
    return GpuInfo(0, name, cap, arch, vram, vram)


def mock_hardware_tier(tier: str) -> HardwareProfile:
    """Return an isolated, process-free target with the full VRAM budget available."""
    if tier not in _TIERS:
        raise ValueError(f"unknown GPU tier {tier}")
    name, arch, vram, cores, ram = _TIERS[tier]
    return HardwareProfile("simulated", [_gpu(name, arch, vram)], "Simulated CPU",
                           cores, cores * 2, ram, ram, "Linux", "mock")


def _target(hardware: HardwareProfile | None, ssh_host: str | None, gpu_arch: str | None,
            vram_mib: int | None, ram_mib: int | None, cpu_cores: int | None) -> HardwareProfile:
    if ssh_host is not None:
        _text("ssh_host", ssh_host)
    for value in (vram_mib, ram_mib, cpu_cores):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("VRAM, RAM and core overrides must be positive integers")
    if hardware is None:
        if None not in (gpu_arch, vram_mib, ram_mib, cpu_cores):
            hardware = HardwareProfile("target", [], "Target CPU", cpu_cores, cpu_cores,
                                       ram_mib, ram_mib, "unknown", "explicit")
        else:
            hardware = detect_hardware(ssh_host)
    gpu = hardware.primary_gpu
    if not gpu or gpu_arch is not None or vram_mib is not None:
        arch = gpu_arch if gpu_arch is not None else (gpu.arch if gpu else "unknown")
        name = gpu.name if gpu and arch == gpu.arch else "Target GPU"
        gpu = _gpu(name, arch, vram_mib or hardware.vram_total_mib)
    _text("GPU name", gpu.name)
    _text("GPU architecture", gpu.arch)
    return replace(hardware, gpus=[gpu], cpu_cores=cpu_cores or hardware.cpu_cores,
                   ram_total_mib=ram_mib or hardware.ram_total_mib,
                   ram_available_mib=ram_mib or hardware.ram_available_mib)


def parse_route_model(spec: str) -> RouteModelSpec:
    """Parse a preset, GGUF path or alias=path (also accepts alias=preset)."""
    _text("model", spec)
    alias, sep, path = spec.partition("=")
    if not sep or "/" in alias:
        alias, path = Path(spec).stem, spec
    _text("alias", alias)
    _text("model_path", path)
    if path in MOCK_ARCHES:
        return RouteModelSpec(alias, f"{path}.gguf", preset=path)
    if not path.lower().endswith(".gguf") and not Path(path).is_file():
        raise ValueError("expected a GGUF path or known model preset")
    return RouteModelSpec(alias, path)


def load_route_models(path: str | Path) -> list[RouteModelSpec]:
    """Read a JSON array or an object with a models array."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(rows, dict):
        rows = rows.get("models")
    if not isinstance(rows, list):
        raise ValueError("expected a JSON array of models")
    models = []
    for row in rows:
        if isinstance(row, str):
            models.append(parse_route_model(row))
            continue
        if not isinstance(row, dict):
            raise ValueError("expected a model string or object")
        for short, key in (("path", "model_path"), ("name", "alias"), ("mock_arch", "preset")):
            if short in row:
                if key in row:
                    raise ValueError(f"specify only one of {short} and {key}")
                row[key] = row.pop(short)
        if "model_path" not in row and "preset" in row:
            row["model_path"] = f"{row['preset']}.gguf"
        model_path = _text("model_path", row.get("model_path"))
        row.setdefault("alias", Path(model_path).stem)
        if "aliases" in row:
            if not isinstance(row["aliases"], list):
                raise ValueError("aliases must be an array")
            row["aliases"] = tuple(row["aliases"])
        try:
            models.append(RouteModelSpec(**row))
        except TypeError as exc:
            raise ValueError(f"invalid model entry: {exc}") from exc
    return models


def _validate_model(model: RouteModelSpec, names: set[str]) -> None:
    if not isinstance(model.aliases, (list, tuple)):
        raise ValueError("aliases must be an array")
    for alias in (model.alias, *model.aliases):
        _text("alias", alias)
        if alias in names:
            raise ValueError(f"duplicate model alias {alias!r}")
        names.add(alias)
    _text("model_path", model.model_path)
    for key in ("ple_path", "mmproj_path", "draft_model_path", "preset", "arch", "engine"):
        value = getattr(model, key)
        if value is not None:
            _text(key, value)
    if model.engine is not None and model.engine not in ENGINES:
        raise ValueError(f"unknown engine {model.engine}")
    if model.is_moe is not None and not isinstance(model.is_moe, bool):
        raise ValueError("is_moe must be a boolean")


def _metadata(model: RouteModelSpec) -> GgufInfo | None:
    if model.preset:
        return mock_gguf_info(model.preset)
    if Path(model.model_path).exists():
        return inspect_gguf(model.model_path)
    return None


def _choose_engine(model: RouteModelSpec, info: GgufInfo | None, hw: HardwareProfile,
                   warnings: list[str]) -> tuple[str, bool, bool]:
    label = " ".join((model.alias, Path(model.model_path).name, model.arch or "", model.preset or "",
                      info.arch if info else "", info.name if info else "")).lower()
    gemma = bool(re.search(r"gemma-?4", label + " " + model.model_path.lower()))
    loyal = bool(re.search(r"loyal|tq1_0|rotated[-_ ]ternary", label) or (info and info.has_tq1_0))
    qwen = bool(re.search(r"qwen-?4", label))
    ple = (model.ple_path is not None or bool(info and info.has_ple and (info.is_sharded or qwen))
           or bool(re.search(r"split[-_ ]?ple|20b[-_ ]?n-?gram", label))
           or (qwen and bool(re.search(r"n[-_ ]?gram|\bple\b|_ple|gsq.*(?:iq3|q3_?k)[-_]xxs", label))))
    moe = model.is_moe
    if moe is None:
        moe = bool((info and info.is_moe) or gemma or qwen or "moe" in label or re.search(r"\d+b-a\d+b", label))
    pascal = hw.primary_gpu.arch == "sm_61"
    if model.engine:
        engine = model.engine
    elif loyal:
        engine = "loyal6gb"
    elif ple:
        engine = "polystrata"
    else:
        engine = "pascal-turbo" if pascal and (moe or hw.vram_total_mib <= 12288) else "llama-server"
    if engine == "polystrata" and hw.ram_total_mib < _PLE_RAM_MIB:
        engine = "pascal-turbo" if pascal else "llama-server"
        warnings.append(f"PolyStrata requires at least {_PLE_RAM_MIB} MiB of host RAM. Falling back to {engine}.")
    return engine, gemma, moe


def _prewarm(model: RouteModelSpec) -> tuple[str, bool]:
    shard = model.ple_path
    if not shard and model.model_path.endswith(_SHARD_ONE):
        shard = model.model_path.removesuffix(_SHARD_ONE) + "-00002-of-00002.gguf"
    if shard and shard.startswith("-"):
        shard = "./" + shard  # Avoid interpreting a relative filename as a cat option.
    return f"cat {shlex.quote(shard or '<ple-shard2.gguf>')} > /dev/null", bool(shard)


def _route(model: RouteModelSpec, hw: HardwareProfile, binaries: dict[str, str], *,
           host: str, cache: str, storage: str, wrap: bool, ctx_size: int, kv_type: str) -> RouteDecision:
    info = _metadata(model)
    warnings: list[str] = []
    notes: list[str] = []
    engine, gemma, moe = _choose_engine(model, info, hw, warnings)
    env = [f"CUDA_CACHE_PATH={cache}", f"CUDA_CACHE_MAXSIZE={CACHE_SIZE}", *OPENMP_ENV]
    if hw.primary_gpu.arch == "sm_61" and engine != "llama-server":
        env.append("GGML_CUDA_PASCAL_GRAPHS=auto")
    args = [binaries[engine], "-m", model.model_path, "--host", host]
    if gemma or "tandem" in (model.draft_model_path or "").lower():
        env.append("LLAMA_MOE_UBATCH=0")
        args.extend(["-ub", "512"])
    if model.mmproj_path:
        args.extend(["--mmproj", model.mmproj_path])
        if hw.requires_mmproj_cpu_offload:
            args.append("--no-mmproj-offload")
    if model.draft_model_path:
        args.extend(["-md", model.draft_model_path])
    if model.ple_path and engine == "polystrata":
        args.extend(["--ple", model.ple_path])

    # Only compatible forks accept the planner's load mode and expert cache flags.
    flags = ["-c", str(ctx_size), "-ctk", kv_type, "-ctv", kv_type, "--fit", "on"]
    if engine in ("pascal-turbo", "polystrata") and moe and hw.vram_total_mib:
        if info is None and gemma:
            info = mock_gguf_info("gemma4")
            warnings.append("Using estimated Gemma-4 weights. Inspect the local GGUF for precise placement.")
        if info and info.is_moe and info.block_count and (info.head_count or info.head_count_kv is not None):
            budget = plan_vram(info, vram_mib=hw.vram_total_mib, cpu_cores=hw.cpu_cores,
                               ctx_size=ctx_size, kv_type=kv_type)
            flags = budget.recommended_flags
            warnings.extend(budget.warnings)
        else:
            warnings.append("Missing MoE metadata. Using automatic placement without a fixed expert cache.")
    server = shlex.join([*args, *flags])
    cmd = server + " --port ${PORT}"
    prewarm = None
    if storage == "hdd" and engine == "polystrata":
        prewarm, concrete = _prewarm(model)
        notes.append(f"Prewarm PLE in RAM: {prewarm}")
        if wrap and concrete:
            # Preserve one unquoted swap macro. The inner shell sees the port only as $1.
            script = f'{prewarm} && exec {server} --port "$1"'
            cmd = shlex.join(["sh", "-c", script, "sh"]) + " ${PORT}"
    return RouteDecision(model.alias, model.model_path, engine, cmd, tuple(env),
                         tuple(model.aliases), tuple(notes), tuple(warnings), prewarm)


def plan_routes(models: Iterable[RouteModelSpec | str], hardware: HardwareProfile | None = None, *,
                ssh_host: str | None = None, gpu_arch: str | None = None, vram_mib: int | None = None,
                ram_mib: int | None = None, cpu_cores: int | None = None, storage: str = "ssd",
                wrap_hdd_prewarm: bool = False, ctx_size: int = 16384, kv_type: str = "q8_0",
                pascal_turbo_bin: str = "pascal-turbo", llama_server_bin: str = "llama-server",
                polystrata_bin: str = "polystrata", loyal6gb_bin: str = "loyal6gb",
                cuda_cache_path: str = CACHE_PATH, host: str = "127.0.0.1",
                health_check_timeout: int = 300, proxy: str | None = None, ttl: int | None = None) -> RoutePlan:
    """Plan one engine per model without launching a server or reading tensor payloads."""
    specs = [parse_route_model(m) if isinstance(m, str) else m for m in models]
    if not specs:
        raise ValueError("provide at least one model via --model or --models-file")
    names: set[str] = set()
    for spec in specs:
        _validate_model(spec, names)
    if storage not in ("ssd", "hdd", "nvme") or kv_type not in KV_TYPES:
        raise ValueError("invalid storage or KV type")
    if type(ctx_size) is not int or ctx_size <= 0:
        raise ValueError("context size must be a positive integer")
    binaries = {"pascal-turbo": pascal_turbo_bin, "llama-server": llama_server_bin,
                "polystrata": polystrata_bin, "loyal6gb": loyal6gb_bin}
    for engine, binary in binaries.items():
        _text(f"{engine} binary", binary)
    _text("cuda_cache_path", cuda_cache_path)
    host = _normalize_host(_text("host", host))
    hw = _target(hardware, ssh_host, gpu_arch, vram_mib, ram_mib, cpu_cores)
    decisions = [_route(m, hw, binaries, host=host, cache=cuda_cache_path, storage=storage,
                        wrap=wrap_hdd_prewarm, ctx_size=ctx_size, kv_type=kv_type) for m in specs]
    return RoutePlan(hw, decisions, storage, health_check_timeout, proxy, ttl)


def generate_route_yaml(plan: RoutePlan) -> str:
    """Emit a UTF-8 llama-swap configuration in model input order."""
    hw = plan.hardware
    gpu = hw.primary_gpu
    target = f"{gpu.name} ({gpu.arch}), {gpu.vram_total_mib} MiB VRAM, {hw.ram_total_mib} MiB RAM"
    _reject_macro("target", target)
    lines = ["# Build with GGML_OPENMP=OFF for zero libgomp spin-wait overhead.",
             "# Target GPU: " + " ".join(target.splitlines()),
             f"healthCheckTimeout: {plan.health_check_timeout}", "models:"]
    for decision in plan.decisions:
        if decision.engine not in ENGINES:
            raise ValueError("invalid engine")
        # Also check directly constructed decisions at the serialization boundary.
        for name in (decision.alias, *decision.aliases):
            _reject_macro("alias", name)
        for item in (*decision.env, *decision.notes, *decision.warnings):
            _reject_macro("environment or comment", item)
        _reject_macro("command", decision.cmd.removesuffix(" ${PORT}"))
        lines.append(f"  # Engine: {decision.engine}")
        for warning in decision.warnings:
            lines.extend(f"  # Warning: {part}" for part in warning.splitlines())
        for note in decision.notes:
            lines.extend(f"  # {part}" for part in note.splitlines())
        lines.extend([f"  {_yaml_quote(decision.alias)}:", "    env:"])
        lines.extend(f"      - {_yaml_quote(item)}" for item in decision.env)
        lines.append(f"    cmd: {_yaml_quote(decision.cmd)}")
        if plan.proxy is not None:
            lines.append(f"    proxy: {_yaml_quote(plan.proxy)}")
        if plan.ttl is not None:
            lines.append(f"    ttl: {plan.ttl}")
        if decision.aliases:
            lines.append("    aliases:")
            lines.extend(f"      - {_yaml_quote(name)}" for name in decision.aliases)
    return "\n".join(lines) + "\n"
