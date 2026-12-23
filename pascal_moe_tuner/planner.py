"""Deterministic search plans and throughput/memory trade-offs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable

from .hardware import HardwareProfile

if TYPE_CHECKING:
    from .runner import BenchmarkResult


@dataclass
class ModelSpec:
    name: str
    model_path: str
    is_moe: bool = False
    mmproj_path: str | None = None
    draft_model_path: str | None = None
    draft_size_mib: int = 0
    ctx_size: int = 8192
    ngl: int | str = "auto"
    threads: int | None = None
    extra_args: list[str] = field(default_factory=list)


@dataclass
class TuneCandidate:
    candidate_id: str
    label: str
    is_baseline: bool
    args: list[str]
    no_mmproj_offload: bool = False
    moe_cache_mib: int | None = None
    moe_cache_cpu_share: float | None = None
    ncmoe: int | None = None
    spec_type: str | None = None
    fit_target_mib: int | None = None
    estimated_vram_mib: int | None = None
    rationale: str = ""


@dataclass(frozen=True)
class SearchSpaceConfig:
    moe_cache_cpu_shares: tuple[float, ...] = (0.0, 0.5, 0.95)
    ncmoe_candidates: tuple[int, ...] | None = None
    spec_types: tuple[str, ...] = ("draft-dflash", "draft-dspark", "draft-mtp",
                                   "draft-dflash,ngram-cache")
    max_candidates: int = 48
    vram_safety_margin_mib: int = 512
    cache_fractions: tuple[float, ...] = (0.25, 0.5, 0.75)
    force_mmproj_cpu: bool = False


def generate_candidates(hw: HardwareProfile, model: ModelSpec,
                        config: SearchSpaceConfig | None = None) -> list[TuneCandidate]:
    """Cover the individual knobs before trying interactions under a bounded budget."""
    cfg = config or SearchSpaceConfig()
    if cfg.max_candidates < 1 or cfg.vram_safety_margin_mib < 0:
        raise ValueError("need a positive candidate budget and nonnegative safety margin")
    if model.ctx_size < 1 or model.draft_size_mib < 0:
        raise ValueError("invalid context or draft size")
    if any(not 0 <= x <= 1 for x in cfg.moe_cache_cpu_shares + cfg.cache_fractions):
        raise ValueError("cache shares and fractions must be between zero and one")
    offload = bool(model.mmproj_path and
                   (hw.requires_mmproj_cpu_offload or cfg.force_mmproj_cpu))
    free = min(hw.vram_free_mib, hw.vram_total_mib)
    kv = max(256, (model.ctx_size + 7) // 8)
    reserve = cfg.vram_safety_margin_mib + kv
    if model.draft_model_path:
        reserve += model.draft_size_mib
    usable = max(0, free - reserve)
    caches = sorted({int(usable * f) // 128 * 128 for f in cfg.cache_fractions} - {0})
    layers = cfg.ncmoe_candidates
    if layers is None:
        step = 8 if hw.is_low_vram else 4
        layers = (0, step, 2 * step, 4 * step) if hw.ram_available_mib >= 32768 else (0, 4, 8)
    if any(n < 0 for n in layers):
        raise ValueError("expert layer counts must be nonnegative")
    specs = [s for s in cfg.spec_types if s and
             (model.draft_model_path or not {"draft-dflash", "draft-dspark"} & set(s.split(",")))]
    fits = [reserve, reserve + 512, reserve + 1024]
    base_fit = reserve if model.draft_model_path else None
    plan: list[TuneCandidate] = []
    seen: set[tuple[str, ...]] = set()

    def add(cache: int | None = None, share: float | None = None,
            n: int | None = None, spec: str | None = None, fit: int | None = base_fit) -> None:
        if len(plan) >= cfg.max_candidates:
            return
        flags: list[str] = []
        labels = []
        if offload and "--no-mmproj-offload" not in model.extra_args:
            flags.append("--no-mmproj-offload")
        for flag, value in (("--moe-cache-mib", cache), ("--moe-cache-cpu-share", share),
                            ("-ncmoe", n), ("--spec-type", spec), ("--fit-target", fit)):
            if value is not None:
                flags.extend((flag, str(value)))
                labels.append(f"{flag.lstrip('-')}={value}")
        key = tuple(flags)
        if key in seen:
            return
        seen.add(key)
        baseline = not plan
        label = "Baseline" if baseline else " ".join(labels)
        rationale = "Default placement" if baseline else "Measure " + label
        if fit is not None:
            rationale += f". Leave {fit} MiB for draft, context and safety"
        if offload:
            rationale += ". Keep projector on CPU"
        # Rough planning estimate only. GGUF layout and KV precision are unknown.
        main_weights = int(free * 0.56)
        if fit is not None:
            # Auto-fit can move main weights to RAM, but the draft and KV still need room.
            main_weights = min(main_weights, max(0, free - fit))
        estimate = main_weights + kv + (model.draft_size_mib if model.draft_model_path else 0)
        estimate += int((cache or 0) * (1 - (share or 0))) - (n or 0) * 48
        plan.append(TuneCandidate(
            "baseline" if baseline else f"c{len(plan):03d}", label, baseline, flags,
            offload or "--no-mmproj-offload" in model.extra_args, cache, share, n, spec,
            fit, max(0, estimate), rationale))

    add()
    if model.is_moe:
        # Rotate dimensions so even a short search sees multiple placements.
        for i in range(max(len(caches), len(cfg.moe_cache_cpu_shares), len(layers), len(specs))):
            if caches and cfg.moe_cache_cpu_shares:
                add(caches[i % len(caches)], cfg.moe_cache_cpu_shares[i % len(cfg.moe_cache_cpu_shares)])
            if i < len(layers):
                add(n=layers[i])
            if i < len(specs):
                add(spec=specs[i])
        for cache in caches:
            for share in cfg.moe_cache_cpu_shares:
                add(cache, share)
                for i, spec in enumerate(specs):
                    add(cache, share, layers[i % len(layers)] if layers else None, spec)
    else:
        for spec in specs:
            add(spec=spec)
        for fit in fits:
            add(fit=fit)
            for spec in specs:
                add(spec=spec, fit=fit)
    return plan


def _scores(result: BenchmarkResult) -> tuple[float, float, float]:
    """Missing secondary observations rank behind measured values."""
    return (result.tg_tok_s_median or 0.0,
            result.pp_tok_s if result.pp_tok_s is not None else -math.inf,
            -result.peak_vram_mib if result.peak_vram_mib is not None else -math.inf)


def _successful(results: Iterable[BenchmarkResult]) -> list[BenchmarkResult]:
    return [r for r in results if r.status == "ok" and r.tg_tok_s_median is not None
            and math.isfinite(r.tg_tok_s_median) and r.tg_tok_s_median > 0]


def select_winner(results: Iterable[BenchmarkResult]) -> BenchmarkResult | None:
    return max(_successful(results), key=_scores, default=None)


def select_pareto_frontier(results: Iterable[BenchmarkResult]) -> list[BenchmarkResult]:
    """Return all non-dominated points in descending winner preference."""
    ranked = sorted(_successful(results), key=_scores, reverse=True)
    frontier: list[BenchmarkResult] = []
    for point in ranked:
        score = _scores(point)
        if not any(_scores(other) != score and
                   all(a >= b for a, b in zip(_scores(other), score)) for other in frontier):
            frontier.append(point)
    return frontier
