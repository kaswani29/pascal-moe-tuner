"""Versioned JSON, Markdown summaries and a small llama-swap YAML emitter."""

from __future__ import annotations

import json
import os
import shlex
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .hardware import HardwareProfile
from .planner import ModelSpec, TuneCandidate
from .runner import CACHE_SIZE, OPENMP_ENV, BenchmarkResult, TuneReport, server_command


def atomic_write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    if target.is_symlink():
        raise PermissionError(f"refusing to write through symlink: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _yaml_quote(value: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("YAML value contains invalid Unicode surrogate") from exc
    return json.dumps(value, ensure_ascii=False)


def _reject_macro(name: str, value: str) -> str:
    # An unfinished opener can consume a later generated ${PORT} in the same scalar.
    if "${" in value:
        raise ValueError(f"{name} must not contain llama-swap macro syntax (${{...}})")
    return value


def _validate_proxy(proxy: str) -> None:
    _reject_macro("proxy", proxy.replace("${PORT}", ""))


def save_json_report(report: TuneReport, path: str | Path) -> None:
    atomic_write_text(path, json.dumps(asdict(report), indent=2, allow_nan=False) + "\n")


def load_json_report(path: str | Path) -> TuneReport:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("unsupported report schema")
    data["hardware"] = HardwareProfile.from_dict(data["hardware"])
    data["model"] = ModelSpec(**data["model"])
    for row in data["results"]:
        row["candidate"] = TuneCandidate(**row["candidate"])
    data["results"] = [BenchmarkResult(**row) for row in data["results"]]
    return TuneReport(**data)


def _cell(value: str) -> str:
    return " ".join(value.split()).replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def _delta(before: float | None, after: float | None) -> str:
    return "—" if not before or after is None else f"{100 * (after / before - 1):+.1f}%"


def _status(row: BenchmarkResult) -> str:
    return {"ok": "OK", "oom": "**OOM**", "error": "**ERROR**",
            "timeout": "**TIMEOUT**", "dry_run": "PLANNED"}[row.status]


def _deployment(report: TuneReport, binary: str | None = None) -> str:
    winner = report.winner
    if winner is None:
        raise ValueError("no successful winner to export")
    sentinel = "\x00LLAMA_SWAP_PORT\x00"
    argv = server_command(report.model, winner.candidate, binary or report.llama_server_bin,
                          report.host, sentinel)
    quoted = []
    for arg in argv:
        if arg == sentinel:
            quoted.append("${PORT}")
        else:
            _reject_macro("command argument", arg)
            quoted.append(shlex.quote(arg))
    return " ".join(quoted)


def render_markdown_report(report: TuneReport) -> str:
    hw, model = report.hardware, report.model
    winner = report.winner
    baseline = next((r for r in report.results if r.candidate.candidate_id == report.baseline_id), None)
    gpu = hw.primary_gpu
    gpu_text = f"{gpu.name} ({gpu.arch}), {gpu.vram_free_mib}/{gpu.vram_total_mib} MiB free" if gpu else "None"
    lines = [f"# Tuning report — {_cell(model.name)}", "",
             f"{report.created_at} · **{report.mode.upper()}**", ""]
    if report.mode != "live":
        lines += ["> Synthetic profile. This report contains no live benchmark measurements.", ""]
    for warning in report.warnings:
        lines += [f"> **Warning** — {_cell(warning)}", ""]
    inflated = [r for r in report.results if r.cache_warning]
    if inflated:
        lines += [f"> **Cache inflation warning** — {len(inflated)} candidates reached at least "
                  "1.25× on warm repeats. Ranking uses novel prompts.", ""]
    lines += ["## Hardware & Model", "",
              f"- Prompt mode — `{report.prompt_mode}`",
              f"- Host — {_cell(hw.hostname)} ({_cell(hw.os_name)}, {_cell(hw.source)})",
              f"- GPU — {_cell(gpu_text)}",
              f"- CPU — {_cell(hw.cpu_model)}, {hw.cpu_cores} cores / {hw.cpu_threads} threads",
              f"- RAM — {hw.ram_available_mib}/{hw.ram_total_mib} MiB available",
              f"- Model — {_cell(model.model_path)} ({'MoE' if model.is_moe else 'dense'}), {model.ctx_size} context",
              f"- Draft — {_cell(model.draft_model_path or 'none')} ({model.draft_size_mib} MiB)",
              f"- Projector — {_cell(model.mmproj_path or 'none')}", "",
              "## Before vs. After", "",
              "| Metric | Baseline | Best Tuned Winner | Delta / Speedup |",
              "|:--|--:|--:|--:|"]
    for title, key in [("tg tok/s (median)", "tg_tok_s_median"), ("pp tok/s", "pp_tok_s"),
                       ("Draft Acceptance %", "draft_acceptance_pct"), ("Peak VRAM MiB", "peak_vram_mib"),
                       ("Avg Power W", "avg_power_w"), ("Max Power W", "max_power_w")]:
        before = getattr(baseline, key) if baseline and baseline.status == "ok" else None
        after = getattr(winner, key) if winner else None
        lines.append(f"| {title} | {_number(before)} | {_number(after)} | {_delta(before, after)} |")
    lines += ["", f"Baseline status — {_status(baseline) if baseline else 'absent'}. "
              f"Winner — {report.winner_id or 'none'}. Deltas are relative to baseline.", "",
              "## Pareto Frontier", "",
              "Non-dominated candidates by generation, prompt processing and peak memory.", ""]
    frontier = {row.candidate.candidate_id: row for row in report.results}
    for key in report.pareto_ids:
        row = frontier[key]
        lines.append(f"- **{key}** — {_number(row.tg_tok_s_median)} tg tok/s, "
                     f"{_number(row.pp_tok_s)} pp tok/s, {_number(row.peak_vram_mib)} MiB")
    if not report.pareto_ids:
        lines.append("No successful measurements.")
    lines += ["", "## Full Candidate Leaderboard", "",
              "| ID | Configuration | Status | tg tok/s | pp tok/s | Draft % | Peak MiB | Avg / max W | "
              "Cache inflation (repeat / novel) | Notes |",
              "|:--|:--|:--|--:|--:|--:|--:|--:|--:|:--|"]
    for row in sorted(report.results, key=lambda r: (r.status != "ok", -(r.tg_tok_s_median or 0),
                                                    -(r.pp_tok_s or 0), r.peak_vram_mib or float("inf"))):
        c = row.candidate
        ratio = "—" if row.cache_inflation_ratio is None else f"{row.cache_inflation_ratio:.2f}×"
        if row.cache_warning:
            ratio = f"**{ratio}**"
        lines.append(f"| {c.candidate_id} | {_cell(c.label)} | {_status(row)} | "
                     f"{_number(row.tg_tok_s_median)} | {_number(row.pp_tok_s)} | "
                     f"{_number(row.draft_acceptance_pct)} | {_number(row.peak_vram_mib)} | "
                     f"{_number(row.avg_power_w)} / {_number(row.max_power_w)} | "
                     f"{ratio} | {_cell(row.error_message or '')[:240]} |")
    if winner:
        lines += ["", "## Winning llama-server command", "", "```sh",
                  shlex.join(winner.command) if winner.command else _deployment(report), "```"]
    return "\n".join(lines) + "\n"


def generate_llama_swap_yaml(report: TuneReport, *, llama_server_bin: str | None = None,
                             cuda_cache_path: str | None = None, model_alias: str | None = None,
                             health_check_timeout: int = 300, proxy: str | None = None,
                             ttl: int | None = None, aliases: Iterable[str] = ()) -> str:
    """JSON string literals (UTF-8) are valid YAML 1.2 double-quoted scalars."""
    if health_check_timeout <= 0 or (ttl is not None and ttl < 0):
        raise ValueError("invalid timeout or TTL")
    quote = _yaml_quote
    cache = _reject_macro("cuda_cache_path", cuda_cache_path or report.cuda_cache_path)
    key_name = _reject_macro("model_alias", model_alias or report.model.name)
    lines = [f"healthCheckTimeout: {health_check_timeout}", "models:",
             f"  {quote(key_name)}:",
             "    env:", f"      - {quote('CUDA_CACHE_PATH=' + cache)}",
             f"      - {quote(f'CUDA_CACHE_MAXSIZE={CACHE_SIZE}')}",
             *(f"      - {quote(setting)}" for setting in OPENMP_ENV),
             f"    cmd: {quote(_deployment(report, llama_server_bin))}"]
    if proxy is not None:
        _validate_proxy(proxy)
        lines.append(f"    proxy: {quote(proxy)}")
    if ttl is not None:
        lines.append(f"    ttl: {ttl}")
    names = [_reject_macro("alias", name) for name in aliases]
    if names:
        lines.append("    aliases:")
        lines.extend(f"      - {quote(name)}" for name in names)
    return "\n".join(lines) + "\n"
