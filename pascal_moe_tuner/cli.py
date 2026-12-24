"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from . import __version__
from .doctor import render_doctor_report, run_doctor
from .exporter import (atomic_write_text, generate_llama_swap_yaml, load_json_report,
                       render_markdown_report, save_json_report)
from .gguf_inspect import (KV_TYPES, MOCK_ARCHES, inspect_gguf, mock_gguf_info,
                           plan_vram, render_vram_plan)
from .hardware import detect_hardware, mock_hardware
from .planner import ModelSpec, SearchSpaceConfig, plan_candidates_with_warnings
from .rco import BPW_TIERS, build_heuristic_rco_profile, load_rco_allocation, render_rco_profile
from .router import (ENGINES, generate_route_yaml, load_route_models, mock_hardware_tier,
                     parse_route_model, plan_routes)
from .runner import CACHE_PATH, BenchmarkResult, LlamaServerRunner, MockLlamaServerRunner


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pascal-moe-tuner",
                                     description="Tune llama-server for low-VRAM NVIDIA GPUs.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(required=True, dest="command")
    detect = commands.add_parser("detect", help="inspect host CPU, RAM and GPUs")
    detect.add_argument("--ssh-host", metavar="HOST", help="query a remote Linux host")
    detect.add_argument("--json", action="store_true", help="emit a JSON profile")
    detect.add_argument("--mock", action="store_true", help="use an 11 GiB Pascal fixture")

    doctor = commands.add_parser("doctor", help="diagnose local llama.cpp builds and MoE offload")
    doctor.add_argument("--llama-server-bin", metavar="PATH", help="inspect this llama-server executable")
    doctor.add_argument("--llama-cli-bin", metavar="PATH", help="inspect this llama-cli executable")
    doctor.add_argument("--threads", "-t", type=_positive, metavar="N", help="planned llama-server thread count")
    doctor.add_argument("--json", action="store_true", help="emit a JSON diagnostic report")
    doctor.add_argument("--strict", action="store_true", help="exit 1 on warnings as well as failures")

    vram = commands.add_parser("vram-plan", help="estimate a single-GPU budget from a GGUF v3 directory")
    source = vram.add_mutually_exclusive_group(required=True)
    source.add_argument("model", nargs="?", metavar="model.gguf", help="local model or numbered shard")
    source.add_argument("--mock-arch", choices=MOCK_ARCHES, help="use synthetic metadata")
    vram.add_argument("--vram-mib", type=_positive, default=8192)
    vram.add_argument("--ctx", type=_positive, default=16384)
    vram.add_argument("--kv-type", choices=KV_TYPES, default="q8_0")
    vram.add_argument("--mmproj-mib", type=_nonnegative, default=0)
    vram.add_argument("--draft-mib", type=_nonnegative, default=0)
    vram.add_argument("--cpu-cores", type=_positive, default=4)
    vram.add_argument("--json", action="store_true", help="emit the plan as JSON")

    rco = commands.add_parser("rco-profile", help="generate llama-quantize tensor overrides")
    source = rco.add_mutually_exclusive_group(required=True)
    source.add_argument("allocation", nargs="?", help="local ISTA-DASLab .rco-allocation.txt file")
    source.add_argument("--arch", choices=("moe", "dense"), help="use built-in role heuristics")
    rco.add_argument("--target-bpw", type=float, choices=BPW_TIERS, help="heuristic tier (default 2.75)")
    rco.add_argument("--granularity", choices=("compact", "exact", "role"),
                     help="default compact for files, role for heuristics")
    rco.add_argument("--include-fixed", action="store_true", help="include float norms, routers and biases")
    rco.add_argument("--base-quant", metavar="TYPE", help="override the positional target quant")
    rco.add_argument("--input-gguf", default="model-bf16.gguf", metavar="PATH", help="source GGUF in example")
    rco.add_argument("--output-gguf", metavar="PATH", help="destination GGUF in example")
    rco.add_argument("--imatrix", metavar="PATH", help="importance matrix in example")
    output = rco.add_mutually_exclusive_group()
    output.add_argument("--flags-only", action="store_true", help="print only shell-quoted --tensor-type flags")
    output.add_argument("--json", action="store_true", help="emit the profile as JSON")

    route = commands.add_parser("route-export", help="route models to engines and emit llama-swap YAML")
    route.add_argument("--model", action="append", default=[], metavar="SPEC",
                       help="preset, model.gguf or alias=path (repeatable)")
    route.add_argument("--models-file", type=Path, metavar="JSON", help="JSON model manifest")
    source = route.add_mutually_exclusive_group()
    source.add_argument("--ssh-host", metavar="HOST", help="detect remote hardware")
    source.add_argument("--mock-gpu", choices=("8gb", "11gb", "24gb", "non-pascal"))
    route.add_argument("--gpu-arch", help="override target architecture, e.g. sm_61")
    route.add_argument("--vram-mib", type=_positive)
    route.add_argument("--ram-mib", type=_positive)
    route.add_argument("--cpu-cores", type=_positive)
    route.add_argument("--storage", choices=("ssd", "hdd", "nvme"), default="ssd")
    route.add_argument("--wrap-hdd-prewarm", action="store_true", help="prewarm known PLE shards before launch")
    route.add_argument("--ctx-size", type=_positive, default=16384)
    route.add_argument("--kv-type", choices=KV_TYPES, default="q8_0")
    for engine in ENGINES:
        route.add_argument(f"--{engine}-bin", default=engine, metavar="PATH")
    route.add_argument("--host", default="127.0.0.1", help="server bind address")
    route.add_argument("--cuda-cache-path", default=CACHE_PATH)
    route.add_argument("--health-check-timeout", type=_positive, default=300)
    route.add_argument("--proxy", help="proxy URL (only the ${PORT} macro is allowed)")
    route.add_argument("--ttl", type=_nonnegative)
    route.add_argument("--json", action="store_true", help="emit the routing plan instead of YAML")
    route.add_argument("--out", type=Path, metavar="PATH", help="write to this file instead of stdout")

    tune = commands.add_parser("tune", help="benchmark a sequential search plan")
    tune.add_argument("--model", required=True, metavar="PATH", help="GGUF path on the server")
    tune.add_argument("--name", help="model alias (defaults to filename stem)")
    kinds = tune.add_mutually_exclusive_group()
    kinds.add_argument("--moe", action="store_true", help="sweep expert placement and cache")
    kinds.add_argument("--dense", action="store_true", help="dense model (default)")
    tune.add_argument("--mmproj", metavar="PATH", help="multimodal projector")
    tune.add_argument("--draft-model", metavar="PATH", help="speculative draft GGUF")
    tune.add_argument("--draft-size-mib", type=_nonnegative, default=0, help="reserve this much for the draft")
    tune.add_argument("--ctx-size", type=_positive, default=8192, help="server context capacity (default %(default)s)")
    tune.add_argument("--runs", type=_positive, default=3, help="timed generations per prompt set (default %(default)s)")
    tune.add_argument("--prompt-mode", choices=("novel", "repeat", "both"), default="novel",
                      help="compare distinct or warmed prompts (default %(default)s)")
    tune.add_argument("--allow-unsafe-lm-cpu-share", action="store_true",
                      help="allow -lm none with CPU share >= 0.5 on hosts with at most 6 cores")
    tune.add_argument("--pp-tokens", type=_nonnegative, default=0, help="approximate long prompt length, 0 disables")
    tune.add_argument("--max-candidates", type=_positive, default=48, help="budget including baseline (default %(default)s)")
    tune.add_argument("--ssh-host", metavar="HOST", help="benchmark via an SSH tunnel")
    tune.add_argument("--llama-server-bin", default="llama-server", help="executable on server host (default %(default)s)")
    tune.add_argument("--host", default="127.0.0.1", help="server bind address (default %(default)s)")
    tune.add_argument("--port", type=_positive, default=8080, help="unused server and local tunnel port (default %(default)s)")
    tune.add_argument("--cuda-cache-path", default=CACHE_PATH, help="persistent CUDA cache directory (default %(default)s)")
    tune.add_argument("--out-dir", type=Path, default=Path("tuning-results"), help="output directory (default %(default)s)")
    for flag, name in (("json", "report.json"), ("md", "report.md"), ("swap", "llama-swap.yaml")):
        tune.add_argument(f"--{flag}-out", type=Path, metavar="PATH", help=f"override {name} location")
    mode = tune.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="preview commands with sample hardware, no processes")
    mode.add_argument("--mock", action="store_true", help="simulate timings on sample hardware")
    for name, desc in (("report", "render a Markdown report"), ("export-swap", "emit llama-swap YAML")):
        sub = commands.add_parser(name, help=desc)
        sub.add_argument("--input", required=True, type=Path, metavar="REPORT.json", help="saved JSON report")
        sub.add_argument("--out", type=Path, metavar="PATH", help="write to this file instead of stdout")
        if name == "export-swap":
            sub.add_argument("--llama-server-bin", help="override recorded binary")
            sub.add_argument("--cuda-cache-path", help="override recorded cache path")
            sub.add_argument("--model-alias", help="override model key")
    return parser


def _write(text: str, path: Path | None) -> None:
    if path is None:
        sys.stdout.write(text)
    else:
        atomic_write_text(path, text)
        print(f"Wrote {path}")


def _route_export(args: argparse.Namespace) -> None:
    models = [parse_route_model(spec) for spec in args.model]
    if args.models_file:
        models.extend(load_route_models(args.models_file))
    hw = mock_hardware_tier(args.mock_gpu) if args.mock_gpu else None
    plan = plan_routes(models, hw, ssh_host=args.ssh_host, gpu_arch=args.gpu_arch,
                       vram_mib=args.vram_mib, ram_mib=args.ram_mib, cpu_cores=args.cpu_cores,
                       storage=args.storage, wrap_hdd_prewarm=args.wrap_hdd_prewarm,
                       ctx_size=args.ctx_size, kv_type=args.kv_type, host=args.host,
                       pascal_turbo_bin=args.pascal_turbo_bin, llama_server_bin=args.llama_server_bin,
                       polystrata_bin=args.polystrata_bin, loyal6gb_bin=args.loyal6gb_bin,
                       cuda_cache_path=args.cuda_cache_path, health_check_timeout=args.health_check_timeout,
                       proxy=args.proxy, ttl=args.ttl)
    text = json.dumps(plan.to_dict(), indent=2, ensure_ascii=False) + "\n" if args.json else generate_route_yaml(plan)
    _write(text, args.out)


def _tune(args: argparse.Namespace) -> int:
    json_target = args.json_out or args.out_dir / "report.json"
    md_target = args.md_out or args.out_dir / "report.md"
    swap_target = args.swap_out or args.out_dir / "llama-swap.yaml"
    resolved_targets = [p.resolve() for p in (json_target, md_target, swap_target)]
    if len(set(resolved_targets)) != 3:
        raise ValueError("output paths (--json-out, --md-out, --swap-out) must be distinct files")
    if args.draft_size_mib and not args.draft_model:
        raise ValueError("--draft-size-mib requires --draft-model")
    if args.pp_tokens and args.pp_tokens + 2 > args.ctx_size:
        raise ValueError("--pp-tokens must leave context space for BOS and generation")
    hw = mock_hardware() if args.mock or args.dry_run else detect_hardware(args.ssh_host)
    if not hw.primary_gpu:
        raise ValueError("no NVIDIA GPU detected, check nvidia-smi or use --mock")
    if args.mock or args.dry_run:
        print("Using simulated GTX 1080 Ti hardware. No live measurements.")
    elif args.draft_model and not args.ssh_host and not args.draft_size_mib:
        args.draft_size_mib = (Path(args.draft_model).stat().st_size + 2**20 - 1) // 2**20
        print(f"Reserving {args.draft_size_mib} MiB based on the draft file size.")
    model = ModelSpec(args.name or Path(args.model).stem, args.model, args.moe, args.mmproj,
                      args.draft_model, args.draft_size_mib, args.ctx_size)
    config = SearchSpaceConfig(max_candidates=args.max_candidates,
                               allow_unsafe_lm_cpu_share=args.allow_unsafe_lm_cpu_share)
    plan, warnings = plan_candidates_with_warnings(hw, model, config)
    for warning in warnings:
        print(f"Warning — {warning}")
    runner = (MockLlamaServerRunner if args.mock else LlamaServerRunner)(
        hw, llama_server_bin=args.llama_server_bin, host=args.host, port=args.port,
        runs=args.runs, prompt_mode=args.prompt_mode, pp_tokens=args.pp_tokens, ssh_host=args.ssh_host,
        dry_run=args.dry_run, cuda_cache_path=args.cuda_cache_path)
    print(f"{model.name} — {len(plan)} candidates on {hw.hostname}, prompt mode {args.prompt_mode}", flush=True)

    def progress(row: BenchmarkResult) -> None:
        detail = shlex.join(row.command) if args.dry_run else (
            f"{row.tg_tok_s_median:.2f} tg tok/s" if row.status == "ok" else (row.error_message or "")[:160])
        print(f"  {row.candidate.candidate_id}  {row.status}  {detail}", flush=True)
        if row.cache_warning:
            print(f"  Warning — {row.cache_warning}", flush=True)

    report = runner.run(model, plan, on_result=progress)
    report.warnings.extend(warnings)
    save_json_report(report, json_target)
    print(f"Wrote {json_target}")
    _write(render_markdown_report(report), md_target)
    if report.winner:
        print(f"Winner {report.winner_id} — {report.winner.tg_tok_s_median:.2f} tg tok/s")
        _write(generate_llama_swap_yaml(report), swap_target)
    elif not args.dry_run:
        print("No successful candidate. No swap configuration written.", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "detect":
            hw = mock_hardware() if args.mock else detect_hardware(args.ssh_host)
            if args.json:
                print(json.dumps(hw.to_dict(), indent=2))
            else:
                print(f"{hw.hostname} ({hw.os_name}, {hw.source}) — {hw.cpu_model}, "
                      f"{hw.cpu_cores} cores / {hw.cpu_threads} threads")
                print(f"RAM {hw.ram_available_mib}/{hw.ram_total_mib} MiB available")
                for gpu in hw.gpus:
                    print(f"GPU {gpu.index} {gpu.name} ({gpu.arch}) — "
                          f"{gpu.vram_free_mib}/{gpu.vram_total_mib} MiB free")
                if not hw.gpus:
                    print("No NVIDIA GPUs detected.")
        elif args.command == "doctor":
            diagnosis = run_doctor(llama_server_bin=args.llama_server_bin, llama_cli_bin=args.llama_cli_bin,
                                   threads=args.threads)
            print(json.dumps(diagnosis.to_dict(), indent=2) if args.json else render_doctor_report(diagnosis))
            return int(diagnosis.status == "fail" or (args.strict and diagnosis.status == "warn"))
        elif args.command == "vram-plan":
            info = mock_gguf_info(args.mock_arch) if args.mock_arch else inspect_gguf(args.model)
            plan = plan_vram(info, vram_mib=args.vram_mib, ctx_size=args.ctx, kv_type=args.kv_type,
                             mmproj_mib=args.mmproj_mib, draft_mib=args.draft_mib, cpu_cores=args.cpu_cores)
            print(json.dumps(plan.to_dict(), indent=2) if args.json else render_vram_plan(plan))
        elif args.command == "rco-profile":
            options = dict(include_fixed=args.include_fixed, base_quant=args.base_quant,
                           input_gguf=args.input_gguf, output_gguf=args.output_gguf, imatrix=args.imatrix)
            if args.arch:
                if args.granularity in ("compact", "exact"):
                    parser.error("compact and exact granularity require an allocation file")
                profile = build_heuristic_rco_profile(args.arch, args.target_bpw or 2.75, **options)
            else:
                if args.target_bpw is not None:
                    parser.error("--target-bpw requires --arch")
                profile = load_rco_allocation(args.allocation, granularity=args.granularity or "compact", **options)
            print(json.dumps(profile.to_dict(), indent=2) if args.json else
                  render_rco_profile(profile, flags_only=args.flags_only))
        elif args.command == "route-export":
            _route_export(args)
        elif args.command == "tune":
            return _tune(args)
        else:
            report = load_json_report(args.input)
            if args.command == "report":
                _write(render_markdown_report(report), args.out)
            else:
                _write(generate_llama_swap_yaml(report, llama_server_bin=args.llama_server_bin,
                                                 cuda_cache_path=args.cuda_cache_path,
                                                 model_alias=args.model_alias), args.out)
        return 0
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
