"""Plan and benchmark llama-server deployments on constrained NVIDIA GPUs."""

from __future__ import annotations

__version__ = "1.0.0"

from .doctor import DoctorCheck, DoctorReport, render_doctor_report, run_doctor
from .exporter import (generate_llama_swap_yaml, load_json_report,
                       render_markdown_report, save_json_report)
from .hardware import GpuInfo, HardwareProfile, detect_hardware, mock_hardware
from .gguf_inspect import (GgufInfo, VramPlan, estimate_kv_cache_mib, inspect_gguf,
                           kv_bytes_per_token, mock_gguf_info, plan_vram, render_vram_plan)
from .planner import (ModelSpec, SearchSpaceConfig, TuneCandidate, generate_candidates,
                      plan_candidates_with_warnings, select_pareto_frontier, select_winner)
from .rco import (RcoProfile, TensorTypeRule, build_heuristic_rco_profile, load_rco_allocation,
                  parse_rco_allocation, render_rco_profile)
from .router import (ENGINES, RouteDecision, RouteModelSpec, RoutePlan, generate_route_yaml,
                     load_route_models, mock_hardware_tier, parse_route_model, plan_routes)
from .runner import (NOVEL_PROMPTS, BenchmarkResult, LlamaServerRunner, MockLlamaServerRunner,
                     TelemetrySample, TuneReport)

__all__ = [
    "__version__", "GpuInfo", "HardwareProfile", "detect_hardware", "mock_hardware",
    "ModelSpec", "SearchSpaceConfig", "TuneCandidate", "generate_candidates",
    "select_pareto_frontier", "select_winner", "BenchmarkResult", "LlamaServerRunner",
    "MockLlamaServerRunner", "TelemetrySample", "TuneReport", "generate_llama_swap_yaml",
    "load_json_report", "render_markdown_report", "save_json_report",
    "GgufInfo", "VramPlan", "inspect_gguf", "mock_gguf_info", "kv_bytes_per_token",
    "estimate_kv_cache_mib", "plan_vram", "render_vram_plan", "NOVEL_PROMPTS",
    "RcoProfile", "TensorTypeRule", "parse_rco_allocation", "load_rco_allocation",
    "build_heuristic_rco_profile", "render_rco_profile",
    "plan_candidates_with_warnings", "DoctorCheck", "DoctorReport", "run_doctor", "render_doctor_report",
    "ENGINES", "RouteModelSpec", "RouteDecision", "RoutePlan", "mock_hardware_tier",
    "parse_route_model", "load_route_models", "plan_routes", "generate_route_yaml",
]
