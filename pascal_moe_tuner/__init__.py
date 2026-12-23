"""Plan and benchmark llama-server deployments on constrained NVIDIA GPUs."""

__version__ = "0.1.0"

from .exporter import (generate_llama_swap_yaml, load_json_report,
                       render_markdown_report, save_json_report)
from .hardware import GpuInfo, HardwareProfile, detect_hardware, mock_hardware
from .planner import (ModelSpec, SearchSpaceConfig, TuneCandidate, generate_candidates,
                      select_pareto_frontier, select_winner)
from .runner import (BenchmarkResult, LlamaServerRunner, MockLlamaServerRunner,
                     TelemetrySample, TuneReport)

__all__ = [
    "__version__", "GpuInfo", "HardwareProfile", "detect_hardware", "mock_hardware",
    "ModelSpec", "SearchSpaceConfig", "TuneCandidate", "generate_candidates",
    "select_pareto_frontier", "select_winner", "BenchmarkResult", "LlamaServerRunner",
    "MockLlamaServerRunner", "TelemetrySample", "TuneReport", "generate_llama_swap_yaml",
    "load_json_report", "render_markdown_report", "save_json_report",
]
