"""Translate GSQ-RCO allocations or sensitivity heuristics into llama-quantize flags."""

from __future__ import annotations

import re
import shlex
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .gguf_inspect import is_lookup_tensor

BPW_TIERS = (2.5, 2.75, 3.0, 3.25, 3.5)
_BASES = ("IQ2_XS", "IQ2_S", "Q3_K_S", "IQ3_XXS", "IQ3_S")
_FLOATS = {"F32", "F16", "BF16"}
_BLOCK = re.compile(r"blk\.(\d+)\.(.+)")
_TYPE = re.compile(r"(?:[IT]?Q\d+(?:_[A-Z0-9]+)*|BF16|[FI](?:8|16|32|64)|MXFP4|NVFP4)")
_FIXED = re.compile(r"norm|bias$|_inp(?:_shexp)?\.weight$|_clip|_conv|ssm_a(?:\.|$)|ssm_dt|"
                    r"ssm_alpha|ssm_beta|exp_probs_b|res_query|output_hc_")


@dataclass(frozen=True)
class TensorTypeRule:
    """One anchored tensor-name regex and GGML storage type."""

    pattern: str
    quant_type: str
    role: str

    @property
    def assignment(self) -> str:
        return f"{self.pattern}={self.quant_type.lower()}"


@dataclass
class RcoProfile:
    """Allocation statistics and the selected llama-quantize overrides."""

    arch_kind: str
    granularity: str
    base_quant: str
    rules: list[TensorTypeRule]
    repository: str | None = None
    gguf_name: str | None = None
    source_url: str | None = None
    target_bpw: float | None = None
    measured_bpw: float | None = None
    declared_tensor_count: int | None = None
    declared_quant_counts: dict[str, int] = field(default_factory=dict)
    mtp_block: int | None = None
    tensor_count: int = 0
    quant_counts: dict[str, int] = field(default_factory=dict)
    role_quant_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    token_embd_type: str | None = None
    warnings: list[str] = field(default_factory=list)
    input_gguf: str = "model-bf16.gguf"
    output_gguf: str | None = None
    imatrix: str | None = None

    def __post_init__(self) -> None:
        self.base_quant = self.base_quant.upper()
        if not _TYPE.fullmatch(self.base_quant):
            raise ValueError(f"invalid base quant type {self.base_quant!r}")
        if not self.output_gguf:
            path = Path(self.input_gguf)
            self.output_gguf = str(path.with_name(f"{path.stem}-{self.base_quant}.gguf"))

    @property
    def token_embd_cpu_resident(self) -> bool:
        return self.token_embd_type is not None

    @property
    def tensor_type_flags(self) -> list[str]:
        return [arg for rule in self.rules for arg in ("--tensor-type", rule.assignment)]

    @property
    def example_command(self) -> str:
        matrix = ["--imatrix", self.imatrix] if self.imatrix else []
        return shlex.join(["llama-quantize", *matrix, *self.tensor_type_flags,
                           self.input_gguf, self.output_gguf, self.base_quant])

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": 1, **asdict(self), "token_embd_cpu_resident": self.token_embd_cpu_resident,
                "tensor_type_flags": self.tensor_type_flags, "example_command": self.example_command}


def _role(name: str, mtp_block: int | None) -> str:
    if is_lookup_tensor(name):
        return "token_embd"
    if name == "output.weight":
        return "output"
    if mtp_block is not None and name.startswith(f"blk.{mtp_block}."):
        return "mtp"
    if _FIXED.search(name):
        return "norms_and_routers"
    if "_shexp" in name or "shared_expert" in name:
        return "shared_exp"
    if "ffn_down_exps" in name or re.search(r"\.experts\.\d+\.down(?:_proj)?\.", name):
        return "ffn_down_exps"
    if re.search(r"ffn_(?:gate_up|gate|up)_exps|\.experts\.", name):
        return "ffn_gate_up_exps"
    if "attn_" in name or "ssm_out" in name or "hc_ffn_" in name:
        return "attn"
    if name.endswith("ffn_down.weight"):
        return "ffn_down_dense"
    if name.endswith(("ffn_gate.weight", "ffn_up.weight")):
        return "ffn_gate_up_dense"
    return "other"


def _header(line: str, metadata: dict[str, Any]) -> None:
    key, _, value = line.partition(":")
    key, value = key.strip().lower(), value.strip()
    fields = {"repository": "repository", "gguf": "gguf_name", "source": "source_url"}
    if key in fields:
        metadata[fields[key]] = value
    elif key.startswith("target bpw"):
        target = re.match(r"\d+(?:\.\d+)?", value)
        if target:
            metadata["target_bpw"] = float(target[0])
    elif key == "tensor count" and value.isdecimal():
        metadata["declared_tensor_count"] = int(value)
    elif key == "quant-type counts":
        parsed_counts = {}
        for part in value.split(","):
            q_name, sep, q_num = part.partition("=")
            q_name, q_num = q_name.strip(), q_num.strip()
            if sep and re.fullmatch(r"\w+", q_name) and q_num.isdecimal():
                parsed_counts[q_name.upper()] = int(q_num)
        metadata["declared_quant_counts"] = parsed_counts
    measured = re.search(r"\bmeasured(?: bpw)?\s*:\s*(\d+(?:\.\d+)?)", line, re.I)
    if measured:
        metadata["measured_bpw"] = float(measured[1])
    if "mtp" in line.lower() and (block := re.search(r"\bblk\.(\d+)\b", line)):
        metadata["mtp_block"] = int(block[1])


def _alternatives(values: list[str]) -> str:
    return values[0] if len(values) == 1 else "(" + "|".join(values) + ")"


def _role_rules(selected: dict[str, str], roles: dict[str, str], mtp_block: int | None) -> list[TensorTypeRule]:
    """Generalize observed suffixes across layers, keeping the MTP block separate."""
    by_role = defaultdict(list)
    for name in selected:
        by_role[roles[name]].append(name)
    rules = []
    for role, names in by_role.items():
        mode = Counter(selected[name] for name in names).most_common(1)[0][0]
        suffixes = set()
        for name in names:
            match = _BLOCK.fullmatch(name)
            if match:
                suffixes.add(re.escape(match[2]))
            else:
                rules.append(TensorTypeRule(f"^{re.escape(name)}$", mode, role))
        if suffixes:
            blocks = r"\d+"
            if mtp_block is not None:
                blocks = str(mtp_block) if role == "mtp" else rf"(?!{mtp_block}\.)\d+"
            pattern = rf"^blk\.{blocks}\.{_alternatives(sorted(suffixes))}$"
            rules.append(TensorTypeRule(pattern, mode, role))
    return rules


def _file_rules(tensors: dict[str, str], roles: dict[str, str], granularity: str,
                include_fixed: bool, mtp_block: int | None) -> list[TensorTypeRule]:
    fixed = {name for name in tensors if roles[name] != "token_embd" and _FIXED.search(name)}
    selected = {name: q for name, q in tensors.items() if include_fixed or q not in _FLOATS or name not in fixed}
    if granularity == "exact":
        return [TensorTypeRule(f"^{re.escape(name)}$", q, roles[name]) for name, q in selected.items()]
    rules = []
    if granularity == "role":
        # Keep lookup tables and fixed tensors at their declared precision, even inside MTP.
        weights = {name: q for name, q in selected.items() if name not in fixed and roles[name] != "token_embd"}
        rules = _role_rules(weights, roles, mtp_block)
        selected = {name: q for name, q in selected.items() if name not in weights}
    elif granularity != "compact":
        raise ValueError("granularity must be compact, exact or role")

    # Count skipped fixed tensors too, so a wildcard cannot accidentally override one.
    occurrences = Counter(m[2] for name in tensors if (m := _BLOCK.fullmatch(name)))
    groups = defaultdict(list)
    for name, q in selected.items():
        match = _BLOCK.fullmatch(name)
        if match:
            groups[match[2], q].append(match[1])
        else:
            rules.append(TensorTypeRule(f"^{re.escape(name)}$", q, roles[name]))
    for (suffix, q), indices in groups.items():
        role = roles[f"blk.{indices[0]}.{suffix}"]
        uniform = len(indices) > 1 and len(indices) == occurrences[suffix]
        blocks = r"\d+" if uniform else _alternatives(sorted(indices, key=int))
        rules.append(TensorTypeRule(rf"^blk\.{blocks}\.{re.escape(suffix)}$", q, role))
    return rules


def parse_rco_allocation(text: str, *, granularity: str = "compact", include_fixed: bool = False,
                         base_quant: str | None = None, input_gguf: str = "model-bf16.gguf",
                         output_gguf: str | None = None, imatrix: str | None = None) -> RcoProfile:
    """Read an ISTA-DASLab allocation from text, preserving declared type names."""
    metadata = {}
    tensors = {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if line.startswith("#"):
            _header(line[1:].strip(), metadata)
            continue
        line = line.partition("#")[0].strip()
        if not line:
            continue
        name, _, q = line.partition(":")
        name, q = name.strip(), q.strip().upper()
        if not name or "=" in name or not _TYPE.fullmatch(q):
            raise ValueError(f"line {number}: expected <tensor name>: <GGML type>, got {line!r}")
        if name in tensors:
            raise ValueError(f"line {number}: duplicate tensor {name!r}")
        tensors[name] = q
    if not tensors:
        raise ValueError("empty RCO allocation (0 tensors)")

    mtp = metadata.get("mtp_block")
    roles = {name: _role(name, mtp) for name in tensors}
    counts = Counter(tensors.values())
    by_role = defaultdict(Counter)
    for name, q in tensors.items():
        by_role[roles[name]][q] += 1
    moe = any(role in by_role for role in ("ffn_down_exps", "ffn_gate_up_exps", "shared_exp"))
    embedding = tensors.get("token_embd.weight")
    if not embedding and "token_embd" in by_role:
        embedding = by_role["token_embd"].most_common(1)[0][0]
    warnings = []
    declared = metadata.get("declared_tensor_count")
    if declared is not None and declared != len(tensors):
        warnings.append(f"Declared {declared} tensors but parsed {len(tensors)}.")
    if "Q2_0" in counts:
        warnings.append("Q2_0 may require a GSQ-patched llama-quantize build. "
                        "Try --tensor-type ...=iq2_xs or q2_k upstream.")
    if not base_quant:
        target = metadata.get("target_bpw")
        base_quant = next((q for q, _ in counts.most_common() if q not in _FLOATS and q != "Q2_0"), "IQ2_S")
        if target in BPW_TIERS:
            base_quant = _BASES[BPW_TIERS.index(target)]
    rules = _file_rules(tensors, roles, granularity, include_fixed, mtp)
    return RcoProfile("moe" if moe else "dense", granularity, base_quant, rules, **metadata,
                      tensor_count=len(tensors), quant_counts=dict(counts), token_embd_type=embedding,
                      role_quant_counts={role: dict(counter) for role, counter in by_role.items()},
                      warnings=warnings, input_gguf=input_gguf, output_gguf=output_gguf, imatrix=imatrix)


MAX_ALLOCATION_BYTES = 16 * 1024 * 1024


def load_rco_allocation(path: str | Path, **options: Any) -> RcoProfile:
    """Load an allocation from a local text file."""
    target = Path(path)
    if target.stat().st_size > MAX_ALLOCATION_BYTES:
        raise ValueError(f"RCO allocation file exceeds {MAX_ALLOCATION_BYTES // (1024 * 1024)} MiB limit")
    return parse_rco_allocation(target.read_text(encoding="utf-8-sig"), **options)


# Columns follow BPW_TIERS. These are starting points, not measured allocations.
_MOE = (
    ("output", r"output\.weight", ("Q5_K", "Q5_K", "Q5_K", "Q6_K", "Q6_K")),
    ("attn", r"blk\.\d+\.(attn_(?!\w*(norm|clip|conv|_inp))\w+|ssm_out)\.weight",
     ("Q5_K", "Q5_K", "Q6_K", "Q6_K", "Q8_0")),
    ("shared_exp", r"blk\.\d+\.ffn_(gate|up|gate_up|down)_shexp\.weight", ("Q6_K", "Q6_K", "Q6_K", "Q8_0", "Q8_0")),
    ("ffn_down_exps", r"blk\.\d+\.ffn_down_exps\.weight", ("IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS")),
    ("ffn_gate_up_exps", r"blk\.\d+\.ffn_(gate|up|gate_up)_exps\.weight",
     ("IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS")),
)
_DENSE = (
    ("output", r"output\.weight", ("Q4_K", "Q4_K", "Q5_K", "Q5_K", "Q6_K")),
    ("attn", r"blk\.\d+\.attn_(k|v)\.weight", ("Q8_0",) * 5),
    ("attn", r"blk\.\d+\.(attn_(q|output|qkv|gate)|ssm_out)\.weight",
     ("IQ4_XS", "Q4_K", "Q4_K", "Q5_K", "Q6_K")),
    ("ffn_down_dense", r"blk\.\d+\.ffn_down\.weight", ("IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS")),
    ("ffn_gate_up_dense", r"blk\.\d+\.ffn_(gate|up)\.weight", ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S")),
)


def build_heuristic_rco_profile(arch: str, target_bpw: float = 2.75, *, granularity: str = "role",
                                include_fixed: bool = False, base_quant: str | None = None,
                                input_gguf: str = "model-bf16.gguf", output_gguf: str | None = None,
                                imatrix: str | None = None) -> RcoProfile:
    """Choose role-level overrides without a model-specific tensor list."""
    if arch not in ("moe", "dense"):
        raise ValueError("arch must be moe or dense")
    if target_bpw not in BPW_TIERS:
        raise ValueError(f"target bpw must be one of {BPW_TIERS}")
    if granularity != "role":
        raise ValueError("compact and exact granularity require an allocation file")
    tier = BPW_TIERS.index(target_bpw)
    rules = [TensorTypeRule(r"^token_embd\.weight$", "BF16", "token_embd")]
    for role, pattern, types in (_MOE if arch == "moe" else _DENSE):
        rules.append(TensorTypeRule(f"^{pattern}$", types[tier], role))
    if include_fixed:
        rules.append(TensorTypeRule(r"^(blk\.\d+\.)?(\w*norm\.weight|ffn_gate_inp(_shexp)?\.weight|\w+\.bias)$",
                                    "F32", "norms_and_routers"))
    return RcoProfile(arch, "role", base_quant or _BASES[tier], rules, target_bpw=target_bpw,
                      token_embd_type="BF16", input_gguf=input_gguf, output_gguf=output_gguf, imatrix=imatrix)


def render_rco_profile(profile: RcoProfile, *, flags_only: bool = False) -> str:
    """Render a shell-quoted command or just its tensor-type arguments."""
    if flags_only:
        return shlex.join(profile.tensor_type_flags)
    source = profile.gguf_name or profile.repository or ("allocation" if profile.tensor_count else "heuristic")
    lines = [f"GSQ-RCO profile — {source} ({profile.arch_kind}, {profile.granularity})"]
    if profile.target_bpw is not None:
        measured = f" (measured {profile.measured_bpw:g})" if profile.measured_bpw is not None else ""
        lines.append(f"Target {profile.target_bpw:g} bpw{measured}")
    if profile.tensor_count:
        counts = ", ".join(f"{q}={n}" for q, n in sorted(profile.quant_counts.items()))
        lines.append(f"{profile.tensor_count} tensors — {counts}")
    if profile.token_embd_cpu_resident:
        lines.append(f"token_embd ({profile.token_embd_type}) stays CPU-resident in llama.cpp "
                     "regardless of -ngl (0 MiB VRAM).")
    if profile.mtp_block is not None:
        lines.append(f"MTP head — blk.{profile.mtp_block}")
    lines.extend(f"Warning — {warning}" for warning in profile.warnings)
    return "\n".join([*lines, "", "Example command", profile.example_command])
