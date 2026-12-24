"""Inspect GGUF v3 directories and estimate single-GPU llama-server memory."""

from __future__ import annotations

import math
import re
import shlex
import struct
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterator

from .planner import LM_CPU_SHARE_RISK, unsafe_lm_cpu_share

_MIB = 1 << 20
_SCALARS = {i: struct.Struct("<" + fmt) for i, fmt in enumerate("BbHhIif?xxQqd")
            if fmt != "x"}
# GGML type ID -> (elements per block, bytes including scales and zero points).
# See gguf-py/gguf/constants.py in ggml-org/llama.cpp.
_BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20),  # F32, F16, Q4_0, Q4_1
    6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),  # Q5 and Q8
    10: (256, 84), 11: (256, 110), 12: (256, 144),  # Q2_K through Q4_K
    13: (256, 176), 14: (256, 210), 15: (256, 292),  # Q5_K through Q8_K
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50),  # IQ2_XXS ... IQ1_S
    20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),  # IQ4_NL ... IQ4_XS
    24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66),  # IQ1_M, BF16, TQ
    39: (32, 17), 40: (64, 36),  # MXFP4, NVFP4
    41: (128, 18), 42: (128, 36), 43: (1, 1), 143: (128, 28),  # Q1_0, Q2_0, F8_E4M3, PTQ1_0
}
KV_TYPES = {"f16": 1, "bf16": 30, "f32": 0, "q8_0": 8, "q4_0": 2, "q4_1": 3,
            "q5_0": 6, "q5_1": 7}
MOCK_ARCHES = ("gemma4", "qwen4", "nemochonk", "dense", "muse-glimmer-8gb", "loyal-6gb",
               "qwen4-gsq-q3k-xxs", "qwen4-gsq-iq3-xxs", "inkling-gsq-iq2s", "gemma4-gsq-iq2s",
               "qwen38-27b-gsq-iq2xs", "qwen38-27b-gsq-iq3s-mtp", "glimmer-gsq-iq2xs")
LayerValue = int | list[int]


def _row_bytes(width: int, type_id: int) -> int:
    block, size = _BLOCKS.get(type_id, _BLOCKS[0])
    return ((width + block - 1) // block) * size


@dataclass
class GgufInfo:
    """Architecture and unpadded weight totals for the shards actually inspected."""

    arch: str
    name: str = ""
    path: str | None = None
    file_type: int | None = None
    alignment: int = 32
    block_count: int = 0
    embedding_length: int = 0
    context_length: int = 0
    feed_forward_length: LayerValue = 0
    expert_feed_forward_length: LayerValue = 0
    expert_count: int = 0
    expert_used_count: int = 0
    head_count: LayerValue = 0
    head_count_kv: LayerValue | None = None
    key_length: LayerValue | None = None
    value_length: LayerValue | None = None
    sliding_window: LayerValue = 0
    sliding_window_pattern: LayerValue = 0
    split_count: int = 1
    split_no: int = 0
    shards_found: int = 1
    tensor_count: int = 0
    expert_tensor_count: int = 0
    expert_bytes: int = 0
    non_expert_bytes: int = 0
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict, repr=False)
    cpu_resident_bytes: int = 0
    cpu_resident_tensor_count: int = 0
    notes: list[str] = field(default_factory=list)
    has_tq1_0: bool = False
    has_ple: bool = False

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 0 or self.expert_tensor_count > 0 or self.expert_bytes > 0

    @property
    def is_sharded(self) -> bool:
        return self.split_count > 1

    @property
    def non_expert_tensor_count(self) -> int:
        return self.tensor_count - self.expert_tensor_count - self.cpu_resident_tensor_count

    @property
    def cpu_resident_mib(self) -> float:
        return self.cpu_resident_bytes / _MIB

    @property
    def expert_mib(self) -> float:
        return self.expert_bytes / _MIB

    @property
    def non_expert_mib(self) -> float:
        return self.non_expert_bytes / _MIB


class _Budget:
    """Shared resource cap across all shards of a single inspection."""

    def __init__(self, bytes_left: int = 128 * _MIB, elements_left: int = 2_000_000,
                 tensors_left: int = 1_000_000, max_shards: int = 64):
        self.bytes_left = bytes_left
        self.elements_left = elements_left
        self.tensors_left = tensors_left
        self.max_shards = max_shards
        self.unknown_types: set[int] = set()


class _Reader:
    """Buffer only bytes guaranteed to belong to the directory, never payload.

    'ahead' is a lower bound on the size of *subsequent* entries. Even the
    last refill on an unpadded stub therefore ends at or before the boundary.
    """

    def __init__(self, stream: BinaryIO, budget: _Budget | None = None):
        self.stream = stream
        self.buf = b""
        self.pos = self.ahead = 0
        self.budget = budget or _Budget()

    def take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.buf):
            rest = self.buf[self.pos:]
            need = n - len(rest)
            if need > self.budget.bytes_left:
                raise ValueError("GGUF directory exceeds size limit")
            chunk = self.stream.read(min(self.budget.bytes_left, need + min(self.ahead, 65536)))
            if len(chunk) < need:
                raise ValueError("truncated GGUF header, metadata or tensor info")
            self.budget.bytes_left -= len(chunk)
            self.buf, self.pos, end = rest + chunk, 0, n
        start, self.pos = self.pos, end
        return self.buf[start:end]

    def string(self) -> str:
        size, = struct.unpack("<Q", self.take(8))
        if size > 16 * _MIB:
            raise ValueError("GGUF string exceeds size limit")
        return self.take(size).decode("utf-8")

    def _skip_vocabulary(self, count: int) -> None:
        """Walk length prefixes in batches without materializing unused tokenizer text."""
        length = _SCALARS[10].unpack_from
        while count:
            # At least eight bytes per remaining string, even if every string
            # is empty. The last string in this batch may cross its boundary.
            batch = self.take(8 * count)
            end = len(batch)
            pos = 0
            last_prefix = end - 8
            while pos <= last_prefix:
                pos += 8 + length(batch, pos)[0]
                count -= 1
            if pos > end:
                if pos - end > 16 * _MIB:
                    raise ValueError("GGUF tokenizer string exceeds size limit")
                self.take(pos - end)
            elif pos < end:
                # Return the partial prefix to the buffer for the next batch.
                self.pos -= end - pos

    def value(self, kind: int, depth: int = 0, *, tokenizer: bool = False) -> Any:
        scalar = _SCALARS.get(kind)
        if scalar:
            return scalar.unpack(self.take(scalar.size))[0]
        if kind == 8:
            return self.string()
        if kind != 9:
            raise ValueError(f"unknown GGUF KV type {kind}")
        element, count = struct.unpack("<IQ", self.take(12))
        if element > 12:
            raise ValueError(f"unknown GGUF array element type {element}")
        if depth >= 16 or count > self.budget.elements_left:
            raise ValueError("GGUF array exceeds nesting or element limit")
        self.budget.elements_left -= count
        scalar = _SCALARS.get(element)
        if scalar:
            raw = self.take(count * scalar.size)
            if tokenizer:
                return None
            return list(struct.unpack(f"<{count}{scalar.format[-1]}", raw))
        if element == 8:
            if tokenizer:
                self._skip_vocabulary(count)
                return None
            return [self.string() for _ in range(count)]
        return [self.value(element, depth + 1) for _ in range(count)]


_EXPERT = re.compile(r"_exps(?:\.|$)|\.experts\.|_exp_|ffn_(?:gate_up|gate|up|down)_exps")


def is_lookup_tensor(name: str) -> bool:
    return name == "token_embd.weight" or "per_layer_token_embd" in name or "ngram" in name


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_nonneg_int(name: str, value: Any, *, maximum: int | None = None) -> int:
    if not _is_int(value) or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"invalid GGUF {name}")
    return value


def _validate_layer_value(name: str, value: Any, *, allow_none: bool = False) -> LayerValue | None:
    if value is None and allow_none:
        return None
    if _is_int(value):
        if value < 0:
            raise ValueError(f"invalid GGUF {name}")
        return value
    if isinstance(value, list) and all(_is_int(v) and v >= 0 for v in value):
        return value
    raise ValueError(f"invalid GGUF {name}")


def _read_directory(path: Path, budget: _Budget | None = None) -> GgufInfo:
    if not path.is_file():
        raise ValueError(f"GGUF path must be a regular file: {path}")
    budget = budget or _Budget()
    # Raw file underneath our bounded buffer avoids implicit OS-stream read-ahead.
    with path.open("rb", buffering=0) as stream:
        reader = _Reader(stream, budget)
        magic, version, tensors, keys = struct.unpack("<4sIQQ", reader.take(24))
        if magic != b"GGUF":
            raise ValueError("invalid GGUF magic")
        if version != 3:
            raise ValueError(f"unsupported GGUF version {version}, expected 3")
        if keys > 100_000 or tensors > budget.tensors_left:
            raise ValueError("GGUF directory entry count exceeds limit")
        budget.tensors_left -= tensors
        info = GgufInfo(arch="", path=str(path), tensor_count=tensors)
        for left in reversed(range(keys)):
            reader.ahead = tensors * 32 + left * 13
            key = reader.string()
            kind, = struct.unpack("<I", reader.take(4))
            value = reader.value(kind, tokenizer=key.startswith("tokenizer."))
            if value is not None:
                info.metadata[key] = value
        info.split_count = info.metadata.get("split.count", 1)
        info.split_no = info.metadata.get("split.no", 0)
        if not (_is_int(info.split_count) and 1 <= info.split_count <= 65535
                and _is_int(info.split_no) and 0 <= info.split_no < info.split_count):
            raise ValueError("invalid GGUF split count or shard number")
        for left in reversed(range(tensors)):
            reader.ahead = left * 32
            name = reader.string()
            rank, = struct.unpack("<I", reader.take(4))
            if not 1 <= rank <= 4:
                raise ValueError(f"invalid GGUF tensor dimension count {rank}")
            *dims, kind, _offset = struct.unpack(f"<{rank}QIQ", reader.take(8 * rank + 12))
            if not all(dims):
                raise ValueError("invalid zero GGUF tensor dimension")
            if kind not in _BLOCKS and kind not in budget.unknown_types:
                budget.unknown_types.add(kind)
                if len(budget.unknown_types) <= 8:
                    info.warnings.append(f"Unknown GGML type {kind}. Estimating its tensors as F32.")
                elif len(budget.unknown_types) == 9:
                    info.warnings.append("Additional unknown GGML types omitted; estimating them as F32.")
            size = _row_bytes(dims[0], kind) * math.prod(dims[1:])
            if kind == 34:  # GGML_TYPE_TQ1_0
                info.has_tq1_0 = True
            if is_lookup_tensor(name):
                if name != "token_embd.weight":
                    info.has_ple = True
                info.cpu_resident_tensor_count += 1
                info.cpu_resident_bytes += size
            elif _EXPERT.search(name):
                info.expert_tensor_count += 1
                info.expert_bytes += size
            else:
                info.non_expert_bytes += size
        return info


def inspect_gguf(path: str | Path, *, discover_shards: bool = True) -> GgufInfo:
    """Read GGUF v3 directories, including numbered siblings.

    Tokenizer vocabulary, merge and score arrays are traversed but omitted from
    the metadata dictionary. They are unrelated to model placement.
    """
    path = Path(path)
    budget = _Budget()
    info = _read_directory(path, budget)
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", path.name)
    if discover_shards and info.is_sharded and match:
        prefix, number, total = match.groups()
        if int(total) != info.split_count or int(number) != info.split_no + 1:
            raise ValueError("GGUF filename disagrees with shard metadata")
        pattern = re.compile(re.escape(prefix) + rf"-(\d{{5}})-of-{total}\.gguf")
        siblings = []
        for sibling in path.parent.iterdir():
            part = pattern.fullmatch(sibling.name)
            if not part or sibling == path or not 1 <= int(part[1]) <= info.split_count:
                continue
            siblings.append((int(part[1]), sibling))
        siblings.sort(key=lambda item: item[0])
        if len(siblings) + 1 > budget.max_shards:
            raise ValueError(f"GGUF shard count exceeds limit ({budget.max_shards})")
        for shard_num, sibling in siblings:
            other = _read_directory(sibling, budget)
            if other.split_count != info.split_count or other.split_no != shard_num - 1:
                raise ValueError(f"inconsistent GGUF shard metadata in {sibling.name}")
            # Often only the first shard carries the architecture and tokenizer.
            for key, value in other.metadata.items():
                if not key.startswith("split."):
                    info.metadata.setdefault(key, value)
            info.shards_found += 1
            info.has_tq1_0 |= other.has_tq1_0
            info.has_ple |= other.has_ple
            info.tensor_count += other.tensor_count
            info.expert_tensor_count += other.expert_tensor_count
            info.cpu_resident_tensor_count += other.cpu_resident_tensor_count
            info.cpu_resident_bytes += other.cpu_resident_bytes
            info.non_expert_bytes += other.non_expert_bytes
            info.expert_bytes += other.expert_bytes
            info.warnings.extend(other.warnings)
    if info.shards_found < info.split_count:
        info.warnings.append(f"Only {info.shards_found}/{info.split_count} shards inspected. "
                             "VRAM estimates extrapolate weight totals assuming equal shard composition.")
    meta = info.metadata
    arch = meta.get("general.architecture", "unknown")
    name = meta.get("general.name", path.stem)
    if not isinstance(arch, str) or not isinstance(name, str):
        raise ValueError("invalid GGUF architecture or model name")
    info.arch = arch
    info.name = name
    file_type = meta.get("general.file_type")
    if file_type is not None:
        _validate_nonneg_int("general.file_type", file_type)
    info.file_type = file_type
    info.alignment = _validate_nonneg_int("general.alignment", meta.get("general.alignment", 32))
    scalar_fields = (
        ("block_count", 65536),
        ("embedding_length", 1_000_000),
        ("context_length", 100_000_000),
        ("expert_count", 65536),
        ("expert_used_count", 65536),
    )
    for key, maximum in scalar_fields:
        full_key = f"{info.arch}.{key}"
        if full_key in meta:
            setattr(info, key, _validate_nonneg_int(full_key, meta[full_key], maximum=maximum))
    if info.expert_count and info.expert_used_count > info.expert_count:
        raise ValueError("invalid GGUF expert_used_count exceeds expert_count")
    layer_fields = (
        ("feed_forward_length", False),
        ("expert_feed_forward_length", False),
        ("attention.head_count", False),
        ("attention.head_count_kv", True),
        ("attention.key_length", True),
        ("attention.value_length", True),
        ("attention.sliding_window", False),
        ("attention.sliding_window_pattern", False),
    )
    for key, allow_none in layer_fields:
        full_key = f"{info.arch}.{key}"
        if full_key in meta:
            setattr(info, key.split(".")[-1],
                    _validate_layer_value(full_key, meta[full_key], allow_none=allow_none))
    return info


def mock_gguf_info(arch: str) -> GgufInfo:
    """Return a placement preset, with optional weights detailed in its notes."""
    if arch == "gemma4":
        full = [(i + 1) % 6 == 0 for i in range(48)]
        return GgufInfo(arch, "Gemma-4 MoE", block_count=48, embedding_length=3072,
                        context_length=131072, head_count=24, head_count_kv=[8 if f else 4 for f in full],
                        sliding_window=[0 if f else 1024 for f in full],
                        feed_forward_length=[12288 if f else 8192 for f in full],
                        expert_feed_forward_length=[2048 if f else 1536 for f in full],
                        expert_count=128, expert_used_count=8, tensor_count=820, expert_tensor_count=144,
                        non_expert_bytes=5632 * _MIB, expert_bytes=14208 * _MIB)
    if arch == "qwen4":
        return GgufInfo(arch, "Qwen4-35B-A3B", block_count=40, embedding_length=2048,
                        context_length=262144, head_count=16, head_count_kv=[2, 2, 2, 8] * 10,
                        sliding_window=[4096, 4096, 4096, 0] * 10, feed_forward_length=6144,
                        expert_feed_forward_length=768, expert_count=192, expert_used_count=8,
                        split_count=2, shards_found=2, tensor_count=643, expert_tensor_count=120,
                        non_expert_bytes=2688 * _MIB, expert_bytes=18176 * _MIB)
    if arch == "nemochonk":
        return GgufInfo(arch, "NemoChonk-95B", block_count=64, embedding_length=4096,
                        context_length=131072, head_count=32, head_count_kv=4, feed_forward_length=12288,
                        expert_feed_forward_length=1024, expert_count=128, expert_used_count=6,
                        split_count=4, shards_found=4, tensor_count=1027, expert_tensor_count=192,
                        non_expert_bytes=4928 * _MIB, expert_bytes=50176 * _MIB)
    if arch == "dense":
        return GgufInfo(arch, "Dense-8B", block_count=32, embedding_length=4096,
                        context_length=8192, head_count=32, head_count_kv=8,
                        feed_forward_length=14336, tensor_count=291, non_expert_bytes=4608 * _MIB)
    if arch == "muse-glimmer-8gb":
        return GgufInfo(arch, "Muse Glimmer 29.6B IQ2_XXS_RXS", block_count=52, embedding_length=4096,
                        context_length=65536, head_count=32, head_count_kv=2, key_length=128, value_length=128,
                        sliding_window=[2048, 2048, 2048, 0] * 13, feed_forward_length=14336,
                        tensor_count=471, non_expert_bytes=7117 * _MIB)
    if arch == "loyal-6gb":
        return GgufInfo(arch, "Loyal 26.9B rotated ternary TQ1_0", block_count=48, embedding_length=4096,
                        context_length=65536, head_count=32, head_count_kv=4, key_length=128, value_length=128,
                        feed_forward_length=14336, tensor_count=435, non_expert_bytes=5878 * _MIB)
    if arch in ("qwen4-gsq-q3k-xxs", "qwen4-gsq-iq3-xxs"):
        iq = arch == "qwen4-gsq-iq3-xxs"
        quant, total, fixed, experts = (("IQ3_XXS", 14817, 2048, 11332) if iq else
                                        ("Q3_K_XXS", 13793, 1920, 10436))
        notes = [
            f"Shard 1 ({total:,} MiB) includes CPU-resident BF16 token_embd.weight "
            "(970 MiB / 0.95 GiB, 0 MiB VRAM).",
            "The optional blk.40 MTP head (~467 MiB) loads only for speculative decoding "
            "and is excluded from this budget.",
            "Shard 2 is a 20B-parameter N-gram lookup table (CPU/SSD, 0 MiB VRAM). "
            "Link BF16 or the 21.76 GB Q8_0 table, or use --ple /path/to/Qwen4-35B-A3B-ngram-*.gguf "
            "on supported llama.cpp builds.",
            f"ln -s ngram/Qwen4-35B-A3B-ngram-BF16.gguf Qwen4-35B-A3B-GSQ-RCO-{quant}-00002-of-00002.gguf",
        ]
        if iq:
            notes.append("3.25 bpw IQ family, 100.2% task-average recovery on ISTA-DASLab evaluations.")
        return GgufInfo(arch, f"Qwen4-35B-A3B GSQ-RCO {quant} ({total / 1024:.2f} GiB)",
                        block_count=40, embedding_length=2048, context_length=262144, head_count=16,
                        head_count_kv=[0, 0, 0, 2] * 10, key_length=256, value_length=256,
                        feed_forward_length=6144, expert_feed_forward_length=768,
                        expert_count=192, expert_used_count=8, split_count=2, shards_found=2,
                        tensor_count=911, expert_tensor_count=120, cpu_resident_tensor_count=1,
                        non_expert_bytes=fixed * _MIB, expert_bytes=experts * _MIB,
                        cpu_resident_bytes=970 * _MIB, notes=notes)
    if arch == "inkling-gsq-iq2s":
        return GgufInfo(arch, "Inkling-2-Mini GSQ-RCO IQ2_S (8.36 GiB / 7.50 GiB GPU)",
                        block_count=24, embedding_length=2304, context_length=1048576,
                        head_count=18, head_count_kv=2, key_length=128, value_length=128,
                        feed_forward_length=6144, expert_feed_forward_length=768,
                        expert_count=128, expert_used_count=8, tensor_count=704, expert_tensor_count=48,
                        non_expert_bytes=1408 * _MIB, expert_bytes=6269 * _MIB,
                        cpu_resident_tensor_count=1, cpu_resident_bytes=883 * _MIB, notes=[
                            "BF16 token_embd.weight stays CPU-resident (883 MiB / 0.86 GiB, 0 MiB VRAM), "
                            "leaving 7.50 GiB of GPU weights. The middle 12 layers loop 3x.",
                            "Reserve --draft-mib 385 for the optional dspark-Inkling-2-Mini-Q8_0.gguf draft.",
                        ])
    if arch == "gemma4-gsq-iq2s":
        full = [(i + 1) % 6 == 0 for i in range(30)]
        return GgufInfo(arch, "Gemma-4 26B-A4B GSQ-RCO IQ2_S (8.09 GiB)",
                        block_count=30, embedding_length=2816, context_length=131072, head_count=16,
                        head_count_kv=[8 if f else 4 for f in full], key_length=256, value_length=256,
                        sliding_window=[0 if f else 1024 for f in full], feed_forward_length=2112,
                        expert_feed_forward_length=704, expert_count=128, expert_used_count=8,
                        tensor_count=540, expert_tensor_count=90, non_expert_bytes=1664 * _MIB,
                        expert_bytes=5948 * _MIB, cpu_resident_tensor_count=1, cpu_resident_bytes=672 * _MIB,
                        notes=["token_embd.weight stays CPU-resident (672 MiB / 0.66 GiB, 0 MiB VRAM).",
                               "For split per-layer embeddings, use --ple /path/to/gemma4-ple.gguf "
                               "on supported builds (CPU/RAM lookup table, 0 MiB VRAM)."])
    if arch in ("qwen38-27b-gsq-iq2xs", "qwen38-27b-gsq-iq3s-mtp"):
        mtp = arch.endswith("-mtp")
        if mtp:
            label = "IQ3_S + MTP (11.29 GiB)"
            notes = [
                "ISTA-DASLab's task-lossless 3.50 bpw tier targets 16 GB+ GPUs or a 24 GB Apple Silicon M4 "
                "(~16–18 GiB wired GPU budget, e.g. --vram-mib 16384).",
                "GPU weights include the 15-tensor blk.64 MTP head (~332 MiB) for --spec-type draft-mtp.",
                "IQ2_S token_embd.weight stays CPU-resident (265 MiB / 0.26 GiB, 0 MiB VRAM).",
            ]
        else:
            label = "IQ2_XS (7.84 GiB)"
            notes = [
                "ISTA-DASLab quantizes token_embd.weight to IQ1_M (165 MiB / 0.16 GiB, CPU-resident, "
                "0 MiB VRAM), leaving 7.68 GiB of dense GPU weights.",
                "On 8 GiB Pascal, expect 1–3 layers on CPU with lean KV and compute reservations, "
                "more with larger margins. Full placement targets 10–12 GiB+ GPUs or a 24 GB Apple Silicon M4.",
            ]
        return GgufInfo(arch, f"Qwen3.8-27B GSQ-RCO {label}", block_count=64, embedding_length=5120,
                        context_length=262144, head_count=24, head_count_kv=[0, 0, 0, 4] * 16,
                        key_length=256, value_length=256, feed_forward_length=17408,
                        tensor_count=866 if mtp else 851, cpu_resident_tensor_count=1,
                        non_expert_bytes=(11296 if mtp else 7863) * _MIB,
                        cpu_resident_bytes=(265 if mtp else 165) * _MIB, notes=notes)
    if arch == "glimmer-gsq-iq2xs":
        return GgufInfo(arch, "Muse-Glimmer-1.5-30B GSQ-RCO IQ2_XS (10.24 GiB / 7.73 GiB GPU)",
                        block_count=52, embedding_length=6656, context_length=65536, head_count=32,
                        head_count_kv=2, key_length=128, value_length=128, feed_forward_length=14336,
                        sliding_window=[2048, 2048, 2048, 0] * 13, tensor_count=731,
                        non_expert_bytes=7916 * _MIB, cpu_resident_tensor_count=1,
                        cpu_resident_bytes=2565 * _MIB, notes=[
                            "llama.cpp keeps BF16 token_embd.weight CPU-resident (2,565 MiB / 2.51 GiB, "
                            "0 MiB VRAM), leaving 7.73 GiB of GPU weights.",
                            "On 8 GiB Pascal, --fit on moves a few layers to RAM for KV and compute headroom. "
                            "12–16 GB GPUs or a 24 GB M4 can fit all weights and the optional "
                            "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf draft (~1,796 MiB).",
                        ])
    raise ValueError(f"unknown mock architecture {arch}")


def _layer(value: LayerValue, i: int, count: int) -> int:
    if isinstance(value, (list, tuple)):
        if len(value) != count:
            raise ValueError(f"expected {count} layer values, got {len(value)}")
        value = value[i]
    if not _is_int(value) or value < 0:
        raise ValueError("expected nonnegative integer layer metadata")
    return value


def _kv_layers(info: GgufInfo, kv_type: str) -> Iterator[tuple[int, int]]:
    """Yield (bytes per position, window) for each attention layer."""
    if kv_type not in KV_TYPES:
        raise ValueError(f"unsupported KV type {kv_type}")
    count = info.block_count
    if not isinstance(count, int) or not 1 <= count <= 65536:
        raise ValueError("missing or invalid GGUF block_count")
    if not info.head_count and info.head_count_kv is None:
        raise ValueError("missing GGUF attention.head_count")
    kind = KV_TYPES[kv_type]
    for i in range(count):
        heads = _layer(info.head_count, i, count)
        kv = heads if info.head_count_kv is None else _layer(info.head_count_kv, i, count)
        if not kv:
            continue  # Recurrent layers may explicitly have zero KV heads.
        dim = info.embedding_length // heads if heads else 0
        key = dim if info.key_length is None else _layer(info.key_length, i, count)
        value = dim if info.value_length is None else _layer(info.value_length, i, count)
        if min(key, value) <= 0:
            raise ValueError("missing or invalid GGUF attention head dimensions")
        window = _layer(info.sliding_window, i, count)
        pattern = info.sliding_window_pattern
        if isinstance(info.sliding_window, int) and pattern:
            # A scalar period marks every Nth layer as full attention.
            local = (i + 1) % pattern != 0 if isinstance(pattern, int) else pattern[i % len(pattern)]
            if not local:
                window = 0
        yield _row_bytes(kv * key, kind) + _row_bytes(kv * value, kind), window


def kv_bytes_per_token(info: GgufInfo, kv_type: str = "q8_0") -> int:
    """Return incremental KV storage before any sliding window saturates."""
    return sum(size for size, _ in _kv_layers(info, kv_type))


def estimate_kv_cache_mib(info: GgufInfo, ctx_size: int, kv_type: str = "q8_0") -> float:
    """Estimate KV storage without rounding away small or heterogeneous layers."""
    if ctx_size < 1:
        raise ValueError("context size must be positive")
    return sum(size * (min(ctx_size, window) if window else ctx_size)
               for size, window in _kv_layers(info, kv_type)) / _MIB


@dataclass
class VramPlan:
    """Single-GPU budget. All memory amounts are whole MiB."""

    name: str
    arch: str
    is_moe: bool
    vram_mib: int
    ctx_size: int
    kv_type: str
    cpu_cores: int
    non_expert_gpu_mib: int
    expert_total_mib: int
    kv_cache_mib: int
    compute_overhead_mib: int
    safety_margin_mib: int
    mmproj_mib: int
    mmproj_on_cpu: bool
    draft_mib: int
    draft_headroom_mib: int
    available_for_experts_mib: int
    recommended_moe_cache_mib: int
    recommended_ncmoe: int | None
    recommended_load_mode: str
    recommended_cpu_share: float | None
    fit_target_mib: int
    recommended_flags: list[str]
    example_command: str
    warnings: list[str]
    architecture: dict[str, Any]
    cpu_resident_mib: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-ready values without tokenizer or arbitrary GGUF metadata."""
        return asdict(self)


def plan_vram(info: GgufInfo, *, vram_mib: int = 8192, ctx_size: int = 16384,
              kv_type: str = "q8_0", mmproj_mib: int = 0, draft_mib: int = 0,
              cpu_cores: int = 4, safety_margin_mib: int = 512,
              compute_overhead_mib: int | None = None, model_path: str | None = None) -> VramPlan:
    """Reserve fixed costs first, then use remaining GPU memory for experts."""
    if min(vram_mib, ctx_size, cpu_cores) < 1:
        raise ValueError("VRAM, context size and CPU cores must be positive")
    if min(mmproj_mib, draft_mib, safety_margin_mib, compute_overhead_mib or 0) < 0:
        raise ValueError("memory reservations must be nonnegative")
    _validate_nonneg_int("embedding_length", info.embedding_length, maximum=1_000_000)
    _validate_nonneg_int("context_length", info.context_length, maximum=100_000_000)
    _validate_nonneg_int("expert_count", info.expert_count, maximum=65536)
    _validate_nonneg_int("expert_used_count", info.expert_used_count, maximum=65536)
    if info.expert_count and info.expert_used_count > info.expert_count:
        raise ValueError("invalid GGUF expert_used_count exceeds expert_count")
    warnings = info.warnings.copy()
    if info.context_length and ctx_size > info.context_length:
        warnings.append(f"Requested context exceeds the model's {info.context_length} trained tokens.")
    kv = math.ceil(estimate_kv_cache_mib(info, ctx_size, kv_type))
    if compute_overhead_mib is None:
        # Allow a CUDA workspace plus scratch proportional to model width.
        compute_overhead_mib = 256 + 64 * math.ceil(info.embedding_length / 1024)
    scale = info.split_count / info.shards_found
    cpu_resident = math.ceil(info.cpu_resident_mib * scale)
    notes = info.notes.copy()
    if cpu_resident and info.path:
        notes.append("llama.cpp keeps token_embd and other lookup tables CPU-resident "
                     "regardless of -ngl (0 MiB VRAM).")
    weights = math.ceil(info.non_expert_mib * scale)
    experts = math.ceil(info.expert_mib * scale)
    fixed = kv + compute_overhead_mib + safety_margin_mib + draft_mib
    # Keep at least one cache increment, or one token's active experts if known.
    active = math.ceil(experts * info.expert_used_count / info.expert_count) if info.expert_count else 0
    minimum = min(experts, max(128, active))
    cpu_proj = mmproj_mib > 0 and weights + fixed + minimum + mmproj_mib > vram_mib
    if cpu_proj:
        warnings.append("Use --no-mmproj-offload to keep the projector on CPU. "
                        "GPU placement would exceed the budget or leave too little expert headroom.")
    gpu_proj = 0 if cpu_proj else mmproj_mib
    room = vram_mib - fixed - gpu_proj
    if room < 0:
        warnings.append(f"Fixed reservations alone exceed VRAM by {-room} MiB. Reduce context or draft size.")
    gpu_weights = min(weights, max(0, room))
    if weights > gpu_weights:
        warnings.append(f"At least {weights - gpu_weights} MiB of non-expert weights must stay on CPU.")
    available = max(0, room - gpu_weights)
    cache = 0
    ncmoe: int | None = None
    share: float | None = None
    mode = "auto"
    resident = 0
    if info.is_moe:
        if not experts:
            warnings.append("No expert tensors found. Check the tensor names and shard set.")
        if experts and experts <= available:
            ncmoe, resident = 0, experts
        else:
            # Cache CPU-backed experts without also budgeting static GPU copies.
            ncmoe = info.block_count
            cache = min(available, experts) // 128 * 128
            if cache:
                mode, share = "none", 0.5
                if unsafe_lm_cpu_share(cpu_cores, mode, share):
                    share = 0.0
                    warnings.append(f"Selected --moe-cache-cpu-share 0.0 with -lm none on {cpu_cores} cores "
                                    f"because {LM_CPU_SHARE_RISK}.")
            elif experts:
                warnings.append("Less than 128 MiB available for a GPU expert cache. Use CPU experts.")
    headroom = max(0, available - cache - resident)
    target = safety_margin_mib + draft_mib + gpu_proj
    flags = ["-c", str(ctx_size), "-ctk", kv_type, "-ctv", kv_type,
             "--fit", "on", "--fit-target", str(target), "-lm", mode]
    if cpu_proj:
        flags.append("--no-mmproj-offload")
    if ncmoe is not None:
        flags.extend(["-ncmoe", str(ncmoe)])
    if cache:
        flags.extend(["--moe-cache-mib", str(cache), "--moe-cache-cpu-share", str(share)])
    model = info.path or f"{info.arch}.gguf"
    if info.split_no and info.shards_found == info.split_count:
        # llama-server loads numbered sets starting at shard one.
        model = re.sub(r"-\d{5}-of-(\d{5}\.gguf)$", r"-00001-of-\1", model)
    command = shlex.join(["llama-server", "-m", str(model_path or model), *flags])
    details = {key: getattr(info, key) for key in (
        "block_count", "embedding_length", "context_length", "feed_forward_length",
        "expert_feed_forward_length", "expert_count", "expert_used_count", "head_count",
        "head_count_kv", "key_length", "value_length", "sliding_window", "sliding_window_pattern",
        "file_type", "alignment", "is_sharded", "shards_found", "split_count", "split_no",
        "tensor_count", "expert_tensor_count", "non_expert_tensor_count", "cpu_resident_tensor_count")}
    return VramPlan(
        name=info.name, arch=info.arch, is_moe=info.is_moe, vram_mib=vram_mib,
        ctx_size=ctx_size, kv_type=kv_type, cpu_cores=cpu_cores, non_expert_gpu_mib=gpu_weights,
        expert_total_mib=experts, kv_cache_mib=kv, compute_overhead_mib=compute_overhead_mib,
        safety_margin_mib=safety_margin_mib, mmproj_mib=mmproj_mib, mmproj_on_cpu=cpu_proj,
        draft_mib=draft_mib, draft_headroom_mib=headroom, available_for_experts_mib=available,
        recommended_moe_cache_mib=cache, recommended_ncmoe=ncmoe, recommended_load_mode=mode,
        recommended_cpu_share=share, fit_target_mib=target, recommended_flags=flags,
        example_command=command, warnings=warnings, architecture=details,
        cpu_resident_mib=cpu_resident, notes=notes)


def render_vram_plan(plan: VramPlan) -> str:
    """Format a compact budget and shell-quoted startup command."""
    a = plan.architecture
    lines = [f"VRAM plan — {plan.name} ({plan.arch}, {'MoE' if plan.is_moe else 'dense'})",
             f"{a['block_count']} layers · {a['tensor_count']} tensors · "
             f"{a['shards_found']}/{a['split_count']} shards · {plan.ctx_size} tokens · {plan.kv_type} KV"]
    for label, key in (("KV heads", "head_count_kv"), ("Window", "sliding_window"),
                       ("FFN", "feed_forward_length"), ("Expert FFN", "expert_feed_forward_length")):
        value = a[key]
        if isinstance(value, list):
            counts = Counter(value)
            lines.append(f"{label} by layer — " + ", ".join(f"{v} × {n}" for v, n in sorted(counts.items())))
    projector = "CPU" if plan.mmproj_on_cpu else "GPU"
    lines += ["", f"GPU budget                    {plan.vram_mib:>7} MiB",
              f"  Non-expert weights          {plan.non_expert_gpu_mib:>7} MiB",
              f"  KV cache                    {plan.kv_cache_mib:>7} MiB",
              f"  Compute overhead            {plan.compute_overhead_mib:>7} MiB",
              f"  Safety margin               {plan.safety_margin_mib:>7} MiB",
              f"  Projector                   {plan.mmproj_mib:>7} MiB" + (f" ({projector})" if plan.mmproj_mib else ""),
              f"  Draft                       {plan.draft_mib:>7} MiB"]
    if plan.is_moe:
        lines += [f"Expert weights (total)        {plan.expert_total_mib:>7} MiB",
                  f"Available for experts         {plan.available_for_experts_mib:>7} MiB",
                  f"Recommended MoE cache         {plan.recommended_moe_cache_mib:>7} MiB"]
    lines.append(f"Additional draft headroom     {plan.draft_headroom_mib:>7} MiB")
    if plan.cpu_resident_mib:
        lines.append(f"CPU-resident weights          {plan.cpu_resident_mib:>7} MiB")
    lines.append("")
    lines.extend(f"Note — {note}" for note in plan.notes)
    lines.extend(f"Warning — {warning}" for warning in plan.warnings)
    return "\n".join([*lines, "Example command", plan.example_command])
