import struct
import tempfile
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from pascal_moe_tuner import inspect_gguf, plan_vram


def string(text):
    encoded = text.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def value(kind, data):
    if kind == 8:
        return string(data)
    if kind == 9:
        item_type, items = data
        return struct.pack("<IQ", item_type, len(items)) + b"".join(value(item_type, v) for v in items)
    return struct.pack("<" + "BbHhIif?xxQqd"[kind], data)


def gguf(meta, tensors=()):
    result = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)))
    for key, (kind, data) in meta.items():
        result += string(key) + struct.pack("<I", kind) + value(kind, data)
    for i, (name, dims, kind) in enumerate(tensors):
        result += string(name) + struct.pack("<I", len(dims))
        result += struct.pack(f"<{len(dims)}QIQ", *dims, kind, i * 4096)
    return bytes(result)


DENSE = {"general.architecture": (8, "test"), "general.name": (8, "Small λ"),
         "test.block_count": (4, 2), "test.embedding_length": (4, 768),
         "test.attention.head_count": (4, 12), "test.context_length": (4, 8192)}


class GgufTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.gguf"

    def test_all_types_and_dense(self):
        scalars = [255, -91, 65535, -234, 2**32 - 1, -65537, 2.5, True, "γ🦊",
                   (9, [(8, ["a", "λ"]), (3, [-5, 2]), (7, [])]), 2**63 + 5, -2**48, 0.125]
        meta = {**DENSE, **{str(i): (i, v) for i, v in enumerate(scalars)}}
        self.path.write_bytes(gguf(meta, [("output.weight", [256, 8], 1)]))
        info = inspect_gguf(self.path)
        for i, expected in enumerate(scalars):
            self.assertEqual(info.metadata[str(i)], [["a", "λ"], [-5, 2], []] if i == 9 else expected)
        self.assertIs(info.metadata["7"], True)
        self.assertEqual((info.arch, info.name, info.alignment), ("test", "Small λ", 32))
        self.assertEqual(info.non_expert_bytes, 4096)
        self.assertFalse(info.is_moe or info.is_sharded)

    def test_hybrid_experts_and_block_sizes(self):
        meta = {**DENSE, "test.expert_count": (4, 32), "test.expert_used_count": (4, 2),
                "general.alignment": (4, 64), "general.file_type": (4, 15),
                "test.feed_forward_length": (9, (4, [1536, 0])),
                "test.expert_feed_forward_length": (9, (4, [0, 768])),
                "test.attention.head_count_kv": (9, (4, [2, 4])),
                "test.attention.sliding_window": (9, (4, [512, 0]))}
        names = ["ffn_gate_exps", "ffn_down_exps", "ffn_up_exps", "ffn_gate_up_exps",
                 "experts.9.down", "ffn_exp_up"]
        tensors = [(f"blk.1.{n}.weight", (256, 32, 2), 12) for n in names]
        tensors += [("blk.1.ffn_gate_inp.weight", (32, 2), 0), ("embed", (32,), 39)]
        self.path.write_bytes(gguf(meta, tensors))
        info = inspect_gguf(self.path)
        self.assertTrue(info.is_moe)
        self.assertEqual((info.expert_count, info.expert_used_count, info.file_type, info.alignment),
                         (32, 2, 15, 64))
        self.assertEqual((info.head_count_kv, info.sliding_window), ([2, 4], [512, 0]))
        self.assertEqual((info.feed_forward_length, info.expert_feed_forward_length),
                         ([1536, 0], [0, 768]))
        self.assertEqual((info.expert_tensor_count, info.non_expert_tensor_count), (6, 2))
        self.assertEqual((info.expert_bytes, info.non_expert_bytes), (6 * 64 * 144, 256 + 17))

    def test_quantization_table_and_fallback(self):
        for kind, expected in {0: 1024, 1: 512, 2: 144, 3: 160, 6: 176, 7: 192, 8: 272, 9: 288,
                               10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 15: 292, 16: 66,
                               17: 74, 18: 98, 19: 50, 20: 144, 21: 110, 22: 82, 23: 136,
                               29: 56, 30: 512, 39: 136, 999: 1024}.items():
            with self.subTest(kind=kind):
                self.path.write_bytes(gguf(DENSE, [("x", (256,), kind)]))
                info = inspect_gguf(self.path)
                self.assertEqual(info.non_expert_bytes, expected)
                self.assertEqual(bool(info.warnings), kind == 999)

    def test_shards_from_either_end_and_missing(self):
        first, second = [self.path.with_name(f"demo-{i:05}-of-00002.gguf") for i in (1, 2)]
        first.write_bytes(gguf({**DENSE, "split.count": (2, 2), "split.no": (2, 0)},
                               [("x", [1024, 1024], 1)]))
        partial = inspect_gguf(first)
        self.assertTrue(partial.is_sharded and partial.warnings)
        self.assertEqual(plan_vram(partial).non_expert_gpu_mib, 4)
        second.write_bytes(gguf({"split.count": (2, 2), "split.no": (2, 1)},
                                [("blk.1.ffn_up_exps.weight", [256, 2], 14)]))
        self.assertEqual(inspect_gguf(first, discover_shards=False), partial)
        for index, path in enumerate((first, second)):
            info = inspect_gguf(path)
            self.assertEqual((info.split_count, info.shards_found, info.split_no), (2, 2, index))
            self.assertEqual((info.tensor_count, info.non_expert_bytes, info.expert_bytes), (2, 2**21, 420))
            self.assertEqual(info.arch, "test")
            self.assertFalse(info.warnings)
            self.assertIn(first.name, plan_vram(info).example_command)

    def test_corruption(self):
        raw = gguf({"x": (9, (8, ["one", "two"]))}, [("y", [256], 0)])
        start = raw[:24] + string("x")
        cases = [b"TEST" + raw[4:], b"GGUF" + struct.pack("<I", 2) + raw[8:],
                 start + struct.pack("<I", 77), start + struct.pack("<IIQ", 9, 99, 0),
                 start + struct.pack("<IIQ", 9, 0, 2**63), start + struct.pack("<IQ", 8, 2**63),
                 raw[:8] + struct.pack("<QQ", 2**63, 0)]
        for data in cases + [raw[:n] for n in range(len(raw))]:
            with self.subTest(size=len(data)):
                self.path.write_bytes(data)
                with self.assertRaises(ValueError):
                    inspect_gguf(self.path)

    def test_sparse_tail_never_read(self):
        meta = {**DENSE, "tokenizer.ggml.tokens": (9, (8, ["", "token", "λ", "x" * 32] * 8000))}
        raw = gguf(meta, [(f"blk.{i}.weight", [1024, 1024], 12) for i in range(1000)])
        with self.path.open("wb") as f:
            f.write(raw)
            f.truncate(8 * 1024**3)
        # Verify actual raw stream position, including the final buffer refill.
        with self.path.open("rb", buffering=0) as f:
            with patch.object(Path, "open", return_value=nullcontext(f)):
                start = time.perf_counter()
                info = inspect_gguf(self.path)
                elapsed = time.perf_counter() - start
                self.assertEqual(f.tell(), len(raw))
        self.assertEqual(info.tensor_count, 1000)
        self.assertLess(elapsed, 0.05)

    def test_tokenizer_batches_and_truncation(self):
        raw = gguf({"tokenizer.ggml.tokens": (9, (8, ["", "x", "a" * 200, "λ", ""])),
                    "tokenizer.ggml.scores": (9, (6, [0.5] * 5)), **DENSE})
        self.path.write_bytes(raw)
        info = inspect_gguf(self.path)
        self.assertEqual(info.name, "Small λ")
        self.assertNotIn("tokenizer.ggml.tokens", info.metadata)
        for end in (70, 150, 290):
            self.path.write_bytes(raw[:end])
            with self.assertRaises(ValueError):
                inspect_gguf(self.path)
