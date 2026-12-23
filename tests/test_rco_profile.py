import contextlib
import io
import json
import re
import shlex
import tempfile
import unittest
from pathlib import Path

from pascal_moe_tuner import (RcoProfile, TensorTypeRule, build_heuristic_rco_profile, inspect_gguf,
                              load_rco_allocation, mock_gguf_info, parse_rco_allocation, plan_vram,
                              render_rco_profile, render_vram_plan)
from pascal_moe_tuner.cli import main
from tests.test_gguf_inspect import DENSE, gguf


QWEN4 = """# RCO per-tensor GGUF allocation
# Repository: ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
# GGUF: Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
# Source: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
# Target bpw (all tensors except token_embd, the n-gram table and the MTP layer): 2.75 (measured: 2.7505)
# GGUF version: 3
# GGUF metadata entries: 68
# Tensor count: 14
# Quant-type counts: BF16=1, F32=2, IQ1_M=2, IQ2_XS=2, IQ2_S=1, Q5_K=4, Q6_K=1, Q8_0=1
# Format: <GGUF tensor name>: <GGML quantization/storage type>
# Includes the 30-tensor MTP head (blk.40) for speculative decoding, not counted in the bpw
#
output.weight: Q5_K
token_embd.weight: BF16
blk.0.ffn_down_exps.weight: IQ2_XS
blk.0.ffn_gate_exps.weight: IQ1_M
blk.0.ffn_up_exps.weight: IQ1_M
blk.0.ffn_gate_inp.weight: F32
blk.0.attn_norm.weight: F32
blk.0.attn_q.weight: Q5_K
blk.0.ffn_up_shexp.weight: Q6_K
blk.1.ffn_down_exps.weight: IQ2_XS
blk.1.attn_q.weight: Q5_K
blk.2.ffn_down_exps.weight: IQ2_S
blk.2.attn_q.weight: Q5_K
blk.40.attn_q.weight: Q8_0
"""

INKLING = """# Repository: ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF
# Tensor count: 704
token_embd.weight: BF16
blk.0.ffn_gate_up_exps.weight: Q2_0  # GSQ
blk.0.ffn_down_exps.weight: IQ2_S
blk.0.attn_k.weight: Q8_0
"""

QWEN38 = """# GGUF: Qwen3.8-27B-GSQ-RCO-IQ3_S-MTP.gguf
# Target bpw: 3.50 (measured: 3.5001)
# blk.64 is the 15-tensor MTP head
token_embd.weight: IQ2_S
blk.0.ssm_out.weight: Q5_K
blk.0.ssm_dt.bias: F32
blk.0.ffn_down.weight: IQ4_XS
blk.0.ffn_gate.weight: IQ3_S
blk.64.ffn_gate.weight: Q6_K
blk.64.ffn_norm.weight: F32
"""

GLIMMER = """# GGUF: Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf
token_embd.weight: BF16
output.weight: Q5_K
blk.0.attn_k.weight: Q8_0
blk.0.attn_v.weight: Q8_0
blk.0.attn_q.weight: IQ4_XS
blk.0.ffn_up.weight: IQ2_XS
blk.0.ffn_down.weight: IQ2_S
"""


def matches(profile, name):
    return [rule.quant_type for rule in profile.rules if re.search(rule.pattern, name)]


class AllocationTests(unittest.TestCase):
    def test_metadata_and_counts(self):
        p = parse_rco_allocation(QWEN4)
        self.assertIsInstance(p, RcoProfile)
        self.assertIsInstance(p.rules[0], TensorTypeRule)
        self.assertEqual(p.repository, "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF")
        self.assertEqual(p.gguf_name, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
        self.assertEqual(p.source_url, "https://huggingface.co/" + p.repository)
        self.assertEqual((p.target_bpw, p.measured_bpw, p.mtp_block), (2.75, 2.7505, 40))
        self.assertEqual((p.tensor_count, p.declared_tensor_count), (14, 14))
        self.assertEqual(p.quant_counts, p.declared_quant_counts)
        self.assertEqual(p.role_quant_counts["mtp"], {"Q8_0": 1})
        self.assertEqual(p.role_quant_counts["ffn_down_exps"], {"IQ2_XS": 2, "IQ2_S": 1})
        self.assertEqual(p.role_quant_counts["attn"], {"Q5_K": 3})
        self.assertEqual(p.role_quant_counts["norms_and_routers"], {"F32": 2})
        self.assertEqual(p.warnings, [])
        self.assertIn("blk.40", render_rco_profile(p))

    def test_models_and_embeddings(self):
        for text, arch, quant, mtp in [(QWEN4, "moe", "BF16", 40), (INKLING, "moe", "BF16", None),
                                      (QWEN38, "dense", "IQ2_S", 64), (GLIMMER, "dense", "BF16", None)]:
            with self.subTest(arch=arch, mtp=mtp):
                p = parse_rco_allocation(text)
                self.assertEqual((p.arch_kind, p.token_embd_type, p.mtp_block), (arch, quant, mtp))
                self.assertTrue(p.token_embd_cpu_resident)
                self.assertEqual(matches(p, "token_embd.weight"), [quant])
                self.assertIn("0 MiB VRAM", render_rco_profile(p))
        p = parse_rco_allocation(INKLING)
        self.assertEqual(len(p.warnings), 2)
        for part in ("704", "parsed 4", "Q2_0", "GSQ", "iq2_xs", "q2_k"):
            self.assertIn(part, " ".join(p.warnings))
        self.assertEqual(matches(p, "blk.0.ffn_gate_up_exps.weight"), ["Q2_0"])
        self.assertFalse(parse_rco_allocation("output.weight: Q5_K").token_embd_cpu_resident)

    def test_role_precedence(self):
        roles = {
            "norms_and_routers": ["attn_norm.weight", "attn_q.bias", "ffn_gate_inp.weight",
                                  "ffn_gate_inp_shexp.weight", "ffn_clip.weight", "attn_conv.weight",
                                  "ssm_a", "ssm_dt.weight", "ssm_conv1d.weight", "ssm_alpha.weight",
                                  "ssm_beta.weight", "exp_probs_b.bias", "res_query.weight", "output_hc_mix",
                                  "hc_attn_norm.weight"],
            "attn": ["ssm_out.weight", "hc_attn_q.weight", "hc_ffn_up.weight"],
            "shared_exp": ["ffn_gate_shexp.weight", "shared_expert.down.weight"],
            "ffn_gate_up_exps": ["experts.2.up.weight", "ffn_gate_up_exps.weight"],
            "token_embd": ["per_layer_token_embd.weight", "ngram_table.weight", "ngram.embd"],
            "other": ["embed", "output.weight", "x"],
        }
        for role, suffixes in roles.items():
            with self.subTest(role=role):
                p = parse_rco_allocation("\n".join(f"blk.7.{s}: BF16" for s in suffixes))
                self.assertEqual(p.role_quant_counts, {role: {"BF16": len(suffixes)}})
                self.assertEqual(p.token_embd_cpu_resident, role == "token_embd")

    def test_compact_and_exact_are_lossless(self):
        text = QWEN4 + """blk.0.ssm_out.weight: Q5_K
blk.1.ssm_out.weight: Q5_K
blk.12.special[0]+.weight: IQ3_S
"""
        expected = dict(line.split(": ") for line in text.splitlines() if line and not line.startswith("#"))
        for mode in ("compact", "exact"):
            with self.subTest(mode=mode):
                p = parse_rco_allocation(text, granularity=mode, include_fixed=True)
                for name, q in expected.items():
                    self.assertEqual(matches(p, name), [q], name)
                    for bad in ("extra." + name, name + ".copy", name.replace(".", "X")):
                        self.assertEqual(matches(p, bad), [], bad)
                for bad in ("blk.10.ffn_down_exps.weight", "blk.4.attn_q.weight", "blk.12.special0.weight"):
                    self.assertEqual(matches(p, bad), [])
                if mode == "compact":
                    patterns = [rule.pattern for rule in p.rules]
                    self.assertIn(r"^blk\.\d+\.ssm_out\.weight$", patterns)
                    self.assertIn(r"^blk\.(0|1|2)\.attn_q\.weight$", patterns)
                    self.assertIn(r"^blk\.40\.attn_q\.weight$", patterns)
                else:
                    self.assertEqual(len(p.rules), len(expected))
                    self.assertEqual(matches(p, "blk.2.ssm_out.weight"), [])

    def test_role_modal_and_mtp_isolation(self):
        p = parse_rco_allocation(QWEN4, granularity="role")
        self.assertEqual(matches(p, "blk.2.ffn_down_exps.weight"), ["IQ2_XS"])
        self.assertEqual(matches(p, "blk.23.ffn_up_exps.weight"), ["IQ1_M"])
        self.assertEqual(matches(p, "blk.40.attn_q.weight"), ["Q8_0"])
        self.assertEqual(matches(p, "blk.400.attn_q.weight"), ["Q5_K"])
        for name in ("blk.40.ffn_up_exps.weight", "blk.0.attn_norm.weight", "blk.1.attn_qXweight",
                     "blk.0.ffn_up.weight", "blk.0.ffn_gate_inp.weight", "other.output.weight"):
            self.assertEqual(matches(p, name), [])
        p = parse_rco_allocation(GLIMMER, granularity="role")
        self.assertEqual(matches(p, "blk.8.attn_q.weight"), ["Q8_0"])

    def test_include_fixed(self):
        text = QWEN38 + "blk.2.ffn_gate_inp.weight: F16\nblk.3.attn_norm.weight: BF16\n"
        for mode in ("exact", "compact", "role"):
            default = parse_rco_allocation(text, granularity=mode)
            fixed = parse_rco_allocation(text, granularity=mode, include_fixed=True)
            for name, q in (("blk.0.ssm_dt.bias", "F32"), ("blk.64.ffn_norm.weight", "F32"),
                            ("blk.2.ffn_gate_inp.weight", "F16"), ("blk.3.attn_norm.weight", "BF16")):
                self.assertEqual(matches(default, name), [])
                self.assertEqual(matches(fixed, name), [q])
            self.assertEqual(matches(default, "token_embd.weight"), ["IQ2_S"])

    def test_mixed_lookup_precisions_and_skipped_fixed_layers(self):
        text = """token_embd.weight: IQ1_M
ngram_table.weight: BF16
per_layer_token_embd.weight: BF16
blk.0.ssm_alpha.weight: Q8_0
blk.1.ssm_alpha.weight: F32
blk.2.ssm_alpha.weight: Q8_0
"""
        for mode in ("compact", "role", "exact"):
            p = parse_rco_allocation(text, granularity=mode)
            self.assertEqual(p.token_embd_type, "IQ1_M")
            self.assertEqual(matches(p, "token_embd.weight"), ["IQ1_M"])
            self.assertEqual(matches(p, "ngram_table.weight"), ["BF16"])
            self.assertEqual(matches(p, "per_layer_token_embd.weight"), ["BF16"])
            self.assertEqual(matches(p, "blk.1.ssm_alpha.weight"), [])
            self.assertEqual(matches(p, "blk.2.ssm_alpha.weight"), ["Q8_0"])

    def test_invalid_lines(self):
        for line in ("missing separator", ": F32", "x:", "x: Q5_K: Q4_K", "x: Q5 K", "x: BAD", "x: Q3_K!"):
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "line 3"):
                parse_rco_allocation("# header\n\n" + line)
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_rco_allocation("x: F32\nx: F16")
        with self.assertRaisesRegex(ValueError, "0 tensors"):
            parse_rco_allocation("# comment\n \n")


class HeuristicTests(unittest.TestCase):
    def test_sensitivity_across_tiers(self):
        order = "IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS Q4_K Q5_K Q6_K Q8_0".split()
        for arch in ("moe", "dense"):
            previous = {}
            for tier in (2.5, 2.75, 3.0, 3.25, 3.5):
                with self.subTest(arch=arch, tier=tier):
                    p = build_heuristic_rco_profile(arch, tier)
                    self.assertEqual(matches(p, "token_embd.weight"), ["BF16"])
                    self.assertTrue(p.token_embd_cpu_resident)
                    self.assertEqual((p.arch_kind, p.target_bpw, p.granularity), (arch, tier, "role"))

                    def rank(name):
                        types = matches(p, name)
                        self.assertEqual(len(types), 1, name)
                        value = order.index(types[0])
                        self.assertGreaterEqual(value, previous.get(name, 0))
                        previous[name] = value
                        return value

                    suffix = "_exps" if arch == "moe" else ""
                    down = rank(f"blk.2.ffn_down{suffix}.weight")
                    for part in ("gate", "up"):
                        self.assertLess(rank(f"blk.2.ffn_{part}{suffix}.weight"), down)
                    self.assertGreater(rank("output.weight"), down)
                    for part in ("attn_q", "attn_output", "attn_gate", "attn_qkv", "ssm_out"):
                        self.assertGreater(rank(f"blk.2.{part}.weight"), down)
                    if arch == "moe":
                        self.assertLess(rank("blk.2.ffn_gate_up_exps.weight"), down)
                        self.assertGreater(rank("blk.2.ffn_down_shexp.weight"), down)
                        self.assertEqual(matches(p, "blk.2.ffn_down.weight"), [])
                    else:
                        for part in ("k", "v"):
                            self.assertEqual(matches(p, f"blk.2.attn_{part}.weight"), ["Q8_0"])
                        self.assertEqual(matches(p, "blk.2.ffn_down_exps.weight"), [])
                    for bad in ("blk.2.attn_norm.weight", "blk.2.ffn_gate_inp_shexp.weight", "outputXweight",
                                "blk.2.attn_q.bias", "blk.2.ffn_down.weight.more", "misc.token_embd.weight"):
                        self.assertEqual(matches(p, bad), [], bad)

    def test_invalid_heuristic(self):
        for arch, bpw in (("other", 2.75), ("moe", 2.6), ("dense", float("nan"))):
            with self.assertRaises(ValueError):
                build_heuristic_rco_profile(arch, bpw)


class CliTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "model.rco-allocation.txt"
        self.path.write_text(QWEN4, encoding="utf-8")

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(main(list(args)), 0, err.getvalue())
        self.assertEqual(err.getvalue(), "")
        return out.getvalue()

    def test_file_and_heuristic_cli(self):
        for source, profile in [([str(self.path)], load_rco_allocation(self.path)),
                                (["--arch", "moe"], build_heuristic_rco_profile("moe")),
                                (["--arch", "dense", "--target-bpw", "3"], build_heuristic_rco_profile("dense", 3))]:
            with self.subTest(source=source):
                args = ["rco-profile", *source]
                output = self.cli(*args)
                self.assertIn("llama-quantize", output)
                self.assertIn("bpw", output)
                self.assertEqual(output, render_rco_profile(profile) + "\n")
                result = json.loads(self.cli(*args, "--json"))
                self.assertEqual(result["schema_version"], 1)
                self.assertEqual(result, profile.to_dict())
                flags = shlex.split(self.cli(*args, "--flags-only"))
                self.assertEqual(flags[::2], ["--tensor-type"] * len(profile.rules))
                self.assertEqual(flags[1::2], [r.assignment for r in profile.rules])
                self.assertIn(r"^token_embd\.weight$=bf16", flags)
                self.assertEqual(shlex.split(result["example_command"])[1:-3], flags)
                self.assertIn(result["base_quant"], result["output_gguf"])

    def test_flags_only_and_overrides(self):
        self.path.write_text(INKLING, encoding="utf-8")
        args = ["rco-profile", str(self.path), "--granularity", "exact", "--imatrix", "matrix's file",
                "--input-gguf", "a b.gguf", "--output-gguf", "new model.gguf", "--base-quant", "Q3_K_S"]
        command = shlex.split(self.cli(*args).splitlines()[-1])
        self.assertEqual(command[:3], ["llama-quantize", "--imatrix", "matrix's file"])
        self.assertEqual(command[-3:], ["a b.gguf", "new model.gguf", "Q3_K_S"])
        self.assertEqual(shlex.split(self.cli(*args, "--flags-only")), command[3:-3])
        self.assertIn("GSQ-patched", self.cli(*args))

    def test_fixed_cli(self):
        args = ["rco-profile", str(self.path), "--granularity", "exact", "--flags-only"]
        self.assertNotIn("=f32", self.cli(*args))
        self.assertIn(r"^blk\.0\.attn_norm\.weight$=f32", self.cli(*args, "--include-fixed"))

    def test_cli_errors(self):
        for args in ([], [str(self.path), "--arch", "moe"], ["--arch", "other"],
                     [str(self.path), "--target-bpw", "2.75"], ["--arch", "dense", "--granularity", "exact"],
                     ["--arch", "moe", "--json", "--flags-only"],
                     *[["--arch", "moe", "--target-bpw", v] for v in ("2.6", "nan", "bad")]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    main(["rco-profile", *args])
                self.assertEqual(exc.exception.code, 2)
        for data, part in (("x: F32\nbroken", "line 2"), ("", "0 tensors"), (None, self.path.name)):
            if data is None:
                self.path.unlink()
            else:
                self.path.write_text(data, encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(main(["rco-profile", str(self.path)]), 1)
            self.assertIn(part, err.getvalue())

    def test_verified_presets(self):
        # Shard one for Qwen4 includes an optional 467 MiB MTP head.
        sizes = [
            ("qwen4-gsq-q3k-xxs", 13793, 12356, 10436, 970, 467, "Q3_K_XXS"),
            ("qwen4-gsq-iq3-xxs", 14817, 13380, 11332, 970, 467, "3.25 bpw"),
            ("inkling-gsq-iq2s", 8560, 7677, 6269, 883, 0, "--draft-mib 385"),
            ("gemma4-gsq-iq2s", 8284, 7612, 5948, 672, 0, "--ple /path/to/gemma4-ple.gguf"),
            ("qwen38-27b-gsq-iq2xs", 8028, 7863, 0, 165, 0, "IQ1_M"),
            ("qwen38-27b-gsq-iq3s-mtp", 11561, 11296, 0, 265, 0, "--spec-type draft-mtp"),
            ("glimmer-gsq-iq2xs", 10481, 7916, 0, 2565, 0, "dflash-Muse-Glimmer"),
        ]
        for arch, total, gpu, experts, cpu, optional, note in sizes:
            with self.subTest(arch=arch):
                info = mock_gguf_info(arch)
                self.assertEqual(info.expert_mib, experts)
                self.assertEqual(info.non_expert_mib + info.expert_mib, gpu)
                self.assertEqual(info.cpu_resident_mib, cpu)
                self.assertEqual(info.cpu_resident_tensor_count, 1)
                self.assertEqual(info.non_expert_tensor_count, info.tensor_count - info.expert_tensor_count - 1)
                self.assertEqual(info.non_expert_mib + info.expert_mib + info.cpu_resident_mib + optional, total)
                self.assertIn(f"{total / 1024:.2f} GiB", info.name)
                plan = plan_vram(info, vram_mib=16384)
                self.assertEqual(plan.non_expert_gpu_mib + plan.expert_total_mib, gpu)
                self.assertEqual(plan.cpu_resident_mib, cpu)
                self.assertEqual(plan.notes, info.notes)
                self.assertIsNot(plan.notes, info.notes)
                args = ["vram-plan", "--mock-arch", arch, "--vram-mib", "16384"]
                self.assertEqual(json.loads(self.cli(*args, "--json")), plan.to_dict())
                output = self.cli(*args)
                self.assertEqual(output, render_vram_plan(plan) + "\n")
                self.assertRegex(output, rf"CPU-resident weights\s+{cpu} MiB")
                for part in ("token_embd", "0 MiB VRAM", note):
                    self.assertIn(part, output)
                if optional:
                    quant = "IQ3_XXS" if "iq3" in arch else "Q3_K_XXS"
                    self.assertIn("ln -s ngram/Qwen4-35B-A3B-ngram-BF16.gguf "
                                  f"Qwen4-35B-A3B-GSQ-RCO-{quant}-00002-of-00002.gguf", output)
                    for part in ("--ple", "N-gram", "blk.40", "467 MiB", "21.76 GB Q8_0"):
                        self.assertIn(part, output)
                    self.assertEqual(info.head_count_kv, [0, 0, 0, 2] * 10)
                if arch.endswith("-mtp"):
                    self.assertIn("24 GB Apple Silicon M4", output)
                    self.assertIn("blk.64", output)
                    self.assertGreater(plan.draft_headroom_mib, 0)
                    self.assertEqual(plan.kv_cache_mib, 544)
                    self.assertFalse(plan.warnings)
        self.assertNotIn("CPU-resident", self.cli("vram-plan", "--mock-arch", "dense"))

    def test_lookup_tables_and_shard_scaling(self):
        first, second = [self.path.with_name(f"model-{i:05}-of-00002.gguf") for i in (1, 2)]
        first.write_bytes(gguf({**DENSE, "split.count": (2, 2), "split.no": (2, 0)}, [
            ("token_embd.weight", [1024, 1024], 30), ("embed", [256], 0),
            ("output.weight", [256], 0), ("x", [256], 0), ("blk.0.ffn_up_exps.weight", [256], 14)]))
        partial = inspect_gguf(first)
        self.assertEqual(partial.cpu_resident_mib, 2)
        self.assertEqual(plan_vram(partial).cpu_resident_mib, 4)
        second.write_bytes(gguf({"split.count": (2, 2), "split.no": (2, 1)}, [
            ("per_layer_token_embd.weight", [256], 22), ("ngram_embd.weight", [256], 30),
            ("ngram_table.weight", [256], 8), ("blk.1.ngram.table", [256], 0)]))
        for path in (first, second):
            info = inspect_gguf(path)
            self.assertEqual(info.cpu_resident_bytes, 2**21 + 82 + 512 + 272 + 1024)
            self.assertEqual(info.non_expert_bytes, 3072)
            self.assertEqual(info.expert_bytes, 210)
            self.assertEqual((info.cpu_resident_tensor_count, info.expert_tensor_count,
                              info.non_expert_tensor_count), (5, 1, 3))
            plan = plan_vram(info, ctx_size=1024)
            self.assertEqual((plan.cpu_resident_mib, plan.non_expert_gpu_mib), (3, 1))
            self.assertEqual(plan.architecture["cpu_resident_tensor_count"], 5)
            self.assertIn("0 MiB VRAM", " ".join(plan.notes))
            self.assertFalse(info.notes)
            self.assertEqual(json.loads(self.cli("vram-plan", str(path), "--ctx", "1024", "--json")), plan.to_dict())
