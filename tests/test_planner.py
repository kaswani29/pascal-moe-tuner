import unittest
from dataclasses import replace

from pascal_moe_tuner import (BenchmarkResult, ModelSpec, SearchSpaceConfig,
                              generate_candidates, mock_hardware,
                              select_pareto_frontier, select_winner)


def hardware(mib):
    hw = mock_hardware()
    return replace(hw, gpus=[replace(hw.primary_gpu, vram_total_mib=mib, vram_free_mib=mib - 512)])


class PlannerTests(unittest.TestCase):
    def test_projector_threshold_including_baseline(self):
        for mib in (8192, 11264, 12288, 12289, 16384, 24576):
            hw = hardware(mib)
            self.assertEqual(hw.is_low_vram, mib <= 16384)
            for projector in (None, "vision.gguf"):
                model = ModelSpec("m", "m", True, projector)
                for c in generate_candidates(hw, model):
                    self.assertEqual("--no-mmproj-offload" in c.args, bool(projector and mib <= 12288))
        self.assertTrue(generate_candidates(hw, model, SearchSpaceConfig(force_mmproj_cpu=True))[0].no_mmproj_offload)

    def test_moe_coverage_and_vram(self):
        sizes = []
        for mib in (8192, 16384):
            hw = hardware(mib)
            plan = generate_candidates(hw, ModelSpec("m", "m", True, draft_model_path="draft"))
            caches = {c.moe_cache_mib for c in plan if c.moe_cache_mib}
            self.assertGreater(len(caches), 1)
            self.assertLess(max(caches), hw.vram_free_mib - 1536)
            sizes.append(max(caches))
            self.assertEqual({c.moe_cache_cpu_share for c in plan if c.moe_cache_mib}, {0, 0.5, 0.95})
            self.assertGreater(len({c.ncmoe for c in plan if c.ncmoe is not None}), 1)
            self.assertEqual({c.spec_type for c in plan if c.spec_type}, set(SearchSpaceConfig().spec_types))
        self.assertGreater(sizes[1], sizes[0])

    def test_draft_reserve_and_spec_types(self):
        model = ModelSpec("dense", "model", draft_model_path="draft", draft_size_mib=4096)
        plan = generate_candidates(hardware(16384), model)
        self.assertEqual({c.spec_type for c in plan if c.spec_type}, set(SearchSpaceConfig().spec_types))
        self.assertGreater(len({c.fit_target_mib for c in plan}), 1)
        for c in plan:
            self.assertGreaterEqual(int(c.args[c.args.index("--fit-target") + 1]), 4096 + 512)
            self.assertNotIn("-ncmoe", c.args)
        plain = generate_candidates(hardware(8192), ModelSpec("plain", "m"),
                                    SearchSpaceConfig(spec_types=("draft-dflash", "draft-mtp,ngram-cache")))
        self.assertEqual({c.spec_type for c in plain}, {None, "draft-mtp,ngram-cache"})

    def test_cap_and_duplicates(self):
        model = ModelSpec("m", "m", True)
        cfg = SearchSpaceConfig(ncmoe_candidates=(0, 0, 0), moe_cache_cpu_shares=(0.5, 0.5),
                                spec_types=("draft-mtp", "draft-mtp"), max_candidates=6)
        plan = generate_candidates(mock_hardware(), model, cfg)
        self.assertTrue(plan[0].is_baseline)
        self.assertEqual(len(plan), 6)
        self.assertEqual(len({tuple(c.args) for c in plan}), len(plan))
        self.assertEqual(plan, generate_candidates(mock_hardware(), model, cfg))
        with self.assertRaises(ValueError):
            generate_candidates(mock_hardware(), model, replace(cfg, max_candidates=0))

    def test_pareto_and_tiebreaks(self):
        plan = generate_candidates(mock_hardware(), ModelSpec("m", "m", True))
        rows = [BenchmarkResult(c, status, tg_tok_s_median=tg, pp_tok_s=pp, peak_vram_mib=vram)
                for c, (status, tg, pp, vram) in zip(plan, [
                    ("ok", 10, 60, 4000), ("ok", 20, 50, 8000), ("ok", 20, 51, 8000),
                    ("ok", 20, 51, 7000), ("ok", 11, 62, 6000), ("ok", 9, 45, 5000),
                    ("oom", 100, 100, 1), ("error", 200, 100, 2)])]
        self.assertIs(select_winner(rows), rows[3])
        self.assertEqual(select_pareto_frontier(rows), [rows[3], rows[4], rows[0]])
        self.assertIsNone(select_winner(rows[-2:]))
        self.assertEqual(select_pareto_frontier([]), [])
