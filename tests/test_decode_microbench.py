from __future__ import annotations

import unittest

from engine.types import RequestSpec
from scripts.bench_decode_batch import (
    clone_snapshot_to_state,
    prefill_snapshot,
    run_benchmark,
)
from tests.helpers import make_tiny_model


class DecodeMicrobenchTests(unittest.TestCase):
    def test_snapshot_cloning_is_isolated(self) -> None:
        model = make_tiny_model(seed=1)
        snap = prefill_snapshot(model, "cpu", "r0", [1, 2, 3, 4, 5], chunk_size=3)
        s1 = clone_snapshot_to_state(snap, model.config)
        s2 = clone_snapshot_to_state(snap, model.config)
        s1.past.layers[0].keys.zero_()
        self.assertGreater(float(s2.past.layers[0].keys.abs().max().item()), 0.0)
        self.assertGreater(float(snap.layers[0][0].abs().max().item()), 0.0)

    def test_equal_and_hetero_batched_decode_preserve_layout_and_exactness(self) -> None:
        model = make_tiny_model(seed=2)
        regimes = {
            "equal_128": [
                RequestSpec(f"e{i}", [((i * 7 + j) % 60) + 1 for j in range(16)], 12, i, 0.0)
                for i in range(4)
            ],
            "hetero": [
                RequestSpec("h0", [1, 2, 3, 4, 5, 6, 7], 12, 0, 0.0),
                RequestSpec("h1", [((j * 3) % 60) + 1 for j in range(15)], 12, 1, 0.0),
                RequestSpec("h2", [((j * 5) % 60) + 1 for j in range(29)], 12, 2, 0.0),
                RequestSpec("h3", [((j * 11) % 60) + 1 for j in range(45)], 12, 3, 0.0),
            ],
        }
        bench = run_benchmark(
            model=model,
            device="cpu",
            regimes=regimes,
            batch_sizes=[1, 2, 4],
            steps=10,
            warmup_steps=1,
        )
        self.assertTrue(bench["mask_behavior"]["equal_128"]["causal_mask_is_none"])
        self.assertFalse(bench["mask_behavior"]["hetero"]["causal_mask_is_none"])
        self.assertEqual(
            bench["mask_behavior"]["hetero"]["causal_mask_shape"],
            [2, 1, 1, 16],
        )

        for regime_name in ("equal_128", "hetero"):
            for bsz in ("2", "4"):
                entry = bench["regimes"][regime_name][bsz]
                ex = entry["exactness"]
                self.assertTrue(ex["all_layout_ok"], (regime_name, bsz, ex["layout_checks"]))
                self.assertTrue(ex["all_exact"], (regime_name, bsz, ex.get("first_mismatch")))
                self.assertTrue(entry["timed_tokens_equal_ref"])
                self.assertGreater(entry["batched"]["agg_tok_per_s"], 0.0)
                self.assertGreater(entry["batched"]["mean_pack_ms"], 0.0)
                self.assertGreater(entry["batched"]["mean_forward_ms"], 0.0)
                self.assertGreater(entry["batched"]["mean_unpack_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
