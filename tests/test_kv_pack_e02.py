from __future__ import annotations

import unittest

import torch

from engine.baseline import BaselineEngine, EngineConfig
from engine.driver import Driver, DriverConfig
from engine.greedy import greedy_lowest_token, greedy_lowest_token_batch
from engine.oracle import compare_tokens, generate_full
from engine.types import Workload
from tests.helpers import make_context, make_tiny_model, request_row


class KvPackOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = make_tiny_model(seed=23)

    def _run_mode(self, rows, kv_pack_mode: str, max_active: int = 8):
        workload = Workload.from_rows("e02", "burst", rows)
        ctx = make_context(self.model, max_active=max_active)
        engine = BaselineEngine(
            ctx,
            variant="optimized",
            config=EngineConfig(
                prefill_chunk_size=128,
                max_active=max_active,
                decode_batch_size=4,
                kv_pack_mode=kv_pack_mode,  # type: ignore[arg-type]
            ),
        )
        result = Driver(
            engine,
            workload,
            config=DriverConfig(deadline_ms=30_000.0),
        ).run()
        return result, engine

    def test_batch_greedy_lowest_token_preserves_exact_tie_rule(self) -> None:
        logits = torch.tensor(
            [
                [1.0, 5.0, 5.0, 2.0],  # tie at 1 and 2 -> lowest is 1
                [0.0, 3.0, 9.0, 4.0],  # unique max at 2
                [7.0, 7.0, 7.0, 7.0],  # all tied -> lowest is 0
            ]
        )
        expected = [greedy_lowest_token(logits[i]) for i in range(3)]
        self.assertEqual(expected, [1, 2, 0])
        self.assertEqual(greedy_lowest_token_batch(logits), expected)

        with self.assertRaises(RuntimeError):
            greedy_lowest_token_batch(torch.tensor([[float("nan"), 1.0]]))

    def test_equal_and_heterogeneous_modes_match_e01_and_oracle(self) -> None:
        rows = [
            request_row("e0", [1, 2, 3, 4, 5, 6], 10),
            request_row("e1", [2, 3, 4, 5, 6, 7], 10),
            request_row("h2", [1 + (i % 50) for i in range(35)], 12),
            request_row("h3", [2 + (i % 50) for i in range(140)], 12),
            request_row("h4", [3 + (i % 50) for i in range(300)], 10),
            request_row("h5", [4 + (i % 50) for i in range(20)], 8),
        ]
        expected = {
            row["request_id"]: generate_full(
                self.model, "cpu", Workload.from_rows("x", "burst", [row]).requests[0]
            )
            for row in rows
        }
        res_e01, _ = self._run_mode(rows, "e01")
        res_pack, _ = self._run_mode(rows, "reusable_pack")
        res_e02, _ = self._run_mode(rows, "e02")

        self.assertTrue(compare_tokens(expected, res_e01.token_ids())["all_requests_exact"])
        self.assertEqual(res_pack.token_ids(), res_e01.token_ids())
        self.assertEqual(res_e02.token_ids(), res_e01.token_ids())

        diag_e01 = res_e01.diagnostics["engine"]
        diag_e02 = res_e02.diagnostics["engine"]
        self.assertLess(diag_e02["kv_total_allocations"], diag_e01["kv_total_allocations"])
        self.assertLess(diag_e02["kv_pack_allocations"], diag_e01["kv_pack_allocations"])
        self.assertLess(diag_e02["kv_unpack_allocations"], diag_e01["kv_unpack_allocations"])

    def test_repeated_buffer_reuse_workspace_resize_and_b1_transition(self) -> None:
        # Phase A: r0 & r1 decode batched (B=2), then r0 finishes and r1 drops to B=1,
        # then r2 (300 tokens > initial 256 cap) finishes prefill and joins r1 (B=2)
        # triggering workspace resize AND testing B=2 -> B=1 -> B=2 state sync.
        rows = [
            request_row("r0", [1, 2, 3, 4], 4),
            request_row("r1", [5, 6, 7, 8], 14),
            request_row("r2", [1 + (i % 60) for i in range(300)], 6),
        ]
        res_e01, _ = self._run_mode(rows, "e01")
        res_e02, engine_e02 = self._run_mode(rows, "e02")
        self.assertEqual(res_e02.token_ids(), res_e01.token_ids())

        hist = res_e02.diagnostics["engine"]["decode_batch_size_histogram"]
        self.assertIn(1, hist)
        self.assertIn(2, hist)

        # Workspace resized once for s_max > 256 (two workspace allocations: initial 256 + 320).
        # Pack allocs per workspace setup = 2 * num_layers(2) + 2 = 6 -> 12 total vs ~60+ in e01.
        self.assertEqual(res_e02.diagnostics["engine"]["kv_pack_allocations"], 12)
        # Each request entering batched decode allocates its private kv_buf once (2 * 2 layers = 4 each -> 12).
        self.assertEqual(res_e02.diagnostics["engine"]["kv_unpack_allocations"], 12)
        for state in engine_e02.finished_states.values():
            self.assertIsNone(state.past)
            self.assertIsNone(state.kv_buf)

    def test_cache_restoration_and_queued_admission_across_batch_sizes_1_to_4(self) -> None:
        rows = [
            request_row(
                f"q{i}",
                [1 + ((i * 9 + j) % 60) for j in range(8 + 3 * i)],
                12 - (i % 5),
            )
            for i in range(11)
        ]
        res_e01, _ = self._run_mode(rows, "e01", max_active=8)
        res_e02, engine_e02 = self._run_mode(rows, "e02", max_active=8)

        self.assertEqual(res_e02.token_ids(), res_e01.token_ids())
        diag = res_e02.diagnostics["engine"]
        self.assertEqual(diag["max_active_seen"], 8)
        self.assertGreaterEqual(diag["max_queue_length"], 3)
        self.assertEqual(diag["max_decode_batch_size"], 4)
        for size in (1, 2, 3, 4):
            self.assertIn(size, diag["decode_batch_size_histogram"])
        for state in engine_e02.finished_states.values():
            self.assertEqual(state.cache_len, state.prompt_len + state.output_tokens - 1)


if __name__ == "__main__":
    unittest.main()
