from __future__ import annotations

import unittest

from engine.baseline import EngineConfig
from engine.oracle import compare_tokens, generate_full
from submission import make_engine
from tests.helpers import make_context, make_tiny_model, request_row, run_workload


class BatchedDecodeLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = make_tiny_model(seed=11)

    def _assert_matches_serialized_and_oracle(
        self, rows, max_active: int = 8, check_step_commits: bool = True
    ):
        opt = run_workload(self.model, rows, variant="optimized", max_active=max_active)
        abl = run_workload(self.model, rows, variant="ablation", max_active=max_active)

        expected = {
            spec.request_id: generate_full(self.model, "cpu", spec)
            for spec in opt.workload.requests
        }
        self.assertTrue(compare_tokens(expected, opt.token_ids())["all_requests_exact"])
        self.assertEqual(opt.token_ids(), abl.token_ids())

        if check_step_commits:
            opt_step_commits = [entry["commits"] for entry in opt.step_trace]
            abl_step_commits = [entry["commits"] for entry in abl.step_trace]
            self.assertEqual(opt_step_commits, abl_step_commits)
        return opt, abl

    def test_submission_adapter_selects_b4_optimized_and_b1_ablation(self) -> None:
        ctx = make_context(self.model)
        opt = make_engine(ctx, "optimized")
        abl = make_engine(ctx, "ablation")
        self.assertEqual(opt.decode_batch_size, 4)
        self.assertEqual(abl.decode_batch_size, 1)

    def test_eight_active_decoders_with_staggered_completions_and_sizes_1_to_4(self) -> None:
        # 8 short prompts finish prefill one per step (steps 1..8), then stagger
        # completions so batch sizes 1, 2, 3, and 4 all appear dynamically.
        budgets = [10, 10, 9, 8, 7, 5, 4, 2]
        rows = [
            request_row(f"r{i}", [1 + ((i * 5 + j) % 60) for j in range(6 + 2 * i)], budgets[i])
            for i in range(8)
        ]
        opt, abl = self._assert_matches_serialized_and_oracle(rows)

        diag_opt = opt.diagnostics["engine"]
        diag_abl = abl.diagnostics["engine"]
        self.assertEqual(diag_opt["max_active_seen"], 8)
        self.assertEqual(diag_opt["max_decode_batch_size"], 4)
        self.assertEqual(diag_abl["max_decode_batch_size"], 1)

        hist = diag_opt["decode_batch_size_histogram"]
        for size in (1, 2, 3, 4):
            self.assertIn(size, hist, f"expected batch size {size} in {hist}")

        # No request ever commits more than once per step (never decoded twice).
        for step_entry in opt.step_trace:
            commits_in_step = step_entry["commits"]
            self.assertEqual(
                len(commits_in_step),
                len(set(commits_in_step)),
                f"duplicate commit in step {step_entry['step']}: {commits_in_step}",
            )

        # Verify decode_step_trace tracks completions and min/max cache lengths.
        trace = diag_opt["decode_step_trace"]
        self.assertTrue(any(entry["completed_requests"] > 0 for entry in trace))
        self.assertTrue(
            any(
                b["max_cache_len"] > b["min_cache_len"]
                for entry in trace
                for b in entry["batches"]
                if b["batch_size"] > 1
            )
        )

    def test_heterogeneous_cache_lengths_prefill_transitions_and_queued_admission(self) -> None:
        # >8 requests (12 total) with heterogeneous prompt lengths (5..260),
        # staggered arrivals, and staggered budgets so completions overlap with
        # new prefill transitions and queued admissions.
        prompt_lens = [5, 19, 130, 260, 12, 128, 40, 200, 9, 140, 25, 175]
        budgets = [6, 4, 5, 3, 7, 4, 8, 3, 4, 5, 6, 4]
        arrivals = [0, 0, 0, 0, 0, 0, 0, 0, 10, 15, 20, 25]
        rows = [
            request_row(
                f"q{i}",
                [1 + ((i * 7 + j) % 60) for j in range(prompt_lens[i])],
                budgets[i],
                arrival_ms=arrivals[i],
            )
            for i in range(12)
        ]
        opt, abl = self._assert_matches_serialized_and_oracle(
            rows, max_active=8, check_step_commits=False
        )

        diag_opt = opt.diagnostics["engine"]
        diag_abl = abl.diagnostics["engine"]
        self.assertEqual(diag_opt["max_active_seen"], 8)
        self.assertGreaterEqual(diag_opt["max_queue_length"], 4)
        self.assertLess(diag_opt["decode_forward_count"], diag_abl["decode_forward_count"])
        self.assertEqual(
            len(diag_opt["forward_trace"]),
            diag_opt["total_target_forward_count"],
        )

        # Verify admission order emission within each decode step.
        order_index = {f"q{i}": i for i in range(12)}
        for entry in diag_opt["decode_step_trace"]:
            emitted_order = [
                rid for batch in entry["batches"] for rid in batch["request_ids"]
            ]
            self.assertEqual(
                emitted_order,
                sorted(emitted_order, key=order_index.__getitem__),
            )

    def test_simultaneous_decode_completion_and_prefill_completion_no_double_decode(self) -> None:
        # r0 completes output budget 3 in step 3's decode phase while r1 finishes a
        # 2-chunk prefill (len=150) in step 3's prefill phase; r1 must not decode
        # until step 4, and queued r2 is admitted cleanly.
        rows = [
            request_row("r0", [1, 2, 3, 4], 3),
            request_row("r1", [1 + (j % 60) for j in range(150)], 4),
            request_row("r2", [5, 6, 7, 8], 3),
        ]
        opt, _ = self._assert_matches_serialized_and_oracle(rows, max_active=2)
        r0_steps = [entry["step"] for entry in opt.step_trace if "r0" in entry["commits"]]
        r1_steps = [entry["step"] for entry in opt.step_trace if "r1" in entry["commits"]]
        self.assertEqual(r0_steps, [1, 2, 3])
        self.assertEqual(r1_steps, [3, 4, 5, 6])


if __name__ == "__main__":
    unittest.main()
