from __future__ import annotations

import unittest

from engine.baseline import EngineConfig
from engine.driver import Driver, DriverConfig
from engine.oracle import compare_tokens, generate_full
from engine.types import Workload
from submission import make_engine
from tests.helpers import make_context, make_tiny_model, request_row, run_workload


class BaselineExactnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = make_tiny_model(seed=7)

    def assert_exact(self, result) -> None:
        expected = {
            spec.request_id: generate_full(self.model, "cpu", spec)
            for spec in result.workload.requests
        }
        correctness = compare_tokens(expected, result.token_ids())
        self.assertTrue(correctness["all_requests_exact"], correctness)
        self.assertEqual(correctness["mismatched_request_count"], 0)

    def test_single_short_request_output_one(self) -> None:
        result = run_workload(
            self.model,
            [request_row("short", [1, 2, 3, 4, 5], 1)],
        )
        self.assert_exact(result)
        self.assertEqual(len(result.commits["short"]), 1)
        self.assertEqual(result.diagnostics["engine"]["prefill_forward_count"], 1)
        self.assertEqual(result.diagnostics["engine"]["decode_forward_count"], 0)

    def test_single_long_request_non_aligned(self) -> None:
        prompt = [1 + (index % 63) for index in range(300)]
        result = run_workload(self.model, [request_row("long", prompt, 5)])
        self.assert_exact(result)
        engine_diag = result.diagnostics["engine"]
        request_diag = engine_diag["requests"]["long"]
        self.assertEqual(request_diag["prefill_chunks"], [128, 128, 44])
        self.assertGreater(result.empty_arrival_steps, 0)
        self.assertGreater(engine_diag["empty_arrival_step_count"], 0)

        trace = engine_diag["forward_trace"]
        self.assertEqual(len(trace), engine_diag["total_target_forward_count"])
        self.assertEqual(
            sum(action["phase"] == "prefill" for action in trace),
            engine_diag["prefill_forward_count"],
        )
        self.assertEqual(
            sum(action["phase"] == "decode" for action in trace),
            engine_diag["decode_forward_count"],
        )
        self.assertAlmostEqual(
            engine_diag["prefill_ms_total"] + engine_diag["decode_ms_total"],
            engine_diag["forward_ms_total"],
        )
        self.assertAlmostEqual(
            request_diag["prefill_ms"] + request_diag["decode_ms"],
            request_diag["forward_ms"],
        )

    def test_simultaneous_and_irregular_arrivals(self) -> None:
        rows = [
            request_row("a", [1], 2, arrival_ms=0),
            request_row("b", [2, 3], 3, arrival_ms=0),
            request_row("c", [4 + (i % 5) for i in range(127)], 1, arrival_ms=25),
            request_row("d", [9 + (i % 7) for i in range(129)], 4, arrival_ms=70),
        ]
        result = run_workload(self.model, rows)
        self.assert_exact(result)
        for request_id, ttft in result.metrics["request_ttft_ms"].items():
            self.assertGreaterEqual(ttft, 0.0, request_id)

    def test_more_than_eight_requests_are_queued(self) -> None:
        rows = [
            request_row(f"r{index}", [1 + (index % 63)] * 20, 2)
            for index in range(12)
        ]
        result = run_workload(self.model, rows)
        self.assert_exact(result)
        diagnostics = result.diagnostics["engine"]
        self.assertEqual(diagnostics["max_active_seen"], 8)
        self.assertGreaterEqual(diagnostics["max_queue_length"], 4)
        self.assertEqual(len(result.commits), 12)

    def test_output_budgets_one_two_and_maximum(self) -> None:
        rows = [
            request_row("one", [1, 2, 3], 1),
            request_row("two", [4, 5, 6], 2),
            request_row("max", [7, 8, 9], 64),
        ]
        result = run_workload(self.model, rows)
        self.assert_exact(result)
        self.assertEqual(len(result.commits["one"]), 1)
        self.assertEqual(len(result.commits["two"]), 2)
        self.assertEqual(len(result.commits["max"]), 64)

    def test_fresh_engine_state_is_repeatable(self) -> None:
        rows = [request_row("repeat", [1 + (i % 63) for i in range(130)], 6)]
        first = run_workload(self.model, rows)
        second = run_workload(self.model, rows)
        self.assert_exact(first)
        self.assert_exact(second)
        self.assertEqual(first.token_ids(), second.token_ids())
        self.assertEqual(first.diagnostics["engine"]["total_commits"], 6)
        self.assertEqual(second.diagnostics["engine"]["total_commits"], 6)

    def test_no_commit_before_scheduled_arrival(self) -> None:
        result = run_workload(
            self.model,
            [request_row("late", [1, 2, 3, 4, 5], 2, arrival_ms=40)],
        )
        self.assert_exact(result)
        first_commit = result.commits["late"][0].time_ms
        self.assertGreaterEqual(first_commit, 40.0 - 1e-6)

    def test_submission_adapter_path(self) -> None:
        context = make_context(self.model)
        first = make_engine(context, "optimized")
        second = make_engine(context, "optimized")
        self.assertIsNot(first, second)

        workload = Workload.from_rows(
            "adapter", "burst", [request_row("adapter", [1, 2, 3, 4], 3)]
        )
        result = Driver(
            first,
            workload,
            config=DriverConfig(deadline_ms=30_000.0),
        ).run()
        expected = {
            spec.request_id: generate_full(self.model, "cpu", spec)
            for spec in result.workload.requests
        }
        self.assertTrue(compare_tokens(expected, result.token_ids())["all_requests_exact"])

    def test_submission_adapter_rejects_unknown_variant(self) -> None:
        context = make_context(self.model)
        with self.assertRaises(ValueError):
            make_engine(context, "baseline")  # type: ignore[arg-type]

    def test_submission_adapter_accepts_practice_config(self) -> None:
        context = make_context(self.model)
        engine = make_engine(
            context,
            "optimized",
            config=EngineConfig(prefill_chunk_size=64, max_active=3),
        )
        self.assertEqual(engine.config.prefill_chunk_size, 64)
        self.assertEqual(engine.max_active, 3)


class CommitLimitGuardTests(unittest.TestCase):
    def test_driver_rejects_more_than_eight_commits_per_step(self) -> None:
        class OverEmitEngine:
            variant = "test"

            def start(self, t0: float) -> None:
                pass

            def step(self, arrivals, emit) -> None:
                for _ in range(9):
                    emit("r", 1)

            def has_work(self) -> bool:
                return False

            def diagnostics(self):
                return {"engine": "test"}

        workload = Workload.from_rows(
            "guard", "burst", [request_row("r", [1, 2], 9)]
        )
        engine = OverEmitEngine()
        with self.assertRaisesRegex(RuntimeError, "more than eight commits"):
            Driver(engine, workload, config=DriverConfig(deadline_ms=5_000)).run()


if __name__ == "__main__":
    unittest.main()
