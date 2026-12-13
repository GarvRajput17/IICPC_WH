from __future__ import annotations

import unittest

from engine.oracle import compare_tokens, generate_full
from tests.helpers import make_tiny_model, request_row, run_workload


class PressureDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = make_tiny_model(seed=11)

    def test_trigger_schedules_held_back_requests_and_metrics(self) -> None:
        rows = [
            request_row("s0", [1 + (i % 5) for i in range(20)], 12, steady=True),
            request_row("s1", [6 + (i % 5) for i in range(20)], 12, steady=True),
            request_row("s2", [11 + (i % 5) for i in range(20)], 12, steady=True),
            request_row("s3", [16 + (i % 5) for i in range(20)], 12, steady=True),
            request_row("p0", [21 + (i % 5) for i in range(30)], 16, arrival_ms=0),
            request_row("p1", [26 + (i % 5) for i in range(30)], 16, arrival_ms=40),
        ]
        result = run_workload(self.model, rows, family="pressure")
        self.assertIsNotNone(result.trigger_ms)
        trigger = result.trigger_ms
        assert trigger is not None
        self.assertAlmostEqual(result.scheduled_arrival_ms["p0"], trigger, places=6)
        self.assertAlmostEqual(result.scheduled_arrival_ms["p1"], trigger + 40.0, places=6)
        self.assertGreaterEqual(result.scheduled_arrival_ms["p0"], trigger - 1e-9)

        expected = {
            spec.request_id: generate_full(self.model, "cpu", spec)
            for spec in result.workload.requests
        }
        correctness = compare_tokens(expected, result.token_ids())
        self.assertTrue(correctness["all_requests_exact"], correctness)
        self.assertIsNotNone(result.metrics["pressure_p95_worst_gap_ms"])
        self.assertEqual(len(result.metrics["steady_worst_gap_ms"]), 4)
        for stream in ("s0", "s1", "s2", "s3"):
            self.assertEqual(len(result.commits[stream]), 12)


if __name__ == "__main__":
    unittest.main()
