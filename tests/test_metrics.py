from __future__ import annotations

import unittest

from engine.metrics import compute_metrics, nearest_rank
from engine.driver_types import CommitRecord


class NearestRankTests(unittest.TestCase):
    def test_burst_size_twelve_takes_twelfth_value(self) -> None:
        self.assertEqual(nearest_rank(list(range(1, 13)), 0.95), 12)

    def test_pressure_four_streams_takes_fourth_value(self) -> None:
        self.assertEqual(nearest_rank([3.0, 1.0, 4.0, 2.0], 0.95), 4.0)
        self.assertEqual(nearest_rank([3.0, 1.0, 4.0, 2.0], 0.50), 2.0)

    def test_empty(self) -> None:
        self.assertIsNone(nearest_rank([], 0.95))


class PressureMetricsTests(unittest.TestCase):
    def test_worst_gap_p95_and_ttft(self) -> None:
        commits = {
            "s0": [CommitRecord(1, 1.0), CommitRecord(2, 2.0), CommitRecord(3, 10.0)],
            "s1": [CommitRecord(1, 1.0), CommitRecord(2, 4.0), CommitRecord(3, 6.0)],
            "s2": [CommitRecord(1, 2.0), CommitRecord(2, 3.0), CommitRecord(3, 4.0)],
            "s3": [CommitRecord(1, 3.0), CommitRecord(2, 8.0), CommitRecord(3, 9.0)],
        }
        scheduled = {"s0": 0.0, "s1": 0.0, "s2": 0.0, "s3": 0.0}
        metrics = compute_metrics(
            commits=commits,
            scheduled_arrival_ms=scheduled,
            output_tokens={request_id: 3 for request_id in commits},
            steady_ids=commits.keys(),
        )
        self.assertEqual(metrics["steady_worst_gap_ms"]["s0"], 8.0)
        self.assertEqual(metrics["steady_worst_gap_ms"]["s1"], 3.0)
        self.assertEqual(metrics["steady_worst_gap_ms"]["s3"], 5.0)
        self.assertEqual(metrics["pressure_p95_worst_gap_ms"], 8.0)
        self.assertEqual(metrics["pressure_p95_ttft_ms"], 3.0)
        self.assertEqual(metrics["makespan_ms"], 10.0)


if __name__ == "__main__":
    unittest.main()
