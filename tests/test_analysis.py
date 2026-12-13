from __future__ import annotations

import unittest

from engine.canary import run_canary
from engine.report import scored_metrics, trial_payload
from scripts.analyze_results import (
    forward_actions_by_step,
    request_table,
    step_forward_summary,
)


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.outcome = run_canary()

    def _raw_run(self) -> dict:
        result = self.outcome["result"]
        return {
            "variant": "optimized",
            "workload": "burst",
            "run_index": 1,
            "trial": trial_payload(result, 0.0),
            "metrics": result.metrics,
            "scored_metrics": scored_metrics(result),
            "diagnostics": result.diagnostics,
            "correctness": {
                "all_requests_exact": True,
                "exact_request_fraction": 1.0,
                "exact_token_fraction": 1.0,
                "mismatches": [],
            },
            "step_trace": result.step_trace,
        }

    def test_request_table_uses_raw_trial_and_engine_diagnostics(self) -> None:
        raw = self._raw_run()
        rows = request_table(raw)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["request_id"], "adapter-canary")
        self.assertEqual(row["prompt_tokens"], 2)
        self.assertEqual(row["output_tokens"], 4)
        self.assertEqual(row["scheduled_ms"], 0.0)
        self.assertEqual(row["prefill_forwards"], 1)
        self.assertEqual(row["decode_forwards"], 3)
        self.assertEqual(row["prefill_chunks"], [2])
        commits = raw["trial"]["adapter-canary"]["commit_ms"]
        expected_gap = max(
            later - earlier for earlier, later in zip(commits, commits[1:])
        )
        self.assertAlmostEqual(row["max_gap_ms"], expected_gap)

    def test_forward_trace_groups_by_step_and_splits_phase(self) -> None:
        raw = self._raw_run()
        grouped = forward_actions_by_step(raw)
        self.assertEqual(sorted(grouped), [1, 2, 3, 4])
        self.assertIn("prefill=", step_forward_summary(grouped[1]))
        self.assertIn("decode=1 fwd", step_forward_summary(grouped[2]))
        engine = raw["diagnostics"]["engine"]
        self.assertAlmostEqual(
            engine["prefill_ms_total"] + engine["decode_ms_total"],
            engine["forward_ms_total"],
        )


if __name__ == "__main__":
    unittest.main()
