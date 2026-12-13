from __future__ import annotations

import unittest

from engine.canary import run_canary
from engine.report import (
    build_document,
    scored_metrics,
    summarize_trials,
    trial_payload,
)


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.outcome = run_canary()
        cls.result = cls.outcome["result"]

    def _run_entry(self) -> dict:
        return {
            "trial": trial_payload(self.result, 123.5),
            "metrics": scored_metrics(self.result),
            "diagnostics": self.result.diagnostics,
            "correctness": {
                "all_requests_exact": True,
                "exact_request_fraction": 1.0,
                "exact_token_fraction": 1.0,
                "mismatches": [],
            },
        }

    def test_trial_payload_uses_required_request_keys(self) -> None:
        payload = trial_payload(self.result, 123.5)
        self.assertEqual(payload["peak_allocated_mib"], 123.5)
        request = payload["adapter-canary"]
        self.assertEqual(set(request), {"token_ids", "scheduled_arrival_ms", "commit_ms"})
        self.assertEqual(request["token_ids"], [5, 2, 0, 7])
        self.assertEqual(len(request["commit_ms"]), 4)

    def test_summary_keeps_every_trial_and_medians_metrics(self) -> None:
        summary = summarize_trials([self._run_entry() for _ in range(3)])
        self.assertEqual(len(summary["trials"]), 3)
        self.assertEqual(summary["peak_allocated_mib"], 123.5)
        self.assertEqual(summary["metrics"]["burst_p95_ttft_ms"], self.result.metrics["ttft_ms"]["p95"])
        self.assertTrue(summary["correctness"]["all_requests_exact"])

    def test_document_has_required_environment_and_workloads(self) -> None:
        document = build_document(
            experiment_id="test",
            environment={
                "gpu": "CPU",
                "torch": "test",
                "transformers": "test",
                "target_revision": "test",
            },
            variants={"burst": {"baseline": summarize_trials([self._run_entry()])}},
            command="python test",
            inputs_info={"path": "x"},
            official=False,
            notes="test",
        )
        self.assertEqual(document["environment"]["gpu"], "CPU")
        self.assertIn("baseline", document["workloads"]["burst"])
        self.assertEqual(
            len(document["workloads"]["burst"]["baseline"]["trials"]), 1
        )


if __name__ == "__main__":
    unittest.main()
