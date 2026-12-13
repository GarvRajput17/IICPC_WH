from __future__ import annotations

import unittest

from engine.canary import run_canary


class CanaryTests(unittest.TestCase):
    def test_synthetic_adapter_canary(self) -> None:
        outcome = run_canary()
        self.assertEqual(outcome["tokens"], [5, 2, 0, 7])
        self.assertEqual(outcome["expected"], [5, 2, 0, 7])

    def test_tie_lowest_eos_ordinary_and_full_budget(self) -> None:
        outcome = run_canary()
        result = outcome["result"]
        tokens = result.token_ids()["adapter-canary"]
        # Position 1 has a tie between IDs 2 and 6; 2 must win.
        self.assertEqual(tokens[1], 2)
        # ID 0 is the canary EOS ID and must still be committed.
        self.assertEqual(tokens[2], 0)
        # All four requested tokens are emitted.
        self.assertEqual(len(tokens), 4)
        self.assertEqual(result.step_count, 4)
        self.assertTrue(all(step["commit_count"] <= 1 for step in result.step_trace))

    def test_callbacks_are_synchronous(self) -> None:
        outcome = run_canary()
        result = outcome["result"]
        for step in result.step_trace:
            self.assertLessEqual(step["start_ms"], step["end_ms"])
        # The driver rejects emit() outside step() and more than eight commits
        # per request per step; reaching this point means both guards passed.
        self.assertEqual(result.diagnostics["driver"]["step_count"], 4)
        self.assertEqual(result.step_trace[0]["commits"], ["adapter-canary"])
        self.assertEqual(result.step_trace[-1]["commits"], ["adapter-canary"])


if __name__ == "__main__":
    unittest.main()
