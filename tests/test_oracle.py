from __future__ import annotations

import unittest

from engine.oracle import generate_cached, generate_full
from engine.types import RequestSpec
from tests.helpers import make_tiny_model


class OracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = make_tiny_model(seed=3)

    def test_cached_chunked_matches_full_recompute(self) -> None:
        spec = RequestSpec(
            request_id="oracle",
            prompt_ids=[1 + (index % 63) for index in range(129)],
            output_tokens=4,
            fixture_index=0,
            scheduled_arrival_ms=0.0,
        )
        cached = generate_cached(self.model, "cpu", spec, chunk_size=128)
        full = generate_full(self.model, "cpu", spec)
        self.assertEqual(cached, full)

    def test_budget_one(self) -> None:
        spec = RequestSpec(
            request_id="one",
            prompt_ids=[1, 2, 3],
            output_tokens=1,
            fixture_index=0,
            scheduled_arrival_ms=0.0,
        )
        self.assertEqual(len(generate_cached(self.model, "cpu", spec)), 1)
        self.assertEqual(len(generate_full(self.model, "cpu", spec)), 1)


if __name__ == "__main__":
    unittest.main()
