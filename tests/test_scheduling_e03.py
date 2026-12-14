from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout

from engine.baseline import BaselineEngine, EngineConfig
from engine.driver import Driver, DriverConfig
from engine.oracle import compare_tokens, generate_full
from engine.report import scored_metrics, trial_payload
from engine.types import Workload
from scripts.analyze_results import print_prefill_interference
from tests.helpers import make_context, make_tiny_model, request_row


class SchedulingE03Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = make_tiny_model(seed=31)

    def _run(self, rows, family: str = "burst", **config_kwargs):
        workload = Workload.from_rows("e03", family, rows)
        ctx = make_context(self.model, max_active=8)
        engine = BaselineEngine(
            ctx,
            variant="optimized",
            config=EngineConfig(**config_kwargs),
        )
        return Driver(
            engine,
            workload,
            config=DriverConfig(deadline_ms=30_000.0),
        ).run()

    def test_scheduler_step_trace_and_gap_correlation(self) -> None:
        rows = [
            request_row("s0", [1 + (i % 60) for i in range(64)], 8, steady=True),
            request_row("s1", [2 + (i % 60) for i in range(64)], 8, steady=True),
            request_row("p0", [3 + (i % 60) for i in range(200)], 4, arrival_ms=0.0),
        ]
        result = self._run(rows, family="pressure", prefill_chunk_size=128)
        eng = result.diagnostics["engine"]
        sched = eng["scheduler_step_trace"]
        self.assertEqual(len(sched), eng["step_count"])
        for entry in sched:
            self.assertEqual(
                set(entry),
                {
                    "step",
                    "active_decode_count",
                    "active_prefill_count",
                    "prefill_request_id",
                    "prefill_tokens",
                    "decode_batch_count",
                    "decode_batch_sizes",
                    "prefill_ms",
                    "decode_ms",
                    "step_wall_ms",
                },
            )
        self.assertEqual(eng["max_prefill_chunk_size"], 128)
        self.assertGreater(eng["avg_prefill_chunk_size"], 0.0)

        raw = {
            "trial": trial_payload(result, 0.0),
            "metrics": result.metrics,
            "scored_metrics": scored_metrics(result),
            "diagnostics": result.diagnostics,
            "step_trace": result.step_trace,
        }
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_prefill_interference(raw)
        out = buf.getvalue()
        self.assertIn("prefill/decode step summary:", out)
        self.assertIn("steady worst-gap prefill correlation:", out)

    def test_scheduling_alternatives_match_oracle_exactness(self) -> None:
        rows = [
            request_row("a0", [1 + ((i + 0) % 63) for i in range(32)], 10),
            request_row("a1", [1 + ((i + 1) % 63) for i in range(32)], 10),
            request_row("a2", [1 + ((i + 2) % 63) for i in range(32)], 10),
            request_row("a3", [1 + ((i + 3) % 63) for i in range(32)], 10),
            request_row("long0", [1 + ((i + 4) % 63) for i in range(192)], 6),
            request_row("long1", [1 + ((i + 5) % 63) for i in range(160)], 6),
        ]
        expected = {
            row["request_id"]: generate_full(
                self.model, "cpu", Workload.from_rows("x", "burst", [row]).requests[0]
            )
            for row in rows
        }

        configs = [
            {"prefill_chunk_size": 128},
            {"prefill_chunk_size": 64},
            {"prefill_chunk_size": 32},
            {"prefill_chunk_size": 128, "active_decode_prefill_chunk_size": 64, "min_decode_for_prefill_bound": 1},
            {"prefill_chunk_size": 128, "active_decode_prefill_chunk_size": 64, "min_decode_for_prefill_bound": 5},
            {"prefill_chunk_size": 128, "max_consecutive_prefill_steps": 2, "min_decode_for_prefill_bound": 1},
        ]
        for cfg in configs:
            result = self._run(rows, **cfg)
            correctness = compare_tokens(expected, result.token_ids())
            self.assertTrue(correctness["all_requests_exact"], (cfg, correctness))

        # Verify bounded active-decode policy actually shrinks chunk sizes when active decoders >= threshold.
        bounded = self._run(
            rows,
            prefill_chunk_size=128,
            active_decode_prefill_chunk_size=64,
            min_decode_for_prefill_bound=1,
        )
        self.assertEqual(bounded.diagnostics["engine"]["max_prefill_chunk_size"], 64)

        # Verify max_consecutive_prefill_steps skips prefill after N consecutive active-decode prefill steps.
        throttled = self._run(
            rows,
            prefill_chunk_size=64,
            max_consecutive_prefill_steps=2,
            min_decode_for_prefill_bound=1,
        )
        sched = throttled.diagnostics["engine"]["scheduler_step_trace"]
        skipped_while_prefill_waiting = [
            s
            for s in sched
            if s["active_decode_count"] >= 1
            and s["active_prefill_count"] >= 1
            and s["prefill_tokens"] == 0
        ]
        self.assertGreater(len(skipped_while_prefill_waiting), 0)


if __name__ == "__main__":
    unittest.main()
