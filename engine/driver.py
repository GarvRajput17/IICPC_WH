from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Any, Callable

from .driver_types import CommitRecord, ReplayResult
from .metrics import compute_metrics
from .types import RequestSpec, Workload


@dataclass
class DriverConfig:
    deadline_ms: float = 90_000.0
    max_steps: int = 1_000_000


class Driver:
    """Synchronous replay driver implementing the participant-brief protocol.

    The driver owns arrival release, trigger handling, callback validation and
    timestamp collection.  It passes only due arrivals to ``engine.step`` and
    never reveals a request's steady-stream label to the engine.
    """

    def __init__(
        self,
        engine: Any,
        workload: Workload,
        config: DriverConfig | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.engine = engine
        self.workload = workload
        self.config = config or DriverConfig()
        self.clock = clock
        self.sleep = sleep

    def run(self) -> ReplayResult:
        specs = self.workload.requests
        by_id = {spec.request_id: spec for spec in specs}
        if len(by_id) != len(specs):
            raise ValueError("duplicate request_id in workload")
        for spec in specs:
            if spec.output_tokens < 1:
                raise ValueError(f"{spec.request_id}: output budget must be positive")
            if not spec.prompt_ids:
                raise ValueError(f"{spec.request_id}: empty prompt")
            if spec.request_id in self.workload.steady_ids and spec.scheduled_arrival_ms is None:
                raise ValueError(f"{spec.request_id}: steady request must arrive at time zero")

        schedule: list[tuple[float, int, str]] = []
        delayed: list[RequestSpec] = []
        for spec in specs:
            if spec.scheduled_arrival_ms is None:
                if spec.release_offset_ms is None:
                    raise ValueError(f"{spec.request_id}: no scheduled time or release offset")
                delayed.append(spec)
            else:
                heapq.heappush(
                    schedule,
                    (float(spec.scheduled_arrival_ms), spec.fixture_index, spec.request_id),
                )

        commits: dict[str, list[CommitRecord]] = {spec.request_id: [] for spec in specs}
        scheduled: dict[str, float] = {}
        for spec in specs:
            if spec.scheduled_arrival_ms is not None:
                scheduled[spec.request_id] = float(spec.scheduled_arrival_ms)

        released: set[str] = set()
        in_step = False
        step_commit_counts: dict[str, int] = {}
        step_commits: list[str] = []
        trigger_ms: float | None = None
        step_trace: list[dict[str, Any]] = []
        empty_arrival_steps = 0

        t0 = self.clock()
        self.engine.start(t0)

        def now_ms() -> float:
            return (self.clock() - t0) * 1000.0

        def emit(request_id: str, token_id: int) -> None:
            # Timestamp first: this callback is the authoritative commit point.
            timestamp = now_ms()
            if not in_step:
                raise RuntimeError("emit() called outside engine.step()")
            if request_id not in by_id:
                raise RuntimeError(f"emit() for unknown request {request_id!r}")
            if request_id not in released:
                raise RuntimeError(f"emit() before request {request_id!r} was released")
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise RuntimeError(f"{request_id}: emitted token is not an int: {token_id!r}")
            if token_id < 0:
                raise RuntimeError(f"{request_id}: negative token ID {token_id}")

            spec = by_id[request_id]
            records = commits[request_id]
            if len(records) >= spec.output_tokens:
                raise RuntimeError(f"{request_id}: emitted more than its output budget")
            if records and timestamp < records[-1].time_ms - 1e-6:
                raise RuntimeError(f"{request_id}: commit timestamps went backwards")
            if spec.scheduled_arrival_ms is not None and timestamp < spec.scheduled_arrival_ms - 1e-6:
                raise RuntimeError(f"{request_id}: commit before scheduled arrival")

            count = step_commit_counts.get(request_id, 0) + 1
            if count > 8:
                raise RuntimeError(f"{request_id}: more than eight commits in one step")
            step_commit_counts[request_id] = count
            step_commits.append(request_id)

            records.append(CommitRecord(token_id=token_id, time_ms=timestamp))

            nonlocal trigger_ms
            if (
                trigger_ms is None
                and request_id in self.workload.steady_ids
                and len(records) == 4
            ):
                trigger_ms = timestamp

        step_count = 0
        while True:
            if now_ms() > self.config.deadline_ms:
                raise TimeoutError(
                    f"replay exceeded {self.config.deadline_ms:.0f} ms deadline"
                )
            if step_count >= self.config.max_steps:
                raise RuntimeError("replay exceeded max_steps")

            # Once the trigger fires, convert each held-back request's offset to
            # an absolute replay time and put it on the release heap.
            if trigger_ms is not None and delayed:
                for spec in delayed:
                    assert spec.release_offset_ms is not None
                    spec.scheduled_arrival_ms = trigger_ms + spec.release_offset_ms
                    scheduled[spec.request_id] = spec.scheduled_arrival_ms
                    heapq.heappush(
                        schedule,
                        (spec.scheduled_arrival_ms, spec.fixture_index, spec.request_id),
                    )
                delayed.clear()

            current = now_ms()
            due: list[RequestSpec] = []
            while schedule and schedule[0][0] <= current + 1e-9:
                _, _, request_id = heapq.heappop(schedule)
                due.append(by_id[request_id])
                released.add(request_id)
            due.sort(key=lambda spec: (spec.scheduled_arrival_ms, spec.fixture_index))

            step_start = now_ms()
            step_commit_counts = {}
            step_commits = []
            in_step = True
            try:
                self.engine.step([spec.engine_payload() for spec in due], emit)
            finally:
                in_step = False
            step_end = now_ms()
            step_count += 1
            if not due:
                empty_arrival_steps += 1
            step_trace.append(
                {
                    "step": step_count,
                    "start_ms": step_start,
                    "end_ms": step_end,
                    "arrival_count": len(due),
                    "arrivals": [spec.request_id for spec in due],
                    "commit_count": sum(step_commit_counts.values()),
                    "commits": list(step_commits),
                }
            )

            if all(len(commits[spec.request_id]) == spec.output_tokens for spec in specs):
                if self.engine.has_work():
                    raise RuntimeError("engine still has work after every budget completed")
                break

            if not self.engine.has_work():
                if delayed:
                    if trigger_ms is None:
                        raise RuntimeError(
                            "engine has no work and the pressure trigger has not fired"
                        )
                    continue
                if schedule:
                    next_arrival = schedule[0][0]
                    if next_arrival > self.config.deadline_ms:
                        raise TimeoutError(
                            f"next arrival at {next_arrival:.1f} ms exceeds deadline"
                        )
                    wait_ms = next_arrival - now_ms()
                    if wait_ms > 0:
                        self.sleep(wait_ms / 1000.0)
                    continue
                raise RuntimeError("engine has no work but requests are incomplete")

        if self.workload.family == "pressure" and trigger_ms is None:
            raise RuntimeError("pressure replay finished without firing the trigger")
        if delayed:
            raise RuntimeError("pressure replay finished with unscheduled requests")
        if any(spec.scheduled_arrival_ms is None for spec in specs):
            raise RuntimeError("some requests were never scheduled")

        wall_ms = now_ms()
        metrics = compute_metrics(
            commits=commits,
            scheduled_arrival_ms=scheduled,
            output_tokens={spec.request_id: spec.output_tokens for spec in specs},
            steady_ids=self.workload.steady_ids,
        )
        engine_diagnostics = self.engine.diagnostics()
        diagnostics = {
            "driver": {
                "step_count": step_count,
                "empty_arrival_steps": empty_arrival_steps,
                "trigger_ms": trigger_ms,
                "wall_ms": wall_ms,
                "deadline_ms": self.config.deadline_ms,
            },
            "engine": engine_diagnostics,
        }
        return ReplayResult(
            workload=self.workload,
            variant=getattr(self.engine, "variant", "unknown"),
            commits=commits,
            scheduled_arrival_ms=scheduled,
            trigger_ms=trigger_ms,
            step_count=step_count,
            empty_arrival_steps=empty_arrival_steps,
            wall_ms=wall_ms,
            metrics=metrics,
            diagnostics=diagnostics,
            step_trace=step_trace,
        )
