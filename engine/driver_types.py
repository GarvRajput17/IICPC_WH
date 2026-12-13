from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .types import Workload


@dataclass
class CommitRecord:
    token_id: int
    time_ms: float


@dataclass
class ReplayResult:
    workload: Workload
    variant: str
    commits: dict[str, list[CommitRecord]]
    scheduled_arrival_ms: dict[str, float]
    trigger_ms: float | None
    step_count: int
    empty_arrival_steps: int
    wall_ms: float
    metrics: dict[str, Any]
    diagnostics: dict[str, Any]
    step_trace: list[dict[str, Any]] = field(default_factory=list)

    def token_ids(self) -> dict[str, list[int]]:
        return {
            request_id: [record.token_id for record in records]
            for request_id, records in self.commits.items()
        }

    def commit_times_ms(self) -> dict[str, list[float]]:
        return {
            request_id: [record.time_ms for record in records]
            for request_id, records in self.commits.items()
        }
