from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from .driver_types import CommitRecord


def nearest_rank(values: Iterable[float], quantile: float) -> float | None:
    """Nearest-rank quantile with a one-based index ``ceil(q * n)``."""

    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    if not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must be in (0, 1]")
    index = max(1, math.ceil(quantile * len(ordered))) - 1
    return ordered[min(index, len(ordered) - 1)]


def _distribution(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "max": None, "min": None}
    return {
        "p50": nearest_rank(values, 0.50),
        "p95": nearest_rank(values, 0.95),
        "max": max(values),
        "min": min(values),
    }


def compute_metrics(
    commits: Mapping[str, list[CommitRecord]],
    scheduled_arrival_ms: Mapping[str, float],
    output_tokens: Mapping[str, int],
    steady_ids: Iterable[str],
) -> dict[str, Any]:
    """Compute the scored metrics plus per-request diagnostics.

    Timestamps are milliseconds from the replay start.  TTFT is first commit
    minus the absolute scheduled release time.  Pressure's primary metric is the
    nearest-rank p95 across the designated streams' individual maximum gaps.
    """

    request_ids = list(output_tokens)
    ttft: dict[str, float] = {}
    itl: dict[str, list[float]] = {}
    worst_gap: dict[str, float] = {}

    for request_id in request_ids:
        records = commits.get(request_id, [])
        if not records:
            raise ValueError(f"{request_id}: no commits")
        expected_tokens = output_tokens.get(request_id)
        if expected_tokens is not None and len(records) != expected_tokens:
            raise ValueError(
                f"{request_id}: {len(records)} commits for budget {expected_tokens}"
            )
        ttft[request_id] = records[0].time_ms - scheduled_arrival_ms[request_id]
        if ttft[request_id] < -1e-6:
            raise ValueError(f"{request_id}: first commit precedes scheduled arrival")
        gaps = [
            records[index].time_ms - records[index - 1].time_ms
            for index in range(1, len(records))
        ]
        if any(gap < -1e-6 for gap in gaps):
            raise ValueError(f"{request_id}: commit timestamps are not monotonic")
        itl[request_id] = gaps
        worst_gap[request_id] = max(gaps) if gaps else 0.0

    steady = list(steady_ids)
    steady_worst_gaps = {request_id: worst_gap[request_id] for request_id in steady}
    steady_itl = {request_id: _distribution(itl[request_id]) for request_id in steady}

    final_commit_ms = max(records[-1].time_ms for records in commits.values())
    makespan_ms = final_commit_ms - min(scheduled_arrival_ms.values())

    metrics: dict[str, Any] = {
        "n_requests": len(request_ids),
        "n_commits": sum(len(records) for records in commits.values()),
        "makespan_ms": makespan_ms,
        "ttft_ms": _distribution(list(ttft.values())),
        "request_ttft_ms": ttft,
        "request_itl_ms": {
            request_id: _distribution(itl[request_id]) for request_id in request_ids
        },
        "request_worst_gap_ms": worst_gap,
        "steady_worst_gap_ms": steady_worst_gaps,
        "steady_itl_ms": steady_itl,
        "pressure_p95_worst_gap_ms": nearest_rank(steady_worst_gaps.values(), 0.95),
        "pressure_p95_ttft_ms": nearest_rank(ttft.values(), 0.95),
        "pressure_p50_ttft_ms": nearest_rank(ttft.values(), 0.50),
        "pressure_max_ttft_ms": max(ttft.values()),
    }
    return metrics


def burst_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    ttft = metrics["ttft_ms"]
    return {
        "burst_p50_ttft_ms": ttft["p50"],
        "burst_p95_ttft_ms": ttft["p95"],
        "burst_max_ttft_ms": ttft["max"],
        "makespan_ms": metrics["makespan_ms"],
    }


def pressure_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "pressure_p95_worst_gap_ms": metrics["pressure_p95_worst_gap_ms"],
        "pressure_p95_ttft_ms": metrics["pressure_p95_ttft_ms"],
        "pressure_p50_ttft_ms": metrics["pressure_p50_ttft_ms"],
        "pressure_max_ttft_ms": metrics["pressure_max_ttft_ms"],
        "makespan_ms": metrics["makespan_ms"],
    }
