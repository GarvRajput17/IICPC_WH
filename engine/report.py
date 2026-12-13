from __future__ import annotations

import statistics
from typing import Any, Mapping

from .driver_types import ReplayResult
from .metrics import burst_metrics, pressure_metrics


def scored_metrics(result: ReplayResult) -> dict[str, Any]:
    """Project a replay's metrics onto the family-specific report fields."""

    metrics = result.metrics
    common = {
        "n_requests": metrics["n_requests"],
        "n_commits": metrics["n_commits"],
        "makespan_ms": metrics["makespan_ms"],
    }
    if result.workload.family == "burst":
        common.update(burst_metrics(metrics))
    else:
        common.update(pressure_metrics(metrics))
    common["ttft_ms"] = metrics["ttft_ms"]
    return common


def trial_payload(result: ReplayResult, peak_allocated_mib: float) -> dict[str, Any]:
    """The required per-trial JSON: peak memory plus three fields per request."""

    payload: dict[str, Any] = {"peak_allocated_mib": float(peak_allocated_mib)}
    for spec in result.workload.requests:
        request_id = spec.request_id
        records = result.commits[request_id]
        if len(records) != spec.output_tokens:
            raise ValueError(
                f"{request_id}: {len(records)} commits for budget {spec.output_tokens}"
            )
        payload[request_id] = {
            "token_ids": [record.token_id for record in records],
            "scheduled_arrival_ms": float(result.scheduled_arrival_ms[request_id]),
            "commit_ms": [record.time_ms for record in records],
        }
    return payload


def _median_numeric(values: list[Any]) -> Any:
    numeric = [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    if not numeric or len(numeric) != len(values):
        return None
    return statistics.median(numeric)


def _median_metrics(runs: list[Mapping[str, Any]]) -> dict[str, Any]:
    keys = set(runs[0]["metrics"])
    for run in runs[1:]:
        keys &= set(run["metrics"])
    result: dict[str, Any] = {}
    for key in sorted(keys):
        value = _median_numeric([run["metrics"][key] for run in runs])
        if value is not None:
            result[key] = value
    return result


def _median_engine_diagnostics(runs: list[Mapping[str, Any]]) -> dict[str, Any]:
    engines = [run["diagnostics"]["engine"] for run in runs]
    drivers = [run["diagnostics"]["driver"] for run in runs]
    result: dict[str, Any] = {}
    for key in sorted(set(engines[0])):
        value = _median_numeric([engine.get(key) for engine in engines])
        if value is not None:
            result[key] = value
    for key in sorted(set(drivers[0])):
        value = _median_numeric([driver.get(key) for driver in drivers])
        if value is not None:
            result[f"driver_{key}"] = value
    return result


def _correctness_summary(runs: list[Mapping[str, Any]]) -> dict[str, Any]:
    correctness = [run["correctness"] for run in runs]
    if any(entry.get("all_requests_exact") is None for entry in correctness):
        return {
            "all_requests_exact": None,
            "exact_request_fraction": None,
            "exact_token_fraction": None,
            "mismatches": [],
        }
    mismatches: list[Any] = []
    for entry in correctness:
        mismatches.extend(entry.get("mismatches", []))
    return {
        "all_requests_exact": all(entry["all_requests_exact"] for entry in correctness),
        "exact_request_fraction": min(
            entry["exact_request_fraction"] for entry in correctness
        ),
        "exact_token_fraction": min(entry["exact_token_fraction"] for entry in correctness),
        "mismatches": mismatches,
    }


def summarize_trials(runs: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate raw trials without hiding any of them."""

    if not runs:
        raise ValueError("at least one trial is required")
    return {
        "trials": [run["trial"] for run in runs],
        "metrics": _median_metrics(runs),
        "peak_allocated_mib": statistics.median(
            float(run["trial"]["peak_allocated_mib"]) for run in runs
        ),
        "diagnostics": _median_engine_diagnostics(runs),
        "correctness": _correctness_summary(runs),
    }


def build_document(
    experiment_id: str,
    environment: Mapping[str, Any],
    variants: Mapping[str, Mapping[str, Any]],
    command: str,
    inputs_info: Mapping[str, Any],
    official: bool,
    notes: str,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "official_t4_measurement": bool(official),
        "command": command,
        "environment": dict(environment),
        "config": dict(config or {}),
        "inputs": dict(inputs_info),
        "workloads": {name: dict(variants[name]) for name in variants},
        "notes": notes,
    }
