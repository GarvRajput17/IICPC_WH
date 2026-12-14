#!/usr/bin/env python3
"""Summarize a raw Stage 0 run to expose the next bottleneck.

This is read-only analysis.  It does not change scheduling or tune anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def request_table(raw: dict[str, Any]) -> list[dict[str, Any]]:
    trial = raw["trial"]
    engine_requests = raw.get("diagnostics", {}).get("engine", {}).get("requests", {})
    rows: list[dict[str, Any]] = []
    for request_id, record in trial.items():
        if request_id == "peak_allocated_mib":
            continue
        commits = record["commit_ms"]
        gaps = [b - a for a, b in zip(commits, commits[1:])]
        diag = engine_requests.get(request_id, {})
        rows.append(
            {
                "request_id": request_id,
                "prompt_tokens": diag.get("prompt_tokens"),
                "output_tokens": diag.get("output_tokens", len(commits)),
                "scheduled_ms": record["scheduled_arrival_ms"],
                "first_commit_ms": commits[0],
                "ttft_ms": commits[0] - record["scheduled_arrival_ms"],
                "queue_wait_ms": diag.get("queue_wait_ms"),
                "prefill_forwards": diag.get("prefill_forward_count"),
                "decode_forwards": diag.get("decode_forward_count"),
                "prefill_chunks": diag.get("prefill_chunks"),
                "max_gap_ms": max(gaps) if gaps else 0.0,
            }
        )
    return rows


def print_header(raw: dict[str, Any], path: Path) -> None:
    engine = raw.get("diagnostics", {}).get("engine", {})
    driver = raw.get("diagnostics", {}).get("driver", {})
    correctness = raw.get("correctness") or {}
    print("=" * 100)
    print(f"{path}")
    print(
        f"variant={raw.get('variant')} workload={raw.get('workload')} "
        f"run={raw.get('run_index')} exact={correctness.get('all_requests_exact')}"
    )
    print(
        "engine: "
        f"steps={engine.get('step_count')} "
        f"empty_steps={engine.get('empty_arrival_step_count')} "
        f"prefill_fwd={engine.get('prefill_forward_count')} "
        f"decode_fwd={engine.get('decode_forward_count')} "
        f"max_active={engine.get('max_active_seen')} "
        f"max_queue={engine.get('max_queue_length')} "
        f"chunk_hist={engine.get('prefill_chunk_size_histogram')} "
        f"decode_hist={engine.get('decode_batch_size_histogram')}"
    )
    if engine.get("decode_pack_ms_total") is not None:
        print(
            "decode_breakdown: "
            f"mode={engine.get('kv_pack_mode')} "
            f"pack={engine.get('decode_pack_ms_total', 0.0):.2f} ms "
            f"model={engine.get('decode_model_ms_total', 0.0):.2f} ms "
            f"unpack={engine.get('decode_unpack_ms_total', 0.0):.2f} ms "
            f"kv_allocs={engine.get('kv_total_allocations')} "
            f"(pack={engine.get('kv_pack_allocations')}, unpack={engine.get('kv_unpack_allocations')})"
        )
    forward_ms = engine.get("forward_ms_total")
    host_ms = engine.get("host_ms_total")
    if forward_ms is not None and host_ms is not None:
        print(
            f"time: forward={forward_ms:.2f} ms host={host_ms:.2f} ms "
            f"driver_wall={driver.get('wall_ms', 0.0):.2f} ms "
            f"trigger={driver.get('trigger_ms')}"
        )
    print(f"metrics: {json.dumps(raw.get('scored_metrics', raw.get('metrics')), sort_keys=True)}")


def print_forward_split(raw: dict[str, Any]) -> None:
    engine = raw.get("diagnostics", {}).get("engine", {})
    prefill = engine.get("prefill_ms_total")
    decode = engine.get("decode_ms_total")
    if prefill is None or decode is None:
        return
    total = max(1e-9, prefill + decode)
    print(
        f"forward split: prefill={prefill:.2f} ms ({100.0 * prefill / total:.1f}%) "
        f"decode={decode:.2f} ms ({100.0 * decode / total:.1f}%)"
    )


def print_requests(raw: dict[str, Any], top: int) -> None:
    rows = sorted(request_table(raw), key=lambda row: row["ttft_ms"], reverse=True)
    print("\nrequests by TTFT (descending):")
    print(
        f"{'request':12s} {'prompt':>6s} {'out':>4s} {'sched':>9s} "
        f"{'ttft':>9s} {'wait':>9s} {'pref':>5s} {'dec':>4s} {'max_gap':>9s} chunks"
    )
    for row in rows[: max(1, top)]:
        print(
            f"{row['request_id']:12s} "
            f"{str(row['prompt_tokens']):>6s} {row['output_tokens']:>4d} "
            f"{row['scheduled_ms']:>9.1f} {row['ttft_ms']:>9.2f} "
            f"{(row['queue_wait_ms'] or 0.0):>9.2f} "
            f"{str(row['prefill_forwards']):>5s} {str(row['decode_forwards']):>4s} "
            f"{row['max_gap_ms']:>9.2f} {row['prefill_chunks']}"
        )


def forward_actions_by_step(raw: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    engine = raw.get("diagnostics", {}).get("engine", {})
    grouped: dict[int, list[dict[str, Any]]] = {}
    for action in engine.get("forward_trace") or []:
        grouped.setdefault(int(action["step"]), []).append(action)
    return grouped


def step_forward_summary(actions: list[dict[str, Any]]) -> str:
    if not actions:
        return "forwards=none"
    prefills = [action for action in actions if action["phase"] == "prefill"]
    decodes = [action for action in actions if action["phase"] == "decode"]
    prefill_ms = sum(float(action["elapsed_ms"]) for action in prefills)
    decode_ms = sum(float(action["elapsed_ms"]) for action in decodes)
    if prefills:
        prefill_desc = ", ".join(
            f"{action['request_id']}[{action['chunk_size']}]"
            for action in prefills
        )
    else:
        prefill_desc = "-"
    return (
        f"prefill={prefill_ms:.2f} ms {prefill_desc}; "
        f"decode={len(decodes)} fwd {decode_ms:.2f} ms"
    )


def print_long_steps(raw: dict[str, Any], top: int) -> None:
    steps = raw.get("step_trace") or []
    if not steps:
        return
    ranked = sorted(
        steps,
        key=lambda step: step["end_ms"] - step["start_ms"],
        reverse=True,
    )
    actions_by_step = forward_actions_by_step(raw)
    print("\nlongest steps:")
    print(
        f"{'step':>6s} {'start':>9s} {'end':>9s} {'dur':>9s} "
        f"{'arr':>4s} {'ncommit':>7s} arrivals / committed"
    )
    for step in ranked[: max(1, top)]:
        arrivals = ",".join(step["arrivals"]) if step["arrivals"] else "-"
        committed = ",".join(step.get("commits", [])) if step.get("commits") else "-"
        print(
            f"{step['step']:>6d} {step['start_ms']:>9.2f} {step['end_ms']:>9.2f} "
            f"{step['end_ms'] - step['start_ms']:>9.2f} "
            f"{step['arrival_count']:>4d} {step['commit_count']:>7d} "
            f"{arrivals} / {committed}"
        )
        print(f"       {step_forward_summary(actions_by_step.get(step['step'], []))}")


def print_pressure_gaps(raw: dict[str, Any]) -> None:
    metrics = raw.get("metrics") or {}
    steady = metrics.get("steady_worst_gap_ms") or {}
    if not steady:
        return
    print("\nsteady-stream worst gaps:")
    trial = raw["trial"]
    steps = raw.get("step_trace") or []
    actions_by_step = forward_actions_by_step(raw)
    for request_id, worst in sorted(steady.items()):
        commits = trial[request_id]["commit_ms"]
        best_index = 0
        best_gap = -1.0
        for index in range(1, len(commits)):
            gap = commits[index] - commits[index - 1]
            if gap > best_gap:
                best_gap = gap
                best_index = index
        start = commits[best_index - 1]
        end = commits[best_index]
        overlapping = [
            step
            for step in steps
            if step["start_ms"] <= end and step["end_ms"] >= start
        ]
        print(f"  {request_id}: worst={worst:.2f} ms from {start:.2f} to {end:.2f} ms")
        for step in overlapping:
            committed = ",".join(step.get("commits", [])) if step.get("commits") else "-"
            print(
                f"    step {step['step']}: {step['start_ms']:.2f}-{step['end_ms']:.2f} ms "
                f"({step['end_ms'] - step['start_ms']:.2f} ms) "
                f"arr={step['arrivals'] or '-'} committed={committed}"
            )
            print(
                f"      {step_forward_summary(actions_by_step.get(step['step'], []))}"
            )


def print_prefill_interference(raw: dict[str, Any]) -> None:
    engine = raw.get("diagnostics", {}).get("engine", {})
    sched = engine.get("scheduler_step_trace") or []
    if not sched:
        return
    with_prefill = [s for s in sched if s.get("prefill_tokens", 0) > 0]
    without_prefill = [s for s in sched if s.get("prefill_tokens", 0) == 0]
    avg_chunk = engine.get("avg_prefill_chunk_size")
    max_chunk = engine.get("max_prefill_chunk_size")
    print("\nprefill/decode step summary:")
    print(
        f"  prefill_chunks={len(with_prefill)}/{len(sched)} steps "
        f"avg_chunk={avg_chunk:.2f} max_chunk={max_chunk}"
    )
    if with_prefill:
        mean_with = sum(s["step_wall_ms"] for s in with_prefill) / len(with_prefill)
        mean_pre = sum(s["prefill_ms"] for s in with_prefill) / len(with_prefill)
        mean_dec = sum(s["decode_ms"] for s in with_prefill) / len(with_prefill)
        print(
            f"  steps WITH prefill:    mean_wall={mean_with:.2f} ms "
            f"(prefill={mean_pre:.2f} ms, decode={mean_dec:.2f} ms)"
        )
    if without_prefill:
        mean_no = sum(s["step_wall_ms"] for s in without_prefill) / len(without_prefill)
        print(f"  steps WITHOUT prefill: mean_wall={mean_no:.2f} ms")

    metrics = raw.get("metrics") or {}
    steady = metrics.get("steady_worst_gap_ms") or {}
    if not steady:
        return
    trial = raw["trial"]
    steps = raw.get("step_trace") or []
    sched_by_step = {s["step"]: s for s in sched}
    print("  steady worst-gap prefill correlation:")
    for request_id, worst in sorted(steady.items()):
        commits = trial[request_id]["commit_ms"]
        best_idx = max(range(1, len(commits)), key=lambda idx: commits[idx] - commits[idx - 1])
        start, end = commits[best_idx - 1], commits[best_idx]
        overlapping = [
            s for s in steps if s["start_ms"] <= end and s["end_ms"] >= start
        ]
        prefill_tok = sum(sched_by_step.get(s["step"], {}).get("prefill_tokens", 0) for s in overlapping)
        prefill_ms = sum(sched_by_step.get(s["step"], {}).get("prefill_ms", 0.0) for s in overlapping)
        decode_ms = sum(sched_by_step.get(s["step"], {}).get("decode_ms", 0.0) for s in overlapping)
        dec_counts = [sched_by_step.get(s["step"], {}).get("active_decode_count", 0) for s in overlapping]
        batches = [sched_by_step.get(s["step"], {}).get("decode_batch_count", 0) for s in overlapping]
        print(
            f"    {request_id}: worst={worst:.2f} ms | overlap_prefill={prefill_tok} tok "
            f"({prefill_ms:.2f} ms) | decode={decode_ms:.2f} ms | "
            f"active_dec={dec_counts} dec_batches={batches}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="raw *_runN.json files")
    parser.add_argument("--top", type=int, default=12, help="rows/steps to print")
    args = parser.parse_args()
    for path in args.paths:
        if not path.is_file():
            print(f"missing file: {path}", file=sys.stderr)
            return 2
        raw = load(path)
        print_header(raw, path)
        print_forward_split(raw)
        print_requests(raw, args.top)
        print_long_steps(raw, args.top)
        print_pressure_gaps(raw)
        print_prefill_interference(raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
