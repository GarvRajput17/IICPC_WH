#!/usr/bin/env python3
"""Stage 0 practice replay: target-only baseline, oracle check and raw results."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from engine.baseline import BaselineEngine, EngineConfig
from engine.driver import Driver, DriverConfig
from engine.inputs import load_public_inputs, sha256_file, workloads_from_inputs
from engine.oracle import compare_tokens, generate
from engine.report import (
    build_document,
    scored_metrics,
    summarize_trials,
    trial_payload,
)
from engine.types import Workload
from submission import make_engine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default="baseline", help="comma-separated: baseline,optimized,ablation")
    parser.add_argument("--workloads", default="burst,pressure", help="comma-separated workload names")
    parser.add_argument("--trials", type=int, default=3, help="measured trials per variant/workload")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "stage0_baseline.json")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "results" / "raw")
    parser.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--revision", default="8faed761d45a263340a0528343f099c05c9a4323")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["auto", "float16", "float32"], default="auto")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--max-active", type=int, default=8)
    parser.add_argument(
        "--kv-pack-mode",
        choices=["e01", "reusable_pack", "e02"],
        default=None,
        help="KV pack/unpack path for optimized variant (default: e02)",
    )
    parser.add_argument(
        "--active-decode-prefill-chunk",
        type=int,
        default=None,
        help="Cap prefill chunk size when active decoders >= --min-decode-for-bound",
    )
    parser.add_argument(
        "--min-decode-for-bound",
        type=int,
        default=1,
        help="Minimum active decoders before bounded prefill policy applies",
    )
    parser.add_argument(
        "--max-consecutive-prefill",
        type=int,
        default=None,
        help="Yield one step without prefill after N consecutive prefill steps while decoding",
    )
    parser.add_argument("--deadline-ms", type=float, default=90_000.0)
    parser.add_argument("--oracle-mode", choices=["cached", "full"], default="cached")
    parser.add_argument("--experiment-id", default="E00-stage0-baseline")
    parser.add_argument("--allow-other-gpu", action="store_true")
    parser.add_argument("--allow-non-fp16", action="store_true")
    parser.add_argument("--skip-oracle", action="store_true")
    parser.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--notes", default="Stage 0: supplied target-only baseline and correctness gate.")
    return parser.parse_args()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def dtype_for(args: argparse.Namespace) -> torch.dtype:
    if args.dtype == "float16":
        return torch.float16
    if args.dtype == "float32":
        return torch.float32
    return torch.float16 if args.device.startswith("cuda") else torch.float32


def load_model(args: argparse.Namespace) -> tuple[Any, Any]:
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    dtype = dtype_for(args)
    print(f"loading tokenizer {args.model}@{args.revision}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    print(f"loading model in {dtype}")
    kwargs: dict[str, Any] = {"revision": args.revision, "dtype": dtype}
    try:
        model = Qwen2ForCausalLM.from_pretrained(
            args.model, attn_implementation="sdpa", **kwargs
        )
    except TypeError:
        model = Qwen2ForCausalLM.from_pretrained(args.model, **kwargs)
    model.to(args.device)
    model.eval()
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    actual_dtype = next(model.parameters()).dtype
    if args.device.startswith("cuda") and actual_dtype != torch.float16 and not args.allow_non_fp16:
        raise RuntimeError(f"official runs require FP16, model loaded as {actual_dtype}")
    return model, tokenizer


def make_warmup_workload() -> Workload:
    rows = [
        {
            "request_id": "warmup-a",
            "arrival_ms": 0,
            "prompt_ids": [17] * 32,
            "output_tokens": 3,
        },
        {
            "request_id": "warmup-b",
            "arrival_ms": 0,
            "prompt_ids": [21] * 160,
            "output_tokens": 3,
        },
    ]
    return Workload.from_rows("warmup", "burst", rows)


def create_engine(
    context: Any,
    variant: str,
    chunk_size: int,
    max_active: int,
    kv_pack_mode: str | None = None,
    active_decode_prefill_chunk: int | None = None,
    min_decode_for_bound: int = 1,
    max_consecutive_prefill: int | None = None,
) -> Any:
    is_opt = variant == "optimized"
    config = EngineConfig(
        prefill_chunk_size=chunk_size if (is_opt or variant == "baseline") else 128,
        max_active=max_active,
        kv_pack_mode=kv_pack_mode if is_opt else None,  # type: ignore[arg-type]
        active_decode_prefill_chunk_size=active_decode_prefill_chunk if is_opt else None,
        min_decode_for_prefill_bound=min_decode_for_bound if is_opt else 1,
        max_consecutive_prefill_steps=max_consecutive_prefill if is_opt else None,
    )
    if variant == "baseline":
        return BaselineEngine(context, variant="baseline", config=config)
    return make_engine(context, variant, config=config)


def run_warmup(
    context: Any,
    variant: str,
    chunk_size: int,
    max_active: int,
    deadline_ms: float,
    kv_pack_mode: str | None = None,
    active_decode_prefill_chunk: int | None = None,
    min_decode_for_bound: int = 1,
    max_consecutive_prefill: int | None = None,
) -> None:
    engine = create_engine(
        context,
        variant,
        chunk_size,
        max_active,
        kv_pack_mode=kv_pack_mode,
        active_decode_prefill_chunk=active_decode_prefill_chunk,
        min_decode_for_bound=min_decode_for_bound,
        max_consecutive_prefill=max_consecutive_prefill,
    )
    Driver(
        engine,
        make_warmup_workload(),
        config=DriverConfig(deadline_ms=deadline_ms),
    ).run()


def oracle_tokens(
    model: Any,
    device: str,
    inputs: dict[str, Any],
    workload_name: str,
    mode: str,
    chunk_size: int,
) -> dict[str, list[int]]:
    workload = workloads_from_inputs(inputs)[workload_name]
    expected: dict[str, list[int]] = {}
    for spec in workload.requests:
        expected[spec.request_id] = generate(
            model, device, spec, mode=mode, chunk_size=chunk_size
        )
        print(f"  oracle {workload_name}/{spec.request_id}: {len(expected[spec.request_id])} tokens")
    return expected


def environment_info(args: argparse.Namespace, model: Any) -> dict[str, Any]:
    import transformers

    gpu = "CPU"
    cuda_version = None
    if args.device.startswith("cuda"):
        gpu = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda
    return {
        "gpu": gpu,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target_model": args.model,
        "target_revision": args.revision,
        "precision": str(next(model.parameters()).dtype),
        "attention_implementation": getattr(model.config, "_attn_implementation", None),
        "cuda": cuda_version,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git_commit(),
    }


def raw_path_for(
    args: argparse.Namespace, variant: str, workload_name: str, trial_index: int
) -> Path:
    return (
        args.raw_dir
        / args.experiment_id
        / variant
        / f"{workload_name}_run{trial_index}.json"
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.trials < 1:
        raise SystemExit("--trials must be positive")
    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    workload_names = [item.strip() for item in args.workloads.split(",") if item.strip()]
    for variant in variants:
        if variant not in {"baseline", "optimized", "ablation"}:
            raise SystemExit(f"unknown variant {variant!r}")
    for workload_name in workload_names:
        if workload_name not in {"burst", "pressure"}:
            raise SystemExit(f"unknown workload {workload_name!r}")

    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available")
        if torch.cuda.device_count() != 1:
            raise SystemExit("exactly one assigned GPU is required")
        gpu_name = torch.cuda.get_device_name(0)
        if "T4" not in gpu_name and not args.allow_other_gpu:
            raise SystemExit(
                f"official practice runs require a T4, got {gpu_name!r}; "
                "pass --allow-other-gpu only for debugging"
            )

    inputs = load_public_inputs(
        args.inputs, model=args.model, revision=args.revision
    )
    model, tokenizer = load_model(args)
    context = SimpleNamespace(
        target=model,
        device=args.device,
        eos_id=int(tokenizer.eos_token_id),
        max_active=args.max_active,
    )
    environment = environment_info(args, model)
    print(json.dumps(environment, indent=2))

    # Keep every timed trial in memory.  The oracle is intentionally computed
    # after all measured trials so its GPU work cannot heat or throttle the GPU
    # during a scored replay.
    runs_by_workload: dict[str, dict[str, list[dict[str, Any]]]] = {
        workload_name: {variant: [] for variant in variants}
        for workload_name in workload_names
    }

    for variant in variants:
        for workload_name in workload_names:
            for trial_index in range(1, args.trials + 1):
                if args.warmup:
                    run_warmup(
                        context,
                        variant,
                        args.chunk_size,
                        args.max_active,
                        args.deadline_ms,
                        kv_pack_mode=args.kv_pack_mode,
                        active_decode_prefill_chunk=args.active_decode_prefill_chunk,
                        min_decode_for_bound=args.min_decode_for_bound,
                        max_consecutive_prefill=args.max_consecutive_prefill,
                    )
                gc.collect()
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    alloc_before = int(
                        torch.cuda.memory_stats().get("allocation.all.allocated", 0)
                    )
                else:
                    alloc_before = 0

                # Rebuild the workload each trial: pressure scheduling mutates
                # held-back requests when the trigger fires.
                workload = workloads_from_inputs(inputs)[workload_name]
                engine = create_engine(
                    context,
                    variant,
                    args.chunk_size,
                    args.max_active,
                    kv_pack_mode=args.kv_pack_mode,
                    active_decode_prefill_chunk=args.active_decode_prefill_chunk,
                    min_decode_for_bound=args.min_decode_for_bound,
                    max_consecutive_prefill=args.max_consecutive_prefill,
                )
                result = Driver(
                    engine,
                    workload,
                    config=DriverConfig(deadline_ms=args.deadline_ms),
                ).run()

                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                    peak_mib = torch.cuda.max_memory_allocated() / 2**20
                    alloc_after = int(
                        torch.cuda.memory_stats().get("allocation.all.allocated", 0)
                    )
                    result.diagnostics["engine"]["cuda_allocations"] = max(
                        0, alloc_after - alloc_before
                    )
                else:
                    peak_mib = 0.0

                payload = trial_payload(result, peak_mib)
                metrics = scored_metrics(result)
                raw_path = raw_path_for(args, variant, workload_name, trial_index)
                raw_run = {
                    "experiment_id": args.experiment_id,
                    "variant": variant,
                    "workload": workload_name,
                    "run_index": trial_index,
                    "trial": payload,
                    "metrics": result.metrics,
                    "scored_metrics": metrics,
                    "diagnostics": result.diagnostics,
                    "correctness": None,
                    "step_trace": result.step_trace,
                    "config": {
                        "prefill_chunk_size": args.chunk_size,
                        "max_active": args.max_active,
                        "kv_pack_mode": args.kv_pack_mode,
                        "active_decode_prefill_chunk": args.active_decode_prefill_chunk,
                        "min_decode_for_bound": args.min_decode_for_bound,
                        "max_consecutive_prefill": args.max_consecutive_prefill,
                        "oracle_mode": args.oracle_mode,
                        "deadline_ms": args.deadline_ms,
                    },
                }
                write_json(raw_path, raw_run)
                runs_by_workload[workload_name][variant].append(
                    {
                        "result": result,
                        "trial": payload,
                        "metrics": metrics,
                        "diagnostics": result.diagnostics,
                        "correctness": None,
                        "raw_path": raw_path,
                        "raw_run": raw_run,
                    }
                )

                primary = (
                    metrics.get("burst_p95_ttft_ms")
                    if workload_name == "burst"
                    else metrics.get("pressure_p95_worst_gap_ms")
                )
                print(
                    f"{variant:9s} {workload_name:8s} run {trial_index} "
                    f"primary={primary if primary is None else round(primary, 2)} ms "
                    f"makespan={round(metrics['makespan_ms'], 2)} ms "
                    f"peak={round(peak_mib, 1)} MiB"
                )

    expected_by_workload: dict[str, dict[str, list[int]]] = {}
    if args.skip_oracle:
        placeholder = {
            "all_requests_exact": None,
            "exact_request_fraction": None,
            "exact_token_fraction": None,
            "mismatched_request_count": None,
            "mismatches": [],
        }
        for workload_runs in runs_by_workload.values():
            for entries in workload_runs.values():
                for entry in entries:
                    entry["correctness"] = placeholder
                    entry["raw_run"]["correctness"] = placeholder
                    write_json(entry["raw_path"], entry["raw_run"])
        print("oracle skipped: exactness gate was not evaluated")
    else:
        for workload_name in workload_names:
            print(f"computing independent oracle for {workload_name} (outside timing)")
            expected_by_workload[workload_name] = oracle_tokens(
                model,
                args.device,
                inputs,
                workload_name,
                args.oracle_mode,
                args.chunk_size,
            )
            oracle_path = (
                args.raw_dir / args.experiment_id / f"oracle_{workload_name}.json"
            )
            write_json(
                oracle_path,
                {
                    "workload": workload_name,
                    "mode": args.oracle_mode,
                    "chunk_size": args.chunk_size,
                    "tokens": expected_by_workload[workload_name],
                },
            )
            for variant in variants:
                for entry in runs_by_workload[workload_name][variant]:
                    correctness = compare_tokens(
                        expected_by_workload[workload_name],
                        entry["result"].token_ids(),
                    )
                    entry["correctness"] = correctness
                    entry["raw_run"]["correctness"] = correctness
                    write_json(entry["raw_path"], entry["raw_run"])
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

    variants_doc: dict[str, dict[str, Any]] = {name: {} for name in workload_names}
    any_inexact = False
    for workload_name in workload_names:
        for variant in variants:
            entries = runs_by_workload[workload_name][variant]
            runs = [
                {
                    "trial": entry["trial"],
                    "metrics": entry["metrics"],
                    "diagnostics": entry["diagnostics"],
                    "correctness": entry["correctness"],
                }
                for entry in entries
            ]
            summary = summarize_trials(runs)
            summary["raw_runs"] = [str(entry["raw_path"]) for entry in entries]
            variants_doc[workload_name][variant] = summary
            if summary["correctness"]["all_requests_exact"] is False:
                any_inexact = True
            print(
                f"{variant:9s} {workload_name:8s} median "
                f"exact={summary['correctness']['all_requests_exact']} "
                f"metrics={json.dumps(summary['metrics'], sort_keys=True)}"
            )

    inputs_info = {
        "path": str(args.inputs),
        "sha256": sha256_file(args.inputs),
        "request_counts": {
            name: len(workloads_from_inputs(inputs)[name].requests)
            for name in workload_names
        },
    }
    official = bool(
        args.device.startswith("cuda")
        and "T4" in environment.get("gpu", "")
        and environment.get("precision") == "torch.float16"
        and args.trials == 3
        and not args.skip_oracle
    )
    document = build_document(
        experiment_id=args.experiment_id,
        environment=environment,
        variants=variants_doc,
        command="python " + " ".join(shlex.quote(part) for part in sys.argv),
        inputs_info=inputs_info,
        official=official,
        notes=args.notes,
        config={
            "prefill_chunk_size": args.chunk_size,
            "max_active": args.max_active,
            "kv_pack_mode": args.kv_pack_mode,
            "active_decode_prefill_chunk": args.active_decode_prefill_chunk,
            "min_decode_for_bound": args.min_decode_for_bound,
            "max_consecutive_prefill": args.max_consecutive_prefill,
            "oracle_mode": args.oracle_mode,
            "deadline_ms": args.deadline_ms,
            "trials": args.trials,
            "variants": variants,
            "workloads": workload_names,
        },
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")

    if args.skip_oracle:
        return 0
    if any_inexact:
        print("EXACTNESS GATE FAILED: see mismatches in raw runs", file=sys.stderr)
        return 1
    print("exactness gate passed for all measured runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
