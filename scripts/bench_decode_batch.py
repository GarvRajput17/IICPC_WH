#!/usr/bin/env python3
"""Isolated E01 microbenchmark for exactness-preserving batched decode.

Compares batched decode (B in {1, 2, 4, 8}) against serialized B=1 decode from
bit-identical initial KV caches across equal-length and heterogeneous-length
contexts, measuring honest pack/forward/unpack latency, peak VRAM, cache layout
invariants, token exactness, and logit differences.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer, DynamicCache, Qwen2ForCausalLM

from engine.greedy import greedy_lowest_token
from engine.inputs import load_public_inputs, workloads_from_inputs


@dataclass
class CacheSnapshot:
    request_id: str
    cache_len: int
    first_token: int
    layers: list[tuple[torch.Tensor, torch.Tensor]]


@dataclass
class RequestDecodeState:
    request_id: str
    cache_len: int
    next_token: int
    past: DynamicCache


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _layer_tensors(cache: DynamicCache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def _set_layer_tensors(
    cache: DynamicCache,
    layer_idx: int,
    keys: torch.Tensor,
    values: torch.Tensor,
) -> None:
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        layer.keys = keys
        layer.values = values
        layer.dtype = keys.dtype
        layer.device = keys.device
        layer.is_initialized = True
    else:
        while len(cache.key_cache) <= layer_idx:
            cache.key_cache.append(keys)
            cache.value_cache.append(values)
        cache.key_cache[layer_idx] = keys
        cache.value_cache[layer_idx] = values


def clone_snapshot_to_state(
    snapshot: CacheSnapshot, config: Any
) -> RequestDecodeState:
    cache = DynamicCache(config=config)
    for idx, (k, v) in enumerate(snapshot.layers):
        _set_layer_tensors(cache, idx, k.clone(), v.clone())
    return RequestDecodeState(
        request_id=snapshot.request_id,
        cache_len=snapshot.cache_len,
        next_token=snapshot.first_token,
        past=cache,
    )


def prefill_snapshot(
    model: Any,
    device: str,
    request_id: str,
    prompt_ids: list[int],
    chunk_size: int = 128,
) -> CacheSnapshot:
    past: DynamicCache | None = None
    cache_len = 0
    first_token: int | None = None
    for start in range(0, len(prompt_ids), chunk_size):
        chunk = prompt_ids[start : start + chunk_size]
        count = len(chunk)
        input_ids = torch.tensor([chunk], dtype=torch.long, device=device)
        attention_mask = torch.ones((1, cache_len + count), dtype=torch.long, device=device)
        position_ids = torch.arange(
            cache_len, cache_len + count, dtype=torch.long, device=device
        ).unsqueeze(0)
        with torch.inference_mode():
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past,
                use_cache=True,
            )
        past = out.past_key_values
        cache_len += count
        first_token = greedy_lowest_token(out.logits[0, -1])
    assert past is not None and first_token is not None
    layers = [(k.detach().clone(), v.detach().clone()) for k, v in _layer_tensors(past)]
    return CacheSnapshot(
        request_id=request_id,
        cache_len=cache_len,
        first_token=first_token,
        layers=layers,
    )


def build_regimes(inputs: dict[str, Any]) -> dict[str, list[Any]]:
    workloads = workloads_from_inputs(inputs)
    by_id = {
        spec.request_id: spec
        for wl in workloads.values()
        for spec in wl.requests
    }
    return {
        "equal_128": [by_id[rid] for rid in ("s0", "s1", "s2", "s3", "b0", "b4", "b8", "b11")],
        "equal_768": [by_id[rid] for rid in ("p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7")],
        "hetero": [by_id[rid] for rid in ("b0", "b3", "b1", "p0", "s0", "b6", "b2", "p1")],
    }


def single_step(
    model: Any,
    device: str,
    state: RequestDecodeState,
    return_logits: bool = False,
) -> tuple[int, torch.Tensor | None]:
    input_ids = torch.tensor([[state.next_token]], dtype=torch.long, device=device)
    attention_mask = torch.ones((1, state.cache_len + 1), dtype=torch.long, device=device)
    position_ids = torch.tensor([[state.cache_len]], dtype=torch.long, device=device)
    with torch.inference_mode():
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=state.past,
            use_cache=True,
        )
    state.past = out.past_key_values
    state.cache_len += 1
    logits_row = out.logits[0, -1]
    token = greedy_lowest_token(logits_row)
    state.next_token = token
    return token, (logits_row.detach() if return_logits else None)


def pack_decode_batch(
    states: list[RequestDecodeState],
    config: Any,
    device: str,
) -> tuple[DynamicCache, torch.Tensor, torch.Tensor, torch.Tensor, int, list[int]]:
    lengths = [s.cache_len for s in states]
    s_max = max(lengths)
    pads = [s_max - length for length in lengths]
    heterogeneous = min(lengths) != s_max

    batched_cache = DynamicCache(config=config)
    num_layers = len(_layer_tensors(states[0].past))
    per_req_layers = [_layer_tensors(s.past) for s in states]

    for layer_idx in range(num_layers):
        k_sample, v_sample = per_req_layers[0][layer_idx]
        bsz = len(states)
        _, n_kv_heads, _, head_dim = k_sample.shape
        padded_k = torch.zeros(
            (bsz, n_kv_heads, s_max, head_dim),
            dtype=k_sample.dtype,
            device=device,
        )
        padded_v = torch.zeros(
            (bsz, n_kv_heads, s_max, head_dim),
            dtype=v_sample.dtype,
            device=device,
        )
        for i, pad_len in enumerate(pads):
            k_i, v_i = per_req_layers[i][layer_idx]
            padded_k[i, :, pad_len:s_max, :] = k_i[0]
            padded_v[i, :, pad_len:s_max, :] = v_i[0]
        _set_layer_tensors(batched_cache, layer_idx, padded_k, padded_v)

    input_ids = torch.tensor(
        [[s.next_token] for s in states], dtype=torch.long, device=device
    )
    position_ids = torch.tensor(
        [[s.cache_len] for s in states], dtype=torch.long, device=device
    )
    if heterogeneous:
        attention_mask = torch.ones(
            (len(states), s_max + 1), dtype=torch.long, device=device
        )
        for i, pad_len in enumerate(pads):
            if pad_len > 0:
                attention_mask[i, :pad_len] = 0
    else:
        attention_mask = torch.ones(
            (len(states), s_max + 1), dtype=torch.long, device=device
        )

    return batched_cache, input_ids, attention_mask, position_ids, s_max, pads


def unpack_decode_batch(
    states: list[RequestDecodeState],
    batched_cache: DynamicCache,
    logits: torch.Tensor,
    return_logits: bool = False,
) -> tuple[list[int], torch.Tensor | None]:
    tokens: list[int] = []
    batched_layers = _layer_tensors(batched_cache)
    for i, state in enumerate(states):
        token = greedy_lowest_token(logits[i, -1])
        tokens.append(token)
        state.next_token = token
        state.cache_len += 1
        req_layers = _layer_tensors(state.past)
        for layer_idx, (bk, bv) in enumerate(batched_layers):
            rk, rv = req_layers[layer_idx]
            new_k = torch.cat([rk, bk[i : i + 1, :, -1:, :]], dim=-2)
            new_v = torch.cat([rv, bv[i : i + 1, :, -1:, :]], dim=-2)
            _set_layer_tensors(state.past, layer_idx, new_k, new_v)
    return tokens, (logits[:, -1, :].detach() if return_logits else None)


def verify_left_padded_cache_layout(
    pre_states: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], int]],
    batched_cache: DynamicCache,
    post_states: list[RequestDecodeState],
    s_max: int,
    pads: list[int],
) -> dict[str, Any]:
    """Verify DynamicLayer.update preserves left padding and appends at s_max."""
    assert batched_cache.get_seq_length() == s_max + 1, (
        f"expected batched cache seq_len {s_max + 1}, got {batched_cache.get_seq_length()}"
    )
    batched_layers = _layer_tensors(batched_cache)
    max_pad_nonzero = 0.0
    max_prefix_diff = 0.0
    for layer_idx, (bk, bv) in enumerate(batched_layers):
        assert bk.shape[-2] == s_max + 1 and bv.shape[-2] == s_max + 1
        for i, pad_len in enumerate(pads):
            if pad_len > 0:
                pad_k_max = float(bk[i, :, :pad_len, :].abs().max().item())
                pad_v_max = float(bv[i, :, :pad_len, :].abs().max().item())
                max_pad_nonzero = max(max_pad_nonzero, pad_k_max, pad_v_max)
            old_k, old_v = pre_states[i][0][layer_idx]
            k_diff = float((bk[i, :, pad_len:s_max, :] - old_k[0]).abs().max().item())
            v_diff = float((bv[i, :, pad_len:s_max, :] - old_v[0]).abs().max().item())
            max_prefix_diff = max(max_prefix_diff, k_diff, v_diff)

    for i, state in enumerate(post_states):
        expected_len = pre_states[i][1] + 1
        assert state.cache_len == expected_len
        assert state.past.get_seq_length() == expected_len
        for rk, rv in _layer_tensors(state.past):
            assert rk.shape[-2] == expected_len and rv.shape[-2] == expected_len

    return {
        "layout_ok": max_pad_nonzero == 0.0 and max_prefix_diff == 0.0,
        "max_pad_nonzero": max_pad_nonzero,
        "max_prefix_diff": max_prefix_diff,
    }


def run_serialized_timed(
    model: Any,
    device: str,
    snapshots: list[CacheSnapshot],
    steps: int,
) -> dict[str, Any]:
    states = [clone_snapshot_to_state(snap, model.config) for snap in snapshots]
    tokens: list[list[int]] = [[] for _ in states]
    step_ms_list: list[float] = []

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    _sync(device)
    t_total_start = time.perf_counter()

    for _ in range(steps):
        _sync(device)
        t0 = time.perf_counter()
        for i, state in enumerate(states):
            tok, _ = single_step(model, device, state, return_logits=False)
            tokens[i].append(tok)
        _sync(device)
        step_ms_list.append((time.perf_counter() - t0) * 1000.0)

    _sync(device)
    total_ms = (time.perf_counter() - t_total_start) * 1000.0
    peak_mib = (
        torch.cuda.max_memory_allocated() / (2**20) if device.startswith("cuda") else 0.0
    )
    total_tokens = len(snapshots) * steps
    return {
        "total_ms": total_ms,
        "mean_step_ms": statistics.mean(step_ms_list),
        "median_step_ms": statistics.median(step_ms_list),
        "p95_step_ms": sorted(step_ms_list)[max(0, int(0.95 * len(step_ms_list)) - 1)],
        "agg_tok_per_s": total_tokens / (total_ms / 1000.0),
        "effective_req_step_ms": total_ms / steps,
        "amortized_ms_per_tok": total_ms / total_tokens,
        "peak_allocated_mib": peak_mib,
        "tokens": tokens,
    }


def run_batched_timed(
    model: Any,
    device: str,
    snapshots: list[CacheSnapshot],
    steps: int,
) -> dict[str, Any]:
    # Pass 1: uninterrupted step timing (sync only at step boundary, matching serialized).
    states = [clone_snapshot_to_state(snap, model.config) for snap in snapshots]
    tokens: list[list[int]] = [[] for _ in states]
    uninterrupted_step_ms: list[float] = []

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    _sync(device)
    t_total_start = time.perf_counter()

    for _ in range(steps):
        _sync(device)
        t0 = time.perf_counter()
        batched_cache, input_ids, attention_mask, position_ids, _, _ = pack_decode_batch(
            states, model.config, device
        )
        with torch.inference_mode():
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=batched_cache,
                use_cache=True,
            )
        step_tokens, _ = unpack_decode_batch(
            states, out.past_key_values, out.logits, return_logits=False
        )
        for i, tok in enumerate(step_tokens):
            tokens[i].append(tok)
        _sync(device)
        uninterrupted_step_ms.append((time.perf_counter() - t0) * 1000.0)

    _sync(device)
    total_ms = (time.perf_counter() - t_total_start) * 1000.0
    peak_mib = (
        torch.cuda.max_memory_allocated() / (2**20) if device.startswith("cuda") else 0.0
    )

    # Pass 2: phase breakdown (pack / forward / unpack).
    states_p2 = [clone_snapshot_to_state(snap, model.config) for snap in snapshots]
    pack_ms_list: list[float] = []
    forward_ms_list: list[float] = []
    unpack_ms_list: list[float] = []
    for _ in range(steps):
        _sync(device)
        t0 = time.perf_counter()
        batched_cache, input_ids, attention_mask, position_ids, _, _ = pack_decode_batch(
            states_p2, model.config, device
        )
        _sync(device)
        t1 = time.perf_counter()
        with torch.inference_mode():
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=batched_cache,
                use_cache=True,
            )
        _sync(device)
        t2 = time.perf_counter()
        unpack_decode_batch(
            states_p2, out.past_key_values, out.logits, return_logits=False
        )
        _sync(device)
        t3 = time.perf_counter()
        pack_ms_list.append((t1 - t0) * 1000.0)
        forward_ms_list.append((t2 - t1) * 1000.0)
        unpack_ms_list.append((t3 - t2) * 1000.0)

    total_tokens = len(snapshots) * steps
    return {
        "total_ms": total_ms,
        "mean_step_ms": statistics.mean(uninterrupted_step_ms),
        "median_step_ms": statistics.median(uninterrupted_step_ms),
        "mean_pack_ms": statistics.mean(pack_ms_list),
        "mean_forward_ms": statistics.mean(forward_ms_list),
        "mean_unpack_ms": statistics.mean(unpack_ms_list),
        "agg_tok_per_s": total_tokens / (total_ms / 1000.0),
        "effective_req_step_ms": total_ms / steps,
        "amortized_ms_per_tok": total_ms / total_tokens,
        "peak_allocated_mib": peak_mib,
        "tokens": tokens,
    }


def run_exactness_and_layout_audit(
    model: Any,
    device: str,
    snapshots: list[CacheSnapshot],
    steps: int,
) -> dict[str, Any]:
    ref_states = [clone_snapshot_to_state(snap, model.config) for snap in snapshots]
    batch_states = [clone_snapshot_to_state(snap, model.config) for snap in snapshots]
    bsz = len(snapshots)

    diverged = [False] * bsz
    first_mismatch: dict[str, Any] | None = None
    exact_tokens = 0
    total_tokens = bsz * steps

    max_abs_logit_diff = 0.0
    min_ref_margin = float("inf")
    layout_checks: list[dict[str, Any]] = []
    max_kv_diff_step1 = 0.0
    max_kv_diff_final = 0.0

    for step_idx in range(steps):
        ref_step_tokens: list[int] = []
        ref_step_logits: list[torch.Tensor] = []
        ref_step_margins: list[float] = []
        for i in range(bsz):
            tok, lrow = single_step(model, device, ref_states[i], return_logits=True)
            assert lrow is not None
            ref_step_tokens.append(tok)
            ref_step_logits.append(lrow)
            top2 = torch.topk(lrow.float(), k=2).values
            margin = float((top2[0] - top2[1]).item())
            ref_step_margins.append(margin)
            if not diverged[i]:
                min_ref_margin = min(min_ref_margin, margin)

        pre_layers_snapshot = [
            ([(k.clone(), v.clone()) for k, v in _layer_tensors(s.past)], s.cache_len)
            for s in batch_states
        ] if step_idx in (0, steps - 1) else None

        batched_cache, input_ids, attention_mask, position_ids, s_max, pads = (
            pack_decode_batch(batch_states, model.config, device)
        )
        with torch.inference_mode():
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=batched_cache,
                use_cache=True,
            )
        batch_step_tokens, batch_step_logits = unpack_decode_batch(
            batch_states, out.past_key_values, out.logits, return_logits=True
        )
        assert batch_step_logits is not None

        if pre_layers_snapshot is not None:
            layout_res = verify_left_padded_cache_layout(
                pre_layers_snapshot,
                out.past_key_values,
                batch_states,
                s_max=s_max,
                pads=pads,
            )
            layout_res["step"] = step_idx
            layout_checks.append(layout_res)

        for i in range(bsz):
            if not diverged[i]:
                logit_diff = float(
                    (batch_step_logits[i].float() - ref_step_logits[i].float())
                    .abs()
                    .max()
                    .item()
                )
                max_abs_logit_diff = max(max_abs_logit_diff, logit_diff)
                if batch_step_tokens[i] == ref_step_tokens[i]:
                    exact_tokens += 1
                else:
                    diverged[i] = True
                    if first_mismatch is None:
                        first_mismatch = {
                            "request_idx": i,
                            "request_id": snapshots[i].request_id,
                            "initial_cache_len": snapshots[i].cache_len,
                            "step": step_idx,
                            "ref_token": ref_step_tokens[i],
                            "batch_token": batch_step_tokens[i],
                            "ref_top1_top2_margin": ref_step_margins[i],
                            "step_max_abs_logit_diff": logit_diff,
                        }
            else:
                if batch_step_tokens[i] == ref_step_tokens[i]:
                    exact_tokens += 1

        if step_idx in (0, steps - 1) and not any(diverged):
            step_kv_diff = 0.0
            for i in range(bsz):
                for (rk, rv), (bk, bv) in zip(
                    _layer_tensors(ref_states[i].past),
                    _layer_tensors(batch_states[i].past),
                ):
                    step_kv_diff = max(
                        step_kv_diff,
                        float((rk - bk).abs().max().item()),
                        float((rv - bv).abs().max().item()),
                    )
            if step_idx == 0:
                max_kv_diff_step1 = step_kv_diff
            else:
                max_kv_diff_final = step_kv_diff

    all_exact = first_mismatch is None and exact_tokens == total_tokens
    return {
        "all_exact": all_exact,
        "exact_requests": sum(1 for d in diverged if not d),
        "total_requests": bsz,
        "exact_tokens": exact_tokens,
        "total_tokens": total_tokens,
        "exact_token_fraction": exact_tokens / total_tokens,
        "first_mismatch": first_mismatch,
        "max_abs_logit_diff_pre_divergence": max_abs_logit_diff,
        "min_ref_top1_top2_margin": min_ref_margin if min_ref_margin != float("inf") else None,
        "max_kv_diff_step1": max_kv_diff_step1,
        "max_kv_diff_final": max_kv_diff_final if not any(diverged) else None,
        "layout_checks": layout_checks,
        "all_layout_ok": all(c["layout_ok"] for c in layout_checks),
    }


def classify_decision(exact: bool, speedup: float) -> str:
    if not exact:
        return "Not exact"
    if speedup > 1.05:
        return "Exact and faster"
    return "Exact but not faster"


def probe_mask_behavior(
    model: Any,
    device: str,
    snapshots: dict[str, CacheSnapshot],
    regimes: dict[str, list[Any]],
) -> dict[str, Any]:
    try:
        from transformers.masking_utils import create_causal_mask
    except ImportError as exc:
        return {"error": str(exc)}

    out: dict[str, Any] = {}
    for name in ("equal_128", "hetero"):
        if name not in regimes:
            continue
        snaps = [snapshots[spec.request_id] for spec in regimes[name][:2]]
        states = [clone_snapshot_to_state(s, model.config) for s in snaps]
        batched_cache, input_ids, attention_mask, position_ids, s_max, _ = (
            pack_decode_batch(states, model.config, device)
        )
        embeds = model.model.embed_tokens(input_ids)
        mask = create_causal_mask(
            config=model.config,
            inputs_embeds=embeds,
            attention_mask=attention_mask,
            past_key_values=batched_cache,
            position_ids=position_ids,
        )
        out[name] = {
            "s_max": s_max,
            "causal_mask_is_none": mask is None,
            "causal_mask_shape": list(mask.shape) if mask is not None else None,
            "causal_mask_dtype": str(mask.dtype) if mask is not None else None,
        }
    return out


def run_benchmark(
    model: Any,
    device: str,
    regimes: dict[str, list[Any]],
    batch_sizes: list[int],
    steps: int = 48,
    warmup_steps: int = 4,
) -> dict[str, Any]:
    unique_specs: dict[str, Any] = {}
    for specs in regimes.values():
        for spec in specs:
            unique_specs[spec.request_id] = spec

    snapshots: dict[str, CacheSnapshot] = {}
    for rid, spec in unique_specs.items():
        snapshots[rid] = prefill_snapshot(model, device, rid, spec.prompt_ids, chunk_size=128)

    mask_behavior = probe_mask_behavior(model, device, snapshots, regimes)

    # Warmup both B=1 and batched paths before timing.
    warmup_regime = regimes.get("hetero") or next(iter(regimes.values()))
    for bsz in batch_sizes:
        warm_snaps = [snapshots[spec.request_id] for spec in warmup_regime[:bsz]]
        run_serialized_timed(model, device, warm_snaps, steps=warmup_steps)
        if bsz > 1:
            run_batched_timed(model, device, warm_snaps, steps=warmup_steps)

    results: dict[str, Any] = {}
    for regime_name, specs in regimes.items():
        results[regime_name] = {}
        for bsz in batch_sizes:
            sub_snaps = [snapshots[spec.request_id] for spec in specs[:bsz]]
            lengths = [s.cache_len for s in sub_snaps]
            ref_timed = run_serialized_timed(model, device, sub_snaps, steps=steps)

            if bsz == 1:
                results[regime_name][str(bsz)] = {
                    "batch_size": bsz,
                    "context_lengths": lengths,
                    "serialized": {k: v for k, v in ref_timed.items() if k != "tokens"},
                    "batched": None,
                    "speedup_vs_serialized": 1.0,
                    "exactness": {
                        "all_exact": True,
                        "exact_tokens": steps,
                        "total_tokens": steps,
                    },
                    "decision": "Baseline (B=1)",
                }
                continue

            batch_timed = run_batched_timed(model, device, sub_snaps, steps=steps)
            audit = run_exactness_and_layout_audit(model, device, sub_snaps, steps=steps)

            # Confirm timed batched run produced the exact same tokens as audit.
            timed_matches_audit = batch_timed["tokens"] == ref_timed["tokens"]
            speedup = ref_timed["total_ms"] / batch_timed["total_ms"]
            exact = bool(audit["all_exact"] and timed_matches_audit)
            results[regime_name][str(bsz)] = {
                "batch_size": bsz,
                "context_lengths": lengths,
                "serialized": {k: v for k, v in ref_timed.items() if k != "tokens"},
                "batched": {k: v for k, v in batch_timed.items() if k != "tokens"},
                "speedup_vs_serialized": speedup,
                "forward_only_speedup": ref_timed["mean_step_ms"] / batch_timed["mean_forward_ms"],
                "timed_tokens_equal_ref": timed_matches_audit,
                "exactness": audit,
                "decision": classify_decision(exact, speedup),
            }
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    return {"mask_behavior": mask_behavior, "regimes": results}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--revision", default="8faed761d45a263340a0528343f099c05c9a4323")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument("--regimes", default="equal_128,equal_768,hetero")
    parser.add_argument("--allow-other-gpu", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "e01_decode_microbench.json")
    return parser.parse_args()


def print_summary_table(bench: dict[str, Any]) -> None:
    print("\n=== Mask Behavior Probe ===")
    print(json.dumps(bench["mask_behavior"], indent=2))
    print("\n=== E01 Batched Decode Microbenchmark Summary ===")
    print(
        f"{'regime':10s} {'B':>2s} {'ref_ms':>7s} {'bat_ms':>7s} "
        f"{'pack':>5s} {'fwd':>6s} {'unpk':>5s} {'spd':>6s} "
        f"{'tok/s':>7s} {'vram':>7s} {'exact':>5s} {'ldiff':>8s} {'min_mgn':>7s} decision"
    )
    for regime_name, by_b in bench["regimes"].items():
        for b_key, entry in by_b.items():
            ref = entry["serialized"]
            bat = entry["batched"]
            ex = entry["exactness"]
            if bat is None:
                print(
                    f"{regime_name:10s} {b_key:>2s} {ref['mean_step_ms']:>7.2f} {'-':>7s} "
                    f"{'-':>5s} {'-':>6s} {'-':>5s} {'1.00x':>6s} "
                    f"{ref['agg_tok_per_s']:>7.1f} {ref['peak_allocated_mib']:>7.1f} "
                    f"{'yes':>5s} {'0.0':>8s} {'-':>7s} {entry['decision']}"
                )
            else:
                ldiff = ex["max_abs_logit_diff_pre_divergence"]
                mgn = ex["min_ref_top1_top2_margin"]
                print(
                    f"{regime_name:10s} {b_key:>2s} {ref['mean_step_ms']:>7.2f} {bat['mean_step_ms']:>7.2f} "
                    f"{bat['mean_pack_ms']:>5.2f} {bat['mean_forward_ms']:>6.2f} {bat['mean_unpack_ms']:>5.2f} "
                    f"{entry['speedup_vs_serialized']:>5.2f}x {bat['agg_tok_per_s']:>7.1f} "
                    f"{bat['peak_allocated_mib']:>7.1f} {'yes' if ex['all_exact'] else 'NO':>5s} "
                    f"{ldiff:>8.5f} {(f'{mgn:.4f}' if mgn is not None else '-'):>7s} {entry['decision']}"
                )
                if ex.get("first_mismatch"):
                    print(f"  -> first_mismatch: {json.dumps(ex['first_mismatch'])}")
                print(
                    f"  -> layout_ok={ex['all_layout_ok']} kv_diff_s1={ex['max_kv_diff_step1']:.6f} "
                    f"kv_diff_end={ex['max_kv_diff_final'] if ex['max_kv_diff_final'] is not None else 'diverged'} "
                    f"eff_req_ms={bat['effective_req_step_ms']:.2f} amort_ms={bat['amortized_ms_per_tok']:.2f}"
                )


def main() -> int:
    args = parse_args()
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise SystemExit("Exactly one CUDA GPU is required")
        gpu_name = torch.cuda.get_device_name(0)
        if "T4" not in gpu_name and not args.allow_other_gpu:
            raise SystemExit(f"Expected Tesla T4 GPU, got {gpu_name!r}")

    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    selected_regimes = [x.strip() for x in args.regimes.split(",") if x.strip()]

    inputs = load_public_inputs(args.inputs, model=args.model, revision=args.revision)
    all_regimes = build_regimes(inputs)
    regimes = {name: all_regimes[name] for name in selected_regimes}

    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    _ = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    try:
        model = Qwen2ForCausalLM.from_pretrained(
            args.model, revision=args.revision, dtype=dtype, attn_implementation="sdpa"
        )
    except TypeError:
        model = Qwen2ForCausalLM.from_pretrained(
            args.model, revision=args.revision, dtype=dtype
        )
    model.to(args.device)
    model.eval()
    _sync(args.device)

    import transformers
    env = {
        "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "CPU",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model": args.model,
        "revision": args.revision,
        "dtype": str(next(model.parameters()).dtype),
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "steps": args.steps,
    }
    print(json.dumps(env, indent=2))

    results = run_benchmark(
        model=model,
        device=args.device,
        regimes=regimes,
        batch_sizes=batch_sizes,
        steps=args.steps,
    )
    print_summary_table(results)

    payload = {"environment": env, "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
