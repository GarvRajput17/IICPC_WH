from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

from .greedy import greedy_lowest_token
from .types import RequestSpec


def _forward_cached(
    model: Any,
    device: str,
    token_ids: list[int],
    past: Any,
    cache_len: int,
) -> tuple[Any, int, int]:
    count = len(token_ids)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones((1, cache_len + count), dtype=torch.long, device=device)
    position_ids = torch.arange(
        cache_len, cache_len + count, dtype=torch.long, device=device
    ).unsqueeze(0)
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past,
            use_cache=True,
        )
    token = greedy_lowest_token(outputs.logits[0, -1])
    return outputs.past_key_values, cache_len + count, token


def generate_cached(
    model: Any,
    device: str,
    spec: RequestSpec,
    chunk_size: int = 128,
) -> list[int]:
    """Target-only greedy generation with a private KV cache and 128-token chunks.

    This path shares only the greedy-tie helper with the engine.  It has no
    scheduler, queue, batching or prefix cache, so it is an independent check of
    request lifecycle and token sequencing.
    """

    past = None
    cache_len = 0
    token = None
    for start in range(0, len(spec.prompt_ids), chunk_size):
        chunk = spec.prompt_ids[start : start + chunk_size]
        past, cache_len, token = _forward_cached(model, device, chunk, past, cache_len)

    if token is None:
        raise ValueError(f"{spec.request_id}: empty prompt")
    generated = [token]
    while len(generated) < spec.output_tokens:
        past, cache_len, token = _forward_cached(
            model, device, [generated[-1]], past, cache_len
        )
        generated.append(token)
    return generated


def generate_full(
    model: Any,
    device: str,
    spec: RequestSpec,
) -> list[int]:
    """Target-only greedy generation by recomputing the whole prefix each step.

    This is O(n^2) and is intended for small synthetic tests where maximum
    independence from the engine's cache path is useful.
    """

    sequence = list(spec.prompt_ids)
    generated: list[int] = []
    for _ in range(spec.output_tokens):
        input_ids = torch.tensor([sequence], dtype=torch.long, device=device)
        attention_mask = torch.ones((1, len(sequence)), dtype=torch.long, device=device)
        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        token = greedy_lowest_token(outputs.logits[0, -1])
        generated.append(token)
        sequence.append(token)
    return generated


def generate(
    model: Any,
    device: str,
    spec: RequestSpec,
    mode: Literal["cached", "full"] = "cached",
    chunk_size: int = 128,
) -> list[int]:
    if mode == "cached":
        return generate_cached(model, device, spec, chunk_size=chunk_size)
    if mode == "full":
        return generate_full(model, device, spec)
    raise ValueError(f"unknown oracle mode {mode!r}")


@dataclass
class Mismatch:
    request_id: str
    position: int
    expected: int
    actual: int
    expected_length: int
    actual_length: int


def compare_tokens(
    expected: dict[str, list[int]],
    actual: dict[str, list[int]],
) -> dict[str, Any]:
    """Compare emitted tokens position by position against the oracle."""

    mismatches: list[Mismatch] = []
    exact_requests = 0
    matching_tokens = 0
    total_expected_tokens = 0

    for request_id, oracle_tokens in expected.items():
        emitted = actual.get(request_id, [])
        total_expected_tokens += len(oracle_tokens)
        length_ok = len(emitted) == len(oracle_tokens)
        first_mismatch: int | None = None
        for position in range(min(len(oracle_tokens), len(emitted))):
            if oracle_tokens[position] == emitted[position]:
                matching_tokens += 1
            elif first_mismatch is None:
                first_mismatch = position
                mismatches.append(
                    Mismatch(
                        request_id=request_id,
                        position=position,
                        expected=oracle_tokens[position],
                        actual=emitted[position],
                        expected_length=len(oracle_tokens),
                        actual_length=len(emitted),
                    )
                )
        if length_ok and first_mismatch is None:
            exact_requests += 1
        if not length_ok and first_mismatch is None:
            mismatches.append(
                Mismatch(
                    request_id=request_id,
                    position=min(len(oracle_tokens), len(emitted)),
                    expected=oracle_tokens[-1] if oracle_tokens else -1,
                    actual=emitted[-1] if emitted else -1,
                    expected_length=len(oracle_tokens),
                    actual_length=len(emitted),
                )
            )

    total_requests = len(expected)
    exact_fraction = exact_requests / total_requests if total_requests else 1.0
    token_fraction = matching_tokens / total_expected_tokens if total_expected_tokens else 1.0
    return {
        "all_requests_exact": exact_requests == total_requests,
        "exact_request_fraction": exact_fraction,
        "exact_token_fraction": token_fraction,
        "mismatched_request_count": len(mismatches),
        "mismatches": [
            {
                "request_id": mismatch.request_id,
                "position": mismatch.position,
                "expected": mismatch.expected,
                "actual": mismatch.actual,
                "expected_length": mismatch.expected_length,
                "actual_length": mismatch.actual_length,
            }
            for mismatch in mismatches
        ],
    }
