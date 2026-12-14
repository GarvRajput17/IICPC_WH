from __future__ import annotations

import time
from typing import Any, Callable

import torch
from transformers import DynamicCache

from .greedy import greedy_lowest_token
from .types import RequestState


def _sync_device(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _cache_layers(cache: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def _set_cache_layer(
    cache: Any,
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


class TargetRunner:
    """Target forward path with private single-request and left-padded decode batching."""

    def __init__(
        self,
        model: Any,
        device: str,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.model = model
        self.device = device
        self.clock = clock

    def forward(self, state: RequestState, token_ids: list[int]) -> int:
        if not token_ids:
            raise ValueError("cannot forward an empty token list")

        count = len(token_ids)
        past_len = state.cache_len
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones((1, past_len + count), dtype=torch.long, device=self.device)
        position_ids = torch.arange(
            past_len, past_len + count, dtype=torch.long, device=self.device
        ).unsqueeze(0)

        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=state.past,
                use_cache=True,
            )

        state.past = outputs.past_key_values
        state.cache_len += count

        logits = outputs.logits
        if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] < 1:
            raise RuntimeError(f"unexpected logits shape {tuple(logits.shape)}")
        return greedy_lowest_token(logits[0, -1])

    def forward_decode_batch(
        self, states: list[RequestState]
    ) -> tuple[list[int], dict[str, Any]]:
        """Run one left-padded decode step (q_len=1) across 2..N requests."""
        if len(states) < 2:
            raise ValueError("forward_decode_batch requires at least two requests")

        t_pack_start = self.clock()
        lengths: list[int] = []
        token_inputs: list[list[int]] = []
        position_inputs: list[list[int]] = []
        per_req_layers: list[list[tuple[torch.Tensor, torch.Tensor]]] = []

        for state in states:
            if state.next_token is None:
                raise RuntimeError(f"{state.request_id}: decoder has no next input token")
            if state.past is None or state.cache_len <= 0:
                raise RuntimeError(f"{state.request_id}: decoder has no initialized KV cache")
            lengths.append(state.cache_len)
            token_inputs.append([state.next_token])
            position_inputs.append([state.cache_len])
            per_req_layers.append(_cache_layers(state.past))

        s_min = min(lengths)
        s_max = max(lengths)
        pads = [s_max - length for length in lengths]
        bsz = len(states)
        num_layers = len(per_req_layers[0])

        batched_cache = DynamicCache(config=self.model.config)
        for layer_idx in range(num_layers):
            k_sample, v_sample = per_req_layers[0][layer_idx]
            _, n_kv_heads, _, head_dim = k_sample.shape
            padded_k = torch.zeros(
                (bsz, n_kv_heads, s_max, head_dim),
                dtype=k_sample.dtype,
                device=self.device,
            )
            padded_v = torch.zeros(
                (bsz, n_kv_heads, s_max, head_dim),
                dtype=v_sample.dtype,
                device=self.device,
            )
            for i, pad_len in enumerate(pads):
                k_i, v_i = per_req_layers[i][layer_idx]
                padded_k[i, :, pad_len:s_max, :] = k_i[0]
                padded_v[i, :, pad_len:s_max, :] = v_i[0]
            _set_cache_layer(batched_cache, layer_idx, padded_k, padded_v)

        input_ids = torch.tensor(token_inputs, dtype=torch.long, device=self.device)
        position_ids = torch.tensor(position_inputs, dtype=torch.long, device=self.device)
        attention_mask = torch.ones((bsz, s_max + 1), dtype=torch.long, device=self.device)
        for i, pad_len in enumerate(pads):
            if pad_len > 0:
                attention_mask[i, :pad_len] = 0

        _sync_device(self.device)
        t_fwd_start = self.clock()

        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=batched_cache,
                use_cache=True,
            )

        _sync_device(self.device)
        t_unpack_start = self.clock()

        logits = outputs.logits
        if logits.ndim != 3 or logits.shape[0] != bsz or logits.shape[1] < 1:
            raise RuntimeError(f"unexpected batched logits shape {tuple(logits.shape)}")

        batched_layers = _cache_layers(outputs.past_key_values)
        tokens: list[int] = []
        for i, state in enumerate(states):
            tokens.append(greedy_lowest_token(logits[i, -1]))
            req_layers = per_req_layers[i]
            for layer_idx, (bk, bv) in enumerate(batched_layers):
                rk, rv = req_layers[layer_idx]
                new_k = torch.cat([rk, bk[i : i + 1, :, -1:, :]], dim=-2)
                new_v = torch.cat([rv, bv[i : i + 1, :, -1:, :]], dim=-2)
                _set_cache_layer(state.past, layer_idx, new_k, new_v)
            state.cache_len += 1

        _sync_device(self.device)
        t_end = self.clock()

        return tokens, {
            "pack_ms": (t_fwd_start - t_pack_start) * 1000.0,
            "model_ms": (t_unpack_start - t_fwd_start) * 1000.0,
            "unpack_ms": (t_end - t_unpack_start) * 1000.0,
            "min_cache_len": s_min,
            "max_cache_len": s_max,
        }
