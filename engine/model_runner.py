from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch
from transformers import DynamicCache

from .greedy import greedy_lowest_token, greedy_lowest_token_batch
from .types import RequestState

KvPackMode = Literal["e01", "reusable_pack", "e02"]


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


def _release_cache(cache: Any) -> None:
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            layer.keys = torch.empty(0, dtype=layer.dtype, device=layer.device)
            layer.values = torch.empty(0, dtype=layer.dtype, device=layer.device)
            layer.is_initialized = False
    else:
        cache.key_cache.clear()
        cache.value_cache.clear()


@dataclass
class _DecodeWorkspace:
    cap_batch: int
    cap_len: int
    dtype: torch.dtype
    k_bufs: list[torch.Tensor]
    v_bufs: list[torch.Tensor]
    mask_buf: torch.Tensor
    batched_cache: DynamicCache


class TargetRunner:
    """Target forward path with private single-request and left-padded decode batching."""

    def __init__(
        self,
        model: Any,
        device: str,
        clock: Callable[[], float] = time.perf_counter,
        kv_pack_mode: KvPackMode = "e02",
    ):
        self.model = model
        self.device = device
        self.clock = clock
        self.kv_pack_mode: KvPackMode = kv_pack_mode
        self._workspace: _DecodeWorkspace | None = None
        self.kv_pack_allocations = 0
        self.kv_unpack_allocations = 0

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

    def _ensure_workspace(
        self,
        bsz: int,
        s_max: int,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> _DecodeWorkspace:
        ws = self._workspace
        if (
            ws is not None
            and ws.cap_batch >= bsz
            and ws.cap_len >= s_max
            and ws.dtype == dtype
            and len(ws.k_bufs) == num_layers
        ):
            return ws

        new_batch = max(bsz, ws.cap_batch if ws is not None else 4)
        new_len = max(256, ((s_max + 63) // 64) * 64, ws.cap_len if ws is not None else 0)
        k_bufs = [
            torch.empty(
                (new_batch, n_kv_heads, new_len, head_dim),
                dtype=dtype,
                device=self.device,
            )
            for _ in range(num_layers)
        ]
        v_bufs = [
            torch.empty(
                (new_batch, n_kv_heads, new_len, head_dim),
                dtype=dtype,
                device=self.device,
            )
            for _ in range(num_layers)
        ]
        mask_buf = torch.ones((new_batch, new_len + 1), dtype=torch.long, device=self.device)
        batched_cache = DynamicCache(config=self.model.config)
        self.kv_pack_allocations += 2 * num_layers + 2
        self._workspace = _DecodeWorkspace(
            cap_batch=new_batch,
            cap_len=new_len,
            dtype=dtype,
            k_bufs=k_bufs,
            v_bufs=v_bufs,
            mask_buf=mask_buf,
            batched_cache=batched_cache,
        )
        return self._workspace

    def _ensure_request_kv_buf(
        self,
        state: RequestState,
        req_layers: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], int]:
        num_layers = len(req_layers)
        cur_len = state.cache_len
        need_cap = cur_len + 1
        buf = state.kv_buf
        if buf is not None:
            req_k_bufs, req_v_bufs, cap_len = buf
            if cap_len >= need_cap:
                if req_layers[0][0].data_ptr() != req_k_bufs[0].data_ptr():
                    dst = []
                    src = []
                    for layer_idx, (rk, rv) in enumerate(req_layers):
                        dst.append(req_k_bufs[layer_idx][:, :, :cur_len, :])
                        src.append(rk)
                        dst.append(req_v_bufs[layer_idx][:, :, :cur_len, :])
                        src.append(rv)
                    torch._foreach_copy_(dst, src)
                    for layer_idx in range(num_layers):
                        _set_cache_layer(
                            state.past,
                            layer_idx,
                            req_k_bufs[layer_idx][:, :, :cur_len, :],
                            req_v_bufs[layer_idx][:, :, :cur_len, :],
                        )
                return req_k_bufs, req_v_bufs, cap_len

        new_cap = cur_len + 64
        k0, v0 = req_layers[0]
        _, n_kv_heads, _, head_dim = k0.shape
        req_k_bufs = [
            torch.empty((1, n_kv_heads, new_cap, head_dim), dtype=k0.dtype, device=self.device)
            for _ in range(num_layers)
        ]
        req_v_bufs = [
            torch.empty((1, n_kv_heads, new_cap, head_dim), dtype=v0.dtype, device=self.device)
            for _ in range(num_layers)
        ]
        dst = []
        src = []
        for layer_idx, (rk, rv) in enumerate(req_layers):
            dst.append(req_k_bufs[layer_idx][:, :, :cur_len, :])
            src.append(rk)
            dst.append(req_v_bufs[layer_idx][:, :, :cur_len, :])
            src.append(rv)
        torch._foreach_copy_(dst, src)
        for layer_idx in range(num_layers):
            _set_cache_layer(
                state.past,
                layer_idx,
                req_k_bufs[layer_idx][:, :, :cur_len, :],
                req_v_bufs[layer_idx][:, :, :cur_len, :],
            )
        state.kv_buf = (req_k_bufs, req_v_bufs, new_cap)
        self.kv_unpack_allocations += 2 * num_layers
        return req_k_bufs, req_v_bufs, new_cap

    def _pack_e01(
        self,
        per_req_layers: list[list[tuple[torch.Tensor, torch.Tensor]]],
        pads: list[int],
        s_max: int,
        bsz: int,
        token_inputs: list[list[int]],
        position_inputs: list[list[int]],
    ) -> tuple[DynamicCache, torch.Tensor, torch.Tensor, torch.Tensor]:
        num_layers = len(per_req_layers[0])
        batched_cache = DynamicCache(config=self.model.config)
        self.kv_pack_allocations += 1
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
            self.kv_pack_allocations += 2
            for i, pad_len in enumerate(pads):
                k_i, v_i = per_req_layers[i][layer_idx]
                padded_k[i, :, pad_len:s_max, :] = k_i[0]
                padded_v[i, :, pad_len:s_max, :] = v_i[0]
            _set_cache_layer(batched_cache, layer_idx, padded_k, padded_v)

        input_ids = torch.tensor(token_inputs, dtype=torch.long, device=self.device)
        position_ids = torch.tensor(position_inputs, dtype=torch.long, device=self.device)
        attention_mask = torch.ones((bsz, s_max + 1), dtype=torch.long, device=self.device)
        self.kv_pack_allocations += 3
        for i, pad_len in enumerate(pads):
            if pad_len > 0:
                attention_mask[i, :pad_len] = 0
        return batched_cache, input_ids, attention_mask, position_ids

    def _pack_reusable(
        self,
        per_req_layers: list[list[tuple[torch.Tensor, torch.Tensor]]],
        pads: list[int],
        s_max: int,
        bsz: int,
        token_inputs: list[list[int]],
        position_inputs: list[list[int]],
    ) -> tuple[DynamicCache, torch.Tensor, torch.Tensor, torch.Tensor]:
        num_layers = len(per_req_layers[0])
        k_sample, _ = per_req_layers[0][0]
        _, n_kv_heads, _, head_dim = k_sample.shape
        ws = self._ensure_workspace(
            bsz, s_max, num_layers, n_kv_heads, head_dim, k_sample.dtype
        )

        pad_views: list[torch.Tensor] = []
        dst_views: list[torch.Tensor] = []
        src_views: list[torch.Tensor] = []
        for layer_idx in range(num_layers):
            k_slice = ws.k_bufs[layer_idx][:bsz, :, :s_max, :]
            v_slice = ws.v_bufs[layer_idx][:bsz, :, :s_max, :]
            for i, pad_len in enumerate(pads):
                if pad_len > 0:
                    pad_views.append(k_slice[i, :, :pad_len, :])
                    pad_views.append(v_slice[i, :, :pad_len, :])
                k_i, v_i = per_req_layers[i][layer_idx]
                dst_views.append(k_slice[i, :, pad_len:s_max, :])
                src_views.append(k_i[0])
                dst_views.append(v_slice[i, :, pad_len:s_max, :])
                src_views.append(v_i[0])
            _set_cache_layer(ws.batched_cache, layer_idx, k_slice, v_slice)

        if pad_views:
            torch._foreach_zero_(pad_views)
        if dst_views:
            torch._foreach_copy_(dst_views, src_views)

        input_ids = torch.tensor(token_inputs, dtype=torch.long, device=self.device)
        position_ids = torch.tensor(position_inputs, dtype=torch.long, device=self.device)
        attention_mask = ws.mask_buf[:bsz, : s_max + 1]
        attention_mask.fill_(1)
        for i, pad_len in enumerate(pads):
            if pad_len > 0:
                attention_mask[i, :pad_len].zero_()
        return ws.batched_cache, input_ids, attention_mask, position_ids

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

        if self.kv_pack_mode == "e01":
            batched_cache, input_ids, attention_mask, position_ids = self._pack_e01(
                per_req_layers, pads, s_max, bsz, token_inputs, position_inputs
            )
        else:
            batched_cache, input_ids, attention_mask, position_ids = self._pack_reusable(
                per_req_layers, pads, s_max, bsz, token_inputs, position_inputs
            )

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

        if self.kv_pack_mode == "e02":
            tokens = greedy_lowest_token_batch(logits[:, -1, :])
            dst_append: list[torch.Tensor] = []
            src_append: list[torch.Tensor] = []
            for i, state in enumerate(states):
                req_k_bufs, req_v_bufs, _ = self._ensure_request_kv_buf(
                    state, per_req_layers[i]
                )
                cur_len = state.cache_len
                next_len = cur_len + 1
                for layer_idx, (bk, bv) in enumerate(batched_layers):
                    dst_append.append(req_k_bufs[layer_idx][:, :, cur_len:next_len, :])
                    src_append.append(bk[i : i + 1, :, -1:, :])
                    dst_append.append(req_v_bufs[layer_idx][:, :, cur_len:next_len, :])
                    src_append.append(bv[i : i + 1, :, -1:, :])
                state.cache_len = next_len
            if dst_append:
                torch._foreach_copy_(dst_append, src_append)
            for i, state in enumerate(states):
                req_k_bufs, req_v_bufs, _ = state.kv_buf
                next_len = state.cache_len
                for layer_idx in range(len(batched_layers)):
                    _set_cache_layer(
                        state.past,
                        layer_idx,
                        req_k_bufs[layer_idx][:, :, :next_len, :],
                        req_v_bufs[layer_idx][:, :, :next_len, :],
                    )
            _release_cache(batched_cache)
        else:
            tokens = []
            for i, state in enumerate(states):
                tokens.append(greedy_lowest_token(logits[i, -1]))
                req_layers = per_req_layers[i]
                for layer_idx, (bk, bv) in enumerate(batched_layers):
                    rk, rv = req_layers[layer_idx]
                    new_k = torch.cat([rk, bk[i : i + 1, :, -1:, :]], dim=-2)
                    new_v = torch.cat([rv, bv[i : i + 1, :, -1:, :]], dim=-2)
                    _set_cache_layer(state.past, layer_idx, new_k, new_v)
                    self.kv_unpack_allocations += 2
                state.cache_len += 1
            if self.kv_pack_mode == "reusable_pack":
                _release_cache(batched_cache)

        _sync_device(self.device)
        t_end = self.clock()

        return tokens, {
            "pack_ms": (t_fwd_start - t_pack_start) * 1000.0,
            "model_ms": (t_unpack_start - t_fwd_start) * 1000.0,
            "unpack_ms": (t_end - t_unpack_start) * 1000.0,
            "min_cache_len": s_min,
            "max_cache_len": s_max,
        }
