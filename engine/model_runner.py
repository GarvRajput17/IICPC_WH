from __future__ import annotations

from typing import Any

import torch

from .greedy import greedy_lowest_token
from .types import RequestState


class TargetRunner:
    """Single-request target forward path with explicit position and cache handling.

    Stage 0 deliberately uses one request per forward, mirroring the supplied
    baseline.  Batching belongs to a later, separately ablated experiment.
    """

    def __init__(self, model: Any, device: str):
        self.model = model
        self.device = device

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
