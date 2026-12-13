from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Literal, Sequence

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from engine.baseline import BaselineEngine, EngineConfig
from engine.driver import Driver, DriverConfig
from engine.types import Workload


def make_tiny_model(seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
    )
    model = Qwen2ForCausalLM(config)
    model.eval()
    return model


def make_context(model: Any, max_active: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        target=model,
        device="cpu",
        eos_id=0,
        max_active=max_active,
    )


def run_workload(
    model: Any,
    rows: Sequence[dict[str, Any]],
    family: Literal["burst", "pressure"] = "burst",
    variant: str = "optimized",
    chunk_size: int = 128,
    max_active: int = 8,
    deadline_ms: float = 30_000.0,
) -> Any:
    workload = Workload.from_rows("test", family, rows)
    context = make_context(model, max_active=max_active)
    engine = BaselineEngine(
        context,
        variant=variant,  # type: ignore[arg-type]
        config=EngineConfig(prefill_chunk_size=chunk_size, max_active=max_active),
    )
    return Driver(
        engine,
        workload,
        config=DriverConfig(deadline_ms=deadline_ms),
    ).run()


def request_row(
    request_id: str,
    prompt_ids: Sequence[int],
    output_tokens: int,
    arrival_ms: float = 0.0,
    steady: bool = False,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "request_id": request_id,
        "arrival_ms": arrival_ms,
        "prompt_ids": list(prompt_ids),
        "output_tokens": output_tokens,
    }
    if steady:
        row["steady"] = True
    return row
