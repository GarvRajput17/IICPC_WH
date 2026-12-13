from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from engine.baseline import BaselineEngine, EngineConfig

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(
    context: Context,
    variant: Literal["optimized", "ablation"],
    config: EngineConfig | None = None,
) -> Engine:
    """Judge adapter entry point.

    Stage 0 is the correctness and measurement foundation.  Both variants use
    the supplied FIFO / 128-token-chunk baseline; the first optimization and its
    ablation will be added only after the Stage 0 T4 gate passes.

    ``config`` is optional and exists only for the practice runner so a baseline
    chunk-size experiment can reach the same code path as the judge adapter.
    The judge calls this factory with two arguments.
    """

    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unknown variant {variant!r}")
    return BaselineEngine(context, variant=variant, config=config)
