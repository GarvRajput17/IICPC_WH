from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import torch

from .baseline import BaselineEngine
from .driver import Driver, DriverConfig
from .types import Workload

CANARY_PATH = Path(__file__).resolve().parents[1] / "adapter-canary.json"


class SyntheticLogitsModel:
    """A hand-checkable model that returns supplied logits rows in call order."""

    def __init__(self, rows: Sequence[Sequence[float]]):
        if not rows:
            raise ValueError("rows must be non-empty")
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("all logits rows must have the same width")
        self.rows = [torch.tensor(list(row), dtype=torch.float32) for row in rows]
        self.calls = 0
        self.config = SimpleNamespace(vocab_size=width)

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> SimpleNamespace:
        if self.calls >= len(self.rows):
            raise RuntimeError(
                f"canary model received more than {len(self.rows)} forwards"
            )
        row = self.rows[self.calls].to(input_ids.device)
        self.calls += 1
        return SimpleNamespace(
            logits=row.view(1, 1, -1),
            past_key_values=None,
        )


def load_canary(path: Path = CANARY_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_canary(path: Path = CANARY_PATH) -> dict[str, Any]:
    fixture = load_canary(path)
    request = dict(fixture["request"])
    workload = Workload.from_rows("canary", "burst", [request])
    model = SyntheticLogitsModel(fixture["next_token_logits"])
    context = SimpleNamespace(
        target=model,
        device="cpu",
        eos_id=int(fixture["eos_id"]),
        max_active=8,
    )
    engine = BaselineEngine(context, variant="optimized")
    result = Driver(
        engine,
        workload,
        config=DriverConfig(deadline_ms=10_000.0),
    ).run()
    tokens = result.token_ids()[request["request_id"]]
    expected = [int(token) for token in fixture["expected_token_ids"]]
    if tokens != expected:
        raise AssertionError(f"canary tokens {tokens} != expected {expected}")
    if len(tokens) != int(request["output_tokens"]):
        raise AssertionError("canary did not emit the full output budget")
    return {
        "tokens": tokens,
        "expected": expected,
        "eos_id": int(fixture["eos_id"]),
        "result": result,
    }
