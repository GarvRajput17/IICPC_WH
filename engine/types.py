from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Literal, Mapping


class Phase(str, Enum):
    """Lifecycle of one request inside the engine."""

    PREFILL = "prefill"
    DECODE = "decode"
    DONE = "done"


@dataclass
class RequestSpec:
    """A benchmark request plus scheduling metadata owned by the practice driver.

    ``scheduled_arrival_ms`` is an absolute replay time.  Pressure requests that
    are held back until the trigger have ``scheduled_arrival_ms is None`` and a
    ``release_offset_ms`` relative to the trigger.  The engine never receives the
    ``steady`` flag or the offset; it only receives the four public request
    fields when the driver releases a request.
    """

    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    fixture_index: int
    scheduled_arrival_ms: float | None
    release_offset_ms: float | None = None
    steady: bool = False

    def engine_payload(self) -> dict[str, Any]:
        """The four-field request object passed to ``Engine.step``."""
        if self.scheduled_arrival_ms is None:
            raise RuntimeError(f"request {self.request_id!r} has not been released")
        return {
            "request_id": self.request_id,
            "arrival_ms": float(self.scheduled_arrival_ms),
            "prompt_ids": list(self.prompt_ids),
            "output_tokens": int(self.output_tokens),
        }


@dataclass
class RequestState:
    """Mutable per-request state.  It is created fresh for every replay."""

    spec: RequestSpec
    status: Phase = Phase.PREFILL
    past: Any = None
    kv_buf: Any = None
    cache_len: int = 0
    prefill_offset: int = 0
    next_token: int | None = None
    generated: list[int] = field(default_factory=list)
    emitted: int = 0
    admitted_at_ms: float = 0.0
    first_commit_ms: float | None = None
    last_commit_ms: float | None = None
    prefill_forward_count: int = 0
    decode_forward_count: int = 0
    prefill_chunks: list[int] = field(default_factory=list)
    forward_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0

    @property
    def request_id(self) -> str:
        return self.spec.request_id

    @property
    def prompt_len(self) -> int:
        return len(self.spec.prompt_ids)

    @property
    def output_tokens(self) -> int:
        return self.spec.output_tokens

    @property
    def queue_wait_ms(self) -> float:
        if self.spec.scheduled_arrival_ms is None:
            return 0.0
        return max(0.0, self.admitted_at_ms - self.spec.scheduled_arrival_ms)

    def finish(self) -> None:
        self.status = Phase.DONE
        # KV state is per replay and can be large; drop it when the request ends.
        self.past = None
        self.kv_buf = None
        self.next_token = None


@dataclass
class Workload:
    """A replayable workload, including driver-only scheduling metadata."""

    name: str
    family: Literal["burst", "pressure"]
    requests: list[RequestSpec]
    steady_ids: set[str]

    @classmethod
    def from_rows(
        cls,
        name: str,
        family: Literal["burst", "pressure"],
        rows: Iterable[Mapping[str, Any]],
    ) -> "Workload":
        requests: list[RequestSpec] = []
        steady_ids: set[str] = set()

        for index, row in enumerate(rows):
            request_id = str(row["request_id"])
            prompt_ids = [int(token) for token in row["prompt_ids"]]
            output_tokens = int(row["output_tokens"])
            steady = bool(row.get("steady", False))

            if family == "pressure" and not steady:
                scheduled: float | None = None
                offset: float | None = float(row["arrival_ms"])
            else:
                scheduled = float(row["arrival_ms"])
                offset = None

            spec = RequestSpec(
                request_id=request_id,
                prompt_ids=prompt_ids,
                output_tokens=output_tokens,
                fixture_index=index,
                scheduled_arrival_ms=scheduled,
                release_offset_ms=offset,
                steady=steady,
            )
            if request_id in steady_ids:
                raise ValueError(f"duplicate request_id {request_id!r}")
            if steady:
                steady_ids.add(request_id)
            requests.append(spec)

        if len({spec.request_id for spec in requests}) != len(requests):
            raise ValueError("duplicate request_id in workload")
        if family == "pressure" and not steady_ids:
            raise ValueError("pressure workload must identify at least one steady request")

        return cls(name=name, family=family, requests=requests, steady_ids=steady_ids)

    @property
    def request_ids(self) -> list[str]:
        return [spec.request_id for spec in self.requests]

    @property
    def expected_outputs(self) -> dict[str, int]:
        return {spec.request_id: spec.output_tokens for spec in self.requests}

    def scheduled_times(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for spec in self.requests:
            if spec.scheduled_arrival_ms is None:
                raise RuntimeError(f"request {spec.request_id!r} has not been released")
            result[spec.request_id] = float(spec.scheduled_arrival_ms)
        return result
