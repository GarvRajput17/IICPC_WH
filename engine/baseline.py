from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping

from .model_runner import TargetRunner
from .types import Phase, RequestSpec, RequestState


@dataclass
class EngineConfig:
    """Configuration for the supplied target-only baseline.

    Stage 0 fixes these values.  Later experiments may add a mechanism switch,
    but the baseline path must remain available and unchanged.
    """

    prefill_chunk_size: int = 128
    max_active: int | None = None


class BaselineEngine:
    """FIFO admission plus the reference step order.

    Each call to :meth:`step` performs:

    1. validate and enqueue the arrivals supplied by the driver;
    2. admit FIFO while fewer than ``context.max_active`` requests are active;
    3. advance every request that was already decoding by one token, in
       admission order;
    4. process one prefill chunk for the oldest request still prefilling;
    5. commit the first token from the final prefill chunk's logits.

    Every forward contains exactly one request.  A request's KV state is created
    inside this engine instance and is never shared between replays.
    """

    def __init__(
        self,
        context: Any,
        variant: Literal["baseline", "optimized", "ablation"] = "optimized",
        config: EngineConfig | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.variant = variant
        self.config = config or EngineConfig()
        if self.config.prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be positive")

        self.model = context.target
        self.device = context.device
        self.eos_id = int(context.eos_id)
        self.max_active = int(self.config.max_active or context.max_active)
        if self.max_active <= 0:
            raise ValueError("max_active must be positive")

        self.runner = TargetRunner(self.model, self.device)
        self.clock = clock
        self.t0: float | None = None

        self.queue: deque[RequestSpec] = deque()
        self.active: dict[str, RequestState] = {}
        self.finished_states: dict[str, RequestState] = {}
        self.seen_ids: set[str] = set()

        self.step_count = 0
        self.empty_arrival_step_count = 0
        self.prefill_forward_count = 0
        self.decode_forward_count = 0
        self.total_commits = 0
        self.forward_ms_total = 0.0
        self.prefill_ms_total = 0.0
        self.decode_ms_total = 0.0
        self.host_ms_total = 0.0
        self.max_queue_len = 0
        self.max_active_seen = 0
        self.chunk_size_histogram: Counter[int] = Counter()
        self.forward_trace: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Clock and high-level state
    # ------------------------------------------------------------------
    def start(self, t0: float) -> None:
        """Align engine diagnostics with the driver's replay clock."""
        self.t0 = t0

    def _now_ms(self) -> float:
        if self.t0 is None:
            self.t0 = self.clock()
        return (self.clock() - self.t0) * 1000.0

    def has_work(self) -> bool:
        return bool(self.active) or bool(self.queue)

    def queue_length(self) -> int:
        return len(self.queue)

    def active_count(self) -> int:
        return len(self.active)

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(
        self,
        arrivals: list[Mapping[str, Any]],
        emit: Callable[[str, int], None],
    ) -> None:
        step_start = self.clock()
        forward_before = self.forward_ms_total
        self.step_count += 1
        if not arrivals:
            self.empty_arrival_step_count += 1

        self._enqueue(arrivals)
        self.max_queue_len = max(self.max_queue_len, len(self.queue))
        self._admit()
        self.max_active_seen = max(self.max_active_seen, len(self.active))

        commit_counts: dict[str, int] = {}
        self._decode_phase(emit, commit_counts)
        self._prefill_phase(emit, commit_counts)

        step_wall_ms = (self.clock() - step_start) * 1000.0
        forward_step_ms = self.forward_ms_total - forward_before
        self.host_ms_total += max(0.0, step_wall_ms - forward_step_ms)

    # ------------------------------------------------------------------
    # Arrival handling and admission
    # ------------------------------------------------------------------
    def _enqueue(self, arrivals: list[Mapping[str, Any]]) -> None:
        for raw in arrivals:
            spec = self._validate_request(raw)
            if spec.request_id in self.seen_ids:
                raise ValueError(f"request_id {spec.request_id!r} was supplied twice")
            self.seen_ids.add(spec.request_id)
            self.queue.append(spec)

    @staticmethod
    def _validate_request(raw: Mapping[str, Any]) -> RequestSpec:
        request_id = raw["request_id"]
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")

        prompt_ids = raw["prompt_ids"]
        if not isinstance(prompt_ids, (list, tuple)) or not prompt_ids:
            raise ValueError(f"{request_id}: prompt_ids must be a non-empty list")
        if any(not isinstance(token, int) or isinstance(token, bool) or token < 0 for token in prompt_ids):
            raise ValueError(f"{request_id}: prompt_ids must contain non-negative integers")

        output_tokens = raw["output_tokens"]
        if not isinstance(output_tokens, int) or isinstance(output_tokens, bool):
            raise ValueError(f"{request_id}: output_tokens must be an integer")
        if not 1 <= output_tokens <= 64:
            raise ValueError(f"{request_id}: output_tokens must be in 1..64")

        arrival_ms = raw["arrival_ms"]
        if not isinstance(arrival_ms, (int, float)) or isinstance(arrival_ms, bool):
            raise ValueError(f"{request_id}: arrival_ms must be numeric")
        if arrival_ms < 0:
            raise ValueError(f"{request_id}: arrival_ms must be non-negative")

        return RequestSpec(
            request_id=request_id,
            prompt_ids=list(prompt_ids),
            output_tokens=output_tokens,
            fixture_index=-1,
            scheduled_arrival_ms=float(arrival_ms),
        )

    def _admit(self) -> None:
        while self.queue and len(self.active) < self.max_active:
            spec = self.queue.popleft()
            self.active[spec.request_id] = RequestState(
                spec=spec,
                status=Phase.PREFILL,
                admitted_at_ms=self._now_ms(),
            )

    # ------------------------------------------------------------------
    # Execution phases
    # ------------------------------------------------------------------
    def _decode_phase(
        self,
        emit: Callable[[str, int], None],
        commit_counts: dict[str, int],
    ) -> None:
        # Snapshot at phase entry: a request whose prefill completes later in
        # this step must not also be advanced as a decoder in the same step.
        decoding = [state for state in self.active.values() if state.status is Phase.DECODE]
        for state in decoding:
            if state.status is not Phase.DECODE:
                continue
            if state.next_token is None:
                raise RuntimeError(f"{state.request_id}: decoder has no next input token")
            token = self._forward(state, [state.next_token], Phase.DECODE)
            state.decode_forward_count += 1
            self.decode_forward_count += 1
            self._commit(state, token, emit, commit_counts)
            if state.status is not Phase.DONE:
                state.next_token = token

    def _prefill_phase(
        self,
        emit: Callable[[str, int], None],
        commit_counts: dict[str, int],
    ) -> None:
        state = next(
            (candidate for candidate in self.active.values() if candidate.status is Phase.PREFILL),
            None,
        )
        if state is None:
            return

        remaining = state.prompt_len - state.prefill_offset
        if remaining <= 0:
            raise RuntimeError(f"{state.request_id}: prefill offset is past the prompt")
        chunk_size = min(self.config.prefill_chunk_size, remaining)
        chunk = state.spec.prompt_ids[state.prefill_offset : state.prefill_offset + chunk_size]

        token = self._forward(state, chunk, Phase.PREFILL)
        state.prefill_offset += chunk_size
        state.prefill_forward_count += 1
        state.prefill_chunks.append(chunk_size)
        self.prefill_forward_count += 1
        self.chunk_size_histogram[chunk_size] += 1

        if state.prefill_offset == state.prompt_len:
            # The final prompt chunk supplies the first committed token.
            self._commit(state, token, emit, commit_counts)
            if state.status is not Phase.DONE:
                state.status = Phase.DECODE
                state.next_token = token

    def _forward(
        self,
        state: RequestState,
        token_ids: list[int],
        phase: Phase,
    ) -> int:
        started = self.clock()
        token = self.runner.forward(state, token_ids)
        elapsed_ms = (self.clock() - started) * 1000.0
        state.forward_ms += elapsed_ms
        self.forward_ms_total += elapsed_ms
        if phase is Phase.PREFILL:
            state.prefill_ms += elapsed_ms
            self.prefill_ms_total += elapsed_ms
        else:
            state.decode_ms += elapsed_ms
            self.decode_ms_total += elapsed_ms
        self.forward_trace.append(
            {
                "step": self.step_count,
                "request_id": state.request_id,
                "phase": phase.value,
                "chunk_size": len(token_ids),
                "elapsed_ms": elapsed_ms,
            }
        )
        return token

    def _commit(
        self,
        state: RequestState,
        token: int,
        emit: Callable[[str, int], None],
        commit_counts: dict[str, int],
    ) -> None:
        count = commit_counts.get(state.request_id, 0) + 1
        if count > 8:
            raise RuntimeError(f"{state.request_id}: more than eight commits in one step")
        commit_counts[state.request_id] = count

        now = self._now_ms()
        emit(state.request_id, int(token))
        if state.first_commit_ms is None:
            state.first_commit_ms = now
        state.last_commit_ms = now
        state.generated.append(int(token))
        state.emitted += 1
        self.total_commits += 1

        if state.emitted >= state.output_tokens:
            state.finish()
            self.active.pop(state.request_id, None)
            self.finished_states[state.request_id] = state

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def diagnostics(self) -> dict[str, Any]:
        requests: dict[str, Any] = {}
        for state in self.active.values():
            requests[state.request_id] = self._request_diagnostics(state)
        # Completed states are no longer active.  Keep their diagnostics in a
        # side table so the final report can still explain queue waits.
        for request_id, state in self._completed_states().items():
            requests[request_id] = self._request_diagnostics(state)

        return {
            "variant": self.variant,
            "max_active": self.max_active,
            "prefill_chunk_size": self.config.prefill_chunk_size,
            "step_count": self.step_count,
            "empty_arrival_step_count": self.empty_arrival_step_count,
            "prefill_forward_count": self.prefill_forward_count,
            "decode_forward_count": self.decode_forward_count,
            "total_target_forward_count": self.prefill_forward_count + self.decode_forward_count,
            "total_commits": self.total_commits,
            "max_decode_batch_size": 1,
            "max_queue_length": self.max_queue_len,
            "max_active_seen": self.max_active_seen,
            "prefill_chunk_size_histogram": dict(sorted(self.chunk_size_histogram.items())),
            "forward_ms_total": self.forward_ms_total,
            "prefill_ms_total": self.prefill_ms_total,
            "decode_ms_total": self.decode_ms_total,
            "host_ms_total": self.host_ms_total,
            "forward_trace": self.forward_trace,
            "prefix_tokens_reused": 0,
            "cache_hit_count": 0,
            "cache_hit_tokens": 0,
            "requests": requests,
        }

    def _completed_states(self) -> dict[str, RequestState]:
        return self.finished_states

    def _request_diagnostics(self, state: RequestState) -> dict[str, Any]:
        return {
            "status": state.status.value,
            "prompt_tokens": state.prompt_len,
            "output_tokens": state.output_tokens,
            "emitted_tokens": state.emitted,
            "queue_wait_ms": state.queue_wait_ms,
            "admitted_at_ms": state.admitted_at_ms,
            "first_commit_ms": state.first_commit_ms,
            "last_commit_ms": state.last_commit_ms,
            "prefill_forward_count": state.prefill_forward_count,
            "decode_forward_count": state.decode_forward_count,
            "prefill_chunks": list(state.prefill_chunks),
            "forward_ms": state.forward_ms,
            "prefill_ms": state.prefill_ms,
            "decode_ms": state.decode_ms,
            "cache_len": state.cache_len,
        }
