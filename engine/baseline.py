from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping

from .model_runner import KvPackMode, TargetRunner
from .types import Phase, RequestSpec, RequestState


@dataclass
class EngineConfig:
    """Configuration for the engine scheduler and decode batching.

    ``decode_batch_size=None`` selects ``4`` for ``variant="optimized"`` and
    ``1`` (serialized decode) for ``"baseline"`` and ``"ablation"``.
    ``kv_pack_mode=None`` selects ``"e02"`` for ``variant="optimized"`` and
    ``"e01"`` otherwise.
    """

    prefill_chunk_size: int = 128
    max_active: int | None = None
    decode_batch_size: int | None = None
    kv_pack_mode: KvPackMode | None = None
    active_decode_prefill_chunk_size: int | None = None
    min_decode_for_prefill_bound: int = 1
    max_consecutive_prefill_steps: int | None = None


class BaselineEngine:
    """FIFO admission plus the reference step order, with optional decode batching.

    Each call to :meth:`step` performs:

    1. validate and enqueue the arrivals supplied by the driver;
    2. admit FIFO while fewer than ``context.max_active`` requests are active;
    3. snapshot requests in ``Phase.DECODE`` at step entry and advance each by
       one token in admission order (using batches of at most
       ``decode_batch_size`` when configured);
    4. process one prefill chunk for the oldest request still prefilling;
    5. commit the first token from the final prefill chunk's logits.

    A request's KV state is created inside this engine instance and is never
    shared between replays.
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
        if (
            self.config.active_decode_prefill_chunk_size is not None
            and self.config.active_decode_prefill_chunk_size <= 0
        ):
            raise ValueError("active_decode_prefill_chunk_size must be positive")
        if self.config.min_decode_for_prefill_bound <= 0:
            raise ValueError("min_decode_for_prefill_bound must be positive")
        if (
            self.config.max_consecutive_prefill_steps is not None
            and self.config.max_consecutive_prefill_steps <= 0
        ):
            raise ValueError("max_consecutive_prefill_steps must be positive")

        if self.config.decode_batch_size is not None:
            self.decode_batch_size = int(self.config.decode_batch_size)
        elif self.variant == "optimized":
            self.decode_batch_size = 4
        else:
            self.decode_batch_size = 1
        if self.decode_batch_size <= 0:
            raise ValueError("decode_batch_size must be positive")

        self.model = context.target
        self.device = context.device
        self.eos_id = int(context.eos_id)
        self.max_active = int(self.config.max_active or context.max_active)
        if self.max_active <= 0:
            raise ValueError("max_active must be positive")

        if self.config.kv_pack_mode is not None:
            self.kv_pack_mode: KvPackMode = self.config.kv_pack_mode
        elif self.variant == "optimized":
            self.kv_pack_mode = "e02"
        else:
            self.kv_pack_mode = "e01"

        self.clock = clock
        self.runner = TargetRunner(
            self.model,
            self.device,
            clock=self.clock,
            kv_pack_mode=self.kv_pack_mode,
        )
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
        self.decode_pack_ms_total = 0.0
        self.decode_model_ms_total = 0.0
        self.decode_unpack_ms_total = 0.0
        self.host_ms_total = 0.0
        self.max_queue_len = 0
        self.max_active_seen = 0
        self.max_decode_batch_size = 0
        self.chunk_size_histogram: Counter[int] = Counter()
        self.decode_batch_size_histogram: Counter[int] = Counter()
        self.forward_trace: list[dict[str, Any]] = []
        self.decode_step_trace: list[dict[str, Any]] = []
        self.scheduler_step_trace: list[dict[str, Any]] = []
        self._consecutive_prefill_steps = 0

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

        active_decode_count = sum(
            1 for state in self.active.values() if state.status is Phase.DECODE
        )
        active_prefill_count = sum(
            1 for state in self.active.values() if state.status is Phase.PREFILL
        )
        decode_fwd_before = self.decode_forward_count
        decode_ms_before = self.decode_ms_total
        prefill_ms_before = self.prefill_ms_total

        commit_counts: dict[str, int] = {}
        step_batch_sizes = self._decode_phase(emit, commit_counts)
        prefill_req_id, prefill_tokens = self._prefill_phase(
            emit,
            commit_counts,
            active_decode_count=active_decode_count,
        )

        step_wall_ms = (self.clock() - step_start) * 1000.0
        forward_step_ms = self.forward_ms_total - forward_before
        self.host_ms_total += max(0.0, step_wall_ms - forward_step_ms)
        self.scheduler_step_trace.append(
            {
                "step": self.step_count,
                "active_decode_count": active_decode_count,
                "active_prefill_count": active_prefill_count,
                "prefill_request_id": prefill_req_id,
                "prefill_tokens": prefill_tokens,
                "decode_batch_count": self.decode_forward_count - decode_fwd_before,
                "decode_batch_sizes": step_batch_sizes,
                "prefill_ms": self.prefill_ms_total - prefill_ms_before,
                "decode_ms": self.decode_ms_total - decode_ms_before,
                "step_wall_ms": step_wall_ms,
            }
        )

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
    ) -> list[int]:
        # Snapshot at phase entry: a request whose prefill completes later in
        # this step must not also be advanced as a decoder in the same step.
        decoding = [state for state in self.active.values() if state.status is Phase.DECODE]
        if not decoding:
            return []

        batch_records: list[dict[str, Any]] = []
        completed_in_decode = 0

        for offset in range(0, len(decoding), self.decode_batch_size):
            batch = decoding[offset : offset + self.decode_batch_size]
            if len(batch) == 1:
                state = batch[0]
                if state.next_token is None:
                    raise RuntimeError(f"{state.request_id}: decoder has no next input token")
                cache_len_before = state.cache_len
                token = self._forward(state, [state.next_token], Phase.DECODE)
                elapsed_ms = float(self.forward_trace[-1]["elapsed_ms"])
                state.decode_forward_count += 1
                self.decode_forward_count += 1
                self.decode_batch_size_histogram[1] += 1
                self.max_decode_batch_size = max(self.max_decode_batch_size, 1)
                self.decode_model_ms_total += elapsed_ms
                batch_records.append(
                    {
                        "request_ids": [state.request_id],
                        "batch_size": 1,
                        "min_cache_len": cache_len_before,
                        "max_cache_len": cache_len_before,
                        "pack_ms": 0.0,
                        "forward_ms": elapsed_ms,
                        "unpack_ms": 0.0,
                    }
                )
                self._commit(state, token, emit, commit_counts)
                if state.status is Phase.DONE:
                    completed_in_decode += 1
                else:
                    state.next_token = token
                continue

            tokens, timing = self._forward_decode_batch(batch)
            self.decode_forward_count += 1
            self.decode_batch_size_histogram[len(batch)] += 1
            self.max_decode_batch_size = max(self.max_decode_batch_size, len(batch))
            self.decode_pack_ms_total += timing["pack_ms"]
            self.decode_model_ms_total += timing["model_ms"]
            self.decode_unpack_ms_total += timing["unpack_ms"]
            batch_records.append(
                {
                    "request_ids": [state.request_id for state in batch],
                    "batch_size": len(batch),
                    "min_cache_len": timing["min_cache_len"],
                    "max_cache_len": timing["max_cache_len"],
                    "pack_ms": timing["pack_ms"],
                    "forward_ms": timing["model_ms"],
                    "unpack_ms": timing["unpack_ms"],
                }
            )
            for state, token in zip(batch, tokens):
                state.decode_forward_count += 1
                self._commit(state, token, emit, commit_counts)
                if state.status is Phase.DONE:
                    completed_in_decode += 1
                else:
                    state.next_token = token

        batch_sizes = [record["batch_size"] for record in batch_records]
        self.decode_step_trace.append(
            {
                "step": self.step_count,
                "eligible_count": len(decoding),
                "batch_sizes": batch_sizes,
                "batches": batch_records,
                "completed_requests": completed_in_decode,
            }
        )
        return batch_sizes

    def _prefill_phase(
        self,
        emit: Callable[[str, int], None],
        commit_counts: dict[str, int],
        active_decode_count: int = 0,
    ) -> tuple[str | None, int]:
        state = next(
            (candidate for candidate in self.active.values() if candidate.status is Phase.PREFILL),
            None,
        )
        if state is None:
            self._consecutive_prefill_steps = 0
            return None, 0

        if (
            self.config.max_consecutive_prefill_steps is not None
            and active_decode_count >= self.config.min_decode_for_prefill_bound
            and self._consecutive_prefill_steps >= self.config.max_consecutive_prefill_steps
        ):
            self._consecutive_prefill_steps = 0
            return None, 0

        remaining = state.prompt_len - state.prefill_offset
        if remaining <= 0:
            raise RuntimeError(f"{state.request_id}: prefill offset is past the prompt")

        chunk_limit = self.config.prefill_chunk_size
        if (
            self.config.active_decode_prefill_chunk_size is not None
            and active_decode_count >= self.config.min_decode_for_prefill_bound
        ):
            chunk_limit = min(chunk_limit, self.config.active_decode_prefill_chunk_size)

        chunk_size = min(chunk_limit, remaining)
        chunk = state.spec.prompt_ids[state.prefill_offset : state.prefill_offset + chunk_size]

        token = self._forward(state, chunk, Phase.PREFILL)
        state.prefill_offset += chunk_size
        state.prefill_forward_count += 1
        state.prefill_chunks.append(chunk_size)
        self.prefill_forward_count += 1
        self.chunk_size_histogram[chunk_size] += 1
        self._consecutive_prefill_steps += 1

        if state.prefill_offset == state.prompt_len:
            # The final prompt chunk supplies the first committed token.
            self._commit(state, token, emit, commit_counts)
            if state.status is not Phase.DONE:
                state.status = Phase.DECODE
                state.next_token = token
        return state.request_id, chunk_size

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
                "batch_size": 1,
                "chunk_size": len(token_ids),
                "elapsed_ms": elapsed_ms,
            }
        )
        return token

    def _forward_decode_batch(
        self, batch: list[RequestState]
    ) -> tuple[list[int], dict[str, Any]]:
        started = self.clock()
        tokens, timing = self.runner.forward_decode_batch(batch)
        elapsed_ms = (self.clock() - started) * 1000.0
        per_req_ms = elapsed_ms / len(batch)
        for state in batch:
            state.forward_ms += per_req_ms
            state.decode_ms += per_req_ms
        self.forward_ms_total += elapsed_ms
        self.decode_ms_total += elapsed_ms
        self.forward_trace.append(
            {
                "step": self.step_count,
                "request_id": ",".join(state.request_id for state in batch),
                "request_ids": [state.request_id for state in batch],
                "phase": Phase.DECODE.value,
                "batch_size": len(batch),
                "chunk_size": 1,
                "min_cache_len": timing["min_cache_len"],
                "max_cache_len": timing["max_cache_len"],
                "pack_ms": timing["pack_ms"],
                "model_ms": timing["model_ms"],
                "unpack_ms": timing["unpack_ms"],
                "elapsed_ms": elapsed_ms,
            }
        )
        return tokens, timing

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

        prefill_tokens_total = sum(
            size * count for size, count in self.chunk_size_histogram.items()
        )
        avg_prefill_chunk_size = (
            prefill_tokens_total / self.prefill_forward_count
            if self.prefill_forward_count > 0
            else 0.0
        )
        max_prefill_chunk_size = max(self.chunk_size_histogram, default=0)

        return {
            "variant": self.variant,
            "max_active": self.max_active,
            "prefill_chunk_size": self.config.prefill_chunk_size,
            "active_decode_prefill_chunk_size": self.config.active_decode_prefill_chunk_size,
            "min_decode_for_prefill_bound": self.config.min_decode_for_prefill_bound,
            "max_consecutive_prefill_steps": self.config.max_consecutive_prefill_steps,
            "step_count": self.step_count,
            "empty_arrival_step_count": self.empty_arrival_step_count,
            "prefill_forward_count": self.prefill_forward_count,
            "decode_forward_count": self.decode_forward_count,
            "total_target_forward_count": self.prefill_forward_count + self.decode_forward_count,
            "total_commits": self.total_commits,
            "decode_batch_size_limit": self.decode_batch_size,
            "max_decode_batch_size": self.max_decode_batch_size,
            "decode_batch_size_histogram": dict(sorted(self.decode_batch_size_histogram.items())),
            "max_queue_length": self.max_queue_len,
            "max_active_seen": self.max_active_seen,
            "prefill_chunk_size_histogram": dict(sorted(self.chunk_size_histogram.items())),
            "prefill_tokens_total": prefill_tokens_total,
            "avg_prefill_chunk_size": avg_prefill_chunk_size,
            "max_prefill_chunk_size": max_prefill_chunk_size,
            "forward_ms_total": self.forward_ms_total,
            "prefill_ms_total": self.prefill_ms_total,
            "decode_ms_total": self.decode_ms_total,
            "decode_pack_ms_total": self.decode_pack_ms_total,
            "decode_model_ms_total": self.decode_model_ms_total,
            "decode_unpack_ms_total": self.decode_unpack_ms_total,
            "kv_pack_mode": self.kv_pack_mode,
            "kv_pack_allocations": self.runner.kv_pack_allocations,
            "kv_unpack_allocations": self.runner.kv_unpack_allocations,
            "kv_total_allocations": (
                self.runner.kv_pack_allocations + self.runner.kv_unpack_allocations
            ),
            "host_ms_total": self.host_ms_total,
            "forward_trace": self.forward_trace,
            "decode_step_trace": self.decode_step_trace,
            "scheduler_step_trace": self.scheduler_step_trace,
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
