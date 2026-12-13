# Engine architecture · Stage 0

This repository currently implements the **target-only reference baseline** and
the measurement/correctness foundation.  It deliberately contains no chunk-size
sweep, scheduling policy, prefix cache, batching, or speculative decoding yet.

## Contract mapping

The judge imports `submission.make_engine(context, variant)` and calls
`engine.step(arrivals, emit)` repeatedly.  `arrivals` contains only requests
whose scheduled release time has passed.  The engine keeps unfinished requests
in its own queue and must make progress when `arrivals` is empty.

The practice runner may pass an optional `config=EngineConfig(...)` so baseline
chunk-size experiments reach the same adapter path; the judge does not use this
argument.

`context` exposes:

| Attribute | Use |
| --- | --- |
| `target` | Loaded `Qwen2ForCausalLM`, FP16, evaluation mode, fixed weights |
| `device` | `"cuda"` on the judge |
| `eos_id` | Target EOS ID; it is an ordinary token during scoring |
| `max_active` | 8 |

`emit(request_id, token_id)` must be called synchronously inside `step` as soon
as a token is host-ready.  A request emits exactly `output_tokens` tokens, even
if EOS appears.  At most eight commits per request per `step` call are allowed.

## One baseline step

`BaselineEngine.step` performs, in order:

1. validate the due arrivals and append them to the FIFO queue;
2. admit queued requests while fewer than `max_active` requests are active;
3. snapshot and advance every request that was already decoding by one token,
   in admission order;
4. choose the oldest request still prefilling and run exactly one 128-token
   prefill chunk for it;
5. if that chunk completed the prompt, commit the argmax of its final logits as
   the request's first output token.

A request admitted in the current step can prefill in the same step.  A request
whose prefill completes in this step is **not** decoded again until the next
step.  Each forward contains one request, matching the supplied baseline.

For an output budget `N`, the call sequence is:

```text
prefill chunks over prompt -> logits -> t1 (committed)
feed t1 -> logits -> t2 (committed)
feed t2 -> logits -> t3
...
feed t(N-1) -> logits -> tN (committed)
```

The final committed token is not fed into another forward because no token
follows it.

## KV-cache ownership and exactness

Each admitted request owns a private KV-cache object (`state.past`) created by
the target model.  The cache is created empty when the request is admitted and
is discarded when the request finishes.  A fresh `BaselineEngine` is constructed
for every timed replay, so no KV state crosses trials.

Every forward passes:

- one new chunk of token IDs,
- an all-ones attention mask of length `cache_len + chunk_len`,
- explicit position IDs `[cache_len, ..., cache_len + chunk_len - 1]`,
- the request's private `past_key_values`,
- `use_cache=True`.

The engine tracks `cache_len` itself rather than relying on a cache-version API.
The final prompt chunk's last-token logits produce the first committed token.
Subsequent decode forwards feed the previously committed token.

Greedy argmax is implemented by `engine/greedy.py`: find the maximum logit and
take the first token ID equal to that maximum.  This guarantees the scoring
contract's "lowest ID wins an exact tie" rule on both CPU and CUDA; it does not
rely on `torch.argmax`'s tie order.

EOS is never special-cased.  A request continues until its full output budget is
committed.

## Replay driver and two clocks

`engine/driver.py` implements the practice replay:

- starts a host monotonic clock only after the prescribed warmup;
- releases only due arrivals, sorted by scheduled time then fixture order;
- converts Pressure offsets to absolute times when the first steady stream's
  fourth token is committed;
- timestamps every commit inside the `emit` callback;
- rejects commits before release, commits outside `step`, non-integer tokens,
  more than eight commits per request per step, and over-budget commits;
- waits for the next release only when the engine has no active or queued work;
- stops after the step that completes every request's budget.

TTFT is `first_commit_ms - scheduled_arrival_ms`.  Burst p95 uses nearest rank
across all requests.  Pressure's primary metric is nearest rank across the four
steady streams' individual maximum consecutive-token gaps.  Makespan is the
final commit minus the earliest scheduled arrival.

## Oracle

`engine/oracle.py` has two independent target-only paths:

- `cached`: private KV cache, 128-token prompt chunks, no scheduler;
- `full`: recomputes the whole prefix for every token (small tests only).

The cached oracle matches how the reference oracle is described in the brief.
The full oracle is used by unit tests as a stronger independence check.

## Diagnostics

`BaselineEngine.diagnostics()` records step count, empty-arrival steps, prefill
and decode forward counts, a prefill/decode elapsed-time split, chunk-size
histogram, maximum active/queue lengths, per-request admission wait, prefill
chunks, per-request forward time, and cache length.  It also keeps a per-forward
trace with step, request ID, phase, chunk size and elapsed milliseconds.  The
driver adds trigger time, wall time, step trace, commit IDs per step, and callback
timestamps.  `scripts/run_practice.py` adds peak allocated GPU memory and
three-trial medians.

## Deliberate Stage 0 simplifications

- `make_engine` returns the baseline for both `"optimized"` and `"ablation"`.
  This is a correctness control, not a final optimized submission.
- No prefix reuse, even for repeated public prompts.
- No decode batching; one request per forward.
- Admission happens at the start of a step; slots freed later in the step are
  reused on the next step.  This is documented so later timing differences are
  attributable to the mechanism under test, not an unrecorded baseline change.
- No CUDA graphs, `torch.compile`, custom kernels, or storage tiers.

## Main files

| Path | Responsibility |
| --- | --- |
| `submission.py` | Judge adapter, `make_engine` |
| `engine/baseline.py` | FIFO scheduler and step lifecycle |
| `engine/model_runner.py` | Single-request target forward path |
| `engine/greedy.py` | Exact lowest-ID argmax |
| `engine/driver.py` | Arrival release, trigger, callbacks, timestamps |
| `engine/oracle.py` | Independent greedy oracle and token comparison |
| `engine/metrics.py` | TTFT, ITL, Pressure worst-gap, nearest rank |
| `engine/report.py` | Required raw-result schema and trial medians |
| `scripts/run_practice.py` | T4 practice replay and artifact writer |
| `scripts/analyze_results.py` | Read-only step/request bottleneck summary |
| `tests/` | Canary, lifecycle, oracle, metrics and driver tests |
