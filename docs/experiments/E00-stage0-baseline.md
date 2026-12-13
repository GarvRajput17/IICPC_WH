# E00 · Stage 0 baseline and correctness foundation

## Experiment ID and title

`E00-stage0-baseline` — reproduce the supplied target-only baseline and
establish trustworthy timestamps, oracle comparisons and raw results.

## Hypothesis

The supplied FIFO / 128-token-chunk baseline can be reproduced exactly on one
Colab T4, with every committed token equal to the independent target-only oracle
and with repeatable TTFT, inter-token gap and makespan measurements.

This is a correctness/measurement hypothesis, not a performance hypothesis.

## Mechanism

None.  The engine admits FIFO up to eight active requests, advances every
already-decoding request by one token in admission order, then runs one
128-token prefill chunk for the oldest request still in prefill.  Every forward
contains one request.  The first token comes from the final prefill chunk's
logits.  A committed token is fed as the input to the next decode forward.

## Expected effect

No latency improvement is expected.  The expected outcome is a known-correct
control with complete raw traces.  Stage 0 must identify whether long prefills,
queue order, decode serialization, callback overhead or model forwards dominate
before selecting a mechanism.

## Control

The reference behaviour described in the participant brief and scoring rules.

## Ablation

Not applicable at Stage 0: there is no mechanism to disable yet.  For this
foundation, `optimized` and `ablation` intentionally resolve to the same
baseline code path.  This is **not** the final submission shape; the first
mechanism experiment (E01 or later) must add a real optimized/ablation pair.

## Correctness risks

- The final prefill chunk must use the correct position IDs, attention mask and
  cache offset, and its last-token logits must produce the first token.
- Each decode forward must feed the **previously committed token**, not a stale
  prompt token.
- EOS must not stop generation before the requested budget.
- Exact argmax ties must choose the lowest token ID, independent of device tie
  order.
- The callback must be synchronous inside `step`; no token may be buffered.
- The driver must never release a request before its scheduled time or reveal
  future arrivals / steady labels to the engine.
- Pressure offsets are relative to the first fourth-token commit among steady
  streams, not to the replay start.
- Every timed trial needs fresh request and KV state.
- At most eight commits per request per `step` call.

## Workloads

Required: public Burst and public Streaming Pressure.

Synthetic/local tests cover: one short request; one long non-aligned request;
simultaneous and irregular arrivals; more than eight requests; prompt lengths
1/2/127/128/129/300; output budgets 1/2/64; early EOS; empty-arrival steps;
pressure trigger scheduling; fresh-state repeatability; callback guards.

## Measurements

Score metrics: exact request/token fraction, Burst p50/p95/max TTFT, Pressure p95
worst steady-stream gap, Pressure p50/p95 TTFT, makespan, peak allocated MiB.

Diagnostics: per-request TTFT and commit timestamps, per-request ITL, prefill and
decode forward counts and elapsed-time split, chunk-size histogram, queue length,
admission wait, forward versus host time, step trace, commit IDs per step, and a
per-forward trace of step, request ID, phase, chunk size and elapsed time.

## Acceptance rule

Defined before running:

- Every request is exact against the independent oracle in every run.
- Each request emits exactly its output budget.
- No callback or adapter-contract violation.
- Three trials per workload complete within the 90-second replay deadline.
- Raw results, environment, command and oracle tokens are preserved.
- The median metrics are recorded as the control for later experiments.
- No performance tuning begins until these conditions pass.

## Result and decision

Local foundation status (CPU tiny-model tests):

- Canary tokens: `[5, 2, 0, 7]`; tie at position 1 resolves to token 2; EOS 0 is
  emitted and generation continues to four tokens.
- Baseline matches the full-recompute oracle on all synthetic lifecycle tests.
- Cached 128-token-chunk oracle matches full recompute on the tiny model.
- 12 requests exercise the eight-active queue; 300-token prompts exercise
  non-aligned final chunks; output budgets 1, 2 and 64 pass.
- Fresh engine instances reproduce the same tokens for the same inputs.
- The driver rejects more than eight commits per request per step.
- The full public-input pipeline, including pressure trigger scheduling and the
  required result schema, passes on a tiny public-tokenizer model under both the
  local and pinned (Torch 2.12.0 / Transformers 5.15.1) environments.
- 26 automated tests pass under both environments.  The pinned environment was
  installed in a clean virtual environment; CUDA was unavailable there, so this
  is a dependency/API check, not a timing check.
- `public-inputs.json` produced by the local tokenizer and by the pinned
  environment has the same SHA-256
  (`ea026d4ba29da159beeea26b19eca70e92e01fba326f3819cf36811033354f25`).
- The practice runner completed one fresh Burst and one fresh Pressure replay on
  the tiny model under the pinned environment and reported
  `exactness gate passed for all measured runs`.  Those millisecond values are
  tiny-model plumbing checks and must not be used as benchmark evidence.
- The analyzer was exercised on those raw traces.  On the tiny-model Pressure
  run, the worst steady gap overlapped a step containing one 10.99 ms 128-token
  prefill forward and seven decode forwards totalling 11.83 ms; that run's
  forward split was 53.1% prefill and 46.9% decode.  The tiny-model Burst split
  was 41.4% prefill and 58.6% decode.  These numbers only prove that the
  attribution path works; they say nothing about Qwen on a T4 and must not be
  used to choose the Stage 1 mechanism.

T4 status: **pending**.  Run the command in `docs/t4_runbook.md`, then record the
commit SHA, environment, three raw runs, medians and exactness result here.  Do
not claim a T4 baseline before those artifacts exist.  In particular, the local
tiny-model step durations are not a substitute for the T4 traces.

Decision: keep the baseline unchanged and treat it as the last known-correct
checkpoint.  After the T4 gate passes, inspect the step traces and counters to
choose the smallest next experiment.  The two candidates are a fixed chunk-size
sweep (to test whether long prefills explain Pressure gaps) and a decode/prefill
ordering policy (to test whether queue order explains Burst TTFT).  Select one
based on measured bottleneck evidence, not on the paper reading list alone.
