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

T4 status: **passed** (`official_t4_measurement: true`).

- **Command:** `python scripts/run_practice.py --variants baseline --workloads burst,pressure --trials 3 --out results/stage0_baseline.json`
- **Colab commit SHA:** `0c2acdfa43da7db097fe1132cdfcb5e0540d6a64`
- **Environment:** `Tesla T4`, `torch 2.12.0+cu126`, `transformers 5.15.1`,
  `Qwen/Qwen2.5-1.5B` (`8faed761d45a263340a0528343f099c05c9a4323`),
  `torch.float16`, `sdpa`, `cuda 12.6`, `python 3.13.18`,
  `Linux-6.6.159+-x86_64-with-glibc2.39`
- **Artifact note:** summary medians and diagnostics below were captured directly
  from the Colab T4 notebook output; the raw per-trial JSON files
  (`results/stage0_baseline.json`, `results/raw/E00-stage0-baseline/...`) were
  generated on the Colab VM (`/content/drafts-on-two-clocks/results/`) and have
  not yet been copied into the local `results/` directory.

| Workload | Exact req / tok | Primary metric (3-trial median) | p50 / max TTFT (ms) | Makespan (ms) | Peak VRAM (MiB) |
| --- | --- | --- | --- | ---: | ---: |
| `burst` | `1.0` / `1.0` (`mismatches: []`) | `burst_p95_ttft_ms`: **8504.674 ms** | 2060.304 / 8504.674 | 11949.825 | 3071.03 |
| `pressure` | `1.0` / `1.0` (`mismatches: []`) | `pressure_p95_worst_gap_ms`: **386.987 ms** | 2900.415 / 12524.791 | 14047.531 | 3080.76 |

Median engine/driver diagnostics across the three trials:

- **Burst (`12` requests, `288` commits, `60` steps, `56` empty-arrival steps):**
  - `total_target_forward_count = 306` (`30` prefill, `276` decode, `max_decode_batch_size = 1`, `max_active_seen = 8`, `max_queue_length = 4`)
  - `forward_ms_total = 11937.189 ms`: **decode `10709.139 ms` (`89.7%`, ~`38.80 ms/fwd`)**, **prefill `1223.999 ms` (`10.3%`, ~`40.80 ms/fwd`)**
  - `host_ms_total = 11.345 ms`, `driver_wall_ms = 11949.92 ms`
- **Pressure (`12` requests, `320` commits, `67` steps, `64` empty-arrival steps):**
  - `total_target_forward_count = 360` (`52` prefill, `308` decode, `max_decode_batch_size = 1`, `max_active_seen = 8`, `max_queue_length = 6`)
  - `forward_ms_total = 14032.736 ms`: **decode `11960.883 ms` (`85.2%`, ~`38.83 ms/fwd`)**, **prefill `2071.853 ms` (`14.8%`, ~`39.84 ms/fwd`)**
  - `host_ms_total = 13.352 ms`, `driver_trigger_ms = 286.934 ms`, `driver_wall_ms = 14047.683 ms`

Decision: keep the baseline unchanged as the Stage 0 known-correct control
checkpoint.  The measured T4 diagnostics show that **decode serialization**
(`max_decode_batch_size = 1`, ~38.8 ms per single-request decode forward,
85–90% of total GPU time) dominates both Pressure worst gap (~310 ms of
serialized decodes + ~40 ms prefill per step) and Burst/Pressure queue-wait
TTFT, while 128-token prefill chunks are only 10–15% of forward time (~40 ms
per chunk) and host overhead is < 0.1%.  Therefore, Stage 1 should target
**exactness-preserving batched decode** (with an `ablation` toggle back to
serialized decode) rather than starting with a chunk-size sweep.
