# Drafts on Two Clocks · Stage 0 foundation

Local inference-engine work for the IICPC Winter AI Hackathon 2026 challenge.
The target is pinned **Qwen/Qwen2.5-1.5B FP16** on one NVIDIA T4; the optional
draft is Qwen2.5-0.5B.

## Status

**Stage 0 — baseline and correctness foundation.**  Implemented and locally
tested:

- exact target-only greedy baseline (FIFO admission, 128-token prefill chunks,
  one request per forward);
- lowest-token-ID tie breaking and EOS-as-ordinary-token handling;
- synthetic adapter canary;
- synchronous replay driver with arrival gating, Pressure trigger handling,
  commit timestamping and callback guards;
- independent target-only oracle (cached reference-style and full-recompute
  modes);
- nearest-rank Burst/Pressure metrics and the required raw-results schema;
- tiny-model tests for long/non-aligned prefills, >8 queued requests, budgets
  1/2/64, empty-arrival steps, fresh-state repeatability and pressure timing;
- an end-to-end replay of the tokenized public inputs on a tiny Qwen2 model
  under both the local environment and the pinned Torch 2.12.0 / Transformers
  5.15.1 environment;
- a read-only trace analyzer for locating queues, long steps and steady-stream
  stalls after a measured run.

No performance mechanism has been added yet.  `optimized` and `ablation` are
aliases of the baseline control until the Stage 0 T4 gate passes.  There are no
fabricated T4 numbers in this repository.

## Quick start (CPU, no model download)

```bash
python -m unittest discover -s tests -t . -v
```

Expected: 26 tests pass.  These use a tiny random Qwen2 model to validate engine
lifecycle and measurement plumbing, not Qwen accuracy.

## T4 baseline run

On a Colab **T4** runtime, from the repository root:

```bash
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
python scripts/run_practice.py \
  --variants baseline \
  --workloads burst,pressure \
  --trials 3 \
  --out results/stage0_baseline.json
```

The runner:

1. checks exactly one T4 and FP16;
2. loads the pinned target revision;
3. performs the prescribed two-request warmup before each timed trial;
4. resets `torch.cuda.reset_peak_memory_stats()` after warmup;
5. runs three fresh-state trials per public workload;
6. compares every emitted token against an independent target-only oracle;
7. writes `results/stage0_baseline.json` and all raw trials under
   `results/raw/E00-stage0-baseline/`.

The command exits nonzero if any request is inexact.  Full instructions and
troubleshooting are in [`docs/t4_runbook.md`](docs/t4_runbook.md).

After a measured run, inspect the raw traces before choosing the next
mechanism:

```bash
python scripts/analyze_results.py \
  results/raw/E00-stage0-baseline/baseline/burst_run1.json \
  results/raw/E00-stage0-baseline/baseline/pressure_run1.json
```

It prints the prefill/decode forward-time split, per-request TTFT and queue
wait, prefill/decode forward counts, the longest steps with the request and
forward type responsible, and the steps that overlap each steady stream's worst
gap.  This is evidence gathering, not tuning.

The eventual final-submission command (valid only after a real mechanism and
ablation exist) is:

```bash
python scripts/run_practice.py \
  --variants baseline,optimized,ablation \
  --workloads burst,pressure \
  --trials 3 \
  --out results/practice.json
```

## One baseline step

`engine.step(arrivals, emit)`:

1. validates and enqueues due arrivals;
2. admits FIFO up to `max_active` (8);
3. advances every already-decoding request by one token in admission order;
4. runs one 128-token prefill chunk for the oldest request still prefilling;
5. commits the first token from the final prefill chunk's logits.

Every request emits exactly its output budget, even after EOS.  Commits happen
synchronously inside `step`.  Each request owns a private KV cache; the last
committed token is fed into the next decode forward.  A fresh engine is created
for every timed trial.

See [`docs/architecture.md`](docs/architecture.md) for cache/position handling,
exactness invariants, driver semantics and diagnostics.

## Why Stage 0 comes first

The scoring is dominated by exact greedy output, then Burst p95 TTFT and
Pressure p95 worst inter-token gap.  Before testing chunk sizes, scheduling,
prefix reuse, batching or speculation, the baseline must prove:

- every token matches the independent oracle;
- the replay timestamps and Pressure trigger are correct;
- all three trials are repeatable and preserved;
- the 90-second deadline and GPU memory limits are respected.

Only then can the step traces show whether long prefills, queue order, decode
serialization or host overhead is the actual bottleneck.

## Repository map

| Path | Purpose |
| --- | --- |
| `submission.py` | Judge adapter exporting `make_engine` |
| `engine/baseline.py` | FIFO baseline scheduler and step lifecycle |
| `engine/model_runner.py` | Single-request target forward with KV cache |
| `engine/greedy.py` | Exact lowest-ID argmax |
| `engine/driver.py` | Arrival release, trigger, callback timestamps |
| `engine/oracle.py` | Independent greedy oracle and comparison |
| `engine/metrics.py` | Nearest-rank TTFT/ITL/worst-gap metrics |
| `engine/report.py` | Required result schema and three-trial medians |
| `scripts/run_practice.py` | T4 practice replay and artifact writer |
| `scripts/analyze_results.py` | Read-only raw-trace bottleneck summary |
| `tests/` | Canary, engine, oracle, metrics, pressure and report tests |
| `docs/architecture.md` | Design and exactness invariants |
| `docs/experiments/E00-stage0-baseline.md` | Stage 0 experiment card |
| `docs/t4_runbook.md` | Colab T4 commands and gate checklist |
| `benchmark/` | Supplied tokenizer/setup helpers |
| `public-workloads.json` | Supplied public practice workloads |

## Stage plan

- **Stage 0 (now):** baseline, canary, oracle, timestamps, raw results.
- **Stage 1/2 (after the T4 gate):** choose the smallest next experiment from
  measured evidence — fixed chunk sizes and/or decode/prefill ordering.  One
  mechanism, one falsifiable hypothesis, one ablation.
- **Later:** exact prefix reuse, adaptive chunking, batching, and only then
  speculative decoding if profiling justifies it.  No RL is planned before the
  simple rules are measured.

## Participant kit

The original kit files remain: [`problem-statement.md`](problem-statement.md),
[`evaluation.md`](evaluation.md), [`public-workloads.json`](public-workloads.json),
[`adapter-canary.json`](adapter-canary.json), [`colab.ipynb`](colab.ipynb) and
the scripts under `benchmark/`.  The target checkpoint is pinned at revision
`8faed761d45a263340a0528343f099c05c9a4323`.
