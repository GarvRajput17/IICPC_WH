# T4 runbook · Stage 0

The official measurements must come from one Colab NVIDIA T4.  The local
repository can be tested on CPU with the tiny-model unit tests, but those are
not benchmark measurements.

## 1. Prepare the runtime

Select **Runtime → Change runtime type → T4 GPU**, then from the repository
root:

```bash
nvidia-smi
python benchmark/setup_t4.py
```

`setup_t4.py` removes TorchAudio, installs the pinned T4 requirements
(PyTorch 2.12.0+cu126, TorchVision 0.27.0+cu126, Transformers 5.15.1) and
verifies the Qwen2 import and a CUDA tensor operation.  Do not skip this check.

## 2. Prepare inputs

```bash
python benchmark/prepare_inputs.py --out public-inputs.json
```

This uses the pinned target tokenizer with `add_special_tokens=False`.  The
resulting `public-inputs.json` is also accepted from the repository if it is
already present.

## 3. Run the local correctness tests first

```bash
python -m unittest discover -s tests -t . -v
```

Expected: 26 tests pass.  This validates the canary, tie rule, EOS handling,
client lifecycle, oracle paths, pressure trigger, metrics and result schema on a
tiny CPU model.  It does not validate Qwen numerics on the T4.

## 4. Run the Stage 0 T4 baseline

```bash
python scripts/run_practice.py \
  --variants baseline \
  --workloads burst,pressure \
  --trials 3 \
  --out results/stage0_baseline.json
```

This performs the prescribed two-request warmup before each timed trial, resets
peak memory statistics after warmup, runs three fresh-state trials per workload,
then runs the independent cached 128-token-chunk oracle outside the timed region
and annotates every raw trial with its exactness comparison.  The default
`--chunk-size 128` is the supplied baseline.  A different chunk size is a later
experiment; it reaches all three Stage 0 aliases through the same adapter
config, but no mechanism comparison exists yet.  It writes:

```text
results/stage0_baseline.json
results/raw/E00-stage0-baseline/oracle_burst.json
results/raw/E00-stage0-baseline/oracle_pressure.json
results/raw/E00-stage0-baseline/baseline/burst_run1.json
...
results/raw/E00-stage0-baseline/baseline/pressure_run3.json
```

The following variants are supported by the runner but are aliases of the
baseline at Stage 0:

```bash
python scripts/run_practice.py --variants baseline,optimized,ablation ...
```

Do not submit such a file as the final `results/practice.json`; it contains no
real mechanism comparison.

## 5. Check the gate

The command exits 0 and prints:

```text
exactness gate passed for all measured runs
```

Then inspect `results/stage0_baseline.json`:

- `environment.gpu` must be `Tesla T4`.
- `environment.torch` must be `2.12.0+cu126`.
- `environment.transformers` must be `5.15.1`.
- `environment.target_revision` must match the pinned revision.
- Each workload's baseline `trials` must contain exactly three entries.
- `correctness.all_requests_exact` must be true for every workload.
- `metrics.makespan_ms`, Burst p95 TTFT and Pressure p95 worst gap must be
  present.
- `peak_allocated_mib` must be recorded for every trial.

Record the command, commit SHA and environment in
`docs/experiments/E00-stage0-baseline.md`.

## 6. Inspect the baseline before changing it

```bash
python scripts/analyze_results.py \
  results/raw/E00-stage0-baseline/baseline/burst_run1.json \
  results/raw/E00-stage0-baseline/baseline/pressure_run1.json
```

The analyzer prints, without modifying anything:

- engine counters: steps, empty-arrival steps, prefill/decode forwards, active
  and queue peaks, chunk-size histogram;
- the total prefill versus decode forward-time split;
- per-request prompt length, TTFT, queue wait, prefill/decode forwards and
  largest inter-token gap;
- the longest steps with their arrivals, committed request IDs and a
  per-forward breakdown (which request prefilled, chunk size, decode count and
  elapsed time);
- for Pressure, each steady stream's worst gap and the overlapping steps with
  the same forward breakdown.

Use this to decide whether the first mechanism experiment should target long
prefill chunks, admission/queue order, decode serialization or host overhead.
Do not select a mechanism from the paper reading list alone.

## 7. Optional stronger oracle check

The default oracle is the reference-style cached path with 128-token chunks.
For a small workload, the full-recompute oracle can be selected:

```bash
python scripts/run_practice.py \
  --variants baseline \
  --workloads burst \
  --trials 1 \
  --oracle-mode full \
  --out results/stage0_full_oracle_burst.json
```

Full recompute is O(n²) and is intentionally not the default for every public
request.  Use it as a spot check, not as the primary measurement.

## Troubleshooting

- **GPU is not a T4**: the runner exits unless `--allow-other-gpu` is passed.
  Debugging on another GPU is allowed, but do not present those timings as
  official.
- **Model loads as FP32 on CUDA**: the runner exits unless `--allow-non-fp16`.
  Fix the load path instead of bypassing the guard.
- **Exactness mismatch**: the raw run contains the first mismatching position.
  Compare its prompt prefix, position, cache offset, attention mask and logits
  before changing later tokens.  Do not tune performance until this is fixed.
- **90-second deadline**: inspect `diagnostics.driver.wall_ms` and the raw step
  trace.  The baseline may be slow, but a valid replay must still finish.
- **Pressure trigger missing**: ensure the four steady requests have at least
  four output tokens each and are released at time zero.
- **Tokenizer download fails**: the model/tokenizer are public; check the
  pinned revision and network access before the timed region.
