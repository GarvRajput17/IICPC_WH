# Game Plan: Exact, Low-Latency LLM Inference on One T4

**Challenge:** IICPC Winter AI Hackathon 2026 --- *Drafts on Two
Clocks*\
**Purpose:** Agent-ready research and experimentation plan.\
**Operating mode:** Establish correctness and evidence first. Do not
begin with a complex implementation.

## 0. Mission

Build a local inference engine for the pinned Qwen2.5-1.5B FP16 target
on one NVIDIA T4. Improve two competing objectives:

-   **TTFT (time to first token):** arrival-to-first-committed-token
    latency for new requests.
-   **Inter-token latency (ITL/TBT):** time between committed tokens for
    already-streaming requests.

The engine supports up to eight active requests and queues excess
arrivals. Qwen2.5-0.5B is an optional draft model, running on the same
GPU.

### Non-negotiable principles

1.  **Correctness before speed.** Every committed token must equal the
    target model's greedy argmax at that position.
2.  **Measure before tuning.** Reproduce the supplied baseline and
    identify the bottleneck first.
3.  **One mechanism per experiment.** Each experiment needs one
    falsifiable hypothesis and one ablation.
4.  **Keep a known-correct checkpoint.** Never overwrite the baseline.
5.  **Do not overfit.** No request-ID heuristics, fixture detection,
    future-arrival inspection, or hidden-workload inference.
6.  **Do not assume paper results transfer.** Published speedups come
    from different models, GPUs, concurrency levels, and workloads.
7.  **Research first.** Agents must explain a mechanism, its risks, and
    its experiment plan before implementing it.

**Success:** exact output on all requests; improved Burst p95 TTFT;
improved Streaming Pressure p95 worst inter-token gap; no scoring-guard
violations; reproducible baseline/optimized/ablation evidence; a clear
technical explanation.

------------------------------------------------------------------------

## 1. Scoring priorities

  -------------------------------------------------------------------------
  Criterion                       Points Importance       Implication
  ---------------- --------------------- ---------------- -----------------
  Exact greedy                        30 **Critical /     Any token
  output                                 hard gate**      mismatch
                                                          invalidates
                                                          latency
                                                          eligibility for
                                                          that trace.

  Burst p95 TTFT                      20 **Very high**    Reduce tail
                                                          first-token
                                                          latency across
                                                          all requests.

  Pressure p95                        20 **Very high**    Prevent new
  worst                                                   prefills from
  inter-token gap                                         stalling ongoing
                                                          streams.

  Reproducible                        20 **High**         Rerunnable
  experiment and                                          command, raw
  analysis                                                results,
                                                          controlled
                                                          ablation,
                                                          credible
                                                          interpretation.

  Live technical                      10 **High**         Explain the
  check                                                   mechanism and
                                                          demonstrate it on
                                                          a fresh
                                                          mini-trace.
  -------------------------------------------------------------------------

### 1.1 Latency eligibility gates

**Burst** - All requests must be exact in all three optimized runs. -
Median optimized makespan must be at most **125%** of baseline median
makespan. - Primary metric: nearest-rank p95 TTFT across every request.

**Streaming Pressure** - All requests must be exact in all three
optimized runs. - Both median p95 TTFT and median makespan must be at
most **125%** of their respective baseline medians. - Primary metric:
nearest-rank p95 across the four designated steady streams' *per-stream
maximum inter-token gaps*.

For each eligible trace:

`trace_points = 20 × min(1, baseline_median / (2 × optimized_median))`

Four hidden traces per family are averaged equally. A 2× improvement
reaches the per-trace cap. Baseline parity gives about half the latency
points if exactness and guards pass. A large win on one public trace
does not guarantee a good hidden-suite result.

**Strategy:** seek robust improvements across varied traces, not
spectacular results on one fixture. Correctness and guardrails outrank
raw speed.

------------------------------------------------------------------------

## 2. Workload and baseline

### 2.1 Why there are two clocks

  ------------------------------------------------------------------------
  Family                  Scored quantity          Main source of pain
  ----------------------- ------------------------ -----------------------
  Burst                   p95 of                   Long prompts
                          arrival-to-first-token   monopolizing GPU time,
                          latency across all       queue order, prefill
                          requests                 scheduling

  Streaming Pressure      p95 of four steady       Long prefill or
                          streams' individual      oversized work delaying
                          worst inter-token gaps   decode
  ------------------------------------------------------------------------

Prioritizing new requests may improve TTFT while pausing streams.
Prioritizing decode protects streams while leaving new requests waiting.
Chunked prefill creates scheduling opportunities but too-small chunks
add overhead.

### 2.2 Supplied baseline

The reference baseline: 1. Admits FIFO up to eight active requests. 2.
In each step, advances every already-decoding request by one token in
admission order. 3. Then processes one 128-token prefill chunk for the
oldest request still in prefill. 4. Uses one request per forward. 5.
Commits the first token from the final prefill chunk's logits.

Reproduce this exactly before comparing alternatives.

### 2.3 Public workloads

**Burst:** 12 requests, 24 output tokens each; arrivals at 0/80/160/240
ms; prompt lengths 128--512 tokens. Some public topics repeat, creating
opportunities to study exact shared-prefix reuse.

**Streaming Pressure:** four steady streams start at zero, each with 128
prompt tokens and 48 output tokens. The first fourth-token commit among
them triggers later arrivals: two 768-token prompts at each of
0/40/100/160 ms after the trigger. Each long request generates 16
tokens. The engine does not receive a steady-stream label.

The public pair is for practice. Hidden traces vary request counts,
prompt/output lengths, arrivals, contents, and prefix relationships.

### 2.4 Official envelope

-   Burst: 1--24 requests.
-   Pressure: 5--24 requests, including four designated steady streams.
-   Prompt length: 1--768 target-tokenizer IDs.
-   Output budget: 1--64 tokens; steady streams: 12--64.
-   Release offsets: 0--5,000 ms; simultaneous and irregular arrivals
    allowed.
-   At most eight active requests; queue the rest.
-   Prompts may be repeated, share prefixes, be near-matches, diverse,
    or non-aligned in length.
-   Replay deadline: 90 seconds.

------------------------------------------------------------------------

## 3. Evaluation methodology

Every agent must follow this protocol. Deviations are exploratory only
and must not be presented as official comparisons.

### 3.1 Fixed environment

Record for every run: - GPU model and memory. - Python, PyTorch, CUDA,
Transformers, and TorchVision versions. - Target model and pinned
revision. - Precision and attention implementation. - Git commit SHA and
experiment configuration. - Variant (baseline, optimized, ablation). -
Runtime errors and peak GPU memory.

Use the prescribed Colab T4 environment for final practice measurements.
Do not compare different GPUs as if they were equivalent.

### 3.2 Run protocol

For each workload and variant:

1.  Start with fresh engine, request, and KV state.
2.  Perform the prescribed warmup outside the timed replay.
3.  Start a host monotonic clock.
4.  Pass only arrivals that are due, in scheduled order; break ties by
    fixture order.
5.  Timestamp each committed token inside the synchronous `emit`
    callback.
6.  Continue until every request emits its full token budget.
7.  Save per-request/per-token timestamps, token IDs, and diagnostic
    counters.
8.  Repeat for **three runs**, each with fresh state.

Use the median of the three run-level metric values. Preserve all raw
runs; never report only the best run.

### 3.3 Required variants

-   **Baseline:** supplied FIFO / 128-token chunk behaviour.
-   **Optimized:** baseline plus the one mechanism being tested.
-   **Ablation:** same code path with that mechanism disabled or
    replaced by its control.

The ablation must isolate one mechanism. Keep workload, hardware, model,
and measurement protocol fixed.

### 3.4 Required metrics

**Score metrics** - Exact request fraction and exact token fraction. -
Burst p50/p95/max TTFT. - Pressure p95 of the four steady streams' worst
inter-token gaps. - Pressure p50/p95 TTFT across all requests. -
Makespan.

**Diagnostic metrics** - Per-request TTFT and per-token timestamps. -
Per-request ITL distribution: p50, p95, max. - Prefill and decode
forward duration. - Number of prefill chunks and chunk sizes. - Decode
batch size / number of streams advanced per step. - Queue length and
admission wait over time. - Prompt tokens computed/reused, cache hit
length/rate. - Target/draft forward counts and speculative accept/reject
counts. - Peak allocated/reserved GPU memory. - Host scheduling time
versus GPU forward time.

Judge timestamps are authoritative. Diagnostic counters explain why a
metric changed; they do not replace the scored measurements.

### 3.5 Experimental discipline

-   Report all three runs, median, and range.
-   Compare on the same environment and workload.
-   Change one tuning dimension at a time.
-   Do not declare a win if the difference is within observed noise.
-   Re-run correctness after every performance-affecting change.
-   Save raw JSON/CSV and exact config.
-   Never silently drop a slow or failed run.

------------------------------------------------------------------------

## 4. Research roadmap: basic to advanced

The sequence is deliberate. Complete each stage's experiment and
decision before moving on.

### Stage 0 --- Baseline and correctness foundation

**Priority: P0 / mandatory**

**Question:** Can we reproduce the reference behaviour, timestamps, and
oracle outputs?

Tasks: - Understand `step(arrivals, emit)` and request lifecycle. -
Reproduce the target-only baseline. - Validate the synthetic adapter
canary, including argmax ties and EOS. - Confirm EOS does not end the
required output budget. - Compare tokens position-by-position against
the independent oracle. - Confirm synchronous callback behaviour and the
per-step commit limit. - Confirm fresh KV/request state for each timed
trial.

Test: - Single short request; single long request. - Simultaneous
requests and irregular arrivals. - More than eight total requests. -
Non-aligned prompt lengths. - Output budgets 1, 2, and maximum. - Early
EOS. - Empty-arrival steps while work remains.

**Pass gate:** exact baseline, repeatable measurements, no adapter
violations. No performance tuning before this gate.

### Stage 1 --- Simple scheduling policies

**Priority: P1 / high expected value, low complexity**

#### 1A. Decode-first versus prefill-first ordering

Hypothesis: protecting active decode reduces Pressure worst gaps, while
giving prefills more GPU time improves Burst TTFT.

Compare: - Supplied baseline order. - Decode-first with a bound on
prefill starvation. - More aggressive prefill opportunity with a bound
on decode starvation.

Measure Pressure worst-gap p95, Burst p95 TTFT, makespan, queue wait,
and decode stalls around prefill.

Risk: pure decode-first can starve new requests; pure prefill-first can
stall streams.

#### 1B. FIFO versus shortest-prompt-first

Hypothesis: serving cheap prefills early may lower typical TTFT and
clear the queue faster.

Compare: - FIFO. - Shortest prompt first (SPF). - Longest prompt first
as a diagnostic control. - A bounded policy that permits short jobs to
move ahead but prevents indefinite starvation.

Measure p50/p95/max TTFT, maximum wait by prompt length, makespan, and
Pressure worst gap.

Risk: SPF may improve median while repeatedly postponing long prompts
and damaging p95.

#### 1C. Admission control

Hypothesis: limiting concurrent prefills may reduce memory pressure and
protect active streams.

Compare: - FIFO admission up to eight active. - Separate active-prefill
limit while decode continues. - Queue-aware admission using observed
prompt length and current active work.

Measure admission wait, TTFT, peak memory, decode gaps, throughput, and
makespan.

Risk: lower concurrency may waste GPU capacity or increase completion
time.

**Stage 1 decision:** retain only policies that improve a target metric
without violating exactness or score guards.

### Stage 2 --- Fixed chunked prefill

**Priority: P1 / strongest direct fit**

Research basis: Sarathi-Serve (OSDI 2024) introduces chunked prefills
and stall-free scheduling to reduce disruption from long prefills while
maintaining useful batching. Its published results use different
models/hardware; use the mechanism, not its speedup as a forecast.

**Idea:** split a long prompt into smaller prefill chunks. Between
chunks, the scheduler can run decode work or other requests. A 768-token
prompt, for example, could be six 128-token chunks.

Test fixed chunk sizes: - 32, 64, 128, 256, and full-prompt prefill. -
Each size independently. - Mixed prompt lengths and non-aligned final
chunks. - Decode interleaving between prefill chunks. - Co-batching
prefill and decode only if safely supported.

Hypotheses: - Smaller chunks reduce the longest uninterrupted prefill
interval and may improve Pressure gaps. - Larger chunks reduce
scheduling/kernel overhead and may improve Burst TTFT or makespan. - An
intermediate size may balance both.

Measure Burst p95 TTFT, Pressure worst-gap p95, per-stream timeline
around prefills, chunk duration, forward count, utilization, makespan,
and memory.

Correctness risks: final prompt state, position IDs, attention masks,
cache offsets, chunk boundaries, and first-token logits must match
target-only execution exactly.

**Ablation:** selected chunked variant versus the original baseline with
chunking disabled.

**Do not begin with RL.** First establish whether fixed chunking
provides measurable value.

### Stage 3 --- Adaptive chunk sizing

**Priority: P2 / promising after fixed chunking**

Research basis: DRLServe (ECAI 2025 proceedings; first published online
in 2026) proposes resource/task-aware adaptive chunking using a
reinforcement-learning policy. Its evaluation uses larger models and
much higher concurrency than this challenge.

Start with simple rules, not RL.

Potential observable inputs: - Active decoding request count. - Queue
length. - Current prompt's remaining prefill tokens. - Decode batch
size. - Recent prefill/decode iteration durations. - Available GPU
memory / cache pressure.

Hypothesis examples: - If active streams exist and recent decode gaps
are high, use smaller chunks. - If no streams are decoding and the queue
is long, use larger chunks. - If the queue is nearly empty, avoid tiny
chunks. - Select from a small set of measured chunk sizes.

Protocol: 1. Use the best fixed chunk size as control. 2. Add one rule
at a time. 3. Tune thresholds on public data only. 4. Freeze the policy
and test on synthetic traces with varied lengths/arrivals. 5. Compare
against fixed-size chunking on both workload families.

Only consider RL if fixed chunking and simple rules are understood,
there is diverse training data, hidden fixtures are not used, policy
overhead is small, and robustness is demonstrated.

**Ablation:** adaptive policy versus same engine forced to use the
default fixed chunk size.

Risk: overfitting two public traces, host overhead, and opaque
decisions.

### Stage 4 --- Exact prefix KV-cache reuse

**Priority: P1/P2 / high potential when prefixes repeat**

**Idea:** prefill computes key/value (KV) states for prompt tokens. If a
later request starts with the exact same token prefix, reuse compatible
KV state instead of recomputing that prefix.

Start with: 1. Exact full-prompt duplicate within the same replay. 2.
Exact shared prefix with a longer prompt. 3. Different prefix lengths.
4. Near-match prompts that must not share state. 5. Cache misses and
eviction.

Correctness requirements: - Cache keys represent exact token identity
and relevant model/position semantics. - Reuse only same target model,
precision, and compatible positional context. - Never reuse across
independent timed trials. - Similar text or near-matching tokens are not
a cache hit. - Append uncached suffix correctly; preserve positions and
masks. - Verify every output token against the oracle.

Measure prefix tokens reused, prefill tokens computed, hit rate/length,
TTFT by hit group, GPU memory, eviction count, and exactness on
no-prefix workloads.

Ablations: - Cache disabled. - Exact full-prompt cache only. - Longest
exact-prefix reuse.

Research: - **PEEK (2026 preprint):** groups queued requests by shared
prefixes, prioritizes cluster pioneers, protects useful cache blocks,
and uses multi-lane scheduling. Its evaluation uses SGLang/vLLM and up
to four H100s; speedups do not transfer directly. - **Fairway (2026
preprint):** balances prefix-reuse priority with fairness to avoid
starving expensive prefills. - **CacheBlend (EuroSys 2025):** reuses
non-prefix cached knowledge with selective recomputation. This is more
complex and not automatically safe under exact per-token greedy output.
Treat as a research reference, not an early implementation target.

### Stage 5 --- Queue-aware prefix scheduling and fairness

**Priority: P2 / only after exact cache reuse works**

Question: when queued requests have different amounts of reusable prefix
state, which should run next?

Compare: - FIFO. - Maximum cache-hit length first. - Minimum estimated
remaining prefill work first. - Fairness-aware reuse priority that
bounds cache-miss waiting time.

Extract the small-system principle from Fairway and PEEK; do not
reproduce their full serving architectures.

Measure Burst p95/max TTFT, TTFT by cache-hit length, longest wait for
cache misses, Pressure worst-gap p95, makespan, and cache hit rate.

Ablation: - Same cache with FIFO. - Same cache with reuse-priority. -
Same cache with fairness bound enabled.

Risk: reuse-first can starve requests with no cache hit. Median gains
may hide poor tail behaviour; the score uses p95.

### Stage 6 --- Decode batching and execution-shape tuning

**Priority: P2 / profile first**

Explore: - Batching multiple decode requests in one forward where
supported. - Batch composition and padding behaviour. - Avoiding
excessive tiny forwards. - Scheduling decode batches around prefill
chunks. - Reducing Python/host overhead.

Hypothesis: decode batching can reduce per-token overhead, but
large/slow iterations may worsen worst inter-token gaps.

Measure per-forward latency by batch size, per-request ITL, Pressure
worst-gap p95, TTFT, makespan, padding waste, and memory.

Correctness risks: batch-specific floating-point behaviour may alter
argmax; masks, cache positions, and sequence lengths must be right.
Recheck exactness after every batching change.

### Stage 7 --- Speculative decoding / draft verification

**Priority: P3 / advanced and high risk on one T4**

Optional draft: Qwen2.5-0.5B. Target: Qwen2.5-1.5B. Both use the same
GPU.

**Idea:** the draft proposes future tokens; the target verifies them.
Only tokens exactly consistent with target greedy decisions may be
committed. Rejected proposals require correct rollback/recovery.

Potential benefit: multiple tokens may be committed per target
verification pass.

Potential costs: - Draft and target compete for the same T4 compute and
memory bandwidth. - Draft execution adds overhead. - Acceptance may be
low. - Verification and rollback add complexity. - The challenge scores
TTFT and worst stream gaps, not only decode throughput.

Experiment sequence: 1. Measure target-only decode latency. 2. Measure
draft proposal cost. 3. Measure target verification cost for proposal
lengths 2, 4, and 8. 4. Measure acceptance rate by position. 5. Compare
target-equivalent committed tokens per millisecond. 6. Test idle and
concurrent-prefill conditions. 7. Determine whether speculation changes
TTFT or only post-first-token decode. 8. Verify exact sequence and
rollback.

Metrics: proposed/accepted/rejected tokens, acceptance by speculative
position, target verification time, draft time, net committed tokens/ms,
TTFT, worst gap, makespan, and peak memory.

Ablation: speculation disabled versus enabled at each tested proposal
length.

**Draft tokens are never committed merely because the draft produced
them.** Every committed token must be justified by target verification.
Reject the method if exactness cannot be guaranteed.

### Stage 8 --- Storage-backed KV cache and disaggregated serving

**Priority: P4 / likely low fit; research-only unless profiling
justifies it**

Cake studies overlapping KV computation and cache loading. Mooncake and
WindServe explore larger disaggregated or multi-GPU serving
architectures.

This challenge has one T4 and prompts capped at 768 tokens. Storage
tiers, CPU/SSD KV loading, and prefill/decode GPU disaggregation may add
more overhead than value.

Only test a lightweight version if profiling proves KV memory pressure
is a bottleneck and transfer/serialization costs are lower than
recomputation. Do not reproduce a multi-node architecture for this
benchmark.

------------------------------------------------------------------------

## 5. Research reading list

Read full papers, not only abstracts. Record publication status, model,
GPU count/type, workload, concurrency, baseline, and metric. Distinguish
TTFT, time per output token, inter-token latency, throughput, and
end-to-end latency.

  ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Paper                                                                                                                                                            Mechanism to extract    Fit
  ---------------------------------------------------------------------------------------------------------------------------------------------------------------- ----------------------- -----------------------
  [Orca / iteration-level scheduling, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)                                                         Schedule at iteration   Foundational
                                                                                                                                                                   boundaries, not only    
                                                                                                                                                                   request boundaries      

  [Sarathi-Serve, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal)                                                                        Chunked prefill and     **High**
                                                                                                                                                                   stall-free scheduling   

  [DRLServe, ECAI 2025 proceedings](https://doi.org/10.3233/FAIA250867)                                                                                            Adaptive chunk size     **Medium-high**
                                                                                                                                                                   from runtime            
                                                                                                                                                                   load/resource state     

  [Cake, ICML 2025](https://proceedings.mlr.press/v267/jin25d.html)                                                                                                Overlap KV computation  Low-medium
                                                                                                                                                                   and cache loading       

  [CacheBlend, EuroSys                                                                                                                                             Non-prefix cache reuse  Low initially
  2025](https://www.microsoft.com/en-us/research/publication/you-only-prefill-once-combining-cached-knowledge-for-large-language-model-serving-with-cacheblend/)   with selective          
                                                                                                                                                                   recomputation           

  [PEEK, 2026 preprint](https://arxiv.org/abs/2607.02525)                                                                                                          Queue-level prefix      **Medium-high** if
                                                                                                                                                                   grouping, cache-aware   prefixes repeat
                                                                                                                                                                   admission, fairness     

  [Fairway, 2026 preprint](https://arxiv.org/abs/2611.02082)                                                                                                       Balance prefix-reuse    **High conceptually**
                                                                                                                                                                   priority and tail       for p95 TTFT
                                                                                                                                                                   fairness                

  [Mooncake, FAST 2025](https://www.usenix.org/conference/fast25/presentation/qin)                                                                                 KV-centric              Low
                                                                                                                                                                   disaggregated cache     
                                                                                                                                                                   architecture            

  [WindServe, ISCA 2025](https://doi.org/10.1145/3695053.3730999)                                                                                                  Disaggregated           Low
                                                                                                                                                                   prefill/decode and      
                                                                                                                                                                   stream scheduling       
  ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Agent interpretation rules: - Say "the authors report X under their
setup," never "we should get X." - "No quality degradation" is not proof
of exact greedy token equality. - Extract the smallest mechanism
testable under this challenge's contract. - Record
hardware/model/workload differences and explain why they limit
transferability.

------------------------------------------------------------------------

## 6. Prioritisation framework

Score each candidate from 1 to 5. A higher score is better; for
complexity and risk, 5 means simpler/safer.

  ------------------------------------------------------------------------
  Criterion                                   Weight Scoring question
  --------------------- ---------------------------- ---------------------
  Expected score impact                          25% Can it improve Burst
                                                     TTFT or Pressure
                                                     worst-gap?

  Exactness safety                               25% Can exact
                                                     target-greedy output
                                                     be preserved and
                                                     verified?

  Fit to T4 + Qwen 1.5B                          15% Does it suit one T4
                                                     and 1--768 token
                                                     prompts?

  Research evidence                              10% Is there credible
                                                     support for the
                                                     mechanism?

  Implementation                                 10% Can it be isolated
  simplicity                                         and debugged?

  Measurement clarity                            10% Can counters and
                                                     ablation identify its
                                                     effect?

  Hidden-workload                                 5% Will it generalize
  robustness                                         beyond public
                                                     examples?
  ------------------------------------------------------------------------

`priority_score = sum(weight × criterion_score / 5)`

**Hard veto:** reject any method that cannot guarantee exact outputs,
violates the adapter contract, relies on hidden-fixture inference, or
exceeds runtime/memory limits, regardless of weighted score.

Suggested order: 1. Correct baseline and measurement. 2. Fixed chunked
prefill. 3. Simple decode/prefill scheduling. 4. Exact prefix cache. 5.
Adaptive chunk-size rules. 6. Fairness-aware prefix scheduling. 7.
Decode batching. 8. Speculative decoding. 9. Storage/disaggregation.

This is an initial research order, not a claim that later ideas are
inherently worse. Reorder only when measurements identify a different
bottleneck.

------------------------------------------------------------------------

## 7. Experiment card required before coding

Every agent must submit this card before implementation.

### Experiment ID and title

Unique ID, e.g. `E02-fixed-chunk-64`.

### Hypothesis

One falsifiable sentence. Example: "Reducing prefill chunk size from 128
to 64 tokens will reduce Pressure worst inter-token gap, with some
additional forward overhead."

### Mechanism

What changes in the inference path? What remains unchanged?

### Expected effect

Which primary metric should improve? Which metric may regress?

### Control

Exact baseline or previous best variant.

### Ablation

The one mechanism to disable or replace.

### Correctness risks

Token IDs, positions, masks, cache state, output ordering, callback
timing, output count.

### Workloads

Public Burst, public Pressure, and relevant synthetic cases.

### Measurements

Score metrics and diagnostic counters.

### Acceptance rule

Define before running: - Exact output in all runs. - No eligibility
guard failure. - Improvement larger than observed run-to-run noise. - No
unacceptable regression in the other family. - Improvement persists
across more than one workload shape.

### Result and decision

Commit SHA, config, three raw runs, median/range, correctness result,
explanation, and keep/reject/investigate decision.

------------------------------------------------------------------------

## 8. Synthetic stress tests

Create deterministic workloads varying one dimension at a time. Save
seeds and generated requests.

  -----------------------------------------------------------------------
  Test                    Variation               What it tests
  ----------------------- ----------------------- -----------------------
  No sharing              Unrelated prompt tokens Cache overhead without
                                                  hits

  Exact duplicates        Repeated identical      Best-case exact cache
                          prompts                 reuse

  Shared prefixes         Short/long common       Prefix reuse value
                          prefixes                

  Near matches            One early/late token    Cache-key correctness
                          differs                 

  Long-prefill pressure   Long prompts during     Worst-gap protection
                          decode                  

  Short bursts            Many short prompts      Queue policy and TTFT
                          together                

  Irregular arrivals      Non-periodic releases   Robustness

  Non-aligned lengths     Lengths not divisible   Final chunk and
                          by chunk size           positions

  Mixed output budgets    Short and long          Fairness and makespan
                          generations             

  Queue overflow          More than eight total   Admission and waiting
                          requests                

  Prefill-only            No active decode        Avoiding wasted decode
                                                  protection

  Decode-heavy            Many active streams,    Decode
                          few new prompts         batching/scheduler
                                                  overhead
  -----------------------------------------------------------------------

Synthetic tests supplement; they do not replace the required public
workload report.

------------------------------------------------------------------------

## 9. Correctness checklist

Run after every meaningful change.

**Token correctness** - \[ \] Exactly the requested number of tokens per
request. - \[ \] Every token equals independent target-only greedy
oracle at that position. - \[ \] Lowest token ID wins argmax ties. - \[
\] EOS is ordinary; continue to full token budget. - \[ \] Draft tokens
are target-verified before commit.

**Driver contract** - \[ \] Process requests only after arrival. - \[ \]
Never inspect future arrivals. - \[ \] Never infer workload identity
from IDs or fixture patterns. - \[ \] Call `emit` synchronously inside
`step`. - \[ \] No more than eight commits per request per `step`. - \[
\] Empty-arrival steps still progress active/queued work. - \[ \] Do not
buffer ready tokens to manipulate timestamps.

**Cache and positions** - \[ \] Exact token-prefix match and compatible
model/position semantics. - \[ \] No KV state across independent
trials. - \[ \] Correct position IDs, masks, offsets, and chunk
boundaries. - \[ \] Eviction never removes state still needed by active
work. - \[ \] Near-match prompts never produce false hits.

**Runtime** - \[ \] One assigned NVIDIA T4. - \[ \] Pinned target
revision and FP16. - \[ \] No outbound inference calls after timing
starts. - \[ \] Every trace completes within 90 seconds. - \[ \] GPU
memory remains within limits.

------------------------------------------------------------------------

## 10. Results schema and report

Maintain machine-readable results for every run. Minimum example:

``` json
{
  "experiment_id": "E02-fixed-chunk-64",
  "git_commit": "commit-sha",
  "variant": "optimized",
  "workload": "pressure",
  "run_index": 1,
  "environment": {
    "gpu": "NVIDIA T4",
    "target_model": "Qwen/Qwen2.5-1.5B",
    "precision": "fp16"
  },
  "config": {"prefill_chunk_size": 64},
  "correctness": {
    "all_requests_exact": true,
    "exact_request_fraction": 1.0,
    "mismatched_tokens": 0
  },
  "metrics_ms": {
    "burst_p95_ttft": null,
    "pressure_p95_worst_gap": 0.0,
    "pressure_p95_ttft": 0.0,
    "makespan": 0.0
  },
  "diagnostics": {
    "prefill_forward_count": 0,
    "decode_forward_count": 0,
    "prefix_tokens_reused": 0,
    "peak_allocated_gpu_mib": 0
  }
}
```

These are schema examples, not measurements. Use `null` for metrics not
applicable to a workload.

Required comparison:

  -------------------------------------------------------------------------
  Variant     Exact?        p95 TTFT     Pressure     Makespan Peak GPU MiB
                                        worst-gap              
                                              p95              
  ----------- --------- ------------ ------------ ------------ ------------
  Baseline                                                     

  Optimized                                                    

  Ablation                                                     
  -------------------------------------------------------------------------

For each experiment answer: 1. Which metric improved, and by how much?
2. Did the other benchmark family regress? 3. Did makespan or TTFT guard
disqualify it? 4. Was every request exact in every run? 5. Which
counter/timeline explains the change? 6. Which workload shape regressed
most? 7. What is now the likely bottleneck? 8. Does it generalize to
synthetic workloads? 9. What is the next smallest experiment to test the
explanation?

------------------------------------------------------------------------

## 11. Agent roles and parallel workflow

**Agent A --- Baseline/correctness owner** - Owns oracle comparison,
adapter contract, baseline replay, regression tests. - Reviews
correctness risks of all changes. - Maintains last known-correct commit.

**Agent B --- Scheduling researcher** - Studies FIFO, shortest-prefill,
admission, decode priority, and fairness. - Produces experiment cards
and policy comparisons. - Does not modify cache/speculation code.

**Agent C --- Chunking researcher** - Studies Sarathi-Serve and
DRLServe. - Tests fixed sizes first, then simple adaptive rules. -
Reports prefill/decode timeline evidence.

**Agent D --- KV-cache researcher** - Studies exact prefix reuse, PEEK,
and Fairway. - Proves exact matching and safe reuse before queue-aware
scheduling.

**Agent E --- Speculative decoding researcher** - Studies draft/verify
mechanics and same-GPU overhead. - Measures proposal/verification cost
and acceptance. - Must prove exactness before performance claims.

**Integrator / experiment lead** - Selects next experiment using the
prioritisation framework. - Merges isolated, tested changes only. - Runs
baseline/optimized/ablation. - Maintains results ledger and final
report.

Parallel-work rules: - Agents must not independently edit the same core
engine files. - Research agents return paper notes, pseudocode,
experiment card, and risks before code. - Keep each mechanism behind a
configuration switch. - Do not combine mechanisms until each has an
isolated result. - Run the full correctness suite after integration.

------------------------------------------------------------------------

## 12. Execution sequence and deliverables

### Phase A --- Foundation

1.  Read participant brief, scoring rules, adapter interface, and
    canary.
2.  Reproduce baseline on T4.
3.  Save baseline results for both public workloads.
4.  Verify exact output and timestamp collection.
5.  Build synthetic workload generation and result logging.

**Deliverable:** known-correct baseline, raw results, repeatable
command.

### Phase B --- Low-complexity scheduling

6.  Compare FIFO with a small set of scheduling policies.
7.  Measure starvation and tail latency.
8.  Keep a policy only if robust and eligible.

**Deliverable:** scheduling report with ablation.

### Phase C --- Chunked prefill

9.  Sweep fixed chunk sizes.
10. Inspect prefill/decode timelines.
11. Select a size based on both families.
12. Compare simple adaptive rules against fixed-size control.

**Deliverable:** chunking report and selected policy.

### Phase D --- Prefix reuse

13. Implement exact-prefix detection and safe reuse.
14. Test duplicates, shared prefixes, near matches, and misses.
15. Measure with and without prefix sharing.
16. Add fairness-aware ordering only if reuse is beneficial.

**Deliverable:** cache tests, hit counters, and ablation.

### Phase E --- Advanced options

17. Profile the remaining bottleneck.
18. Decide whether decode batching or speculation is justified.
19. Prototype one advanced mechanism at a time.
20. Reject mechanisms whose T4 overhead exceeds their benefit.

**Deliverable:** measured go/no-go decision.

### Phase F --- Final candidate

21. Freeze the best integrated design.
22. Run baseline, optimized, and ablation on both public workloads,
    three runs each.
23. Verify every output exactly.
24. Generate raw `practice.json` and final report.
25. Rehearse a fresh mini-trace and explain mechanism, trade-offs, and
    limitations.

------------------------------------------------------------------------

## 13. Instructions to coding agents

Before implementation: 1. Read this plan and the official participant
brief/scoring rules. 2. Inspect the repository and identify the baseline
and tests. 3. Report current architecture and smallest safe insertion
point. 4. Write an experiment card with hypothesis, control, ablation,
metrics, and correctness risks. 5. Wait for the experiment to be
selected before broad architectural changes.

For an approved experiment: - Keep the baseline path intact. - Add a
configuration flag for the mechanism. - Add targeted correctness tests
before performance tests. - Record all configuration and environment
details. - Run three measured trials per variant. - Save raw results and
a concise interpretation. - Do not silently change other scheduling,
batching, or cache parameters.

**Final objective:** discover the smallest combination of mechanisms
that measurably improves the two latency objectives while preserving
exact target-greedy output. We are not trying to implement every paper.
