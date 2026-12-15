# Benchmarking methodology

Code: `benchmarking/{sweep,scheduler,runner,capacity_search}.py`, `hardware/telemetry.py`, `analysis/{throttling,protocols,statistics}.py`.

## Primary 24-point design

Full factorial = 2 models × 3 KV precisions × 6 batch sizes × 4 contexts = 144. The primary design keeps one point per (batch, context) grid cell
and assigns it to a (precision, model) cell by `cell = (bi + 2·ci) mod 6`. Verified in `tests/test_harness.py`: every cell has 4 points, all four contexts,
and one low/medium/high batch size; each (batch, context) pair appears exactly once.
**Aliasing:** model is tied to batch-index parity (0.5B sees batches 1/4/16, 1.5B sees 2/8/32). Within-config precision comparisons (same batch/context, different precision) are therefore *not* in this design; they come from the paired quantization study and the optional full-factorial mode.
The manifest (`results/raw/<exp>.manifest.json`) is written before any measurement and is immutable; unsupported/OOM points are recorded with `status`, never replaced.

## Run protocol

* Warm-up: `warmup_runs` (default 2) full-length generations per config on first encounter, in both protocols.
* Measured: 7 repetitions. Decode throughput = decode tokens ÷ decode wall time, bracketed by `cuda.synchronize()`; per-step CUDA events are kept separately.
* Fixed seeds; random prompts (content is irrelevant to throughput/memory); greedy decoding; EOS ignored so every run generates exactly `output_len` tokens.
* CPU runs are tagged `device=cpu` and are excluded from roofline validation by construction.

## Protocols

| | A naive | B controlled |
|---|---|---|
| order | fixed; all reps of config *i* back-to-back | 7 blocks; each block runs every config once |
| within a block | – | seeded shuffle; odd blocks run the reverse order (ABBA counterbalancing) |
| telemetry | recorded, **not** used | used to invalidate runs |
| summary | mean/CV of everything | median of valid runs |

Block structure keeps pairs for paired statistics. Interleaving is among configs sharing a loaded model (reloading weights between runs would itself disturb GPU state).

## Telemetry and throttling

NVML sampled at 0.1–0.25 s in a background thread, wall-clock stamped; windows are cut with the run's own start/end stamps. Criteria (`ThrottleCriteria`) are fixed before analysis:
clock-event reasons (hardware slowdown, SW/HW thermal, power brake; SW power cap only noted unless configured), mean SM clock below `ref × (1 − 10 %)` where `ref` = p95 SM clock of the first warm-up window, foreign compute processes on the GPU, optional max temperature.
**Throughput is never an input** — a slow run with healthy telemetry stays valid. Raw samples are saved to `results/telemetry/`; every record keeps `throttled`, `valid`, `exclusion_reason`. Both filtered and unfiltered aggregates are written.
Without NVML the verdict is `telemetry_missing` (invalid under protocol B) rather than assumed healthy.

## Separating the effects

`variability_table` reports four CVs per config so contributions are not conflated:
A naive · B1 interleaving only (all runs) · B2 + telemetry filtering · B3 robust CV (1.4826·MAD/median). The median/robust summary does **not** reduce physical noise; it only changes how it is summarised.
Equivalent workloads and repetition counts are required for A vs B. If fewer than 5 valid runs remain, the config is flagged `insufficient_evidence`; the pre-declared remedy is to run additional blocks, not to relax criteria.

## Sustainable batch size

Exponential doubling, then binary search; each probe is a fresh subprocess (clean CUDA state after OOM). A batch is sustainable iff it loads, completes the workload `consecutive` (2) times without OOM, keeps peak reserved memory ≤ (1−margin)·device memory, and meets an optional TPOT limit. Probe history is saved so non-monotonic behaviour is visible.
