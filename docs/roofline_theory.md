# Roofline theory for autoregressive decoding

Implementation: `src/llm_roofline/modeling/{flops,memory,kv_cache,roofline,calibration}.py`.

## 1. The model

Arithmetic intensity `AI = FLOPs / bytes` (FLOP/byte). Attainable performance
`P = min(P_peak, BW × AI)`. The ridge point `AI* = P_peak / BW` separates memory-bound (AI < AI*) from
compute-bound (AI > AI*) work; `classify()` also reports *near-ridge* when AI is within ±25 % of AI*.
(Williams, Waterman, Patterson, *Roofline*, CACM 2009.)

Per decode step the harness predicts

```
t_compute = FLOPs / (P_peak · compute_eff)
t_memory  = Bytes / (BW · bw_eff)
t_step    = max(t_compute, t_memory) + overhead_fixed + overhead_per_layer · L
throughput = B / t_step       (aggregate)      per-sequence = 1 / t_step
```

`predict_generation` evaluates this at every generated position (context grows by one token per step) and sums
step times. Token 1 comes from prefill, so decode throughput is `B·(N_out−1) / Σ t_step`; prefill tokens are never mixed in.

## 2. FLOPs (1 MAC = 2 FLOPs)

Per sequence, per layer, with `ctx` attended tokens (hidden `h`, head dim `d`, query heads `n_h`, KV heads `n_kv`):

| op | FLOPs |
|---|---|
| Q projection | `2·h·n_h·d` |
| K and V projections | `4·h·n_kv·d` (GQA shrinks this) |
| scores `QKᵀ` | `2·n_h·d·ctx` |
| weighted sum `PV` | `2·n_h·d·ctx` |
| O projection | `2·n_h·d·h` |
| SwiGLU MLP (gate, up, down) | `6·h·inter` |

plus the LM head `2·h·V` once per token. Small terms (RMSNorm ≈5/elem, RoPE ≈6/elem, softmax ≈5/score,
SiLU·mul ≈5/elem) are included as `minor` and are < 1 % of the total; embedding lookup is a gather (0 FLOPs).
The baseline `2·N` ignores attention and therefore cannot see context length at all (tested).

## 3. Memory traffic vs capacity

Capacity (resident bytes) and traffic (bytes moved per step) are different quantities (`memory.py` vs `kv_cache.py`).
Assumptions for one batched step:

* **Weights are read once per step**, not once per sequence: the batch is the N-dimension of the same GEMM.
  This is the entire reason batching raises AI: FLOPs scale with B, weight bytes do not.
* **KV cache is read once per sequence per step** (no cross-sequence reuse; prefix sharing is disabled in baselines) and one K/V row per layer is written.
* **Activations**: `activation_traffic_factor` hidden-sized round trips per layer per sequence (coarse; eager PyTorch ≈ 12, fused engines lower). This is a *modelling assumption*, absorbed by calibration.
* **Logits**: fp32 written and re-read.
* `BackendTraits` captures backend behaviour: `cache_update` (`append` vs `concat`), `dequant` (`none|fused|unfused`; unfused adds a write and read of an fp16 temporary), `gqa_materialized` (K/V expanded to all query heads before attention).

Overlap assumption: compute and memory overlap perfectly *inside* a step (`max`), launch/framework overhead does not overlap (added).
Kernel fusion is assumed absent for activations unless `activation_traffic_factor` is lowered.

## 4. Why decode is memory-bound

At B=1 each weight byte is used for 2 FLOPs (one MAC) → AI ≈ 1–2 FLOP/B, two orders of magnitude below the ridge of any modern GPU (hundreds of FLOP/B).
Batching multiplies FLOPs by B at constant weight traffic, so AI grows ~linearly until KV traffic (∝ B·ctx) dominates the bytes — KV traffic does *not* amortise over the batch, so long contexts re-impose a memory-bound regime and AI saturates at roughly `AI_kv ≈ n_h/n_kv` FLOP/B for attention (GQA group size).
Hence: throughput rises almost linearly with batch size while weights dominate, then flattens as the KV term takes over.

## 5. Calibration and validation protocol

* Uncalibrated: ceilings from microbenchmarks (`hardware calibrate`), all efficiencies = 1, overheads = 0.
* Calibrated: 4 interpretable parameters (`compute_eff`, `bw_eff`, `overhead_fixed_s`, `overhead_per_layer_s`) fit by bounded least squares on log-throughput **using only the calibration subset**.
* Held-out error is reported on a disjoint subset chosen by a seeded split recorded in `validation_<exp>.json`. In-sample error is labelled as such and is never presented as predictive accuracy.
* The model is not replaced by regression: parameters can only rescale ceilings and add overheads.

## 6. Why this is an approximation

Real kernels have tail effects (wave quantisation), imperfect overlap, L2-cache reuse of small KV caches, clock/power dynamics, allocator behaviour and Python/launch overhead that is B-independent but model-size-dependent. Small models (0.5B) are launch-overhead-bound at low batch; the fixed/per-layer overhead terms exist for that reason. Treat predictions as bounds + a calibrated estimate, not a simulator.
