# Progress

## Done (all phases implemented; see IMPLEMENTATION_PLAN.md)
Modeling core, hardware discovery/calibration/telemetry, PyTorch backend with compressed KV cache, harness (24-pt design, ABBA scheduler, runner, resume, capacity search), statistics, throttling, validation pipeline, plots (13 figures, PNG+SVG), report generator, CLI, docs, interview guide, CI, Docker.
Tests: CPU suite passes (see final run below); GPU test skips without CUDA.

## Executed on this host (CPU only)
Quantization study, Qwen2.5-0.5B, WikiText-2 test, quick mode (16 windows x 512, 8176 tokens), fp32 weights, KV cache via CompressedKVLayer, group 32:
| KV | PPL | degradation | KV reduction (measured buffers) |
|---|---|---|---|
| fp16 | 20.287 | 0 | 0 |
| int8 | 20.689 | +1.98 % | 46.9 % |
| int4 | 68.778 | +239 % | 71.9 % |
Raw: results/processed/quantization_study.json.

## Findings / caveats
* INT8 reduction matches ~47 %. INT8 perplexity cost (1.98 %) is ~5x the 0.4 % target; INT4 (+239 %) is catastrophically worse than 3.1 %. Reported as Not supported.
* Hypothesis (NOT tested): Qwen2.5 keys carry large outlier channels (QKV bias); per-token group-wise symmetric quantization suffers, whereas per-channel key quantization (KIVI) or smaller groups may not. Worth testing before blaming the model; also quick mode is a subset and single-pass.
* Our cache quantizes the current chunk's K/V too (pessimistic vs fused kernels).

## Not yet measured (needs NVIDIA GPU)
Hardware calibration, 24-pt sweep, prediction error (<=13 % claim), naive-vs-controlled CV (19 -> 4 %), sustainable batch (1.9x, 1.3x), throttling, llama.cpp/vLLM runs (adapters unexecuted).

## Decisions
Group quantization along head_dim; unfused dequant made explicit in the roofline traits; model/batch aliasing in the 24-pt design documented; CPU timings never used for validation.

## INT4 / INT8 perplexity investigation (CPU, Qwen2.5-0.5B, 4 windows x 512 tokens, fp32 weights; scripts/diagnose_kv_*.py, results/processed/int4_diagnosis*.json)
Baseline PPL 17.41 (this subset differs from the 16-window study, so compare degradations only within this table).

| scheme | PPL degradation |
|---|---|
| K int8 g32 only | +1.81 % |
| V int8 g32 only | -0.01 % |
| K int4 g32 only | **+187 %** |
| V int4 g32 only | +1.66 % |
| K int8 + V int4 (g32) | +2.16 % |
| K+V int4 g16 / g8 | +84.8 % / +43.9 % |
| K int4 per-channel (token axis, chunk-local) + V int4 g32 | +12.9 % |
| K int8 per-channel (chunk-local) + V int4 g32 | **+0.82 %** |

Evidence: **keys, not values, cause the damage.** Key channels are extreme outliers (layer 8: max channel |k| 219 vs median-channel 5.3, ratio 41x; layers 0-2 also >10x; values max ratio 3.4x). Per-token group-wise quantization lets one outlier channel set the scale for its whole group, so the other channels in that group collapse to a few levels; smaller groups help only partly. Per-channel (token-axis) key quantization helps strongly, matching the motivation of KIVI (Liu et al.).
Consequences: (1) INT8 cost (~1.8 %) is entirely from K; (2) V int4 is cheap (~1.7 %); (3) a mixed scheme (K per-channel int8 + V int4) reaches +0.82 %.
Caveats: per-channel variants are fake-quant diagnostics with chunk-local scales (not a stored cache; real use needs a residual window/streaming scales); 4 windows, single pass, no CI; the outlier statistics come from one 512-token prompt. Not yet implemented in CompressedKVLayer.
Suggested next step: add per-channel key quantization + fp16 residual window to CompressedKVLayer and re-run the study with separate K/V precisions.

## Per-channel key cache implemented and measured (ChannelKeyKVLayer, `kc{K}v{V}` schemes)
Real stored cache (not fake-quant): keys per-channel over 32-token blocks, values per-token group 32, newest 32-63 tokens kept unquantized. Same setup as the main study (Qwen2.5-0.5B, CPU, fp32 weights, WikiText-2 quick: 16 windows x 512, 8176 tokens, chunk 64). Raw: results/processed/quantization_study.json.

| scheme | PPL | degradation | measured KV reduction* | asymptotic reduction (long ctx, analytical) |
|---|---|---|---|---|
| fp16 | 20.287 | 0 | 0 | 0 |
| int8 per-token (old) | 20.689 | +1.98 % | 46.9 % | 46.9 % |
| int4 per-token (old) | 68.778 | +239 % | 71.9 % | 71.9 % |
| kc8v8 | 20.306 | +0.09 % | 27.5 % | 46.9 % |
| kc8v4 | 20.362 | **+0.37 %** | 40.3 % | 59.4 % |
| kc4v4 | 21.948 | +8.19 % | 53.2 % | 71.9 % |

*Measured on a ~528-token workload, batch 4, where the 32-63-token residual window is a large fraction, and with an fp32 residual on this CPU host (a fp16 residual on GPU would be smaller). The savings approach the analytical column as context grows.
Reading: per-channel INT8 keys cut the INT8 cost from +1.98 % to +0.09 %; kc8v4 (+0.37 %) lands near the 0.4 % reference at ~59 % asymptotic saving, i.e. better than plain INT8 on both axes at long context. Pure 4-bit keys (kc4v4, +8.2 %) are still far from the 3.1 % reference: not supported; INT4 keys need more than block-32 per-channel scales (e.g. smaller blocks, outlier channel handling, or a larger residual window) - untested.
Caveats: one model, one text subset, single deterministic pass (no CI); residual window and block size were not tuned; the "~0.4 % INT8" reference is only matched by a *different* scheme (kc8v4 mixes INT8 keys with INT4 values), so it does not validate the plain-INT8 claim. Throughput/capacity effects of these schemes are unmeasured (GPU needed); the cache is unfused so speed gains should not be assumed.
