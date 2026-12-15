# llm-roofline-harness

**Roofline-Modeled LLM Inference Harness** — analytically predict autoregressive decode throughput from a model's `config.json` and a GPU's measured ceilings, validate the prediction against real PyTorch inference, study KV-cache quantization (INT8/INT4) end to end, and benchmark reliably on shared or throttling GPUs.

> **Honesty statement.** This repository was developed on a machine **without an NVIDIA GPU**. Everything that can run without one has been run and tested (analytical model, quantizers, compressed cache, perplexity through the cache, harness plumbing, 70+ tests). **No GPU throughput, calibration, variability or sustainable-batch numbers exist yet** — they are reported as *Not yet measured* in [`reports/report.md`](reports/report.md), and the exact commands to produce them are in [`docs/reproducibility.md`](docs/reproducibility.md). No measurement is simulated or hardcoded. The llama.cpp and vLLM adapters are implemented but were **not executed**.

## Research questions
1. Can an analytical roofline model predict decode throughput (target: ≤13 % mean error over a 24-point sweep)?
2. When is decoding memory-bound vs compute-bound? 3. How do batch, context and KV precision affect throughput and memory?
4. What is the best KV compression / quality / batch-capacity trade-off? 5. How can benchmark variance be reduced on shared/throttled GPUs? 6. How do PyTorch, llama.cpp and vLLM differ?

The reference outcomes (≈47 % INT8 KV saving, ≈1.9× batch, ≈0.4 % / 3.1 % perplexity degradation, CV 19 %→4 %, ≈13 % error) are **hypotheses**; the report states for each whether it is Supported / Partially supported / Not supported / Not yet measured, using rules fixed in `analysis/report.py`.

## Architecture

```
hardware discovery → model architecture → roofline model → experiment design → backend adapter
        → GPU telemetry → benchmark execution → statistics → validation → figures + report
```
Details: [docs/architecture.md](docs/architecture.md).

## Mathematical foundations (summary)
`AI = FLOPs/bytes`, `P = min(P_peak, BW·AI)`, ridge `= P_peak/BW`; `t_step = max(FLOPs/(P·e_c), bytes/(BW·e_m)) + overhead`; `throughput = B/t_step`, summed over a growing context.
Decode FLOPs per op (QKV/O projections, `QKᵀ`, `PV`, SwiGLU, LM head; 1 MAC = 2 FLOPs, GQA-aware), weights read once per batched step, KV traffic ∝ B·ctx.
`KV bytes = 2·L·B·S·n_kv·d·bytes_per_element(+scales)`. Full derivation: [docs/roofline_theory.md](docs/roofline_theory.md), [docs/kv_cache_quantization.md](docs/kv_cache_quantization.md), [docs/statistical_methods.md](docs/statistical_methods.md).

## Install

```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.10–3.14 (CI: 3.10, 3.11)
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or CPU wheels; match your CUDA
pip install -e ".[pytorch,dev]"
```
Separate environments are required for vLLM (`requirements/vllm.txt`, pins its own torch) and llama.cpp (build natively; `requirements/llamacpp.txt`). Models are never downloaded at install time.
GPU: any NVIDIA GPU, ≥12 GB for the full sweep (≥24 GB comfortable); CPU is enough for tests and the analytical model. Windows is supported for the PyTorch/analysis parts; vLLM needs Linux.

## Quick start

```bash
llm-roofline doctor                                   # environment + capability matrix
llm-roofline models inspect --model Qwen/Qwen2.5-0.5B # architecture from config.json (+ revision sha)
llm-roofline hardware inspect && llm-roofline hardware calibrate   # GPU only
llm-roofline predict --model Qwen/Qwen2.5-0.5B --batch-size 8 --context-length 2048 --kv-precision fp16
llm-roofline benchmark --backend pytorch --model Qwen/Qwen2.5-0.5B --batch-size 8 --context-length 2048 --runs 7
llm-roofline sweep --config configs/benchmark.yaml          # 24-point primary design (add --dry-run to only write the manifest)
llm-roofline quantization evaluate --config configs/quantization.yaml
llm-roofline capacity search --model Qwen/Qwen2.5-0.5B --kv-precision int8
llm-roofline analyze && llm-roofline plot && llm-roofline report
```
Without the console script: `python -m llm_roofline.cli <command>`.

## Experiment methodology
Balanced 24-point fractional design (documented aliasing), 2–3 warm-ups, 7 repetitions, fixed seeds, immutable manifest/raw data, resumable runs; protocols A (naive) vs B (ABBA-interleaved blocks + telemetry-based invalidation + median) with the effects separated; bootstrap CIs over runs; seeded calibration/held-out split. See [docs/benchmarking_methodology.md](docs/benchmarking_methodology.md).

## Results available today (CPU-only host)

<!-- RESULTS-START -->
Measured on CPU (Qwen2.5-0.5B, WikiText-2 quick mode, 8176 tokens, group 32, perplexity through the quantized cache):
INT8: 46.9 % KV reduction, +1.98 % perplexity; INT4: 71.9 % reduction, +239 % perplexity (target hypotheses 0.4 % / 3.1 % **not supported**; diagnosed: key-channel outliers, not values; see PROGRESS.md).
With a per-channel-key cache (`kc8v4`: INT8 keys per channel, INT4 values per token, 32-token fp window): +0.37 % perplexity at ~59 % asymptotic KV saving (+0.09 % for `kc8v8`; `kc4v4` still +8.2 %).
Everything GPU-dependent is *Not yet measured*. Full table: [`reports/report.md`](reports/report.md).
<!-- RESULTS-END -->

## Visualization gallery
`llm-roofline plot` produces PNG + SVG for: roofline, predicted-vs-measured (±13/20 % bands), throughput vs batch / context, KV memory vs context, memory by precision, max batch by precision, perplexity vs memory saving, Pareto frontier, naive-vs-controlled variability, SM-clock/temperature time series, error heatmap, backend comparison, throughput with bootstrap CIs. Figures are drawn only from processed measured data; tests use watermarked `SYNTHETIC` fixtures.

## Limitations
* Roofline is an approximation (perfect overlap, idealised reuse, coarse activation traffic); the HF eager/SDPA path has overheads the model only captures through calibrated parameters.
* The custom INT8/INT4 cache dequantizes **unfused**; native fused kernels will have different throughput.
* 7-run bootstrap CIs are descriptive; model×batch aliasing in the 24-point design; single-GPU; no multi-GPU/tensor parallel.
* llama.cpp/vLLM adapters unexecuted here; quick-mode perplexity uses a subset of WikiText-2.

## Reproducibility
Manifest + raw JSONL + telemetry per experiment, git hash, seeds, model revisions, `--resume`. See [docs/reproducibility.md](docs/reproducibility.md) (includes Colab/Kaggle commands).

## Future improvements
Fused Triton dequant-attention, Nsight Compute validation of traffic terms, prefill model, KIVI-style residual window in the executable cache, more models/GPUs, paged-cache simulator.

## Tests
`pytest -m "not gpu"` (CPU); GPU tests auto-skip. `ruff check src tests`.

## References (verified against arXiv/Crossref on 2026-12-15)
1. S. Williams, A. Waterman, D. Patterson, "Roofline: an insightful visual performance model for multicore architectures," *Communications of the ACM* 52(4), 2009. doi:10.1145/1498765.1498785
2. W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," SOSP 2023. arXiv:2309.06180
3. J. Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints," arXiv:2305.13245
4. Z. Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," arXiv:2402.02750
5. C. Hooper et al., "KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization," arXiv:2401.18079
6. Z. Yuan et al., "LLM Inference Unveiled: Survey and Roofline Model Insights," arXiv:2402.16363
7. Qwen Team, "Qwen2.5 Technical Report," arXiv:2412.15115
8. Official docs: PyTorch (`torch.cuda.Event`), Hugging Face Transformers cache API, NVML, llama.cpp (`llama-batched-bench`), vLLM (`--kv-cache-dtype`).
#   l l m - r o o f l i n e - b e n c h m a r k  
 