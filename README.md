# llm-roofline-harness

**Roofline-Modeled LLM Inference Harness.** Predict autoregressive decode throughput analytically from a model's `config.json` and a GPU's measured ceilings. Validate the prediction against real PyTorch inference, study KV-cache quantization end to end, and benchmark reliably on shared or throttling GPUs.

> **Honesty statement.** This repository was developed on a machine **without an NVIDIA GPU**. Everything that runs without one has been run and tested: the analytical model, the quantizers, the compressed caches, perplexity through those caches, the harness plumbing, and 81 tests. **No GPU throughput, calibration, variability or sustainable-batch numbers exist yet.** They are reported as *Not yet measured* in [`reports/report.md`](reports/report.md), and the commands to produce them are in [`docs/reproducibility.md`](docs/reproducibility.md). No measurement is simulated or hardcoded. The llama.cpp and vLLM adapters are implemented but were **not executed**.

## What it does

| Area | Capability |
|---|---|
| Roofline model | FLOPs and memory traffic per decode step (GQA-aware), calibrated against measured ceilings, summed over a growing context |
| KV-cache quantization | Executable compressed caches (INT8, INT4, and per-channel-key `kc{K}v{V}` schemes) plugged into Hugging Face attention, with perplexity measured through them |
| Capacity search | Largest sustainable batch size per KV precision, using subprocess-isolated probes |
| Benchmarking | Naive vs controlled protocol, NVML telemetry, throttling detection, seeded bootstrap CIs |
| Backends | PyTorch (primary), llama.cpp (`llama-batched-bench`), vLLM (`LLM` API); the last two are unexecuted |
| Reporting | Figures plus a claim-validation table (Supported / Partially supported / Not supported / Not yet measured) |

The reference outcomes (about 13 % prediction error, 47 % INT8 KV saving, 1.9x batch, 0.4 % / 3.1 % perplexity degradation, CV 19 % to 4 %) are **hypotheses**. The report states for each one whether it held, using rules fixed in `analysis/report.py`. Measured values are never adjusted to match them.

## Results available today (CPU-only host)

<!-- RESULTS-START -->
Qwen2.5-0.5B on CPU (fp32 weights), WikiText-2 quick mode (16 windows x 512 = 8176 tokens, chunk 64, group 32), perplexity measured through the quantized cache. Single deterministic pass, no confidence interval.

| KV scheme | Perplexity change | KV saved (measured, ~528 tokens) | KV saved (long-context estimate) |
|---|---|---|---|
| fp16 | baseline (20.29) | 0 % | 0 % |
| INT8, per-token groups | +1.98 % | 46.9 % | 46.9 % |
| INT4, per-token groups | +239 % | 71.9 % | 71.9 % |
| `kc8v8` (INT8 keys per channel, INT8 values) | +0.09 % | 27.5 % | 46.9 % |
| `kc8v4` (INT8 keys per channel, INT4 values) | +0.37 % | 40.3 % | 59.4 % |
| `kc4v4` (INT4 keys per channel, INT4 values) | +8.19 % | 53.2 % | 71.9 % |

* **Why INT4 collapsed.** Qwen2.5 keys have a few extreme outlier channels (max/median up to about 41x in layer 8). A per-token group shares one scale across channels, so an outlier flattens its neighbours. Diagnosis on 4 windows: INT4 keys only cost +187 %, INT4 values only cost +1.7 %. See [`PROGRESS.md`](PROGRESS.md).
* **Fix.** Quantize keys per channel over 32-token blocks (KIVI-style) and keep the newest 32 to 63 tokens unquantized. `kc8v4` lands near the 0.4 % reference at about 59 % asymptotic saving.
* **Claim status.** The 47 % INT8 saving is *supported*. The 0.4 % (INT8) and 3.1 % (INT4) perplexity claims are *not supported* as stated. `kc8v4` only matches 0.4 % with a different scheme, and `kc4v4` (+8.2 %) is still far from 3.1 %.
* **Measured saving is lower at short context.** The unquantized window is a large share of a ~528-token workload, and this CPU host holds it in fp32. The saving approaches the long-context column as context grows.
* **Not measured.** Throughput and batch-capacity effects of these schemes need a GPU. The caches dequantize unfused, so do not assume a speedup.

Everything GPU-dependent is *Not yet measured*. Full table: [`reports/report.md`](reports/report.md).
<!-- RESULTS-END -->

## Architecture

```mermaid
flowchart TD
    H[Hardware discovery and calibration] --> R[Roofline model]
    A[Model config.json] --> R
    R --> X[Experiment design]
    X --> B{Backend adapter}
    B --> P[PyTorch]
    B --> L[llama.cpp, not executed]
    B --> V[vLLM, not executed]
    P --> N[Benchmark runner + NVML telemetry]
    L --> N
    V --> N
    N --> W[(Raw results, append only)]
    W --> S[Statistics and validation]
    S --> F[Figures and report]
```

Source layout (`src/llm_roofline/`):

| Package | Contents |
|---|---|
| `modeling/` | `architecture`, `flops`, `kv_cache`, `memory`, `roofline`, `calibration` |
| `hardware/` | GPU discovery, CUDA microbenchmarks (bandwidth, GEMM, launch overhead), NVML telemetry |
| `backends/` | `pytorch_backend`, `llamacpp_backend`, `vllm_backend`, capability matrix |
| `quantization/` | group-wise quantizers, `CompressedKVLayer`, `ChannelKeyKVLayer`, perplexity, study driver |
| `benchmarking/` | sweep design, scheduler (naive and controlled), capacity search, runner, immutable raw store |
| `analysis/` | statistics, validation, throttling detection, protocol comparison, report |
| `visualization/` | roofline, throughput, quantization and variance plots |
| `cli.py` | `llm-roofline` command line |

More detail: [docs/architecture.md](docs/architecture.md).

## Mathematical foundations (summary)

* `AI = FLOPs / bytes`, attainable `P = min(P_peak, BW * AI)`, ridge point `= P_peak / BW`.
* `t_step = max(FLOPs / (P * e_c), bytes / (BW * e_m)) + overhead`, and `throughput = B / t_step`, summed over a growing context.
* Decode FLOPs per op: QKV/O projections, `QK^T`, `PV`, SwiGLU, LM head. 1 MAC = 2 FLOPs, GQA-aware. Weights are read once per batched step. KV traffic scales with `B * ctx`.
* `KV bytes = 2 * L * B * S * n_kv * d * bytes_per_element`, where quantized types add `2 / group_size` bytes per element for fp16 scales (INT8 g32 = 1.0625 B, INT4 g32 = 0.5625 B).

Derivations: [docs/roofline_theory.md](docs/roofline_theory.md), [docs/kv_cache_quantization.md](docs/kv_cache_quantization.md), [docs/statistical_methods.md](docs/statistical_methods.md).

## Install

```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.10-3.14 (CI: 3.10, 3.11)
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or CPU wheels; match your CUDA
pip install -e ".[pytorch,dev]"
```

* vLLM needs its own environment (`requirements/vllm.txt` pins its own torch). llama.cpp is built natively (`requirements/llamacpp.txt`). Models are never downloaded at install time.
* **GPU:** any NVIDIA GPU. At least 12 GB for the full sweep, 24 GB is comfortable. CPU is enough for the tests and the analytical model.
* **Windows:** supported for the PyTorch and analysis parts. vLLM needs Linux.
* `huggingface_hub` must be `>=1.3,<2` for transformers 5.x.

## Quick start

```bash
llm-roofline doctor                                   # environment + capability matrix
llm-roofline models inspect --model Qwen/Qwen2.5-0.5B # architecture from config.json (+ revision sha)
llm-roofline hardware inspect && llm-roofline hardware calibrate   # GPU only
llm-roofline predict --model Qwen/Qwen2.5-0.5B --batch-size 8 --context-length 2048 --kv-precision fp16
llm-roofline benchmark --backend pytorch --model Qwen/Qwen2.5-0.5B --batch-size 8 --context-length 2048 --runs 7
llm-roofline sweep --config configs/benchmark.yaml          # 24-point primary design (--dry-run writes only the manifest)
llm-roofline quantization evaluate --config configs/quantization.yaml
llm-roofline capacity search --model Qwen/Qwen2.5-0.5B --kv-precision kc8v4
llm-roofline analyze && llm-roofline plot && llm-roofline report
```

Without the console script on PATH: `python -m llm_roofline.cli <command>`.

**KV precisions:** `fp16`, `bf16`, `fp32`, `int8`, `int4`, and the per-channel-key schemes `kc8v8`, `kc8v4`, `kc4v8`, `kc4v4` (first digit = key bits, second = value bits). Capability depends on the backend: run `llm-roofline doctor`.

## Experiment methodology

* Balanced 24-point fractional design with documented aliasing (model is aliased with batch parity).
* 2 to 3 warm-ups, 7 repetitions, fixed seeds, immutable manifest and raw data, resumable runs.
* **Protocol A (naive):** fixed order, all repetitions of a config back to back, no telemetry filtering.
* **Protocol B (controlled):** 7 blocks, seeded shuffle with reversed odd blocks (ABBA), telemetry-based invalidation, median.
* The throttling classifier uses telemetry only, never throughput.
* Bootstrap CIs over runs (10k seeded resamples). Calibration fits 4 interpretable parameters on a seeded subset and reports a held-out split.

See [docs/benchmarking_methodology.md](docs/benchmarking_methodology.md).

## Visualization gallery

`llm-roofline plot` produces PNG and SVG for: roofline, predicted vs measured (+/-13 and 20 % bands), throughput vs batch and context, KV memory vs context, memory by precision, max batch by precision, perplexity vs memory saving, Pareto frontier, naive vs controlled variability, SM-clock and temperature time series, error heatmap, backend comparison, and throughput with bootstrap CIs. Figures are drawn only from processed measured data. Tests use watermarked `SYNTHETIC` fixtures.

## Limitations

* The roofline is an approximation: perfect overlap, idealised reuse, coarse activation traffic. The HF eager/SDPA path has overheads the model captures only through calibrated parameters.
* The custom quantized caches dequantize **unfused**. Native fused kernels will have different throughput.
* The per-channel-key cache keeps a 32 to 63 token unquantized window, so short-context savings are below the asymptotic figure. Block size and window length were not tuned.
* Perplexity results come from one model (Qwen2.5-0.5B), a WikiText-2 subset, and a single deterministic pass.
* 7-run bootstrap CIs are descriptive. The 24-point design aliases model with batch parity. Single GPU only, no tensor parallelism.
* llama.cpp and vLLM adapters were not executed here.

## Reproducibility

Manifest, raw JSONL and telemetry per experiment, plus git hash, seeds, model revisions and `--resume`. See [docs/reproducibility.md](docs/reproducibility.md), which includes Colab and Kaggle commands.

## Documentation

[architecture](docs/architecture.md), [roofline theory](docs/roofline_theory.md), [KV-cache quantization](docs/kv_cache_quantization.md), [benchmarking methodology](docs/benchmarking_methodology.md), [statistical methods](docs/statistical_methods.md), [backend comparison](docs/backend_comparison.md), [reproducibility](docs/reproducibility.md), [troubleshooting](docs/troubleshooting.md), [interview guide](docs/interview_guide.md) (48 Q&A). Project state: [PROGRESS.md](PROGRESS.md), [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

## Future improvements

* Close the 4-bit key gap: smaller blocks, a larger unquantized window, separate handling of outlier channels.
* Fused Triton dequant-attention, and Nsight Compute validation of the traffic terms.
* A prefill model, more models and GPUs, a paged-cache simulator.

## Tests

```bash
pytest -m "not gpu"        # CPU; GPU tests auto-skip. Currently 81 passed, 1 skipped.
ruff check src tests
```

## References

Verified against arXiv and Crossref on 2026-12-15.

1. S. Williams, A. Waterman, D. Patterson, "Roofline: an insightful visual performance model for multicore architectures," *Communications of the ACM* 52(4), 2009. doi:10.1145/1498765.1498785
2. W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," SOSP 2023. arXiv:2309.06180
3. J. Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints," arXiv:2305.13245
4. Z. Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," arXiv:2402.02750
5. C. Hooper et al., "KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization," arXiv:2401.18079
6. Z. Yuan et al., "LLM Inference Unveiled: Survey and Roofline Model Insights," arXiv:2402.16363
7. Qwen Team, "Qwen2.5 Technical Report," arXiv:2412.15115
8. Official docs: PyTorch (`torch.cuda.Event`), Hugging Face Transformers cache API, NVML, llama.cpp (`llama-batched-bench`), vLLM (`--kv-cache-dtype`).

## License

See [LICENSE](LICENSE).
