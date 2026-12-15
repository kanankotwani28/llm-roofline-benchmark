# Implementation plan

## Phase 0 — environment audit (2026-12-15)

| item | finding |
|---|---|
| OS | Windows 11 (PowerShell/Git Bash) |
| Python | 3.14.3 (project supports ≥3.10; CI matrix 3.10/3.11) |
| GPU / CUDA | **none** (`nvidia-smi` absent, `torch 2.11.0+cpu`, NVML library not found) |
| Installed | numpy, pandas, scipy, pydantic, PyYAML, matplotlib, typer, torch (CPU), transformers 5.3.0; installed here: pytest, ruff, seaborn, nvidia-ml-py, datasets |
| Not installed / unavailable | vLLM (Linux+CUDA only), llama.cpp / llama-cpp-python |
| Network | Hugging Face reachable (configs, weights, WikiText-2) |

### Consequences (recorded limitations)
* All GPU experiments (hardware calibration, 24-point sweep, protocol A/B variability, sustainable-batch search, throttling telemetry) **cannot run here** and are left as exact commands (`docs/reproducibility.md`). No CPU/simulated numbers are substituted.
* Runnable here: analytical model, unit/integration tests on a tiny random Qwen2, quantizer/cache correctness, KV memory measurements (real buffer allocations), and **perplexity through the quantized cache on the real Qwen2.5-0.5B** (CPU, numerical quality is device-independent up to fp32 arithmetic).
* llama.cpp and vLLM adapters are written against their documented interfaces but cannot be executed here.

## Phases
1. Mathematical core — `modeling/*`, `hardware/*`, unit tests. ✔
2. Reference backend — `backends/pytorch_backend.py`, telemetry, raw store, smoke test. ✔
3. Harness — sweep design, schedulers, runner, capacity search, validation pipeline. ✔ (GPU execution pending)
4. Quantization — quantizers, compressed cache, perplexity, study. ✔ (perplexity executed on CPU; capacity search GPU-pending)
5. Statistical reliability — bootstrap, protocols A/B, throttling classifier. ✔ (needs GPU data)
6. Additional backends — llama.cpp / vLLM adapters + capability matrix. ✔ code, ✘ not executed
7. Reporting/docs — plots, report generator, README, interview guide. ✔

See `PROGRESS.md` for status and decisions.
