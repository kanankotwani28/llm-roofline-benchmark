# Backend comparison

**Status in this repository:** the PyTorch backend is implemented *and executed in CI/tests*. The llama.cpp and vLLM adapters are implemented against the public CLI/API but **have not been executed** in the development environment (no NVIDIA GPU, Windows host). Their code paths are unverified until you run them on a compatible machine; treat any first run as a smoke test.

Use PyTorch as the single primary backend for roofline validation and the quantization study. Cross-backend numbers are a *separate* experiment (same model, batch, input/output length; each engine's own best precision), and they measure different things:

| | PyTorch (HF) | llama.cpp (`llama-batched-bench`) | vLLM (offline `LLM`) |
|---|---|---|---|
| model format | HF safetensors | GGUF (convert with `convert_hf_to_gguf.py`) | HF safetensors |
| batching | static, lockstep | parallel sequences `-npl` | continuous batching + PagedAttention |
| KV precisions | fp32/fp16/bf16/int8/int4 (custom, unfused), fp8 cast | ggml types: `f16`, `q8_0`, `q4_0`, … (V-quant needs `-fa`); detect with your build | `auto`, `fp8*` (float). INT8/INT4 **not assumed** |
| timing | CUDA events + wall, per step | engine-reported `t_pp`, `t_tg` | wall clock; TTFT only if `RequestOutput.metrics` populated |
| memory | exact allocator + KV bytes | none (use NVML) | block count/utilisation budget; device-level |
| prefill/decode API | yes | no | no |
| prefix caching | n/a | n/a | disabled in baselines (`enable_prefix_caching=False`) |

Key differences to keep in mind when reading comparisons:

* **Memory management.** PyTorch preallocates `input+output` tokens per sequence (exact, no fragmentation). vLLM pre-reserves `gpu_memory_utilization` of VRAM as a block pool (default block 16 tokens) so "peak memory" is the budget, not usage; paging nearly eliminates fragmentation and lets continuous batching admit requests as blocks free up (Kwon et al., SOSP 2023). llama.cpp allocates the KV buffer for `-c` tokens up front.
* **Fairness.** llama.cpp `tg` counts all `ntg` tokens as generation (token 1 included); the harness normalises the *denominators* it can (`decode_tokens`) but cannot split prefill out of vLLM wall time when engine metrics are absent. Prefer vLLM's metrics-enabled runs or report E2E throughput explicitly.
* **KV precision names are not interchangeable**: INT8 (this repo) ≠ FP8 (vLLM) ≠ ggml `q8_0` (block-wise with per-block scale). A GGUF with quantized *weights* says nothing about cache quantization.

## llama.cpp: GGUF conversion

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON && cmake --build build -j --target llama-batched-bench
pip install -r requirements.txt
python convert_hf_to_gguf.py /path/to/Qwen2.5-0.5B --outfile models/qwen2.5-0.5b-f16.gguf --outtype f16
build/bin/llama-batched-bench --help | grep -E "ctk|ctv|output-format"   # verify flags on YOUR build
```

The adapter records the executable's `--version` output (build number and commit) in each result's metadata.

## vLLM

Install in a separate virtualenv (Linux + CUDA; it pins its own torch). `VLLMBackend.load_model(spec, kv_precision, max_model_len)` fixes the KV dtype at engine construction, so each precision needs its own engine instance.
