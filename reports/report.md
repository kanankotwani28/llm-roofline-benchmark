# Roofline-Modeled LLM Inference: Experimental Report

_Generated automatically from `results/processed`; every number below is read from a result file. Sections with no data say so._

## Abstract

This report evaluates an analytical roofline model for autoregressive decode throughput, KV-cache quantization trade-offs and benchmarking-variance control. Status of each reference claim is in the table below.

## Claim validation

| Claim | Actual measured value | Configuration / file | CI | Status |
|---|---|---|---|---|
| <=13% mean prediction error over 24-pt sweep | Not yet measured | - | - | **Not yet measured** |
| ~47% KV memory reduction (INT8 vs FP16) | 46.9% (measured buffer allocation, group 32) | quantization_study.json | deterministic | **Supported** |
| ~1.9x sustainable batch (INT8 vs FP16) | Not yet measured (needs CUDA capacity search) | - | - | **Not yet measured** |
| ~1.3x batch headroom (INT4 vs INT8) | Not yet measured (needs CUDA capacity search) | - | - | **Not yet measured** |
| ~0.4% relative perplexity degradation (INT8) | 1.98% (quick mode, 8176 tokens, window 512) | quantization_study.json | none (single deterministic pass) | **Not supported** |
| ~3.1% relative perplexity degradation (INT4) | 239.02% (quick mode, 8176 tokens, window 512) | quantization_study.json | none (single deterministic pass) | **Not supported** |
| CV reduced ~19% -> ~4% | Not yet measured | - | - | **Not yet measured** |

## Hardware and software environment

No hardware profile found (run `llm-roofline hardware inspect --output results/hardware_profile.json`).

## Roofline model validation

Not yet measured: requires a CUDA sweep (`llm-roofline sweep`) followed by `llm-roofline analyze`.

## KV-cache quantization and sustainable batch size

| precision | PPL | degradation % | KV bytes (measured) | reduction % | max batch | source |
|---|---|---|---|---|---|---|
| fp16 | 20.287 | 0.00 | 25952256 | 0.0 | None | None |
| int8 | 20.689 | 1.98 | 13787136 | 46.9 | None | None |
| int4 | 68.778 | 239.02 | 7299072 | 71.9 | None | None |
| kc8v8 | 20.306 | 0.09 | 18825216 | 27.5 | None | None |
| kc8v4 | 20.362 | 0.37 | 15482880 | 40.3 | None | None |
| kc4v4 | 21.948 | 8.19 | 12140544 | 53.2 | None | None |

Device: cpu; mode: quick. max sustainable batch NOT measured (requires CUDA); analytical estimates only where VRAM is known

## Benchmark reliability

Not yet measured: requires one naive and one controlled sweep on CUDA.


## Cross-backend comparison and capability matrix

| backend | installed | version | formats | weight precisions | KV precisions | batch semantics | timing | unsupported |
|---|---|---|---|---|---|---|---|---|
| pytorch | yes | 2.11.0 | hf safetensors | fp32, fp16, bf16 | fp32, fp16, bf16, int8, int4, kc8v8, kc8v4, kc4v8, kc4v4, fp8 | static batch, lockstep decode | cuda events, wall clock, per-step | - |
| llamacpp | no | - | - | - | - | - | - | neither llama.cpp executables nor llama-cpp-python found |
| vllm | no | - | - | - | - | - | - | vllm not installed (Linux + CUDA only; conflicts with other torch pins) |

Backends not installed were not executed; no cross-backend numbers are reported without result files.

## Limitations

- Roofline is an approximation (perfect overlap, idealised reuse); see docs/roofline_theory.md.
- Bootstrap CIs from n=7 runs are descriptive. Perplexity here uses a custom unfused cache; native fused kernels may differ.
- Results are specific to the recorded GPU, driver, and library versions.

## References

See README.md and docs/ (verified citations).