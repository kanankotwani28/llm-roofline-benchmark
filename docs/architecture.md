# Architecture

```
Hardware discovery ──► Model architecture ──► Roofline model ──► Experiment design
 hardware/discovery      modeling/architecture   modeling/{flops,      benchmarking/sweep
 hardware/calibration                            memory,kv_cache,      benchmarking/scheduler
                                                 roofline,calibration}
                                                                              │
 Statistics ◄── Benchmark runner ◄── Backend adapter ◄───────────────────────┘
 analysis/*      benchmarking/runner   backends/{pytorch,llamacpp,vllm}
     │                 ▲ telemetry (hardware/telemetry.py, NVML thread)
     ▼
 Validation ─► Visualization ─► Report      (analysis/validation, visualization/*, analysis/report)
```

Each box is importable and testable alone; `modeling/` and `analysis/` need no GPU, and `torch` is only imported by backends, quantization and the runner.

## Data flow and immutability

1. `sweep` writes `results/raw/<exp>.manifest.json` (design, config, hardware profile, architectures, ceilings, throttle criteria, git commit) **before** running.
2. The runner appends one JSON line per attempted run to `results/raw/<exp>.jsonl` (`RawStore` refuses to overwrite; `--resume` skips already-recorded `(config_key, rep)`), and raw telemetry samples to `results/telemetry/<exp>.jsonl`.
3. `analyze` reads raw files and writes only to `results/processed/` (CSV/JSON). Raw data is never edited; filtering is a view.
4. `plot` and `report` read processed data only.

## Backend interface

`load_model, prefill, decode, generate, get_memory_usage, get_supported_precisions, get_backend_metadata, cleanup` (`backends/base.py`).
Adapted per engine rather than faked: PyTorch implements everything and reports exact KV bytes, peaks and per-step CUDA-event times. llama.cpp and vLLM raise `UnsupportedOperation` for `prefill/decode` and list in `GenerationResult.unavailable` the metrics they cannot provide. `capabilities.py` introspects the installed versions to build the capability matrix and to *record* unsupported combinations (`status=unsupported` + reason).

## Module map

| concern | files |
|---|---|
| closed-form model | `modeling/flops.py`, `memory.py`, `kv_cache.py`, `roofline.py` |
| calibration/hold-out | `modeling/calibration.py` |
| compressed cache | `quantization/quantizers.py`, `cache_adapter.py` |
| quality | `quantization/perplexity.py`, `quantization/study.py` |
| harness | `benchmarking/*` |
| telemetry/throttling | `hardware/telemetry.py`, `analysis/throttling.py` |
| statistics | `analysis/statistics.py`, `protocols.py`, `validation.py`, `tradeoffs.py` |
| CLI | `cli.py` |
