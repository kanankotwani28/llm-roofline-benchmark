# Troubleshooting

| symptom | cause / fix |
|---|---|
| `ImportError: huggingface-hub>=1.3.0,<2.0 is required` | `datasets` pulled hub 2.x; `pip install "huggingface-hub>=1.3,<2"` (transformers 5.x pin). |
| `NVMLError_LibraryNotFound` / telemetry `available=False` | No NVIDIA driver. Runs are marked `telemetry_missing` (invalid under protocol B). |
| Every run excluded | Check `exclusion_reason`: `foreign_gpu_processes` (shared GPU), `clock_event:*` (thermal/power), `sm_clock_drop`. Fix the environment; do not loosen criteria after seeing results. |
| `status=oom` rows | Expected for large batch × context; recorded, not retried. Use `capacity search` to find the limit. |
| `last dim N not divisible by group_size` | `kv_group_size` must divide `head_dim` (64 for Qwen2.5-0.5B, 128 for 1.5B). |
| "CUDA unavailable" on `sweep` | By design; GPU measurements are never simulated. Use a GPU or `--dry-run`. |
| Windows symlink warning from huggingface_hub | Harmless; enable Developer Mode or set `HF_HUB_DISABLE_SYMLINKS_WARNING=1`. |
| `FileExistsError` for results | Raw results are immutable; choose a new `--experiment-id` or pass `--resume`. |
| llama.cpp: unknown flag | Flags drift between builds: check `llama-batched-bench --help` and pass overrides through `extra_args`. |
| vLLM: KV dtype error for int8/int4 | Not supported (FP8 only). Recorded as an unsupported combination. |
| Predicted ≫ measured at small batch for 0.5B | Launch/Python overhead dominated: calibrate `overhead_*` parameters; this is expected for tiny models. |
