# Reproducibility and running on GPUs

## What you get from the repo

* Pinned ranges in `requirements/`; record exact versions with `pip freeze > results/raw/<exp>.freeze.txt` (the manifest stores Python/platform/hardware/git commit/config automatically).
* Seeds: prompt seed, schedule seed, bootstrap seed, calibration-split seed — all in config / CLI.
* Model revision: `ModelArch.revision` stores the resolved Hub commit sha in each record.

## Full experiment (any NVIDIA GPU with ≥ 12 GB; ≥ 24 GB recommended for batch 32 × 4096 on the 1.5B model)

```bash
git clone <repo> && cd llm-roofline-harness
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your CUDA
pip install -e ".[pytorch,dev]"
llm-roofline doctor
llm-roofline hardware inspect            # results/hardware_profile.json (theoretical specs)
llm-roofline hardware calibrate          # measured bandwidth / FLOP/s / launch overhead
python scripts/download_models.py        # optional; records revisions
llm-roofline sweep --config configs/benchmark.yaml --protocol controlled --experiment-id primary24-controlled
llm-roofline sweep --config configs/benchmark.yaml --protocol naive      --experiment-id primary24-naive
llm-roofline quantization evaluate --config configs/quantization.yaml --mode full
llm-roofline analyze
llm-roofline plot
llm-roofline report
```

`scripts/run_experiments.sh` chains these. Use `--resume` with the same `--experiment-id` to continue after an interruption.
Do not run other GPU jobs concurrently — foreign processes invalidate runs under protocol B (by design). Close browsers/video; avoid changing power limits.

## Google Colab / Kaggle

```python
!git clone <repo> && cd llm-roofline-harness && pip install -e ".[pytorch]" -q
!llm-roofline hardware calibrate && llm-roofline sweep --config configs/benchmark.yaml
```

Colab free GPUs (T4, 16 GB) are shared and often throttled — a good stress test for protocol B, but expect many excluded runs and drop batch 32 × 4096 on the 1.5B model if it OOMs (it will be recorded as `status=oom`). Sessions are time-limited: use `--resume` and download `results/` before disconnecting. Kaggle offers T4×2 / P100; the harness uses GPU 0 only.

## Minimal modes

* **CPU smoke:** `pytest` (tiny random Qwen2, no network) and `llm-roofline sweep --dry-run`.
* **Minimal GPU:** `llm-roofline benchmark --model Qwen/Qwen2.5-0.5B --batch-size 4 --context-length 512 --runs 7`.
* **Full research mode:** the commands above.

## Rules the code enforces

* No GPU ⇒ `sweep` refuses to run unless `--allow-cpu`; CPU timings are tagged `device=cpu` and `analyze` skips validation for them.
* Existing raw files are never overwritten (`FileExistsError`) unless `--resume`.
