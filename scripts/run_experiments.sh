#!/usr/bin/env bash
# Full research pipeline. Requires an NVIDIA GPU; nothing here is simulated.
set -euo pipefail
STAMP=${STAMP:-$(date +%Y%m%d-%H%M%S)}
llm-roofline doctor
llm-roofline hardware inspect
llm-roofline hardware calibrate
llm-roofline sweep --config configs/benchmark.yaml --protocol controlled --experiment-id "primary24-controlled-$STAMP"
llm-roofline sweep --config configs/benchmark.yaml --protocol naive      --experiment-id "primary24-naive-$STAMP"
llm-roofline quantization evaluate --config configs/quantization.yaml --mode full
llm-roofline analyze
llm-roofline plot
llm-roofline report
