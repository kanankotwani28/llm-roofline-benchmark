#!/usr/bin/env bash
# Create a virtualenv and install the PyTorch-backend stack. Pass CUDA wheel index as $1 (e.g. cu124); default: CPU wheels.
set -euo pipefail
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
if [ "${1:-}" != "" ]; then pip install torch --index-url "https://download.pytorch.org/whl/$1"; fi
pip install -e ".[pytorch,dev]"
llm-roofline doctor
