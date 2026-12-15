"""Download the study models and record the exact revisions (never run automatically at install time).

Usage: python scripts/download_models.py [--models Qwen/Qwen2.5-0.5B ...] [--cache-dir DIR]
Writes models/revisions.json. For llama.cpp, see docs/backend_comparison.md for GGUF conversion.
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"])
ap.add_argument("--cache-dir", default=None)
a = ap.parse_args()
out = {}
for m in a.models:
    sha = HfApi().model_info(m).sha
    path = snapshot_download(m, revision=sha, cache_dir=a.cache_dir)
    out[m] = {"revision": sha, "path": path}
    print(f"{m} @ {sha} -> {path}")
Path("models").mkdir(exist_ok=True)
Path("models/revisions.json").write_text(json.dumps(out, indent=2))
