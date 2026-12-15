"""Experiment design: the 24-point primary design and the optional full factorial.

Primary design (fractional factorial, deterministic, no randomness needed)
---------------------------------------------------------------------------
Full factorial = 2 models x 3 KV precisions x 6 batch sizes x 4 contexts = 144 points.
We keep 24 = one point per (batch, context) cell of the 6x4 grid, each assigned to exactly one of the
6 (precision, model) cells by a Latin-style rule::

    cell(bi, ci) = (bi + 2*ci) mod 6        # bi = batch index 0..5, ci = context index 0..3

Properties (asserted in tests):
* every (model, precision) cell gets exactly 4 points;
* each cell sees all four context lengths (short and long) and one low, one medium and one high batch
  size (the batch index parity classes {0,2,4} and {1,3,5} each hit the low/med/high pairs);
* every one of the 24 (batch, context) grid cells is used exactly once.

Known aliasing (documented, not hidden): cell parity is tied to the model, so the 0.5B model sees
batches {1,4,16} and the 1.5B model {2,8,32}.  Within-config precision comparisons therefore come
from the separate paired quantization experiment, not from this design.
"""

from __future__ import annotations

import itertools
import json
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config import BenchmarkConfig


@dataclass(frozen=True)
class ConfigPoint:
    model: str
    batch_size: int
    input_len: int
    output_len: int
    kv_precision: str
    weight_dtype: str = "fp16"
    backend: str = "pytorch"
    design: str = "primary24"

    @property
    def key(self) -> str:
        return (f"{self.backend}|{self.model}|{self.weight_dtype}|kv={self.kv_precision}|"
                f"b={self.batch_size}|in={self.input_len}|out={self.output_len}")


def primary_design(cfg: BenchmarkConfig) -> list[ConfigPoint]:
    cells = [(p, m) for p in cfg.kv_precisions for m in cfg.models]
    if len(cells) != len(cfg.batch_sizes):
        raise ValueError("primary24 design requires len(batch_sizes) == len(models) * len(kv_precisions) "
                         f"(got {len(cfg.batch_sizes)} vs {len(cells)}); use mode='full_factorial'")
    n = len(cells)
    pts = []
    for bi, b in enumerate(cfg.batch_sizes):
        for ci, c in enumerate(cfg.input_lengths):
            prec, model = cells[(bi + 2 * ci) % n]
            pts.append(ConfigPoint(model, b, c, cfg.output_len, prec, cfg.weight_dtype, cfg.backend, "primary24"))
    return sorted(pts, key=lambda p: (p.model, p.kv_precision, p.batch_size, p.input_len))


def full_factorial(cfg: BenchmarkConfig) -> list[ConfigPoint]:
    return [ConfigPoint(m, b, c, cfg.output_len, p, cfg.weight_dtype, cfg.backend, "full_factorial")
            for m, p, b, c in itertools.product(cfg.models, cfg.kv_precisions, cfg.batch_sizes, cfg.input_lengths)]


def generate_design(cfg: BenchmarkConfig) -> list[ConfigPoint]:
    return primary_design(cfg) if cfg.mode == "primary24" else full_factorial(cfg)


def design_summary(points: list[ConfigPoint], cfg: BenchmarkConfig) -> dict:
    """Included vs excluded combinations, for the manifest and the report."""
    full = {p.key for p in full_factorial(cfg)}
    inc = {p.key for p in points}
    return {"n_points": len(points), "n_full_factorial": len(full), "n_excluded": len(full - inc),
            "excluded_keys": sorted(full - inc) if len(full) <= 400 else "omitted (too many)",
            "coverage": {"models": sorted({p.model for p in points}),
                         "kv_precisions": sorted({p.kv_precision for p in points}),
                         "batch_sizes": sorted({p.batch_size for p in points}),
                         "input_lengths": sorted({p.input_len for p in points})}}


def write_manifest(points: list[ConfigPoint], cfg: BenchmarkConfig, path: str | Path, extra: dict | None = None) -> Path:
    """Persist the exact configuration list *before* any measurement is taken."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"manifest {path} exists; manifests are immutable")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"config": cfg.model_dump(), "design": design_summary(points, cfg),
           "points": [{**asdict(p), "key": p.key} for p in points],
           "python": sys.version, "platform": platform.platform(), **(extra or {})}
    path.write_text(json.dumps(doc, indent=2))
    return path
