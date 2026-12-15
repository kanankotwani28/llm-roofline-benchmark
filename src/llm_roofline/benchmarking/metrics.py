"""Run records and the append-only raw result store.

Raw files are immutable: ``RawStore`` only ever appends JSONL lines to a per-experiment file and
refuses to truncate/overwrite.  Filtering and aggregation write to *processed* files elsewhere.
"""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


def git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                           cwd=Path(__file__).resolve().parent)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:
        return None


@dataclass
class RunRecord:
    experiment_id: str
    run_id: str
    block_id: int
    config_key: str
    rep: int
    protocol: str
    schedule_position: int
    timestamp: float
    model: str
    model_revision: str | None
    backend: str
    backend_version: str | None
    device: str
    gpu_model: str | None
    cuda_version: str | None
    driver_version: str | None
    batch_size: int
    input_len: int
    output_len: int
    weight_precision: str
    kv_precision: str
    seed: int
    prefill_time_s: float | None = None
    decode_time_s: float | None = None
    generated_tokens: int | None = None
    decode_tokens: int | None = None
    measured_tps: float | None = None
    per_seq_tps: float | None = None
    ttft_s: float | None = None
    tpot_s: float | None = None
    prefill_tps: float | None = None
    predicted_tps: float | None = None
    predicted_bottleneck: str | None = None
    arithmetic_intensity: float | None = None
    est_flops_per_step: float | None = None
    est_bytes_per_step: float | None = None
    peak_allocated_bytes: int | None = None
    peak_reserved_bytes: int | None = None
    kv_bytes_measured: int | None = None
    kv_bytes_estimated: float | None = None
    weight_bytes: int | None = None
    sm_clock_mean: float | None = None
    sm_clock_min: float | None = None
    sm_clock_max: float | None = None
    temp_mean: float | None = None
    temp_max: float | None = None
    power_mean: float | None = None
    telemetry_samples: int | None = None
    throttle_mask: int | None = None
    throttled: bool | None = None          # telemetry verdict (always computed)
    valid: bool = False                    # protocol-dependent: naive keeps all ok runs
    exclusion_reason: str | None = None
    status: str = "ok"                     # ok | oom | unsupported | error
    git_commit: str | None = None
    t_start: float | None = None
    t_end: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


class RawStore:
    """Append-only JSONL store (one file per experiment)."""

    def __init__(self, path: str | Path, resume: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size > 0 and not resume:
            raise FileExistsError(f"{self.path} already exists; pass resume=True to append or choose a new experiment id")

    def append(self, rec: RunRecord) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(rec.to_json() + "\n")
            f.flush()

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def completed(self) -> set[tuple[str, int]]:
        """(config_key, rep) pairs already recorded (any status) - used for resumption."""
        return {(r["config_key"], r["rep"]) for r in self.records()}


def load_raw(path: str | Path) -> pd.DataFrame:
    """Load one JSONL file or every ``*.jsonl`` under a directory into a DataFrame."""
    p = Path(path)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    rows = [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def now() -> float:
    return time.time()
