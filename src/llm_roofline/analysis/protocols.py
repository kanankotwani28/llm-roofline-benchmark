"""Aggregation of raw runs and the naive-vs-controlled variability comparison.

Four treatments are reported separately so the effect of each ingredient is not conflated:
  A  naive            : protocol=naive, every executed run, CV of raw values
  B1 interleaved only : protocol=controlled, every executed run (no telemetry filter), CV
  B2 + telemetry filter: protocol=controlled, valid runs only, CV
  B3 + robust summary : same runs as B2, robust CV (1.4826*MAD/median)
The median itself does not change how variable the underlying measurements are; B3 only changes how
the spread is *summarised*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .statistics import bootstrap_ci, cv_pct, robust_cv_pct


def ok_runs(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["status"] == "ok") & df["measured_tps"].notna()]


def aggregate_configs(df: pd.DataFrame, valid_only: bool = True, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Per-config median throughput (+ bootstrap 95% CI) with attempted/accepted/excluded counts."""
    rows = []
    for key, g in df.groupby("config_key"):
        executed = ok_runs(g)
        used = executed[executed["valid"]] if valid_only else executed
        row = {"config_key": key, "attempted": len(g), "executed": len(executed), "accepted": len(used),
               "excluded": len(g) - len(used),
               "exclusion_reasons": "; ".join(sorted({str(r) for r in g["exclusion_reason"].dropna()}))}
        first = g.iloc[0]
        row.update({c: first[c] for c in ["model", "backend", "batch_size", "input_len", "output_len",
                                          "kv_precision", "weight_precision", "predicted_tps", "predicted_bottleneck",
                                          "arithmetic_intensity", "est_flops_per_step", "est_bytes_per_step",
                                          "kv_bytes_estimated"] if c in g})
        if len(used) >= 2:
            est, lo, hi = bootstrap_ci(used["measured_tps"], np.median, n_boot, seed=seed)
            row.update(measured_tps=est, ci_lo=lo, ci_hi=hi, cv_pct=cv_pct(used["measured_tps"]),
                       peak_reserved_bytes=used["peak_reserved_bytes"].max() if "peak_reserved_bytes" in used else np.nan,
                       kv_bytes_measured=used["kv_bytes_measured"].max() if "kv_bytes_measured" in used else np.nan)
            row["insufficient_evidence"] = len(used) < 5
        else:
            row.update(measured_tps=np.nan, ci_lo=np.nan, ci_hi=np.nan, cv_pct=np.nan, insufficient_evidence=True)
        rows.append(row)
    return pd.DataFrame(rows)


def variability_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-config CV under treatments A, B1, B2, B3 (needs both protocols in ``df``)."""
    rows = []
    for key, g in ok_runs(df).groupby("config_key"):
        a = g[g["protocol"] == "naive"]["measured_tps"]
        b = g[g["protocol"] == "controlled"]
        bv = b[b["valid"]]["measured_tps"]
        rows.append({"config_key": key, "n_naive": len(a), "n_controlled": len(b), "n_controlled_valid": len(bv),
                     "cv_A_naive": cv_pct(a) if len(a) > 1 else np.nan,
                     "cv_B1_interleaved": cv_pct(b["measured_tps"]) if len(b) > 1 else np.nan,
                     "cv_B2_filtered": cv_pct(bv) if len(bv) > 1 else np.nan,
                     "cv_B3_robust": robust_cv_pct(bv) if len(bv) > 1 else np.nan})
    return pd.DataFrame(rows)


def variability_summary(vt: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Median-over-configs CV per treatment with a bootstrap CI over *configs*."""
    out = {}
    for col in ["cv_A_naive", "cv_B1_interleaved", "cv_B2_filtered", "cv_B3_robust"]:
        x = vt[col].dropna().to_numpy()
        if len(x) >= 2:
            est, lo, hi = bootstrap_ci(x, np.median, n_boot, seed=seed)
            out[col] = {"median_cv_pct": est, "ci_lo": lo, "ci_hi": hi, "n_configs": len(x)}
        else:
            out[col] = {"median_cv_pct": float("nan"), "n_configs": len(x)}
    return out
