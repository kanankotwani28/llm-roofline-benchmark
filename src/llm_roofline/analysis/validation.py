"""Prediction-vs-measurement validation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ape_pct(predicted, measured):
    """Absolute percentage error: 100 * |pred - meas| / meas."""
    p, m = np.asarray(predicted, float), np.asarray(measured, float)
    return 100.0 * np.abs(p - m) / m


def error_summary(predicted, measured, thresholds=(10.0, 13.0, 20.0)) -> dict[str, float]:
    """MAPE, median APE, MAE, RMSE, max APE and the share of points within each threshold.

    ``mape`` below 13% (average) and ``frac_within_13`` == 1.0 (every point) are different claims.
    """
    p, m = np.asarray(predicted, float), np.asarray(measured, float)
    if p.size == 0 or p.shape != m.shape:
        raise ValueError("need equal-length, non-empty arrays")
    ape = ape_pct(p, m)
    out = {"n": int(p.size), "mape": float(ape.mean()), "median_ape": float(np.median(ape)),
           "mae": float(np.abs(p - m).mean()), "rmse": float(np.sqrt(((p - m) ** 2).mean())),
           "max_ape": float(ape.max()), "signed_bias_pct": float((100 * (p - m) / m).mean())}
    for t in thresholds:
        out[f"frac_within_{int(t)}"] = float((ape <= t).mean())
    return out


def error_table(df: pd.DataFrame, pred_col: str = "predicted_tps", meas_col: str = "measured_tps") -> pd.DataFrame:
    out = df.copy()
    out["ape_pct"] = ape_pct(out[pred_col], out[meas_col])
    out["signed_error_pct"] = 100 * (out[pred_col] - out[meas_col]) / out[meas_col]
    return out


def breakdown(df: pd.DataFrame, by: str, pred_col: str = "predicted_tps", meas_col: str = "measured_tps") -> pd.DataFrame:
    """Error summary per level of ``by`` (model, batch size, context, KV precision, bottleneck, backend)."""
    rows = []
    for key, g in df.groupby(by):
        rows.append({by: key, **error_summary(g[pred_col], g[meas_col])})
    return pd.DataFrame(rows)


def outliers(df: pd.DataFrame, threshold_pct: float = 13.0, **kw) -> pd.DataFrame:
    t = error_table(df, **kw)
    return t[t["ape_pct"] > threshold_pct].sort_values("ape_pct", ascending=False)
