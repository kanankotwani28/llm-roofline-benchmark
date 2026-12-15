"""Quantization trade-off analysis: capacity gain, Pareto frontier, constrained recommendation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def capacity_improvement(baseline_max_batch: int, quant_max_batch: int) -> float:
    """Quantized max batch / baseline max batch."""
    if baseline_max_batch < 1:
        raise ValueError("baseline max batch must be >= 1")
    return quant_max_batch / baseline_max_batch


def pareto_front(df: pd.DataFrame, maximize: list[str], minimize: list[str]) -> pd.DataFrame:
    """Rows not dominated on all objectives (a dominates b if >= everywhere and > somewhere)."""
    m = np.column_stack([df[c].to_numpy(float) for c in maximize] +
                        [-df[c].to_numpy(float) for c in minimize])
    keep = np.ones(len(df), bool)
    for i in range(len(df)):
        dom = np.all(m >= m[i], axis=1) & np.any(m > m[i], axis=1)
        if dom.any():
            keep[i] = False
    out = df[keep].copy()
    out["pareto"] = True
    return out


def recommend_precision(table: pd.DataFrame, max_ppl_degradation_pct: float = 1.0,
                        objective: str = "max_batch", max_kv_bytes: float | None = None) -> dict:
    """Pick the precision with the best ``objective`` subject to a quality (and optional memory) constraint.

    ``table`` columns: kv_precision, ppl_degradation_pct, max_batch, decode_tps, kv_bytes.
    Returns a dict with the choice and the list of feasible candidates; ``choice`` is None if none feasible.
    """
    ok = table[table["ppl_degradation_pct"] <= max_ppl_degradation_pct]
    if max_kv_bytes is not None:
        ok = ok[ok["kv_bytes"] <= max_kv_bytes]
    if ok.empty:
        return {"choice": None, "feasible": [], "constraint": max_ppl_degradation_pct}
    # ties on the objective are broken by lower perplexity degradation (do not assume INT8 is optimal)
    best = ok.sort_values([objective, "ppl_degradation_pct"], ascending=[False, True]).iloc[0]
    return {"choice": best["kv_precision"], "feasible": ok["kv_precision"].tolist(),
            "constraint": max_ppl_degradation_pct, "objective": objective}


def marginal_gains(table: pd.DataFrame, order=("fp16", "int8", "int4")) -> pd.DataFrame:
    """Step-wise gains (e.g. INT4 vs INT8) along the precision ladder: the 'knee' is where the
    extra memory/batch gain per extra % perplexity degradation drops."""
    t = table.set_index("kv_precision").loc[[o for o in order if o in set(table["kv_precision"])]]
    rows = []
    for a, b in zip(t.index[:-1], t.index[1:]):
        dppl = t.loc[b, "ppl_degradation_pct"] - t.loc[a, "ppl_degradation_pct"]
        rows.append({"from": a, "to": b,
                     "batch_gain_x": t.loc[b, "max_batch"] / max(t.loc[a, "max_batch"], 1),
                     "kv_bytes_saved_pct": 100 * (1 - t.loc[b, "kv_bytes"] / t.loc[a, "kv_bytes"]),
                     "extra_ppl_degradation_pct": dppl,
                     "decode_tps_ratio": t.loc[b, "decode_tps"] / t.loc[a, "decode_tps"]})
    return pd.DataFrame(rows)
