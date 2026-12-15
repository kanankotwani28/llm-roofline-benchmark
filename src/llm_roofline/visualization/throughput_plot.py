"""Throughput, prediction-accuracy, heatmap, backend and CI figures (inputs: aggregated config tables)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .roofline_plot import PALETTE, finish


def predicted_vs_measured(df: pd.DataFrame, out_dir=None, name="pred_vs_measured", synthetic=False,
                          pred="predicted_tps", meas="measured_tps"):
    fig, ax = plt.subplots(figsize=(6, 6))
    lim = [min(df[pred].min(), df[meas].min()) * 0.8, max(df[pred].max(), df[meas].max()) * 1.2]
    x = np.array(lim)
    ax.plot(x, x, "k-", lw=1.2, label="identity")
    for pct, ls in [(13, "--"), (20, ":")]:
        ax.plot(x, x * (1 + pct / 100), "gray", ls=ls, lw=0.9)
        ax.plot(x, x * (1 - pct / 100), "gray", ls=ls, lw=0.9, label=f"±{pct}%")
    markers = {m: mk for m, mk in zip(sorted(df["model"].unique()), ["o", "s", "^", "D"])}
    for (m, p), g in df.groupby(["model", "kv_precision"]):
        ax.scatter(g[meas], g[pred], marker=markers[m], color=PALETTE.get(p), s=40, label=f"{m.split('/')[-1]} / {p}")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Measured decode throughput (tokens/s)",
           ylabel="Predicted decode throughput (tokens/s)", title="Predicted vs measured")
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.25)
    return finish(fig, name, out_dir, "Bands: ±13% and ±20% around identity.", synthetic)


def _lines(df, xcol, xlabel, name, out_dir, synthetic, title, ycol="measured_tps"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (m, p), g in df.groupby(["model", "kv_precision"]):
        g = g.groupby(xcol)[[ycol] + (["predicted_tps"] if "predicted_tps" in g else [])].median().reset_index()
        ax.plot(g[xcol], g[ycol], "o-", color=PALETTE.get(p), label=f"{m.split('/')[-1]} {p} (measured)", alpha=0.9)
        if "predicted_tps" in g:
            ax.plot(g[xcol], g["predicted_tps"], "x--", color=PALETTE.get(p), alpha=0.5)
    ax.set(xscale="log", xlabel=xlabel, ylabel="Aggregate decode throughput (tokens/s)", title=title)
    ax.set_xticks(sorted(df[xcol].unique()))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    return finish(fig, name, out_dir, "Solid = measured median; dashed x = analytical prediction.", synthetic)


def throughput_vs_batch(df, out_dir=None, name="throughput_vs_batch", synthetic=False):
    return _lines(df, "batch_size", "Batch size", name, out_dir, synthetic, "Throughput vs batch size")


def throughput_vs_context(df, out_dir=None, name="throughput_vs_context", synthetic=False):
    return _lines(df, "input_len", "Context (input) length (tokens)", name, out_dir, synthetic, "Throughput vs context length")


def error_heatmap(df: pd.DataFrame, out_dir=None, name="error_heatmap", synthetic=False):
    d = df.assign(ape=100 * (df["predicted_tps"] - df["measured_tps"]).abs() / df["measured_tps"])
    piv = d.pivot_table(index="batch_size", columns="input_len", values="ape", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto", origin="lower")
    ax.set_xticks(range(len(piv.columns)), piv.columns)
    ax.set_yticks(range(len(piv.index)), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            if not np.isnan(piv.values[i, j]):
                ax.text(j, i, f"{piv.values[i, j]:.0f}", ha="center", va="center", color="w", fontsize=8)
    ax.set(xlabel="Input length", ylabel="Batch size", title="Absolute percentage error (%)")
    fig.colorbar(im, ax=ax, label="APE %")
    return finish(fig, name, out_dir, "Empty cells = configuration not in the design (or not measured).", synthetic)


def backend_comparison(df: pd.DataFrame, out_dir=None, name="backend_comparison", synthetic=False):
    """Grouped bars of median throughput per backend for shared configs (controlled cross-backend experiment)."""
    piv = df.pivot_table(index="config_label", columns="backend", values="measured_tps", aggfunc="median")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    piv.plot.bar(ax=ax)
    ax.set(ylabel="Decode throughput (tokens/s)", xlabel="", title="Backend comparison (identical workload)")
    ax.tick_params(axis="x", rotation=30, labelsize=7)
    return finish(fig, name, out_dir, "Backends report different timing definitions - see docs/backend_comparison.md.", synthetic)


def throughput_with_ci(agg: pd.DataFrame, out_dir=None, name="throughput_ci", synthetic=False):
    a = agg.dropna(subset=["measured_tps"]).sort_values("measured_tps").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(a) + 1.5))
    err = np.vstack([a["measured_tps"] - a["ci_lo"], a["ci_hi"] - a["measured_tps"]])
    ax.errorbar(a["measured_tps"], range(len(a)), xerr=err, fmt="o", ms=4, capsize=2,
                color="#1f77b4")
    ax.set_yticks(range(len(a)), [f"{r.model.split('/')[-1]} {r.kv_precision} b={r.batch_size} in={r.input_len}" for r in a.itertuples()], fontsize=6)
    ax.set(xlabel="Median decode throughput (tokens/s)", title="Throughput with bootstrap 95% CI")
    ax.grid(True, axis="x", alpha=0.3)
    return finish(fig, name, out_dir, "Percentile bootstrap over runs (n≈7): intervals are descriptive, coverage not guaranteed.", synthetic)
