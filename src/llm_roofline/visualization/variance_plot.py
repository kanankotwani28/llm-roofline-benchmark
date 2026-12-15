"""Benchmark-reliability figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .roofline_plot import finish


def variability_plot(vt: pd.DataFrame, out_dir=None, name="variability", synthetic=False):
    """vt = analysis.protocols.variability_table output."""
    cols = {"cv_A_naive": "A naive", "cv_B1_interleaved": "B1 +interleave", "cv_B2_filtered": "B2 +telemetry filter",
            "cv_B3_robust": "B3 robust CV"}
    data = [vt[c].dropna() for c in cols]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.boxplot(data, tick_labels=list(cols.values()), showmeans=True)
    ax.set(ylabel="Run-to-run CV (%) per config", title="Run-to-run variability by protocol")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    return finish(fig, name, out_dir, "CV = 100·std/mean over repeated runs of the same config. B3 changes the summary, not the physical noise.", synthetic)


def telemetry_timeseries(samples_jsonl: str | Path, out_dir=None, name="telemetry_timeseries", synthetic=False):
    rows = [json.loads(line) for line in Path(samples_jsonl).read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("no telemetry samples")
    t = df["t"] - df["t"].iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, df["sm_clock_mhz"], color="#1f77b4", label="SM clock (MHz)")
    ax.set(xlabel="Time (s)", ylabel="SM clock (MHz)")
    ax2 = ax.twinx()
    ax2.plot(t, df["temperature_c"], color="#d62728", label="Temperature (°C)")
    ax2.set_ylabel("Temperature (°C)")
    ax.set_title("SM clock and temperature during the experiment")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)
    return finish(fig, name, out_dir, "Raw NVML samples, wall-clock aligned with run start/end stamps.", synthetic)
