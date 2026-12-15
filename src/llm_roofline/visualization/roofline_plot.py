"""Shared plotting helpers and the roofline figure.  All figures are drawn from data passed in;
nothing here generates measurements.  ``synthetic=True`` stamps a visible SYNTHETIC watermark so
test fixtures can never be mistaken for results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..modeling.roofline import Ceilings  # noqa: E402

PALETTE = {"fp16": "#1f77b4", "int8": "#ff7f0e", "int4": "#2ca02c", "fp8": "#9467bd", "bf16": "#8c564b", "fp32": "#7f7f7f"}


def finish(fig, name: str, out_dir: str | Path | None, caption: str = "", synthetic: bool = False) -> list[Path]:
    """Add caption/watermark and save PNG + SVG."""
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC TEST DATA", ha="center", va="center", fontsize=32, color="red", alpha=0.25, rotation=25)
    if caption:
        fig.text(0.01, 0.005, caption, fontsize=7, color="#444", ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.03 if caption else 0, 1, 1))
    paths = []
    if out_dir:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "svg"):
            p = d / f"{name}.{ext}"
            fig.savefig(p, dpi=200 if ext == "png" else None)
            paths.append(p)
    plt.close(fig)
    return paths


def roofline_plot(ceil: Ceilings, points: list[dict], out_dir=None, name: str = "roofline", synthetic: bool = False,
                  title: str = "Roofline: decode-phase configurations"):
    """``points``: dicts with ai (FLOP/byte), perf (attained FLOP/s) and optional label/group."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ai_axis = np.logspace(-2, 4, 400)
    ax.plot(ai_axis, np.minimum(ceil.peak_flops, ceil.mem_bw * ai_axis), "k-", lw=2, label="roofline")
    ax.axvline(ceil.ridge_point, color="gray", ls="--", lw=1)
    ax.annotate(f"ridge = {ceil.ridge_point:.0f} FLOP/B", (ceil.ridge_point, ceil.peak_flops * 0.4), rotation=90,
                ha="right", fontsize=8, color="gray")
    groups = sorted({p.get("group", "") for p in points})
    for g in groups:
        pts = [p for p in points if p.get("group", "") == g]
        ax.scatter([p["ai"] for p in pts], [p["perf"] for p in pts], s=28, alpha=0.85,
                   color=PALETTE.get(g), label=g or "configs")
    ax.set(xscale="log", yscale="log", xlabel="Arithmetic intensity (FLOP/byte)", ylabel="Performance (FLOP/s)", title=title)
    ax.set_ylim(ceil.peak_flops * 1e-4, ceil.peak_flops * 2)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    return finish(fig, name, out_dir, f"Ceilings source: {ceil.source}. Memory roof = BW x AI; compute roof = peak FLOP/s.", synthetic)
