"""KV-cache memory / capacity / quality figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from ..modeling.architecture import ModelArch
from ..modeling.kv_cache import kv_cache_bytes
from .roofline_plot import PALETTE, finish


def kv_memory_vs_context(arch: ModelArch, batch: int = 8, precisions=("fp16", "int8", "int4"), contexts=None,
                         out_dir=None, name="kv_memory_vs_context", synthetic=False, group_size=32):
    """Analytical curves (labelled as such) - measured allocations are shown in precision_memory_bars."""
    contexts = contexts or [256, 512, 1024, 2048, 4096, 8192, 16384]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for p in precisions:
        ax.plot(contexts, [kv_cache_bytes(arch, batch, c, p, group_size) / 2**30 for c in contexts], "o-",
                color=PALETTE[p], label=p)
    ax.set(xscale="log", xlabel="Cached sequence length (tokens)", ylabel="KV cache (GiB)",
           title=f"KV memory vs context - {arch.name.split('/')[-1]}, batch {batch} (analytical)")
    ax.set_xticks(contexts, [str(c) for c in contexts], rotation=45, fontsize=7)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return finish(fig, name, out_dir, f"GQA: {arch.num_kv_heads} KV heads vs {arch.num_heads} query heads; group size {group_size}.", synthetic)


def precision_memory_bars(df: pd.DataFrame, out_dir=None, name="precision_memory", synthetic=False):
    """df columns: kv_precision, kv_bytes (measured or analytical), source."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(df["kv_precision"], df["kv_bytes"] / 2**20, color=[PALETTE.get(p) for p in df["kv_precision"]])
    ax.set(ylabel="KV cache (MiB)", title="KV memory by precision (identical workload)")
    return finish(fig, name, out_dir, f"Source: {', '.join(sorted(set(df.get('source', ['n/a']))))}.", synthetic)


def max_batch_bars(df: pd.DataFrame, out_dir=None, name="max_batch", synthetic=False):
    """df columns: kv_precision, max_batch, source ('measured'|'analytical')."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(df["kv_precision"], df["max_batch"], color=[PALETTE.get(p) for p in df["kv_precision"]])
    ax.set(ylabel="Max sustainable batch size", title="Sustainable batch size by KV precision")
    return finish(fig, name, out_dir, f"Source: {', '.join(sorted(set(df.get('source', ['n/a']))))}.", synthetic)


def ppl_vs_memory(df: pd.DataFrame, out_dir=None, name="ppl_vs_memory", synthetic=False):
    """df columns: kv_precision, kv_reduction_pct, ppl_degradation_pct."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for r in df.itertuples():
        ax.scatter(r.kv_reduction_pct, r.ppl_degradation_pct, s=80, color=PALETTE.get(r.kv_precision))
        ax.annotate(r.kv_precision, (r.kv_reduction_pct, r.ppl_degradation_pct), textcoords="offset points", xytext=(6, 4))
    ax.set(xlabel="KV memory reduction vs fp16 (%)", ylabel="Relative perplexity degradation (%)",
           title="Quality cost of KV compression")
    ax.grid(True, alpha=0.3)
    return finish(fig, name, out_dir, "Perplexity measured through the quantized cache (see docs/kv_cache_quantization.md).", synthetic)


def pareto_plot(df: pd.DataFrame, front: pd.DataFrame, out_dir=None, name="pareto", synthetic=False):
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.scatter(df["ppl_degradation_pct"], df["max_batch"], s=70, color="#bbb", label="dominated")
    ax.scatter(front["ppl_degradation_pct"], front["max_batch"], s=90, color="#d62728", label="Pareto-optimal")
    for r in df.itertuples():
        ax.annotate(r.kv_precision, (r.ppl_degradation_pct, r.max_batch), textcoords="offset points", xytext=(6, 4))
    ax.set(xlabel="Relative perplexity degradation (%)", ylabel="Max sustainable batch size", title="Quantization Pareto frontier")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return finish(fig, name, out_dir, "Objectives: maximise batch size (and throughput), minimise perplexity degradation and memory.", synthetic)
