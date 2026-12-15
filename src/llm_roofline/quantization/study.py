"""KV-cache quantization study: perplexity through the quantized cache, measured KV allocation,
analytical vs measured memory, and (CUDA only) subprocess-isolated sustainable batch search.

What is measured where
* perplexity      : any device (numerical quality is not a timing claim); quick or full mode.
* KV bytes        : real buffer allocations of ``CompressedKVLayer`` (any device).
* max batch       : CUDA only (needs real OOM behaviour); otherwise ``None`` + reason, plus a clearly
                    labelled *analytical* estimate if a VRAM size is known.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from ..analysis.tradeoffs import capacity_improvement, marginal_gains, pareto_front, recommend_precision
from ..backends.base import GenerationRequest, ModelSpec
from ..backends.pytorch_backend import PyTorchBackend
from ..benchmarking.capacity_search import search_max_batch, subprocess_probe
from ..config import QuantizationConfig
from ..modeling.architecture import ModelArch, load_architecture
from ..modeling.kv_cache import kv_cache_bytes, kv_reduction_pct
from ..modeling.memory import estimate_max_batch
from .perplexity import evaluate_perplexity, load_wikitext2_tokens, relative_degradation_pct


def run_study(cfg: QuantizationConfig, out_path: str | Path, device: str | None = None, model=None, tokenizer=None,
              tokens: torch.Tensor | None = None, arch: ModelArch | None = None, do_capacity: bool = True,
              capacity_limit: int = 1024) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = "fp16" if device.startswith("cuda") else "fp32"  # fp16 matmuls are not meaningful on CPU
    be = PyTorchBackend()
    be.load_model(ModelSpec(cfg.model, weight_dtype, device=device), model=model)
    arch = arch or load_architecture(cfg.model)
    if tokens is None:
        from transformers import AutoTokenizer

        tok = tokenizer or AutoTokenizer.from_pretrained(cfg.model)
        tokens = load_wikitext2_tokens(tok, cfg.split, text_file=cfg.text_file)
    max_windows = cfg.quick_windows if cfg.mode == "quick" else None
    rows, ppl_meta = [], {}
    for p in cfg.kv_precisions:
        r = evaluate_perplexity(be.model, tokens, p, cfg.window, cfg.chunk, cfg.group_size, max_windows)
        ppl_meta[p] = r.as_dict()
        gen = be.generate(GenerationRequest(4, cfg.window, 16, p, cfg.group_size))
        rows.append({"kv_precision": p, "ppl": r.ppl, "kv_bytes_measured": gen.kv_cache_bytes,
                     "kv_bytes_theoretical": kv_cache_bytes(arch, 4, cfg.window + 16, p, cfg.group_size),
                     "decode_tps_cpu_or_gpu": gen.decode_tps, "timing_source": gen.timing_source})
    t = pd.DataFrame(rows)
    base = t[t.kv_precision == "fp16"].iloc[0] if "fp16" in set(t.kv_precision) else t.iloc[0]
    t["ppl_degradation_pct"] = [relative_degradation_pct(base.ppl, x) for x in t.ppl]
    t["kv_reduction_pct"] = [kv_reduction_pct(base.kv_bytes_measured, x) for x in t.kv_bytes_measured]
    t["kv_bytes"] = t["kv_bytes_measured"]

    cap_note = None
    t["max_batch"], t["max_batch_source"] = None, None
    if do_capacity and device.startswith("cuda"):
        be.cleanup()  # probes run in fresh subprocesses and need the VRAM
        hist = {}
        for i, p in enumerate(t.kv_precision):
            sr = search_max_batch(lambda b, p=p: subprocess_probe(cfg.model, weight_dtype, p, cfg.capacity_input_len,
                                                                  cfg.capacity_output_len, b, group_size=cfg.group_size),
                                  limit=capacity_limit)
            t.loc[i, "max_batch"], t.loc[i, "max_batch_source"] = sr.max_batch, "measured"
            hist[p] = [h.__dict__ for h in sr.history]
        ppl_meta["capacity_history"] = hist
    else:
        cap_note = "max sustainable batch NOT measured (requires CUDA); analytical estimates only where VRAM is known"
        if device.startswith("cuda"):
            free = torch.cuda.mem_get_info()[0]
            for i, p in enumerate(t.kv_precision):
                t.loc[i, "max_batch"] = estimate_max_batch(arch, free, cfg.capacity_input_len + cfg.capacity_output_len, p,
                                                           weight_dtype, safety_margin_frac=0.05, group_size=cfg.group_size,
                                                           capacity_slack=0.0, unfused_dequant=True).max_batch
                t.loc[i, "max_batch_source"] = "analytical"

    result = {"config": cfg.model_dump(), "device": device, "weight_dtype": weight_dtype, "table": t.to_dict("records"),
              "ppl_meta": ppl_meta, "capacity_note": cap_note, "mode": cfg.mode}
    have_batch = t["max_batch"].notna().all()
    if have_batch:
        t["max_batch"] = t["max_batch"].astype(float)
        by = t.set_index("kv_precision")["max_batch"]
        result["capacity_improvement"] = {f"{b}_over_{a}": capacity_improvement(int(by[a]), int(by[b]))
                                           for a, b in [("fp16", "int8"), ("fp16", "int4"), ("int8", "int4")]
                                           if a in by.index and b in by.index and by[a] >= 1}
        result["pareto"] = pareto_front(t.assign(neg=-t.ppl_degradation_pct), ["max_batch", "neg"], [])[["kv_precision"]].kv_precision.tolist()
        result["recommendation"] = recommend_precision(t, cfg.max_ppl_degradation_pct, "max_batch")
        result["marginal_gains"] = marginal_gains(t.assign(decode_tps=t["decode_tps_cpu_or_gpu"])).to_dict("records")
    result["table"] = t.to_dict("records")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=2, default=float))
    be.cleanup()
    return result
