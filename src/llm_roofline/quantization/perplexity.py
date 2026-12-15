"""Teacher-forced perplexity through the *actual* (possibly quantized) KV cache.

Each window of ``window`` tokens is processed left-to-right in chunks of ``chunk`` tokens with a
fresh cache of the requested precision.  Because ``CompressedKVLayer.update`` returns the
dequantized tensors for *all* cached positions including the current chunk, every attention
operation consumes quantized K/V - there is no full-sequence fp16 forward that bypasses the cache.
(Pessimistic detail: the current chunk's K/V are also quantized before use; real decode kernels
often attend to the new token's K/V at full precision.)

    PPL = exp(sum NLL / n_valid_tokens);  n_valid = windows * (window - 1)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .cache_adapter import make_cache


@dataclass
class PerplexityResult:
    kv_precision: str
    group_size: int
    window: int
    chunk: int
    n_windows: int
    n_tokens: int
    nll_sum: float
    ppl: float

    def as_dict(self) -> dict:
        return asdict(self)


def load_wikitext2_tokens(tokenizer, split: str = "test", max_tokens: int | None = None,
                          text_file: str | None = None) -> torch.Tensor:
    """Tokenize WikiText-2 (raw) joined by blank lines, or a local text file (offline use)."""
    if text_file:
        text = open(text_file, encoding="utf-8").read()
    else:
        from datasets import load_dataset

        try:  # canonical namespaced id; older `datasets` releases only know the bare name
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
        except Exception:
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        text = "\n\n".join(ds["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    return ids[:max_tokens] if max_tokens else ids


@torch.inference_mode()
def evaluate_perplexity(model, token_ids: torch.Tensor, kv_precision: str = "fp16", window: int = 512,
                        chunk: int = 64, group_size: int = 32, max_windows: int | None = None
                        ) -> PerplexityResult:
    device = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers
    n_windows = token_ids.numel() // window
    if max_windows:
        n_windows = min(n_windows, max_windows)
    if n_windows < 1:
        raise ValueError("not enough tokens for one window")
    nll, count = 0.0, 0
    for w in range(n_windows):
        ids = token_ids[w * window:(w + 1) * window].to(device).unsqueeze(0)
        cache = make_cache(kv_precision, n_layers, group_size, capacity=window)
        for s in range(0, window - 1, chunk):
            e = min(s + chunk, window - 1)  # inputs ids[s:e] predict ids[s+1:e+1]
            out = model(input_ids=ids[:, s:e], past_key_values=cache, use_cache=True)
            logits = out.logits.float()
            nll += F.cross_entropy(logits[0], ids[0, s + 1:e + 1], reduction="sum").item()
            count += e - s
    return PerplexityResult(kv_precision, group_size, window, chunk, n_windows, count, nll,
                            math.exp(nll / count))


def relative_degradation_pct(baseline_ppl: float, quant_ppl: float) -> float:
    return 100.0 * (quant_ppl - baseline_ppl) / baseline_ppl
