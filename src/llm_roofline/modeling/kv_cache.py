"""Analytical KV-cache memory model.

Theoretical:  KV bytes = 2 * L * B * S * n_kv * d * bytes_per_element
(2 = keys and values).  On top of that an *allocation* model adds quantization
metadata (scales / zero points), a full-precision residual window, alignment padding,
and paged-block rounding.  GQA enters only through ``n_kv`` (not ``n_heads``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .architecture import ModelArch


@dataclass(frozen=True)
class KVPrecision:
    name: str
    bits: int
    quantized: bool  # carries scale metadata


KV_PRECISIONS: dict[str, KVPrecision] = {
    "fp32": KVPrecision("fp32", 32, False),
    "fp16": KVPrecision("fp16", 16, False),
    "bf16": KVPrecision("bf16", 16, False),
    "fp8": KVPrecision("fp8", 8, False),   # e4m3/e5m2 float, NOT integer; per-tensor scale ignored
    "int8": KVPrecision("int8", 8, True),
    "int4": KVPrecision("int4", 4, True),
    # KIVI-style mixed schemes: keys per-channel (scale per channel per token-block), values per-token groups,
    # recent tokens kept in fp16.  `bits` is the K/V average; with block == group_size the metadata cost is
    # identical to per-token grouping (2 B per `group_size` elements).  Residual window: use residual_len.
    "kc8v8": KVPrecision("kc8v8", 8, True),
    "kc8v4": KVPrecision("kc8v4", 6, True),
    "kc4v8": KVPrecision("kc4v8", 6, True),
    "kc4v4": KVPrecision("kc4v4", 4, True),
}


def get_precision(name: str) -> KVPrecision:
    try:
        return KV_PRECISIONS[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown KV precision {name!r}; known: {sorted(KV_PRECISIONS)}") from exc


def bytes_per_element(precision: str, group_size: int = 32, scale_bytes: int = 2,
                      zero_point: bool = False) -> float:
    """Average stored bytes per KV element including per-group metadata.

    Symmetric quantization stores one scale per group (``scale_bytes``, fp16 by default);
    asymmetric adds a zero point of the same width.
    """
    p = get_precision(precision)
    bpe = p.bits / 8.0
    if p.quantized:
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        bpe += (scale_bytes * (2 if zero_point else 1)) / group_size
    return bpe


@dataclass(frozen=True)
class KVAllocation:
    theoretical_bytes: float   # 2*L*B*S*nkv*d * (payload bits only, no metadata)
    payload_bytes: float
    metadata_bytes: float
    residual_extra_bytes: float
    padding_bytes: float
    allocated_bytes: float     # what a backend would actually reserve

    @property
    def overhead_fraction(self) -> float:
        return self.allocated_bytes / self.theoretical_bytes - 1.0


def kv_elements(arch: ModelArch, batch: int, seq_len: int) -> int:
    """Number of K plus V elements: 2 * L * B * S * n_kv * d."""
    return 2 * arch.num_layers * batch * seq_len * arch.num_kv_heads * arch.head_dim


def kv_cache_bytes(arch: ModelArch, batch: int, seq_len: int, precision: str = "fp16",
                   group_size: int = 32, zero_point: bool = False) -> float:
    """Resident KV bytes including quantization metadata (no padding / paging)."""
    return kv_elements(arch, batch, seq_len) * bytes_per_element(precision, group_size, zero_point=zero_point)


def kv_cache_allocation(arch: ModelArch, batch: int, seq_len: int, precision: str = "fp16",
                        group_size: int = 32, zero_point: bool = False, residual_len: int = 0,
                        block_size: int | None = None, align_bytes: int = 1,
                        capacity_slack: float = 0.0) -> KVAllocation:
    """Effective allocated KV bytes.

    residual_len : most recent tokens kept in fp16 (KIVI-style) on top of the quantized body.
    block_size   : paged allocation granularity in tokens (vLLM-style); per-sequence length is
                   rounded up to a multiple of it -> internal fragmentation.
    align_bytes  : each (layer, seq, K|V) tensor allocation rounded up to this many bytes.
    capacity_slack: fractional over-allocation (e.g. 1.0 for amortised doubling buffers).
    """
    if residual_len < 0 or capacity_slack < 0:
        raise ValueError("residual_len and capacity_slack must be >= 0")
    p = get_precision(precision)
    per_tok_elems = 2 * arch.num_layers * arch.num_kv_heads * arch.head_dim
    theoretical = batch * seq_len * per_tok_elems * p.bits / 8.0

    stored_len = seq_len if block_size is None else math.ceil(seq_len / block_size) * block_size
    stored_len = math.ceil(stored_len * (1.0 + capacity_slack))
    resid = min(residual_len, seq_len) if p.quantized else 0
    body_len = stored_len - resid

    payload = batch * body_len * per_tok_elems * p.bits / 8.0
    metadata = 0.0
    if p.quantized:
        metadata = batch * body_len * per_tok_elems / group_size * 2 * (2 if zero_point else 1)
    residual_bytes = batch * resid * per_tok_elems * 2.0  # fp16 residual window
    raw = payload + metadata + residual_bytes
    n_tensors = 2 * arch.num_layers * batch
    per_tensor = raw / n_tensors
    padded = math.ceil(per_tensor / align_bytes) * align_bytes * n_tensors if align_bytes > 1 else raw
    return KVAllocation(
        theoretical_bytes=theoretical,
        payload_bytes=payload,
        metadata_bytes=metadata,
        residual_extra_bytes=residual_bytes,
        padding_bytes=padded - raw,
        allocated_bytes=padded,
    )


def kv_reduction_pct(baseline_bytes: float, quantized_bytes: float) -> float:
    """100 * (baseline - quantized) / baseline."""
    return 100.0 * (baseline_bytes - quantized_bytes) / baseline_bytes
