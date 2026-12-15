"""KV cache implementations plugged into Hugging Face ``Cache`` (real attention execution).

``CompressedKVLayer`` stores history *only* in compressed form (fp16/bf16/fp32 passthrough,
int8, packed int4, fp8 when torch supports it) in preallocated buffers and appends in place.
On every ``update`` it returns a **dequantized view/copy** for attention.  This is an *unfused*
dequantization: a temporary fp16 tensor of the full cached length is materialised per layer per
step (freed after the layer's attention).  That temporary is real memory traffic and is the reason
unfused INT4/INT8 caches can be slower than FP16 even though they store fewer bytes; the roofline
model captures it with ``BackendTraits(dequant="unfused")``.

No duplicate full-precision cache is kept for quantized precisions.  The fp16 baseline uses the
same preallocated code path so the comparison isolates the numeric format, not the allocator.
"""

from __future__ import annotations

import re
from typing import Any

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from .quantizers import dequantize_int4, dequantize_int8, quantize_int4, quantize_int8, quantized_nbytes

_PASSTHROUGH = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class CompressedKVLayer(CacheLayerMixin):
    is_sliding = False
    is_compileable = False

    def __init__(self, precision: str = "fp16", group_size: int = 32, capacity: int | None = None) -> None:
        super().__init__()
        precision = precision.lower()
        if precision not in {*_PASSTHROUGH, "int8", "int4", "fp8"}:
            raise ValueError(f"unsupported KV precision {precision!r}")
        if precision == "fp8" and not hasattr(torch, "float8_e4m3fn"):
            raise ValueError("this torch build has no float8_e4m3fn")
        self.precision, self.group_size, self.capacity = precision, group_size, capacity
        self.length = 0
        self._buf: dict[str, torch.Tensor] = {}
        self.out_dtype = torch.float16

    # -- storage ----------------------------------------------------------------------
    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        b, h, _, d = key_states.shape
        self.dtype, self.device = key_states.dtype, key_states.device
        self.out_dtype = key_states.dtype
        cap = self.capacity or 256
        self._alloc(b, h, d, cap)
        self.is_initialized = True

    def _alloc(self, b: int, h: int, d: int, cap: int) -> None:
        dev = self.device
        new: dict[str, torch.Tensor] = {}
        for name in ("k", "v"):
            if self.precision in _PASSTHROUGH:
                new[name] = torch.empty(b, h, cap, d, dtype=_PASSTHROUGH[self.precision], device=dev)
            elif self.precision == "fp8":
                new[name] = torch.empty(b, h, cap, d, dtype=torch.float8_e4m3fn, device=dev)
            elif self.precision == "int8":
                new[name] = torch.empty(b, h, cap, d, dtype=torch.int8, device=dev)
                new[name + "_s"] = torch.empty(b, h, cap, d // self.group_size, dtype=torch.float16, device=dev)
            else:  # int4 packed
                new[name] = torch.empty(b, h, cap, d // 2, dtype=torch.uint8, device=dev)
                new[name + "_s"] = torch.empty(b, h, cap, d // self.group_size, dtype=torch.float16, device=dev)
        for k, t in new.items():
            if k in self._buf and self.length:
                t[:, :, : self.length] = self._buf[k][:, :, : self.length]
        self._buf = new
        self.capacity = cap

    def _write(self, name: str, x: torch.Tensor, sl: slice) -> None:
        if self.precision in _PASSTHROUGH or self.precision == "fp8":
            self._buf[name][:, :, sl] = x.to(self._buf[name].dtype)
        else:
            q, s = (quantize_int8 if self.precision == "int8" else quantize_int4)(x, self.group_size)
            self._buf[name][:, :, sl] = q
            self._buf[name + "_s"][:, :, sl] = s

    def _read(self, name: str) -> torch.Tensor:
        n = self.length
        t = self._buf[name][:, :, :n]
        if self.precision in _PASSTHROUGH:
            # zero-copy view when the stored dtype equals the model dtype (the normal case)
            return t if t.dtype == self.out_dtype else t.to(self.out_dtype)
        if self.precision == "fp8":
            return t.to(self.out_dtype)
        s = self._buf[name + "_s"][:, :, :n]
        fn = dequantize_int8 if self.precision == "int8" else dequantize_int4
        return fn(t, s, self.group_size, self.out_dtype)

    # -- Cache layer API ----------------------------------------------------------------
    def update(self, key_states: torch.Tensor, value_states: torch.Tensor,
               cache_kwargs: dict[str, Any] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        n = key_states.shape[-2]
        if self.length + n > self.capacity:  # amortised doubling (counted in nbytes)
            b, h, _, d = key_states.shape
            self._alloc(b, h, d, max(self.capacity * 2, self.length + n))
        sl = slice(self.length, self.length + n)
        self._write("k", key_states, sl)
        self._write("v", value_states, sl)
        self.length += n
        return self._read("k"), self._read("v")

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        return self.length + cache_position.shape[0], 0

    def get_seq_length(self) -> int:
        return self.length

    def get_max_cache_shape(self) -> int:
        return -1

    def reset(self) -> None:
        self.length = 0

    def nbytes(self) -> int:
        """Allocated bytes of the compressed buffers (payload + scales), full capacity."""
        return quantized_nbytes(*self._buf.values())

    def used_nbytes(self) -> int:
        """Bytes corresponding to the tokens actually stored (excludes spare capacity)."""
        if not self._buf or not self.capacity:
            return 0
        return int(self.nbytes() * self.length / self.capacity)


_SCHEME = re.compile(r"^kc(4|8)v(4|8)$")


def parse_scheme(name: str) -> tuple[int, int] | None:
    """'kc8v4' -> (8, 4): per-channel INT8 keys, per-token INT4 values."""
    m = _SCHEME.match(name.lower())
    return (int(m.group(1)), int(m.group(2))) if m else None


class ChannelKeyKVLayer(CacheLayerMixin):
    """KIVI-style cache: keys quantized **per channel** over blocks of ``block`` tokens, values per token.

    Why: Qwen2.5 keys have a few outlier channels (max/median up to ~40x in some layers).  A per-token group
    shares one scale across channels, so an outlier channel flattens its neighbours; per-channel scales
    isolate it (see PROGRESS.md for the measured effect).
    Layout: the newest ``residual_len`` .. ``residual_len+block-1`` tokens stay in full precision (needed because a
    per-channel scale needs a whole block of tokens); once ``residual_len + block`` tokens are pending, the
    oldest whole blocks are quantized and moved to the compressed store.  Keys are stored transposed
    ``[B, H, D, tokens]`` so a block's per-channel scale is one group along the last axis (packed INT4 packs
    along tokens).  Dequantization is unfused: attention receives a fresh fp tensor of the full length.
    """

    is_sliding = False
    is_compileable = False

    def __init__(self, k_bits: int = 8, v_bits: int = 4, block: int = 32, residual_len: int = 32,
                 group_size: int = 32, capacity: int | None = None) -> None:
        super().__init__()
        if k_bits not in (4, 8) or v_bits not in (4, 8):
            raise ValueError("k_bits and v_bits must be 4 or 8")
        if block < 2 or block % 2:
            raise ValueError("block must be an even integer >= 2")
        self.k_bits, self.v_bits, self.block, self.residual_len = k_bits, v_bits, block, residual_len
        self.group_size, self.capacity = group_size, capacity
        self.length = self.qlen = 0
        self.rk: torch.Tensor | None = None
        self.rv: torch.Tensor | None = None
        self._buf: dict[str, torch.Tensor] = {}
        self.out_dtype = torch.float16

    # -- storage -----------------------------------------------------------------------
    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.out_dtype = key_states.dtype
        b, h, _, d = key_states.shape
        cap = -(-(self.capacity or 256) // self.block) * self.block
        self._alloc(b, h, d, cap)
        self.is_initialized = True

    def _alloc(self, b: int, h: int, d: int, cap: int) -> None:
        dev, blk, g = self.device, self.block, self.group_size
        kd = cap if self.k_bits == 8 else cap // 2
        vd = d if self.v_bits == 8 else d // 2
        new = {"kq": torch.empty(b, h, d, kd, dtype=torch.int8 if self.k_bits == 8 else torch.uint8, device=dev),
               "ks": torch.empty(b, h, d, cap // blk, dtype=torch.float16, device=dev),
               "vq": torch.empty(b, h, cap, vd, dtype=torch.int8 if self.v_bits == 8 else torch.uint8, device=dev),
               "vs": torch.empty(b, h, cap, d // g, dtype=torch.float16, device=dev)}
        if self._buf and self.qlen:
            n, ku = self.qlen, self.qlen if self.k_bits == 8 else self.qlen // 2
            new["kq"][..., :ku] = self._buf["kq"][..., :ku]
            new["ks"][..., : n // blk] = self._buf["ks"][..., : n // blk]
            new["vq"][:, :, :n] = self._buf["vq"][:, :, :n]
            new["vs"][:, :, :n] = self._buf["vs"][:, :, :n]
        self._buf, self.capacity = new, cap

    def _flush(self) -> None:
        count = self.rk.shape[2]
        if count < self.residual_len + self.block:
            return
        nblk = (count - self.residual_len) // self.block
        n = nblk * self.block
        if self.qlen + n > self.capacity:
            b, h, _, d = self.rk.shape
            self._alloc(b, h, d, max(self.capacity * 2, self.qlen + n))
        kq_fn = quantize_int8 if self.k_bits == 8 else quantize_int4
        vq_fn = quantize_int8 if self.v_bits == 8 else quantize_int4
        q, s = kq_fn(self.rk[:, :, :n].transpose(-1, -2).contiguous(), self.block)  # group = one block of tokens
        o = self.qlen if self.k_bits == 8 else self.qlen // 2
        self._buf["kq"][..., o: o + q.shape[-1]] = q
        self._buf["ks"][..., self.qlen // self.block: self.qlen // self.block + nblk] = s
        q, s = vq_fn(self.rv[:, :, :n], self.group_size)
        self._buf["vq"][:, :, self.qlen: self.qlen + n] = q
        self._buf["vs"][:, :, self.qlen: self.qlen + n] = s
        self.rk, self.rv = self.rk[:, :, n:].contiguous(), self.rv[:, :, n:].contiguous()
        self.qlen += n

    def _body(self) -> tuple[torch.Tensor, torch.Tensor]:
        n, dt = self.qlen, self.out_dtype
        ku = n if self.k_bits == 8 else n // 2
        kd = dequantize_int8 if self.k_bits == 8 else dequantize_int4
        vd = dequantize_int8 if self.v_bits == 8 else dequantize_int4
        k = kd(self._buf["kq"][..., :ku], self._buf["ks"][..., : n // self.block], self.block, dt).transpose(-1, -2)
        v = vd(self._buf["vq"][:, :, :n], self._buf["vs"][:, :, :n], self.group_size, dt)
        return k, v

    # -- Cache layer API -------------------------------------------------------------
    def update(self, key_states: torch.Tensor, value_states: torch.Tensor,
               cache_kwargs: dict[str, Any] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.rk = key_states if self.rk is None else torch.cat([self.rk, key_states], dim=2)
        self.rv = value_states if self.rv is None else torch.cat([self.rv, value_states], dim=2)
        self.length += key_states.shape[2]
        self._flush()
        if self.qlen == 0:
            return self.rk, self.rv
        k, v = self._body()
        return torch.cat([k, self.rk.to(self.out_dtype)], dim=2), torch.cat([v, self.rv.to(self.out_dtype)], dim=2)

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        return self.length + cache_position.shape[0], 0

    def get_seq_length(self) -> int:
        return self.length

    def get_max_cache_shape(self) -> int:
        return -1

    def reset(self) -> None:
        self.length = self.qlen = 0
        self.rk = self.rv = None

    def nbytes(self) -> int:
        """Compressed buffers (full capacity) + the fp residual window currently held."""
        res = sum(t.numel() * t.element_size() for t in (self.rk, self.rv) if t is not None)
        return quantized_nbytes(*self._buf.values()) + res


def make_cache(precision: str, num_layers: int, group_size: int = 32, capacity: int | None = None) -> Cache:
    """HF ``Cache`` of :class:`CompressedKVLayer` (fp*/int8/int4/fp8) or :class:`ChannelKeyKVLayer` (``kc{K}v{V}``)."""
    scheme = parse_scheme(precision)
    if scheme:
        return Cache(layers=[ChannelKeyKVLayer(scheme[0], scheme[1], group_size, group_size, group_size, capacity)
                             for _ in range(num_layers)])
    return Cache(layers=[CompressedKVLayer(precision, group_size, capacity) for _ in range(num_layers)])


def cache_nbytes(cache: Cache) -> int:
    return sum(layer.nbytes() for layer in cache.layers if hasattr(layer, "nbytes"))
