"""Symmetric group-wise KV quantizers (INT8, packed INT4) and their inverses.

Layout: groups run along the *last* dimension (head_dim), so each token's K/V row quantizes
independently of every other token - required for append-only decode caches.

    scale = max(|x|) / qmax        (qmax = 127 for INT8, 7 for INT4)
    q     = clamp(round(x / scale), -qmax, qmax)
    x_hat = q * scale

Scales are stored as fp16 (2 bytes / group) and the *rounded* fp16 scale is used on both the
quantize and dequantize side, so the round trip is consistent.  INT4 values are stored with an
offset of +8 as unsigned nibbles and two nibbles are packed per byte (low nibble = even index).
"""

from __future__ import annotations

import torch

QMAX = {"int8": 127, "int4": 7}
_MIN_SCALE = 6.2e-5  # smallest normal fp16; avoids 0 / subnormal scales for all-zero groups


def _grouped(x: torch.Tensor, group_size: int) -> torch.Tensor:
    d = x.shape[-1]
    if d % group_size:
        raise ValueError(f"last dim {d} not divisible by group_size {group_size}")
    return x.reshape(*x.shape[:-1], d // group_size, group_size)


def _quantize_levels(x: torch.Tensor, group_size: int, qmax: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = _grouped(x.float(), group_size)
    scale = (g.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(_MIN_SCALE).to(torch.float16)
    q = torch.clamp(torch.round(g / scale.float()), -qmax, qmax).to(torch.int8)
    return q.reshape(x.shape), scale.squeeze(-1)


def _dequantize_levels(q: torch.Tensor, scale: torch.Tensor, group_size: int, dtype: torch.dtype) -> torch.Tensor:
    g = _grouped(q.float(), group_size) * scale.float().unsqueeze(-1)
    return g.reshape(q.shape).to(dtype)


def quantize_int8(x: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (int8 tensor same shape as x, fp16 scales [..., D/group_size])."""
    return _quantize_levels(x, group_size, QMAX["int8"])


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor, group_size: int = 32,
                    dtype: torch.dtype = torch.float16) -> torch.Tensor:
    return _dequantize_levels(q, scale, group_size, dtype)


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack signed values in [-8, 7] (last dim even) into uint8, two per byte."""
    if q.shape[-1] % 2:
        raise ValueError("last dim must be even to pack int4")
    u = (q.to(torch.int16) + 8).to(torch.uint8)  # 0..15
    return u[..., 0::2] | (u[..., 1::2] << 4)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_int4`; returns int8 in [-8, 7] with doubled last dim."""
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = (packed >> 4).to(torch.int8) - 8
    return torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def quantize_int4(x: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (packed uint8 [..., D/2], fp16 scales [..., D/group_size]); levels in [-7, 7]."""
    q, scale = _quantize_levels(x, group_size, QMAX["int4"])
    return pack_int4(q), scale


def dequantize_int4(packed: torch.Tensor, scale: torch.Tensor, group_size: int = 32,
                    dtype: torch.dtype = torch.float16) -> torch.Tensor:
    return _dequantize_levels(unpack_int4(packed), scale, group_size, dtype)


def quantized_nbytes(*tensors: torch.Tensor) -> int:
    """Real storage in bytes (what the allocator holds), used for memory accounting."""
    return sum(t.numel() * t.element_size() for t in tensors)
