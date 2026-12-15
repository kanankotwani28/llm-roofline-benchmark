"""Per-decode-step FLOP estimation (architecture aware) plus the 2*N baseline.

Convention: one multiply-accumulate = 2 FLOPs.  For one sequence generating one token
with ``ctx`` tokens attended (cached past + the new token):

per layer
  Q proj        2 * h * (n_heads*d)
  K, V proj     2 * 2 * h * (n_kv*d)        <- GQA shrinks this
  scores QK^T   2 * n_heads * d * ctx       <- every *query* head attends; K/V are shared
  weights  AV   2 * n_heads * d * ctx
  O proj        2 * (n_heads*d) * h
  SwiGLU MLP    3 * 2 * h * inter           (gate, up, down)
final: LM head  2 * h * vocab

Optional small terms (``include_minor``): softmax (~5 flops/score: max, sub, exp, sum, div),
RMSNorm (~5 flops/element, 2 per layer + final), RoPE (~6 flops/element on q and k),
SiLU*up (~5 flops/element of the intermediate).  These are rough and <1% of the total.
Embedding lookup is a gather (0 FLOPs).
"""

from __future__ import annotations

from dataclasses import dataclass

from .architecture import ModelArch


@dataclass(frozen=True)
class FlopBreakdown:
    qkv_proj: float
    attn_scores: float
    attn_values: float
    o_proj: float
    mlp: float
    lm_head: float
    minor: float

    @property
    def total(self) -> float:
        return (self.qkv_proj + self.attn_scores + self.attn_values + self.o_proj
                + self.mlp + self.lm_head + self.minor)

    @property
    def attention(self) -> float:
        return self.attn_scores + self.attn_values

    def as_dict(self) -> dict[str, float]:
        return {"qkv_proj": self.qkv_proj, "attn_scores": self.attn_scores,
                "attn_values": self.attn_values, "o_proj": self.o_proj, "mlp": self.mlp,
                "lm_head": self.lm_head, "minor": self.minor, "total": self.total}


def _check(batch: int, ctx: int) -> None:
    if batch < 1 or ctx < 1:
        raise ValueError(f"batch and ctx must be >= 1 (got {batch}, {ctx})")


def decode_step_flops(arch: ModelArch, batch: int, ctx: int, include_minor: bool = True) -> FlopBreakdown:
    """FLOPs of one decode step for ``batch`` sequences each attending to ``ctx`` tokens."""
    _check(batch, ctx)
    L, h, d = arch.num_layers, arch.hidden_size, arch.head_dim
    nh, nkv, inter = arch.num_heads, arch.num_kv_heads, arch.intermediate_size
    qkv = L * (2 * h * nh * d + 2 * 2 * h * nkv * d)
    scores = L * 2 * nh * d * ctx
    values = L * 2 * nh * d * ctx
    o = L * 2 * nh * d * h
    mlp = L * 3 * 2 * h * inter
    head = 2 * h * arch.vocab_size
    minor = 0.0
    if include_minor:
        minor = (L * (5 * nh * ctx + 2 * 5 * h + 6 * (nh + nkv) * d + 5 * inter) + 5 * h)
    return FlopBreakdown(*(batch * x for x in (qkv, scores, values, o, mlp, head, minor)))


def simplified_decode_flops(arch: ModelArch, batch: int) -> float:
    """Baseline: 2 * parameters per token. Ignores attention over context entirely."""
    _check(batch, 1)
    return 2.0 * arch.param_count * batch


def prefill_flops(arch: ModelArch, batch: int, seq_len: int) -> float:
    """Total prefill FLOPs (causal attention counts the triangle; LM head only on last token)."""
    _check(batch, seq_len)
    L, h, d = arch.num_layers, arch.hidden_size, arch.head_dim
    nh, nkv, inter = arch.num_heads, arch.num_kv_heads, arch.intermediate_size
    per_tok = L * (2 * h * nh * d + 4 * h * nkv * d + 2 * nh * d * h + 6 * h * inter)
    attn = L * 4 * nh * d * (seq_len * (seq_len + 1) / 2)  # sum_{t=1..S} 2*nh*d*t*2
    return batch * (per_tok * seq_len + attn + 2 * h * arch.vocab_size)
