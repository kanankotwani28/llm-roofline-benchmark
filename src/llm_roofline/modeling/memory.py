"""Memory *capacity* (resident bytes) vs memory *traffic* (bytes moved per decode step).

Traffic assumptions for one batched decode step (documented in docs/roofline_theory.md):
* Weights are streamed from HBM **once per step**, not once per sequence: all B sequences are
  rows of the same GEMM, so weight reuse across the batch is B-fold.  (Valid when the GEMM
  kernel tiles the batch dimension, which holds for B <= ~64 on current libraries.)
* KV cache is read once per step for each sequence (no cross-sequence reuse) and one new
  K/V row per layer is written.
* Activations: ``activation_traffic_factor`` hidden-state-sized round trips per layer per
  sequence for *unfused* eager execution (residual, norms, projections outputs, MLP
  intermediates).  This is a coarse term; fused backends have a smaller factor.
* Logits: written in fp32 and re-read for sampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .architecture import ModelArch, dtype_bytes
from .kv_cache import bytes_per_element, get_precision, kv_cache_allocation


@dataclass(frozen=True)
class BackendTraits:
    """Backend-specific execution behaviour that changes memory traffic / overhead.

    cache_update : 'append'  -> in-place write of the new row (preallocated / paged cache)
                   'concat'  -> torch.cat style: whole cache is read and re-written each step
    dequant      : 'none' | 'unfused' | 'fused' (only matters for quantized KV precision).
                   'unfused' = read compressed, write fp16 temp, read fp16 temp for attention.
    gqa_materialized : K/V expanded to n_heads before attention (HF repeat_kv): attention
                   reads group_size x more KV bytes (and writes them once).
    activation_traffic_factor : hidden-sized read/write round trips per layer per sequence.
    """

    name: str = "generic"
    cache_update: str = "append"
    dequant: str = "none"
    gqa_materialized: bool = False
    activation_traffic_factor: float = 12.0

    def __post_init__(self) -> None:
        if self.cache_update not in {"append", "concat"}:
            raise ValueError(self.cache_update)
        if self.dequant not in {"none", "unfused", "fused"}:
            raise ValueError(self.dequant)


@dataclass(frozen=True)
class TrafficBreakdown:
    weights: float
    kv_read: float
    kv_write: float
    kv_temp: float          # dequant temporaries / GQA expansion / concat copies
    activations: float
    logits: float

    @property
    def total(self) -> float:
        return self.weights + self.kv_read + self.kv_write + self.kv_temp + self.activations + self.logits

    def as_dict(self) -> dict[str, float]:
        return {"weights": self.weights, "kv_read": self.kv_read, "kv_write": self.kv_write,
                "kv_temp": self.kv_temp, "activations": self.activations,
                "logits": self.logits, "total": self.total}


def decode_weight_read_bytes(arch: ModelArch, weight_dtype: str) -> float:
    """Bytes of weights streamed per decode step.

    Embedding *lookup* touches only B rows, but the LM head reads the full vocab x hidden
    matrix.  Tied: that matrix is the embedding table, already in param_count.  Untied: the
    input table is not streamed, so it is subtracted.
    """
    params = arch.param_count if arch.tie_embeddings else arch.param_count - arch.embedding_params
    return params * dtype_bytes(weight_dtype)


def decode_step_traffic(arch: ModelArch, batch: int, ctx: int, weight_dtype: str = "fp16",
                        kv_precision: str = "fp16", traits: BackendTraits | None = None,
                        group_size: int = 32, act_dtype: str = "fp16") -> TrafficBreakdown:
    traits = traits or BackendTraits()
    kv_bpe = bytes_per_element(kv_precision, group_size)
    fp16_bpe = 2.0
    row_elems = 2 * arch.num_layers * arch.num_kv_heads * arch.head_dim  # K+V elems per token
    kv_read = batch * ctx * row_elems * kv_bpe
    kv_write = batch * row_elems * kv_bpe
    temp = 0.0
    quantized = get_precision(kv_precision).quantized
    if traits.cache_update == "concat":
        temp += 2.0 * batch * ctx * row_elems * kv_bpe  # copy: read old + write new
    if quantized and traits.dequant == "unfused":
        full = batch * ctx * row_elems * fp16_bpe
        temp += 2.0 * full  # write fp16 temp, read it back in attention (compressed read counted above)
    if traits.gqa_materialized:
        full_fp = batch * ctx * row_elems * (kv_bpe if not quantized else fp16_bpe)
        temp += (arch.gqa_group_size - 1) * 2.0 * full_fp  # expanded write + read
    act = batch * arch.num_layers * traits.activation_traffic_factor * arch.hidden_size * dtype_bytes(act_dtype)
    logits = batch * arch.vocab_size * 4.0 * 2.0
    return TrafficBreakdown(decode_weight_read_bytes(arch, weight_dtype), kv_read, kv_write, temp, act, logits)


# ---- capacity ----------------------------------------------------------------------------
@dataclass(frozen=True)
class MemoryBudget:
    available_vram: float
    model_weights: float
    runtime_overhead: float
    workspace: float
    safety_margin: float

    @property
    def kv_budget(self) -> float:
        """Available KV Budget = VRAM - weights - runtime overhead - workspace - safety margin."""
        return self.available_vram - self.model_weights - self.runtime_overhead - self.workspace - self.safety_margin


@dataclass(frozen=True)
class CapacityEstimate:
    budget: MemoryBudget
    per_sequence_bytes: float
    max_batch: int
    per_sequence_workspace: float = 0.0
    notes: list[str] = field(default_factory=list)


def per_sequence_workspace_bytes(arch: ModelArch, seq_len: int, kv_precision: str = "fp16",
                                 unfused_dequant: bool = False) -> float:
    """Transient per-sequence memory: fp32 logits + (optionally) one layer's dequantized K/V temp."""
    logits = arch.vocab_size * 4.0
    temp = 0.0
    if unfused_dequant and get_precision(kv_precision).quantized:
        temp = 2.0 * seq_len * arch.kv_dim * 2.0 * 2  # K and V, fp16, x2 for transient copy
    return logits + temp


def estimate_max_batch(arch: ModelArch, available_vram: float, seq_len: int, kv_precision: str = "fp16",
                       weight_dtype: str = "fp16", runtime_overhead: float = 600e6,
                       workspace: float = 256e6, safety_margin_frac: float = 0.05,
                       group_size: int = 32, block_size: int | None = None,
                       residual_len: int = 0, capacity_slack: float = 0.0,
                       unfused_dequant: bool = False) -> CapacityEstimate:
    """Analytical upper bound on the sustainable batch size (a hypothesis to test, not a result)."""
    budget = MemoryBudget(available_vram, arch.weight_bytes(weight_dtype), runtime_overhead, workspace,
                          safety_margin_frac * available_vram)
    one = kv_cache_allocation(arch, 1, seq_len, kv_precision, group_size, block_size=block_size,
                              residual_len=residual_len, capacity_slack=capacity_slack).allocated_bytes
    ws = per_sequence_workspace_bytes(arch, seq_len, kv_precision, unfused_dequant)
    per_seq = one + ws
    mb = max(0, int(budget.kv_budget // per_seq)) if budget.kv_budget > 0 else 0
    return CapacityEstimate(budget, one, mb, ws)
