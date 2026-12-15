"""Roofline model and decode throughput prediction.

    AI            = FLOPs / bytes
    attainable    = min(peak_flops, bw * AI)
    ridge         = peak_flops / bw
    t_compute     = FLOPs / (peak_flops * compute_eff)
    t_memory      = bytes / (bw * bw_eff)
    t_step        = max(t_compute, t_memory) + overhead_fixed + overhead_per_layer * L
    throughput    = B / t_step           (aggregate tokens/s; per-sequence = 1 / t_step)

Assumption: compute and memory overlap perfectly *within* a step (max, not sum); kernel launch
and framework overhead do not overlap and are added.  The step time is evaluated at every
generated position (context grows) and summed - see ``predict_generation``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .architecture import ModelArch
from .flops import decode_step_flops, simplified_decode_flops
from .memory import BackendTraits, TrafficBreakdown, decode_step_traffic, decode_weight_read_bytes


@dataclass(frozen=True)
class Ceilings:
    """Hardware ceilings in FLOP/s and bytes/s, with provenance."""

    peak_flops: float
    mem_bw: float
    source: str = "unspecified"  # 'theoretical' | 'measured' | 'user'

    def __post_init__(self) -> None:
        if self.peak_flops <= 0 or self.mem_bw <= 0:
            raise ValueError("ceilings must be positive")

    @property
    def ridge_point(self) -> float:
        """FLOPs/byte at which the memory and compute roofs meet."""
        return self.peak_flops / self.mem_bw


@dataclass(frozen=True)
class ModelParams:
    """Calibratable, interpretable parameters (defaults = uncalibrated ideal model)."""

    compute_eff: float = 1.0
    bw_eff: float = 1.0
    overhead_fixed_s: float = 0.0
    overhead_per_layer_s: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    if bytes_moved <= 0:
        raise ValueError("bytes_moved must be > 0")
    return flops / bytes_moved


def attainable_flops(ceil: Ceilings, ai: float) -> float:
    return min(ceil.peak_flops, ceil.mem_bw * ai)


def classify(ceil: Ceilings, ai: float, tolerance: float = 0.25) -> str:
    """'memory-bound' | 'compute-bound' | 'near-ridge' (AI within +-tolerance of ridge)."""
    ridge = ceil.ridge_point
    if abs(ai - ridge) <= tolerance * ridge:
        return "near-ridge"
    return "memory-bound" if ai < ridge else "compute-bound"


@dataclass(frozen=True)
class StepPrediction:
    batch: int
    ctx: int
    flops: float
    traffic: TrafficBreakdown
    arithmetic_intensity: float
    attainable_flops: float
    bottleneck: str
    t_compute: float
    t_memory: float
    t_overhead: float
    step_time: float

    @property
    def throughput(self) -> float:
        return self.batch / self.step_time


def predict_decode_step(arch: ModelArch, ceil: Ceilings, batch: int, ctx: int, weight_dtype: str = "fp16",
                        kv_precision: str = "fp16", traits: BackendTraits | None = None,
                        params: ModelParams | None = None, group_size: int = 32,
                        simplified: bool = False) -> StepPrediction:
    """One decode step.  ``simplified=True`` -> 2*N FLOPs and weight-only traffic baseline."""
    params = params or ModelParams()
    if simplified:
        flops = simplified_decode_flops(arch, batch)
        w = decode_weight_read_bytes(arch, weight_dtype)
        traffic = TrafficBreakdown(w, 0.0, 0.0, 0.0, 0.0, 0.0)
    else:
        flops = decode_step_flops(arch, batch, ctx).total
        traffic = decode_step_traffic(arch, batch, ctx, weight_dtype, kv_precision, traits, group_size)
    ai = arithmetic_intensity(flops, traffic.total)
    t_c = flops / (ceil.peak_flops * params.compute_eff)
    t_m = traffic.total / (ceil.mem_bw * params.bw_eff)
    t_o = params.overhead_fixed_s + params.overhead_per_layer_s * arch.num_layers
    return StepPrediction(batch, ctx, flops, traffic, ai, attainable_flops(ceil, ai), classify(ceil, ai),
                          t_c, t_m, t_o, max(t_c, t_m) + t_o)


@dataclass(frozen=True)
class GenerationPrediction:
    batch: int
    input_len: int
    output_len: int
    decode_steps: int
    decode_time: float
    aggregate_tps: float
    per_sequence_tps: float
    mean_ai: float
    mean_flops: float
    mean_bytes: float
    bottleneck: str   # majority bottleneck over steps
    first_step: StepPrediction
    last_step: StepPrediction


def predict_generation(arch: ModelArch, ceil: Ceilings, batch: int, input_len: int, output_len: int,
                       weight_dtype: str = "fp16", kv_precision: str = "fp16",
                       traits: BackendTraits | None = None, params: ModelParams | None = None,
                       group_size: int = 32, simplified: bool = False) -> GenerationPrediction:
    """Decode-phase prediction with growing context.

    Token 1 is produced by prefill; decode step j (j = 0..output_len-2) consumes the token at
    position input_len + j and attends to ctx = input_len + j + 1 tokens.  Prefill is *not*
    included, matching the harness's decode-throughput definition.
    """
    if output_len < 2:
        raise ValueError("output_len must be >= 2 (token 1 comes from prefill)")
    steps = [predict_decode_step(arch, ceil, batch, input_len + j + 1, weight_dtype, kv_precision, traits,
                                 params, group_size, simplified) for j in range(output_len - 1)]
    total_t = sum(s.step_time for s in steps)
    n = len(steps)
    kinds = [s.bottleneck for s in steps]
    major = max(set(kinds), key=kinds.count)
    return GenerationPrediction(batch, input_len, output_len, n, total_t, batch * n / total_t,
                                n / total_t, sum(s.arithmetic_intensity for s in steps) / n,
                                sum(s.flops for s in steps) / n, sum(s.traffic.total for s in steps) / n,
                                major, steps[0], steps[-1])
