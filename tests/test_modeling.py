import math

import pytest
from conftest import QWEN05_CFG, TINY_ARCH_CFG

from llm_roofline.modeling.architecture import ModelArch, dtype_bytes
from llm_roofline.modeling.calibration import Observation, fit_params, predict_obs, split_calibration_holdout
from llm_roofline.modeling.flops import decode_step_flops, prefill_flops, simplified_decode_flops
from llm_roofline.modeling.kv_cache import bytes_per_element, kv_cache_allocation, kv_cache_bytes, kv_reduction_pct
from llm_roofline.modeling.memory import BackendTraits, decode_step_traffic, decode_weight_read_bytes, estimate_max_batch
from llm_roofline.modeling.roofline import (
    Ceilings,
    ModelParams,
    arithmetic_intensity,
    attainable_flops,
    classify,
    predict_decode_step,
    predict_generation,
)


# ---- architecture ----------------------------------------------------------------------
def test_architecture_extraction(qwen05):
    assert (qwen05.num_layers, qwen05.hidden_size, qwen05.num_heads, qwen05.num_kv_heads) == (24, 896, 14, 2)
    assert qwen05.head_dim == 64 and qwen05.gqa_group_size == 7
    assert qwen05.param_count == 494_032_768  # official Qwen2.5-0.5B parameter count


def test_explicit_head_dim_overrides_hidden_over_heads(tiny_arch):
    assert tiny_arch.head_dim == 2  # explicit head_dim in config
    derived = ModelArch.from_config_dict({k: v for k, v in TINY_ARCH_CFG.items() if k != "head_dim"}, "x")
    assert derived.head_dim == 4 // 2


def test_dtype_bytes():
    assert dtype_bytes("fp16") == 2 and dtype_bytes("int4") == 0.5
    with pytest.raises(ValueError):
        dtype_bytes("fp7")


# ---- flops -----------------------------------------------------------------------------
def test_decode_flops_hand_computed(tiny_arch):
    # L=1 h=4 nh=2 nkv=1 d=2 inter=8 vocab=10, ctx=3, batch=1 (derivation in comments of flops.py)
    f = decode_step_flops(tiny_arch, 1, 3, include_minor=False)
    assert f.qkv_proj == 64 and f.attn_scores == 24 and f.attn_values == 24
    assert f.o_proj == 32 and f.mlp == 192 and f.lm_head == 80 and f.total == 416


def test_flops_scale_linearly_with_batch(qwen05):
    assert decode_step_flops(qwen05, 8, 512).total == pytest.approx(8 * decode_step_flops(qwen05, 1, 512).total)


def test_attention_flops_grow_with_context_but_not_weights(qwen05):
    a, b = decode_step_flops(qwen05, 1, 512), decode_step_flops(qwen05, 1, 1024)
    assert b.attention == pytest.approx(2 * a.attention) and b.mlp == a.mlp and b.lm_head == a.lm_head


def test_gqa_reduces_kv_projection_flops(qwen05):
    mha = ModelArch.from_config_dict({**QWEN05_CFG, "num_key_value_heads": 14}, "mha")
    assert decode_step_flops(mha, 1, 512).qkv_proj > decode_step_flops(qwen05, 1, 512).qkv_proj
    # attention-score FLOPs are determined by query heads, so GQA does not change them
    assert decode_step_flops(mha, 1, 512).attn_scores == decode_step_flops(qwen05, 1, 512).attn_scores


def test_simplified_baseline_is_2n(qwen05):
    assert simplified_decode_flops(qwen05, 1) == 2 * qwen05.param_count
    arch_aware = decode_step_flops(qwen05, 1, 1).total
    assert arch_aware == pytest.approx(simplified_decode_flops(qwen05, 1), rel=0.02)  # agree at ctx=1 (embedding table ~= lm_head)


def test_prefill_flops_positive_and_input_validation(qwen05):
    d = decode_step_flops(qwen05, 1, 1)
    assert prefill_flops(qwen05, 1, 128) > 128 * (d.total - d.lm_head) * 0.95  # LM head only on the last prompt token
    with pytest.raises(ValueError):
        decode_step_flops(qwen05, 0, 10)


# ---- KV cache --------------------------------------------------------------------------
def test_kv_formula_qwen05(qwen05):
    # 2 * 24 layers * 2 kv heads * 64 dim * 2 bytes = 12288 B per token per sequence
    assert kv_cache_bytes(qwen05, 1, 1, "fp16") == 12288
    assert kv_cache_bytes(qwen05, 8, 2048, "fp16") == 8 * 2048 * 12288


def test_gqa_cache_is_group_size_smaller_than_mha(qwen05):
    mha_bytes = 2 * qwen05.num_layers * qwen05.num_heads * qwen05.head_dim * 2
    assert mha_bytes / 12288 == qwen05.gqa_group_size == 7


def test_quantization_metadata_accounting():
    assert bytes_per_element("fp16") == 2.0
    assert bytes_per_element("int8", 32) == pytest.approx(1 + 2 / 32)
    assert bytes_per_element("int4", 32) == pytest.approx(0.5 + 2 / 32)
    assert bytes_per_element("int8", 32, zero_point=True) == pytest.approx(1 + 4 / 32)


def test_kv_reduction_percentages(qwen05):
    base = kv_cache_bytes(qwen05, 4, 1024, "fp16")
    assert kv_reduction_pct(base, kv_cache_bytes(qwen05, 4, 1024, "int8", 32)) == pytest.approx(46.875)
    assert kv_reduction_pct(base, kv_cache_bytes(qwen05, 4, 1024, "int4", 32)) == pytest.approx(71.875)


def test_allocation_padding_paging_residual(qwen05):
    a = kv_cache_allocation(qwen05, 2, 100, "fp16", block_size=16)
    assert a.allocated_bytes == pytest.approx(2 * 112 * 12288)  # 100 -> 7 blocks of 16
    assert a.allocated_bytes > a.theoretical_bytes
    q = kv_cache_allocation(qwen05, 2, 100, "int8", group_size=32, residual_len=32)
    assert q.residual_extra_bytes == 2 * 32 * 12288 and q.metadata_bytes > 0
    p = kv_cache_allocation(qwen05, 1, 3, "int4", align_bytes=4096)
    assert p.padding_bytes > 0 and p.allocated_bytes % 4096 == 0


# ---- memory / traffic ------------------------------------------------------------------
def test_weights_not_reread_per_sequence(qwen05):
    t1 = decode_step_traffic(qwen05, 1, 512)
    t8 = decode_step_traffic(qwen05, 8, 512)
    assert t8.weights == t1.weights == decode_weight_read_bytes(qwen05, "fp16")
    assert t8.kv_read == pytest.approx(8 * t1.kv_read)


def test_unfused_dequant_and_concat_add_traffic(qwen05):
    base = decode_step_traffic(qwen05, 4, 1024, kv_precision="int8", traits=BackendTraits(dequant="fused"))
    unf = decode_step_traffic(qwen05, 4, 1024, kv_precision="int8", traits=BackendTraits(dequant="unfused"))
    cat = decode_step_traffic(qwen05, 4, 1024, kv_precision="fp16", traits=BackendTraits(cache_update="concat"))
    assert unf.kv_temp > base.kv_temp == 0 and cat.kv_temp > 0


def test_max_batch_estimate_monotone_in_precision(qwen05):
    cap = {p: estimate_max_batch(qwen05, 8e9, 2048, p).max_batch for p in ("fp16", "int8", "int4")}
    assert cap["fp16"] < cap["int8"] < cap["int4"]
    assert estimate_max_batch(qwen05, 1e8, 2048).max_batch == 0  # weights alone do not fit


# ---- roofline --------------------------------------------------------------------------
CEIL = Ceilings(peak_flops=100e12, mem_bw=1e12, source="user")


def test_ridge_and_attainable():
    assert CEIL.ridge_point == 100
    assert attainable_flops(CEIL, 10) == 10e12
    assert attainable_flops(CEIL, 1000) == 100e12
    assert arithmetic_intensity(200, 100) == 2


def test_bottleneck_classification():
    assert classify(CEIL, 10) == "memory-bound"
    assert classify(CEIL, 95) == "near-ridge"
    assert classify(CEIL, 1000) == "compute-bound"


def test_decode_is_memory_bound_at_small_batch_and_time_matches_bytes(qwen05):
    s = predict_decode_step(qwen05, CEIL, 1, 512)
    assert s.bottleneck == "memory-bound" and s.t_memory > s.t_compute
    assert s.step_time == pytest.approx(s.traffic.total / CEIL.mem_bw)
    assert s.throughput == pytest.approx(1 / s.step_time)


def test_batching_raises_arithmetic_intensity_and_throughput(qwen05):
    s1, s32 = predict_decode_step(qwen05, CEIL, 1, 512), predict_decode_step(qwen05, CEIL, 32, 512)
    assert s32.arithmetic_intensity > 5 * s1.arithmetic_intensity
    assert s32.throughput > 10 * s1.throughput


def test_overhead_and_efficiency_params(qwen05):
    base = predict_decode_step(qwen05, CEIL, 1, 512)
    slow = predict_decode_step(qwen05, CEIL, 1, 512, params=ModelParams(bw_eff=0.5, overhead_fixed_s=1e-3, overhead_per_layer_s=1e-4))
    assert slow.step_time == pytest.approx(base.t_memory / 0.5 + 1e-3 + 24 * 1e-4)


def test_generation_uses_growing_context(qwen05):
    g = predict_generation(qwen05, CEIL, 4, 512, 129)
    assert g.decode_steps == 128 and g.last_step.ctx == 512 + 128 and g.first_step.ctx == 513
    assert g.last_step.step_time > g.first_step.step_time
    assert g.aggregate_tps == pytest.approx(4 * 128 / g.decode_time)
    assert g.per_sequence_tps == pytest.approx(g.aggregate_tps / 4)
    with pytest.raises(ValueError):
        predict_generation(qwen05, CEIL, 1, 512, 1)


def test_simplified_vs_architecture_aware_diverge_at_long_context(qwen05):
    a = predict_decode_step(qwen05, CEIL, 8, 4096).step_time
    s = predict_decode_step(qwen05, CEIL, 8, 4096, simplified=True).step_time
    assert a > 1.2 * s  # KV traffic is invisible to the 2N baseline


# ---- calibration -----------------------------------------------------------------------
def test_calibration_recovers_known_parameters_and_split_is_disjoint(qwen05):
    truth = ModelParams(compute_eff=0.6, bw_eff=0.7, overhead_fixed_s=0.5e-3, overhead_per_layer_s=30e-6)
    obs = [Observation(f"k{b}-{c}-{p}", qwen05, b, c, 33, p, "fp16", 0.0,
                       BackendTraits(dequant="unfused" if p != "fp16" else "none"))
           for b in (1, 2, 4, 8, 16, 32) for c in (512, 2048) for p in ("fp16", "int8")]
    obs = [Observation(o.key, o.arch, o.batch, o.input_len, o.output_len, o.kv_precision, o.weight_dtype,
                       predict_obs(o, CEIL, truth), o.traits) for o in obs]  # noiseless synthetic *model* data (unit test only)
    cal, hold = split_calibration_holdout([o.key for o in obs], 0.4, seed=1)
    assert not set(cal) & set(hold) and len(cal) + len(hold) == len(obs)
    fit = fit_params([o for o in obs if o.key in set(cal)], CEIL)
    for o in obs:
        if o.key in set(hold):
            assert predict_obs(o, CEIL, fit) == pytest.approx(o.measured_tps, rel=0.05)
    assert split_calibration_holdout([o.key for o in obs], 0.4, seed=1) == (cal, hold)
    assert math.isfinite(fit.bw_eff)
