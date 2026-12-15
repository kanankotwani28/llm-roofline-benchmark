import pytest

torch = pytest.importorskip("torch")

from llm_roofline.quantization.cache_adapter import CompressedKVLayer, cache_nbytes, make_cache  # noqa: E402
from llm_roofline.quantization.quantizers import (  # noqa: E402
    dequantize_int4,
    dequantize_int8,
    pack_int4,
    quantize_int4,
    quantize_int8,
    unpack_int4,
)


def test_int8_scale_formula_and_range():
    x = torch.tensor([[0.0, 1.27, -1.27, 0.5]])
    q, s = quantize_int8(x, group_size=4)
    assert s.shape == (1, 1) and s.dtype == torch.float16
    assert float(s[0, 0]) == pytest.approx(1.27 / 127, rel=1e-3)
    assert q.dtype == torch.int8 and q.max() == 127 and q.min() == -127
    assert q[0, 3] == round(0.5 / (1.27 / 127))


def test_int8_roundtrip_error_bounded_by_half_scale():
    torch.manual_seed(0)
    x = torch.randn(3, 5, 64)
    q, s = quantize_int8(x, 32)
    y = dequantize_int8(q, s, 32, torch.float32)
    bound = (s.float().repeat_interleave(32, dim=-1) / 2) * 1.01
    assert (x - y).abs().le(bound).all()


def test_int8_exact_on_grid_values():
    x = (torch.arange(-127, 128).float() * 0.01).reshape(1, 255)
    # one group, amax=1.27 -> scale 0.01 -> every value sits on the grid (up to fp16 scale rounding)
    q, s = quantize_int8(x, 255)
    assert torch.equal(q[0], torch.arange(-127, 128, dtype=torch.int8))
    assert torch.allclose(dequantize_int8(q, s, 255, torch.float32), x, atol=2e-3)


def test_int4_pack_unpack_all_values():
    v = torch.arange(-8, 8, dtype=torch.int8).reshape(1, 16)
    packed = pack_int4(v)
    assert packed.dtype == torch.uint8 and packed.shape == (1, 8)  # genuinely half the bytes
    assert torch.equal(unpack_int4(packed), v)


def test_int4_signed_reconstruction_and_levels():
    x = torch.tensor([[-7.0, -3.5, 0.0, 3.5, 7.0, 1.0, -1.0, 0.0]])
    q, s = quantize_int4(x, group_size=8)
    assert q.shape == (1, 4) and float(s[0, 0]) == pytest.approx(1.0, rel=1e-3)
    y = dequantize_int4(q, s, 8, torch.float32)
    assert torch.allclose(y, torch.tensor([[-7.0, -4.0, 0.0, 4.0, 7.0, 1.0, -1.0, 0.0]]), atol=1e-2)  # 3.5 rounds half-to-even -> 4
    assert unpack_int4(q).abs().max() <= 7


def test_int4_requires_even_dim_and_divisible_groups():
    with pytest.raises(ValueError):
        pack_int4(torch.zeros(1, 3, dtype=torch.int8))
    with pytest.raises(ValueError):
        quantize_int8(torch.zeros(1, 10), group_size=4)


def test_zero_group_does_not_produce_nan():
    q, s = quantize_int4(torch.zeros(1, 32), 32)
    assert torch.isfinite(dequantize_int4(q, s, 32)).all()


@pytest.mark.parametrize("prec,max_err", [("fp16", 2e-3), ("int8", 0.05), ("int4", 0.5)])
def test_cache_layer_returns_close_history_and_grows(prec, max_err):
    torch.manual_seed(1)
    layer = CompressedKVLayer(prec, group_size=16, capacity=4)  # tiny capacity forces regrowth
    ks = [torch.randn(2, 2, 3, 32) for _ in range(4)]
    vs = [torch.randn(2, 2, 3, 32) for _ in range(4)]
    for k, v in zip(ks, vs):
        out_k, out_v = layer.update(k, v)
    assert layer.get_seq_length() == 12 and out_k.shape == (2, 2, 12, 32)
    assert (out_k - torch.cat(ks, dim=2)).abs().max() <= max_err + 1e-6
    assert (out_v - torch.cat(vs, dim=2)).abs().max() <= max_err + 1e-6


def test_history_is_stored_compressed_without_fp_duplicate():
    ratios = {}
    for prec in ("fp32", "int8", "int4"):
        layer = CompressedKVLayer(prec, group_size=32, capacity=64)
        layer.update(torch.randn(1, 2, 64, 64), torch.randn(1, 2, 64, 64))
        ratios[prec] = layer.nbytes() / (2 * 1 * 2 * 64 * 64 * 4)  # vs fp32 payload
        assert layer.keys is None or layer.keys.numel() == 0 or prec == "fp32"  # no shadow full-precision tensors
    assert ratios["int8"] == pytest.approx((1 + 2 / 32) / 4)
    assert ratios["int4"] == pytest.approx((0.5 + 2 / 32) / 4)


def test_make_cache_counts_bytes_across_layers():
    c = make_cache("int8", 3, 32, capacity=8)
    for i in range(3):
        c.update(torch.randn(1, 2, 8, 32), torch.randn(1, 2, 8, 32), i)
    assert cache_nbytes(c) == 3 * 2 * (1 * 2 * 8 * 32 + 1 * 2 * 8 * 1 * 2)  # int8 payload + fp16 scales per layer, K and V


# ---- per-channel key cache (KIVI-style) ------------------------------------------------
from llm_roofline.quantization.cache_adapter import ChannelKeyKVLayer, parse_scheme  # noqa: E402


def test_scheme_parsing():
    assert parse_scheme("kc8v4") == (8, 4) and parse_scheme("int4") is None


@pytest.mark.parametrize("kb,vb,tol", [(8, 8, 0.03), (8, 4, 0.5), (4, 4, 0.9)])
def test_channel_key_layer_history_residual_and_growth(kb, vb, tol):
    torch.manual_seed(2)
    layer = ChannelKeyKVLayer(kb, vb, block=8, residual_len=8, group_size=16, capacity=8)  # forces regrowth
    ks = [torch.randn(2, 2, n, 32) for n in (20, 1, 1, 5, 1, 12)]
    vs = [torch.randn(2, 2, n, 32) for n in (20, 1, 1, 5, 1, 12)]
    for k, v in zip(ks, vs):
        ok, ov = layer.update(k, v)
    K, V = torch.cat(ks, 2), torch.cat(vs, 2)
    assert layer.get_seq_length() == 40 == ok.shape[2] and layer.qlen % 8 == 0 and layer.qlen > 0
    res = layer.rk.shape[2]
    assert 8 <= res < 16
    assert torch.equal(ok[:, :, -res:], K[:, :, -res:])            # recent window is exact
    assert (ok - K).abs().max() <= tol and (ov - V).abs().max() <= tol


def test_per_channel_keys_beat_per_token_on_outlier_channel():
    torch.manual_seed(3)
    k = torch.randn(1, 2, 64, 32)
    k[..., 5] *= 60  # one outlier channel, as measured in Qwen2.5 keys
    pc = ChannelKeyKVLayer(4, 8, block=32, residual_len=32, group_size=32, capacity=64)
    out, _ = pc.update(k, torch.randn_like(k))
    pt = CompressedKVLayer("int4", 32, 64)
    out_pt, _ = pt.update(k, torch.randn_like(k))
    n = pc.qlen
    keep = [c for c in range(32) if c != 5]  # error on the *ordinary* channels the outlier would damage
    err = lambda y: ((y[:, :, :n, keep] - k[:, :, :n, keep]).norm() / k[:, :, :n, keep].norm()).item()  # noqa: E731
    assert err(out) < 0.5 * err(out_pt)


def test_channel_key_layer_bytes_and_make_cache():
    layer = ChannelKeyKVLayer(8, 4, block=32, residual_len=32, group_size=32, capacity=128)
    layer.update(torch.randn(1, 2, 128, 64), torch.randn(1, 2, 128, 64))
    fp16_bytes = 2 * 1 * 2 * 128 * 64 * 2
    assert layer.qlen == 96 and layer.rk.shape[2] == 32
    # compressed capacity (128 tok) K int8 + V int4 + scales, plus 32 fp32 residual tokens x (K,V)
    expected = 1 * 2 * 64 * 128 + 1 * 2 * 64 * 4 * 2 + 1 * 2 * 128 * 32 + 1 * 2 * 128 * 2 * 2 + 2 * (1 * 2 * 32 * 64 * 4)
    assert layer.nbytes() == expected < fp16_bytes * 2
    c = make_cache("kc8v4", 2, 32, capacity=64)
    assert isinstance(c.layers[0], ChannelKeyKVLayer)
