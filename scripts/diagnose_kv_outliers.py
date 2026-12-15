import sys, json, math
sys.path.insert(0, 'src')
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, CacheLayerMixin
from llm_roofline.quantization.quantizers import quantize_int4, dequantize_int4, quantize_int8, dequantize_int8
from llm_roofline.quantization.perplexity import load_wikitext2_tokens
import torch.nn.functional as F

M = "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32).eval()
ids = load_wikitext2_tokens(tok, max_tokens=512 * 4)

# ---- 1. capture K/V statistics -------------------------------------------------
class Rec(CacheLayerMixin):
    is_sliding = False
    def __init__(s): super().__init__(); s.k = s.v = None
    def lazy_initialization(s, k, v): s.is_initialized = True
    def update(s, k, v, kw=None): s.k, s.v = k, v; s.is_initialized = True; return k, v
    def get_mask_sizes(s, cp): return cp.shape[0], 0
    def get_seq_length(s): return 0 if s.k is None else s.k.shape[2]
    def get_max_cache_shape(s): return -1
with torch.inference_mode():
    layers = [Rec() for _ in range(24)]
    cache = Cache(layers=layers)
    model(input_ids=ids[None, :512], past_key_values=cache, use_cache=True)
    out = {}
    for name in ("k", "v"):
        rows = []
        for i, l in enumerate(layers):
            x = getattr(l, name)[0]                 # [kvh, S, D]
            ch = x.abs().amax(dim=(0, 1))           # per-channel absmax over heads/tokens
            med = ch.median().item()
            rows.append((i, ch.max().item(), med, ch.max().item() / med))
        out[name] = rows
    for name in out:
        r = out[name]
        print(name, "max channel absmax / median-channel absmax: worst layers",
              sorted(((round(a[3], 1), a[0], round(a[1], 1)) for a in r), reverse=True)[:5],
              "median ratio", round(sorted(a[3] for a in r)[12], 1))
    # relative reconstruction error per scheme (all layers)
    def relerr(x, fq):
        return ((fq(x) - x).norm() / x.norm()).item()
    def fq4(g): return lambda x: dequantize_int4(*quantize_int4(x, g), g, torch.float32)
    def fq8(g): return lambda x: dequantize_int8(*quantize_int8(x, g), g, torch.float32)
    def fq4_tokaxis(x, g=64):  # per-channel: group along token axis (KIVI-style for keys)
        t = x.transpose(-1, -2).contiguous()
        return dequantize_int4(*quantize_int4(t, g), g, torch.float32).transpose(-1, -2)
    print("rel error  (K / V)")
    for lab, f in [("int8 g32", fq8(32)), ("int4 g32", fq4(32)), ("int4 g16", fq4(16)), ("int4 g8", fq4(8)),
                   ("int4 g64(per-token)", fq4(64)), ("int4 per-channel(token axis,g64)", fq4_tokaxis)]:
        ek = sum(relerr(l.k, f) for l in layers) / 24
        ev = sum(relerr(l.v, f) for l in layers) / 24
        print(f"  {lab:34s} K={ek:.4f}  V={ev:.4f}")

# ---- 2. perplexity with separate K / V schemes (fake-quant diagnostic cache) ----
class FQ(CacheLayerMixin):
    is_sliding = False
    def __init__(s, fk, fv): super().__init__(); s.fk, s.fv, s.k, s.v = fk, fv, None, None
    def lazy_initialization(s, k, v): s.is_initialized = True
    def update(s, k, v, kw=None):
        k, v = s.fk(k), s.fv(v)
        s.k = k if s.k is None else torch.cat([s.k, k], 2)
        s.v = v if s.v is None else torch.cat([s.v, v], 2)
        s.is_initialized = True
        return s.k, s.v
    def get_mask_sizes(s, cp): return s.get_seq_length() + cp.shape[0], 0
    def get_seq_length(s): return 0 if s.k is None else s.k.shape[2]
    def get_max_cache_shape(s): return -1

ident = lambda x: x
@torch.inference_mode()
def ppl(fk, fv, windows=4, W=512, C=64):
    nll = n = 0
    for w in range(windows):
        x = ids[w * W:(w + 1) * W][None]
        cache = Cache(layers=[FQ(fk, fv) for _ in range(24)])
        for s in range(0, W - 1, C):
            e = min(s + C, W - 1)
            lg = model(input_ids=x[:, s:e], past_key_values=cache, use_cache=True).logits.float()
            nll += F.cross_entropy(lg[0], x[0, s + 1:e + 1], reduction="sum").item(); n += e - s
    return math.exp(nll / n)

def tokaxis_chunk(x, g=None):  # per-channel along tokens within the current chunk (diagnostic approximation)
    t = x.transpose(-1, -2).contiguous(); gg = t.shape[-1] if g is None else g
    return dequantize_int4(*quantize_int4(t, gg), gg, torch.float32).transpose(-1, -2)

base = ppl(ident, ident)
print("baseline fp32", round(base, 4))
res = {}
for lab, fk, fv in [
    ("K int8 g32, V int8 g32", fq8(32), fq8(32)),
    ("K int4 g32, V fp", fq4(32), ident),
    ("K fp, V int4 g32", ident, fq4(32)),
    ("K int8 g32, V int4 g32", fq8(32), fq4(32)),
    ("K int4 g16, V int4 g16", fq4(16), fq4(16)),
    ("K int4 g8, V int4 g8", fq4(8), fq4(8)),
    ("K int4 g32 (all), no bias fix", fq4(32), fq4(32)),
    ("K int4 per-channel(chunk tokens), V int4 g32", tokaxis_chunk, fq4(32)),
]:
    p = ppl(fk, fv)
    res[lab] = p
    print(f"{lab:48s} ppl={p:8.3f}  degr={100 * (p - base) / base:+8.2f}%", flush=True)
json.dump({"baseline": base, "variants": res}, open("results/processed/int4_diagnosis.json", "w"), indent=2)
