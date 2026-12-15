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
    n = x.shape[-2]; t = x.transpose(-1, -2).contiguous()
    if n % 2: t = F.pad(t, (0, 1))
    gg = t.shape[-1]
    return dequantize_int4(*quantize_int4(t, gg), gg, torch.float32).transpose(-1, -2)[..., :n, :]

def fq4(g): return lambda x: dequantize_int4(*quantize_int4(x, g), g, torch.float32)
def fq8(g): return lambda x: dequantize_int8(*quantize_int8(x, g), g, torch.float32)
base = ppl(ident, ident)
print("baseline fp32", round(base, 4))
res = {}
for lab, fk, fv in [
    ("K int8 g32, V fp", fq8(32), ident),
    ("K fp, V int8 g32", ident, fq8(32)),
    ("K int4 per-channel(chunk tokens), V int4 g32", tokaxis_chunk, fq4(32)),
    ("K int8 per-channel(chunk), V int4 g32", lambda x: dequantize_int8(*quantize_int8(x.transpose(-1,-2).contiguous(), x.shape[-2]), x.shape[-2], torch.float32).transpose(-1,-2), fq4(32)),
]:
    p = ppl(fk, fv); res[lab] = p
    print(f"{lab:48s} ppl={p:8.3f}  degr={100 * (p - base) / base:+8.2f}%", flush=True)
json.dump({"baseline": base, "variants": res}, open("results/processed/int4_diagnosis_followup.json", "w"), indent=2)
