# KV-cache quantization

Implementation: `quantization/quantizers.py`, `cache_adapter.py`, `perplexity.py`, `study.py`; analytics in `modeling/kv_cache.py`.

## Memory formula

`KV bytes = 2 · L · B · S · n_kv · d · bytes_per_element` — the 2 is K and V; GQA enters through `n_kv`, not `n_heads`
(Qwen2.5-0.5B: 14 query heads, 2 KV heads → a 7× smaller cache than MHA).

`bytes_per_element = bits/8 + scale_bytes/group_size (+ zero-point)`. With fp16 scales and group size 32:
INT8 = 1 + 2/32 = 1.0625 B (−46.9 % vs fp16) and INT4 = 0.5 + 2/32 = 0.5625 B (−71.9 %). The "~47 %" INT8 reference
therefore falls out of group-32 metadata accounting; it is *not* 50 %.
`kv_cache_allocation()` additionally models residual fp16 windows, alignment, paged-block rounding and capacity slack.

## Quantizers

Symmetric, group-wise along `head_dim` so each token's row quantizes independently (append-only):
`scale = max|x|/qmax` (qmax 127 / 7), `q = clamp(round(x/scale), −qmax, qmax)`, `x̂ = q·scale`. Scales are stored fp16 and the
*rounded* scale is used in both directions. INT4 uses levels −7..7 stored as offset nibbles, **two per byte** (`pack_int4`); a test
asserts the packed tensor has half the bytes. All-zero groups get a floor scale (no NaNs).

## Real cache integration (not a standalone function)

`CompressedKVLayer` subclasses HF `CacheLayerMixin` and is used by every forward pass:

* history is stored only compressed in preallocated buffers (amortised doubling if capacity is exceeded); no shadow fp16 copy (tested);
* each `update` quantizes the new rows, writes in place and returns a **dequantized** tensor of the full cached length for attention;
* this dequantization is **unfused** — an fp16 temporary of `B·n_kv·ctx·d` per layer per step is materialised, then freed. It is real traffic and
  is why INT4/INT8 can lower memory yet *not* raise throughput. A fused kernel (as in vLLM FP8 / llama.cpp q8_0 flash-attention) avoids it;
  `BackendTraits(dequant="fused")` models that case;
* the fp16 baseline uses the same preallocated path, so comparisons isolate the numeric format rather than allocator behaviour.

## Perplexity through the cache

`evaluate_perplexity` runs each window left-to-right in chunks (default 64 tokens) with a fresh cache of the requested precision.
Every attention op reads the (de)quantized cache — including the current chunk's own K/V, which is slightly pessimistic relative to kernels that
attend to the new token at full precision. Teacher-forced NLL is accumulated in fp32; `PPL = exp(ΣNLL / n_tokens)`.
Test `test_perplexity_runs_through_cache` checks fp32-cache chunked NLL equals a single full forward pass exactly (so plumbing is correct) and that
INT8/INT4 change outputs (so quantization is in the loop).
Controls: same weights, tokenizer, split (WikiText-2 raw test via `Salesforce/wikitext`), windows, chunking and seed across precisions. Quick mode = first 16 windows; full = the whole split.
Quick-mode numbers are noisy estimates of full-split values — see the report's token counts.

## Memory ≠ throughput

Lower KV bytes help only if (a) KV traffic is a meaningful part of step bytes (long context × large batch) **and** (b) dequantization is fused or cheap.
For short contexts the weights dominate traffic and KV compression changes throughput little. Its primary benefit is **capacity** (larger sustainable batch).

## Native engines

Do not conflate formats: vLLM's `--kv-cache-dtype fp8*` is a float format; llama.cpp's `q8_0/q4_0` cache types are block-quantized ggml types
(quantized V needs flash attention) and are independent of GGUF *weight* quantization. See `docs/backend_comparison.md`.
