# Interview guide

Be precise about what is *measured* vs *implemented but unexecuted*: check `reports/report.md` and `PROGRESS.md` before you speak. Never quote a reference target as your result.

## 30-second introduction
"I built a harness that predicts LLM decode throughput from first principles with a roofline model, then validates it against real GPU measurements. It reads architecture from the model config, accounts for grouped-query attention, separates weight traffic (read once per batched step) from KV-cache traffic (grows with batch × context), and I validated it on a controlled 24-point sweep with a held-out calibration split. I also implemented a genuinely compressed INT8/INT4 KV cache inside the attention path, measured perplexity through it, and searched for the maximum sustainable batch size. Finally I built a telemetry-driven benchmarking protocol to reduce run-to-run noise on shared or throttling GPUs."

## Two-minute explanation
Autoregressive decode computes one token per step per sequence, so every step streams all weights for ~2 FLOPs per weight → arithmetic intensity ~1 FLOP/B, far under the GPU ridge point (`modeling/roofline.py`). Batching raises FLOPs without raising weight bytes, so throughput scales almost linearly until KV traffic, which scales with batch×context and cannot be amortised, takes over (`modeling/memory.py`). GQA cuts KV size by `n_heads/n_kv` (7× on Qwen2.5-0.5B). The model computes step FLOPs and bytes from config, takes `max(compute, memory) + overhead`, and sums over a growing context. Ceilings come from CUDA-event microbenchmarks (`hardware/calibration.py`); four interpretable calibration parameters are fit on a seeded calibration subset only and reported on a held-out set. For quantization, `CompressedKVLayer` stores history as int8 / packed int4 with group scales and returns dequantized views (unfused), so memory savings are real, perplexity is measured through the cache, and the dequant cost is explicit. Reliability: ABBA-interleaved blocks, NVML-based invalidation fixed before analysis, medians and bootstrap CIs over runs.

## Five-minute deep dive (outline)
1. Problem: predict and explain decode throughput; why simple `2N` fails (no context term).  2. Model: FLOPs per op (`flops.py`), traffic assumptions (`memory.py`), overheads, calibration protocol.  3. Implementation traps I handled: tied embeddings (LM head read), qkv bias in param count, GQA in score FLOPs vs KV bytes, token-1-from-prefill accounting, HF cache API.  4. Quantization: layout (grouped along head_dim for append-only), packing, why unfused dequant can be slower, perplexity-through-cache test equals full forward for fp32.  5. Experimental rigor: balanced 24-point design with documented aliasing, immutable manifests/raw data, throttling criteria independent of throughput, subprocess-isolated capacity search.  6. Limits: single-GPU, PyTorch only validated, n=7 bootstrap caveats, llama.cpp/vLLM adapters unexecuted here.

## Questions and answers

### Transformer inference
1. **Prefill vs decode?** Prefill processes all prompt tokens in parallel (large GEMMs, compute-bound, builds the KV cache); decode generates one token per step per sequence (GEMV/skinny GEMM, memory-bound). `prefill_flops` vs `decode_step_flops` in `modeling/flops.py`.
2. **Why is decode memory-bound?** Each step streams all weights (`decode_weight_read_bytes`) to do ~2 FLOPs/param/sequence; AI ≈ B FLOP/B vs a ridge of hundreds.
3. **How does batching help?** Weights are read once per step regardless of B (B-fold reuse), raising AI and throughput almost linearly while weight traffic dominates (`test_batching_raises_arithmetic_intensity_and_throughput`).
4. **What stops linear scaling?** KV traffic ∝ B·ctx, activations ∝ B, eventually compute, plus memory capacity.
5. **Why does context length hurt?** Per-step KV read ∝ ctx, and attention FLOPs ∝ ctx, but KV bytes dominate (attention AI ≈ group size).
6. **Where is token 1 produced?** By prefill; decode steps = `output_len−1`. Mixing prefill tokens into decode throughput is a classic error (`predict_generation`, `GenerationResult`).

### KV cache and GQA
7. **KV cache size formula?** `2·L·B·S·n_kv·d·bytes` (`kv_cache.py`); Qwen2.5-0.5B fp16 = 12 288 B/token/sequence.
8. **What does GQA change?** Shares each K/V head across `n_h/n_kv` query heads: cache and K/V projection FLOPs shrink, score FLOPs do not (they follow query heads) (`test_gqa_*`).
9. **Capacity vs traffic?** Capacity = resident bytes (limits batch); traffic = bytes moved per step (limits speed). Different functions.
10. **Why is allocated ≠ theoretical?** Scales/metadata, alignment, paging blocks, residual windows, slack (`kv_cache_allocation`).
11. **How does PagedAttention help?** Fixed-size blocks remove external fragmentation and over-reservation, enabling larger batches and sharing (Kwon et al.).
12. **Continuous batching?** Requests join/leave the running batch every step instead of waiting for the slowest sequence; improves utilisation under variable lengths. My PyTorch backend is static lockstep batching — I say that explicitly.

### Quantization
13. **How is INT8 done here?** Symmetric, per-group of 32 along head_dim, `scale = amax/127`, fp16 scales (`quantizers.py`).
14. **Why 46.9 % and not 50 %?** Scale metadata: 1+2/32 = 1.0625 B vs 2 B.
15. **INT4 packing?** Offset nibbles, two per byte; test asserts the packed tensor is half the int8 size and round-trips all 16 levels.
16. **Why group along head_dim?** Per-token independence → append-only cache without re-quantizing history.
17. **Is the memory saving real?** Yes: buffers are compressed, no fp16 shadow copy (`test_history_is_stored_compressed_without_fp_duplicate`), measured by `nbytes()`.
18. **Why can INT4 be slower?** Unfused dequant materialises an fp16 temporary every layer every step; a fused kernel avoids it. Modeled by `BackendTraits.dequant`.
19. **Why not just call the quantize function and claim savings?** Without integration into attention you measure nothing about quality or traffic.
20. **Perplexity through the cache?** Chunked teacher forcing with a fresh cache per window; fp32 chunked == full forward (tested); INT8/INT4 change logits (tested).
21. **Why pessimistic?** Current-chunk K/V are also quantized before attention.
22. **FP8 vs INT8?** FP8 is a float format (e4m3/e5m2), INT8 integer with scale; vLLM supports FP8; never relabel.
23. **Knee?** Pareto over (batch capacity, throughput, perplexity, memory); `recommend_precision` under a quality cap; INT8 is not assumed optimal (`analysis/tradeoffs.py`).

### GPU and CUDA
24. **Why CUDA events?** Kernel launches are async; host timers measure enqueue. Events time device execution; wall time with `synchronize()` gives end-to-end.
25. **How is bandwidth measured?** Large device copy; bytes counted as read+write = 2N (`measure_bandwidth`).
26. **Why a GEMM for peak FLOPs?** Large square fp16 GEMM hits tensor cores near peak; effective ≠ datasheet peak.
27. **Launch overhead?** Time per tiny kernel; matters for small models/low batch where steps are tens of µs per kernel (`measure_launch_overhead`).
28. **Memory hierarchy relevance?** Weights/KV stream from HBM/GDDR; L2 can cache small KV, an unmodelled effect; registers/shared memory matter for fused attention.
29. **SM count and theoretical FLOPs?** `SMs × FLOP/SM/clk × clock` using a per-compute-capability table; flagged as an estimate, measured ceilings preferred.

### Roofline and validation
30. **Define ridge point and its meaning.** `P_peak/BW`; below → memory-bound.
31. **Why `max()` not sum?** Assumes perfect compute/memory overlap; real kernels overlap partially → model is an optimistic bound before calibration.
32. **What do calibration parameters mean?** `compute_eff`, `bw_eff` (fraction of ceilings achieved), fixed and per-layer overhead (launch/Python).
33. **How do you avoid overfitting claims?** Seeded calibration/held-out split; report uncalibrated, in-sample, held-out (`analysis/pipeline.py`).
34. **MAPE<13 % vs all within 13 %?** Different claims; both reported (`error_summary`).
35. **How would you investigate an outlier?** Check telemetry (clock/power), step-time distribution, `kv_dequant`/`gqa_materialized` traits, batch-size regime, profiler traces.
36. **Why not a regression model?** Loses interpretability and extrapolation; calibration only rescales physics.

### Experiment design and statistics
37. **Why a fractional design?** 144 combos × 7 reps is costly; the Latin-style assignment balances model×precision cells and covers batch/context levels. Aliasing: model ↔ batch parity (documented).
38. **Why ABBA interleaving?** Drift (thermal ramp) otherwise confounds with config order; reversing alternate blocks balances positions.
39. **CV vs variance?** CV = std/mean, unit-free; variance is std².
40. **Why bootstrap runs not tokens?** Tokens within a run are correlated through shared GPU state; the run is the independent unit.
41. **Limits of a 7-sample bootstrap?** Narrow, discrete, under-covering intervals; descriptive only.
42. **Does the median reduce noise?** No; it reports a robust summary. Reduction in physical noise comes from interleaving and invalidating perturbed runs — I separate B1/B2/B3 to show which effect is which.
43. **How do you avoid p-hacking the throttle filter?** Criteria are declared in code/manifest first; throughput is not an input; both filtered and unfiltered results reported; exclusions retained with reasons.

### Engineering
44. **Why subprocess probes for capacity search?** After an OOM the CUDA allocator state is untrustworthy; fresh processes give clean, comparable probes (`capacity_search.py`).
45. **Reproducibility?** Immutable manifests, append-only JSONL, seeds, git hash, revisions, `--resume`.
46. **What is not validated?** llama.cpp/vLLM adapters (unexecuted here), GPU results unless you ran the sweep; see `PROGRESS.md`.
47. **Biggest modeling weakness?** Activation traffic factor and ignoring L2 reuse/wave quantisation; that is what the overhead/efficiency terms absorb.
48. **What would you do next?** Fused INT8/INT4 attention (Triton), Nsight-guided traffic validation, prefill model, multi-GPU/tensor parallel, more models.
