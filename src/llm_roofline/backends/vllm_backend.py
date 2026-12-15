"""vLLM offline-inference backend.

STATUS: implemented against vLLM's public ``LLM``/``SamplingParams`` API; NOT executed in the
development environment (vLLM needs Linux + NVIDIA GPU).  Behaviour that differs from PyTorch:

* No explicit prefill()/decode(): the scheduler does continuous batching with PagedAttention.
* Time to first token / decode split come from ``RequestOutput.metrics`` only if the installed
  version populates it; otherwise they are reported as unavailable.  Aggregate decode throughput
  is then ``generated_tokens / (t_end - t_first_token)`` - an *engine-level approximation*.
* KV dtype: only what ``--kv-cache-dtype`` accepts in the installed build (FP8 variants are
  float formats and are never relabelled as INT8).  Prefix caching is disabled for baselines.
"""

from __future__ import annotations

import time
from typing import Any

from .base import BackendOOM, GenerationRequest, GenerationResult, InferenceBackend, ModelSpec

_KV_MAP = {"fp16": "auto", "bf16": "auto", "fp8": "fp8"}


class VLLMBackend(InferenceBackend):
    name = "vllm"

    def __init__(self, gpu_memory_utilization: float = 0.85, enforce_eager: bool = False) -> None:
        self.gpu_mem_util, self.enforce_eager = gpu_memory_utilization, enforce_eager
        self.llm = None
        self.spec: ModelSpec | None = None
        self._kv: str | None = None

    def load_model(self, spec: ModelSpec, kv_precision: str = "fp16", max_model_len: int = 8192) -> None:
        from vllm import LLM  # lazy import: optional dependency

        if kv_precision not in _KV_MAP:
            raise ValueError(f"vLLM adapter: KV precision {kv_precision!r} unsupported (only {sorted(_KV_MAP)})")
        self.spec, self._kv = spec, kv_precision
        try:
            self.llm = LLM(model=spec.model, revision=spec.revision,
                           dtype={"fp16": "float16", "bf16": "bfloat16"}[spec.weight_dtype],
                           kv_cache_dtype=_KV_MAP[kv_precision], enable_prefix_caching=False, seed=0,
                           gpu_memory_utilization=self.gpu_mem_util, max_model_len=max_model_len,
                           enforce_eager=self.enforce_eager)
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise BackendOOM(str(exc)) from exc
            raise

    def generate(self, req: GenerationRequest) -> GenerationResult:
        import random

        from vllm import SamplingParams

        if req.kv_precision != self._kv:
            raise ValueError("vLLM fixes kv_cache_dtype at engine construction; reload with load_model(kv_precision=...)")
        rng = random.Random(req.seed)
        vocab = self.llm.get_tokenizer().vocab_size
        prompts = [{"prompt_token_ids": [rng.randrange(1000, vocab - 1000) for _ in range(req.input_len)]}
                   for _ in range(req.batch_size)]
        sp = SamplingParams(temperature=0.0, max_tokens=req.output_len, min_tokens=req.output_len, ignore_eos=True)
        t0 = time.perf_counter()
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        t1 = time.perf_counter()
        n_gen = sum(len(o.outputs[0].token_ids) for o in outs)
        m = [getattr(o, "metrics", None) for o in outs]
        first = [getattr(x, "first_token_time", None) for x in m if x is not None]
        arrive = [getattr(x, "arrival_time", None) for x in m if x is not None]
        have = bool(first) and all(v is not None for v in first + arrive)
        ttft = (max(first) - min(arrive)) if have else None
        decode_t = (t1 - t0) - ttft if have else None
        cc = getattr(self.llm.llm_engine, "cache_config", None)
        return GenerationResult(
            backend=self.name, device="cuda", timing_source="wallclock+engine_metrics" if have else "wallclock",
            prefill_time_s=ttft, decode_time_s=decode_t, e2e_time_s=t1 - t0,
            prefill_tokens=req.batch_size * req.input_len, decode_tokens=n_gen - req.batch_size if have else n_gen,
            generated_tokens=n_gen,
            unavailable=["per_step_latency", "peak_memory_counters"] + ([] if have else ["ttft", "decode_time_split"]),
            extra={"num_gpu_blocks": getattr(cc, "num_gpu_blocks", None), "block_size": getattr(cc, "block_size", None),
                   "prefix_caching": False, "gpu_memory_utilization": self.gpu_mem_util})

    def get_memory_usage(self) -> dict[str, int | None]:
        try:
            import torch

            free, total = torch.cuda.mem_get_info()
            return {"device_used": total - free, "device_total": total,
                    "note": "device-level; vLLM pre-allocates its KV pool"}
        except Exception:
            return {"device_used": None}

    def get_supported_precisions(self) -> dict[str, list[str]]:
        from .capabilities import detect_vllm

        return {"weights": ["fp16", "bf16"], "kv_cache": detect_vllm().get("kv_precisions", [])}

    def get_backend_metadata(self) -> dict[str, Any]:
        from .capabilities import _version

        return {"backend": self.name, "vllm": _version("vllm"), "gpu_memory_utilization": self.gpu_mem_util,
                "prefix_caching": False, "kv_cache_dtype": _KV_MAP.get(self._kv or "fp16")}

    def cleanup(self) -> None:
        self.llm = None
        import gc

        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
