"""Transparent reference backend: Hugging Face Transformers + PyTorch, explicit prefill/decode.

* Greedy decoding, EOS ignored so exactly ``output_len`` tokens are produced (throughput runs).
* Random prompts from a fixed seed: throughput and memory do not depend on prompt content,
  but perplexity experiments use real text (quantization.perplexity).
* KV cache = :class:`CompressedKVLayer` for every precision (fp16 baseline uses the same
  preallocated code path as int8/int4), so memory is measured, not assumed.
* Timing: CUDA events for device time, ``perf_counter`` with synchronisation for wall time.
  On CPU only wall-clock is recorded and tagged ``cpu_wallclock`` - never used for GPU validation.
"""

from __future__ import annotations

import time
from typing import Any

import torch

from ..quantization.cache_adapter import cache_nbytes, make_cache
from .base import BackendOOM, GenerationRequest, GenerationResult, InferenceBackend, ModelSpec

_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


class PyTorchBackend(InferenceBackend):
    name = "pytorch"

    def __init__(self) -> None:
        self.model = None
        self.spec: ModelSpec | None = None
        self.device = "cpu"

    # -- lifecycle ----------------------------------------------------------------------
    def load_model(self, spec: ModelSpec, model: Any = None) -> None:
        """Load HF weights, or adopt a pre-built ``model`` (used by tests with tiny random models)."""
        from transformers import AutoModelForCausalLM

        self.spec = spec
        self.device = spec.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dt = _DTYPES[spec.weight_dtype]
        try:
            if model is None:
                try:
                    model = AutoModelForCausalLM.from_pretrained(spec.model, revision=spec.revision, dtype=dt)
                except TypeError:  # older transformers
                    model = AutoModelForCausalLM.from_pretrained(spec.model, revision=spec.revision, torch_dtype=dt)
            self.model = model.to(device=self.device, dtype=dt).eval()
        except torch.cuda.OutOfMemoryError as exc:
            self.cleanup()
            raise BackendOOM(str(exc)) from exc

    def cleanup(self) -> None:
        self.model = None
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- explicit two-phase API -----------------------------------------------------------
    def _prompt(self, req: GenerationRequest) -> torch.Tensor:
        g = torch.Generator().manual_seed(req.seed)
        v = self.model.config.vocab_size
        lo, hi = (1000, v - 1000) if v > 4000 else (1, v)
        ids = torch.randint(lo, hi, (req.batch_size, req.input_len), generator=g)
        return ids.to(self.device)

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor, kv_precision: str = "fp16", capacity: int | None = None,
                kv_group_size: int = 32):
        """Run the prompt; returns (cache, first_token[B,1]).  Only the last position's logits are kept."""
        cache = make_cache(kv_precision, self.model.config.num_hidden_layers, kv_group_size,
                           capacity or input_ids.shape[1])
        out = self.model(input_ids=input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return cache, out.logits[:, -1].argmax(dim=-1, keepdim=True)

    @torch.inference_mode()
    def decode(self, cache, token: torch.Tensor) -> torch.Tensor:
        """One autoregressive step: feed ``token`` [B,1], return next greedy token [B,1]."""
        out = self.model(input_ids=token, past_key_values=cache, use_cache=True)
        return out.logits[:, -1].argmax(dim=-1, keepdim=True)

    # -- end-to-end ----------------------------------------------------------------------
    @torch.inference_mode()
    def generate(self, req: GenerationRequest) -> GenerationResult:
        if self.model is None:
            raise RuntimeError("load_model() first")
        if req.output_len < 2:
            raise ValueError("output_len must be >= 2")
        cuda = self.device.startswith("cuda")
        try:
            ids = self._prompt(req)
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t_start = time.perf_counter()
            if cuda:
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
            cache, tok = self.prefill(ids, req.kv_precision, req.input_len + req.output_len, req.kv_group_size)
            if cuda:
                e1.record()
                torch.cuda.synchronize()
            t_prefill = time.perf_counter()
            toks, step_events = [tok], []
            for _ in range(req.output_len - 1):
                if cuda:
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                tok = self.decode(cache, tok)
                if cuda:
                    b.record()
                    step_events.append((a, b))
                toks.append(tok)
            if cuda:
                torch.cuda.synchronize()
            t_end = time.perf_counter()
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise BackendOOM(str(exc)) from exc

        if cuda:
            prefill_dev = e0.elapsed_time(e1) / 1e3
            steps = [a.elapsed_time(b) / 1e3 for a, b in step_events]
            timing = "cuda_events+wallclock"
            peaks = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
        else:
            prefill_dev, steps, timing, peaks = t_prefill - t_start, [], "cpu_wallclock", (None, None)
        wb = sum(p.numel() * p.element_size() for p in self.model.parameters())
        return GenerationResult(
            backend=self.name, device=self.device, timing_source=timing,
            prefill_time_s=t_prefill - t_start, decode_time_s=t_end - t_prefill, e2e_time_s=t_end - t_start,
            prefill_tokens=req.batch_size * req.input_len, decode_tokens=req.batch_size * (req.output_len - 1),
            generated_tokens=req.batch_size * req.output_len, step_times_s=steps,
            peak_allocated_bytes=peaks[0], peak_reserved_bytes=peaks[1], kv_cache_bytes=cache_nbytes(cache),
            weight_bytes=wb, token_ids=torch.cat(toks, dim=1).cpu(),
            unavailable=[] if cuda else ["peak_memory", "cuda_event_timing"],
            extra={"prefill_device_time_s": prefill_dev,
                   "kv_dequant": "none" if req.kv_precision in {"fp32", "fp16", "bf16"} else "unfused",
                   "cache_update": "append"})

    # -- introspection -------------------------------------------------------------------
    def get_memory_usage(self) -> dict[str, int | None]:
        if not torch.cuda.is_available():
            return {"allocated": None, "reserved": None, "peak_allocated": None, "peak_reserved": None}
        return {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(),
                "peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved()}

    def get_supported_precisions(self) -> dict[str, list[str]]:
        kv = ["fp32", "fp16", "bf16", "int8", "int4", "kc8v8", "kc8v4", "kc4v8", "kc4v4"] + (["fp8"] if hasattr(torch, "float8_e4m3fn") else [])
        return {"weights": ["fp32", "fp16", "bf16"], "kv_cache": kv}

    def get_backend_metadata(self) -> dict[str, Any]:
        import transformers

        return {"backend": self.name, "torch": torch.__version__, "transformers": transformers.__version__,
                "cuda": torch.version.cuda, "device": self.device,
                "kv_cache_impl": "CompressedKVLayer (preallocated, unfused dequant for int8/int4)",
                "attention_impl": getattr(getattr(self.model, "config", None), "_attn_implementation", None)}
