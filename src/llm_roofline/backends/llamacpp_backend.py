"""llama.cpp backend driving the native ``llama-batched-bench`` executable.

STATUS: implemented against the documented CLI/JSONL output; NOT executed in the development
environment (no llama.cpp build / GPU available there).  Treat results as unverified until you
run ``llm-roofline doctor`` + a smoke benchmark on a machine with llama.cpp.

Measurement capabilities (differences vs PyTorch are intentional and explicit):
* prompt-processing and token-generation speeds are *engine reported* (t_pp/speed_pp, t_tg/speed_tg)
* no per-step latencies, no peak-memory counters (use NVML telemetry for memory)
* KV cache type is set with ``-ctk/-ctv`` (ggml types, e.g. f16, q8_0, q4_0) and is independent
  of the GGUF *weight* quantization.  Quantized V cache needs flash attention (``-fa``).
* weights are never converted here: produce GGUF with llama.cpp's ``convert_hf_to_gguf.py``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Any

from .base import BackendOOM, GenerationRequest, GenerationResult, InferenceBackend, ModelSpec

_KV_MAP = {"fp16": "f16", "fp32": "f32", "bf16": "bf16", "int8": "q8_0", "int4": "q4_0"}


class LlamaCppBackend(InferenceBackend):
    name = "llamacpp"

    def __init__(self, executable: str | None = None, n_gpu_layers: int = 999, flash_attn: bool = True,
                 extra_args: list[str] | None = None) -> None:
        self.exe = executable or shutil.which("llama-batched-bench")
        self.n_gpu_layers, self.flash_attn, self.extra_args = n_gpu_layers, flash_attn, extra_args or []
        self.spec: ModelSpec | None = None

    def load_model(self, spec: ModelSpec) -> None:
        if not self.exe:
            raise RuntimeError("llama-batched-bench not found on PATH; build llama.cpp (see docs/backend_comparison.md)")
        if not os.path.isfile(spec.model) or not spec.model.endswith(".gguf"):
            raise FileNotFoundError(f"{spec.model!r} is not a .gguf file; convert with convert_hf_to_gguf.py")
        self.spec = spec

    def build_command(self, req: GenerationRequest) -> list[str]:
        ctype = _KV_MAP.get(req.kv_precision)
        if ctype is None:
            raise ValueError(f"no ggml cache type for {req.kv_precision}")
        n_kv = req.batch_size * (req.input_len + req.output_len) + 256
        cmd = [self.exe, "-m", self.spec.model, "-c", str(n_kv), "-b", "2048", "-ub", "512",
               "-npp", str(req.input_len), "-ntg", str(req.output_len), "-npl", str(req.batch_size),
               "-ngl", str(self.n_gpu_layers), "-ctk", ctype, "-ctv", ctype, "--output-format", "jsonl"]
        if self.flash_attn:
            cmd += ["-fa"]
        return cmd + self.extra_args

    @staticmethod
    def parse_output(stdout: str) -> dict[str, Any]:
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
        raise ValueError("no JSONL record found in llama-batched-bench output")

    def generate(self, req: GenerationRequest) -> GenerationResult:
        proc = subprocess.run(self.build_command(req), capture_output=True, text=True)
        if proc.returncode != 0:
            if "out of memory" in (proc.stderr + proc.stdout).lower():
                raise BackendOOM(proc.stderr[-500:])
            raise RuntimeError(f"llama-batched-bench failed: {proc.stderr[-500:]}")
        r = self.parse_output(proc.stdout)
        return GenerationResult(
            backend=self.name, device="cuda" if self.n_gpu_layers else "cpu", timing_source="engine_reported",
            prefill_time_s=r["t_pp"], decode_time_s=r["t_tg"], e2e_time_s=r.get("t"),
            prefill_tokens=req.batch_size * req.input_len, decode_tokens=req.batch_size * req.output_len,
            generated_tokens=req.batch_size * req.output_len,
            unavailable=["per_step_latency", "peak_memory", "kv_cache_bytes", "prefill_decode_split_api"],
            extra={"speed_pp": r.get("speed_pp"), "speed_tg": r.get("speed_tg"), "n_kv_max": r.get("n_kv_max"),
                   "flash_attn": self.flash_attn, "n_gpu_layers": self.n_gpu_layers, "cmd": self.build_command(req),
                   "note": "llama.cpp tg phase generates output_len tokens per sequence (token 1 is a decode step)"})

    def get_memory_usage(self) -> dict[str, int | None]:
        return {"allocated": None, "reserved": None, "note": "not exposed by batched-bench; use NVML telemetry"}

    def get_supported_precisions(self) -> dict[str, list[str]]:
        from .capabilities import detect_llamacpp

        return {"weights": ["gguf-defined (f16, q8_0, q4_k_m, ...)"], "kv_cache": detect_llamacpp().get("kv_precisions", [])}

    def get_backend_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {"backend": self.name, "executable": self.exe, "n_gpu_layers": self.n_gpu_layers,
                                "flash_attn": self.flash_attn}
        if self.exe:
            try:
                out = subprocess.run([self.exe, "--version"], capture_output=True, text=True, timeout=20)
                meta["version_output"] = (out.stdout + out.stderr).strip()[-300:]  # build number + commit
            except Exception as exc:
                meta["version_error"] = repr(exc)
        return meta

    def cleanup(self) -> None:
        self.spec = None
