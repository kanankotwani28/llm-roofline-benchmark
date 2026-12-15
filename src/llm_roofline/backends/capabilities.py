"""Backend capability detection and matrix generation (reflects the *installed* versions)."""

from __future__ import annotations

import importlib.metadata as md
import shutil
from typing import Any


def _version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def detect_pytorch() -> dict[str, Any]:
    ver = _version("torch")
    if not ver:
        return {"installed": False, "reason": "torch not installed"}
    import torch

    kv = ["fp32", "fp16", "bf16", "int8", "int4", "kc8v8", "kc8v4", "kc4v8", "kc4v4"] + (["fp8"] if hasattr(torch, "float8_e4m3fn") else [])
    return {"installed": True, "version": ver, "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "model_formats": ["hf safetensors"], "weight_precisions": ["fp32", "fp16", "bf16"],
            "kv_precisions": kv, "kv_notes": "int8/int4 = custom unfused CompressedKVLayer; fp8 = plain cast (no scales)",
            "batch_semantics": "static batch, lockstep decode", "timing": ["cuda events", "wall clock", "per-step"],
            "memory": ["allocated", "reserved", "peak", "exact KV bytes"], "unsupported": []}


def detect_llamacpp() -> dict[str, Any]:
    exe = shutil.which("llama-batched-bench") or shutil.which("llama-bench")
    py = _version("llama-cpp-python")
    if not (exe or py):
        return {"installed": False, "reason": "neither llama.cpp executables nor llama-cpp-python found"}
    kv = ["f16"]  # always present
    if py:
        try:
            import llama_cpp

            for name in ("f32", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1"):
                if hasattr(llama_cpp, f"GGML_TYPE_{name.upper()}"):
                    kv.append(name)
        except Exception:
            pass
    else:
        kv += ["q8_0", "q4_0"]  # `llama-bench --help` lists the cache types; verify with `-ctk` on your build
    return {"installed": True, "version": py, "executable": exe, "model_formats": ["gguf"],
            "weight_precisions": ["f16", "q8_0", "q4_*", "q5_*", "..."], "kv_precisions": sorted(set(kv)),
            "kv_notes": "quantized V cache requires flash attention (-fa); names are ggml types (q8_0 != torch int8)",
            "batch_semantics": "llama-batched-bench parallel sequences (-npl)",
            "timing": ["engine-reported pp/tg t and t/s"], "memory": ["not reported by batched-bench; use NVML"],
            "unsupported": ["separate prefill()/decode() calls", "per-step latency"]}


def detect_vllm() -> dict[str, Any]:
    ver = _version("vllm")
    if not ver:
        return {"installed": False, "reason": "vllm not installed (Linux + CUDA only; conflicts with other torch pins)"}
    kv = ["auto"]
    try:  # introspect the installed literal type instead of trusting memory
        import typing

        from vllm.config.cache import CacheDType

        kv = list(typing.get_args(CacheDType))
    except Exception:
        kv.append("(could not introspect; check `vllm serve --help` for --kv-cache-dtype)")
    return {"installed": True, "version": ver, "model_formats": ["hf safetensors", "gguf (experimental)"],
            "weight_precisions": ["fp16", "bf16", "fp8", "awq/gptq (quantized checkpoints)"], "kv_precisions": kv,
            "kv_notes": "FP8 is a float format, not INT8; integer INT8/INT4 KV cache is NOT assumed supported",
            "batch_semantics": "continuous batching + PagedAttention",
            "timing": ["wall clock", "RequestOutput.metrics when exposed"],
            "memory": ["gpu_memory_utilization budget", "num_gpu_blocks from cache config"],
            "unsupported": ["separate prefill()/decode() calls"]}


def capability_matrix() -> dict[str, dict[str, Any]]:
    return {"pytorch": detect_pytorch(), "llamacpp": detect_llamacpp(), "vllm": detect_vllm()}


def is_supported(backend: str, kv_precision: str, matrix: dict[str, dict[str, Any]] | None = None) -> tuple[bool, str]:
    """(supported, reason).  Used by the sweep to *record* skipped combinations."""
    m = (matrix or capability_matrix()).get(backend)
    if not m or not m.get("installed"):
        return False, (m or {}).get("reason", f"unknown backend {backend}")
    alias = {"fp16": {"fp16", "f16", "auto"}, "int8": {"int8", "q8_0"}, "int4": {"int4", "q4_0"}, "kc8v8": {"kc8v8"}, "kc8v4": {"kc8v4"}, "kc4v8": {"kc4v8"}, "kc4v4": {"kc4v4"},
             "fp8": {"fp8", "fp8_e4m3", "fp8_e5m2"}, "fp32": {"fp32", "f32"}, "bf16": {"bf16"}}
    if backend == "vllm" and kv_precision in {"int8", "int4"}:
        return False, "vLLM exposes FP8 (float) KV cache only; INT8/INT4 KV cache not supported"
    if alias.get(kv_precision, {kv_precision}) & set(m["kv_precisions"]):
        return True, "ok"
    return False, f"{backend} {m.get('version')} does not list KV precision {kv_precision!r}"


def render_markdown(matrix: dict[str, dict[str, Any]]) -> str:
    lines = ["| backend | installed | version | formats | weight precisions | KV precisions | batch semantics | timing | unsupported |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, v in matrix.items():
        if not v.get("installed"):
            lines.append(f"| {k} | no | - | - | - | - | - | - | {v.get('reason')} |")
            continue

        def j(x):
            return ", ".join(x) if isinstance(x, list) else str(x)

        lines.append(f"| {k} | yes | {v.get('version')} | {j(v['model_formats'])} | {j(v['weight_precisions'])} | "
                     f"{j(v['kv_precisions'])} | {v['batch_semantics']} | {j(v['timing'])} | {j(v['unsupported']) or '-'} |")
    return "\n".join(lines)
