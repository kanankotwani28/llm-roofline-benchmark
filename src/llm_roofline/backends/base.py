"""Common backend interface.

The interface is *adapted* per engine instead of pretending all engines expose the same
internals: PyTorch can separate prefill/decode and report device-level memory; llama.cpp
(batched-bench) and vLLM (offline LLM.generate) only report engine-level aggregates, so their
``prefill``/``decode`` raise :class:`UnsupportedOperation` and ``generate`` documents which
fields are measured vs unavailable (``None``) in :attr:`GenerationResult.unavailable`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class UnsupportedOperation(RuntimeError):
    """The backend cannot do this (explicitly recorded, never silently emulated)."""


class BackendOOM(RuntimeError):
    """Out-of-memory during load or generate (CUDA memory has been released best-effort)."""


@dataclass(frozen=True)
class ModelSpec:
    model: str                      # HF repo id, local dir, or GGUF path
    weight_dtype: str = "fp16"
    revision: str | None = None
    max_context: int | None = None
    device: str | None = None       # None -> cuda if available else cpu
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationRequest:
    batch_size: int
    input_len: int
    output_len: int
    kv_precision: str = "fp16"
    kv_group_size: int = 32
    seed: int = 0


@dataclass
class GenerationResult:
    backend: str
    device: str
    timing_source: str                        # 'cuda_events+wallclock' | 'cpu_wallclock' | 'engine_reported'
    prefill_time_s: float | None
    decode_time_s: float | None
    e2e_time_s: float | None
    prefill_tokens: int
    decode_tokens: int                        # generated tokens produced by decode steps only
    generated_tokens: int                     # incl. token 1 from prefill
    step_times_s: list[float] = field(default_factory=list)
    peak_allocated_bytes: int | None = None
    peak_reserved_bytes: int | None = None
    kv_cache_bytes: int | None = None          # measured allocation of KV buffers if observable
    weight_bytes: int | None = None
    token_ids: Any = None                      # for determinism checks
    unavailable: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def decode_tps(self) -> float | None:
        """Aggregate decode tokens/s (prefill tokens never included)."""
        if not self.decode_time_s or not self.decode_tokens:
            return None
        return self.decode_tokens / self.decode_time_s

    @property
    def prefill_tps(self) -> float | None:
        return self.prefill_tokens / self.prefill_time_s if self.prefill_time_s else None

    @property
    def ttft_s(self) -> float | None:
        return self.prefill_time_s

    @property
    def tpot_s(self) -> float | None:
        return self.decode_time_s / len(self.step_times_s) if self.step_times_s else None


class InferenceBackend(ABC):
    name: str = "abstract"

    @abstractmethod
    def load_model(self, spec: ModelSpec) -> None: ...

    def prefill(self, *args: Any, **kwargs: Any) -> Any:
        raise UnsupportedOperation(f"{self.name} does not expose a separate prefill step")

    def decode(self, *args: Any, **kwargs: Any) -> Any:
        raise UnsupportedOperation(f"{self.name} does not expose a separate decode step")

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResult: ...

    @abstractmethod
    def get_memory_usage(self) -> dict[str, int | None]: ...

    @abstractmethod
    def get_supported_precisions(self) -> dict[str, list[str]]:
        """{'weights': [...], 'kv_cache': [...]} for the *installed* version."""

    @abstractmethod
    def get_backend_metadata(self) -> dict[str, Any]: ...

    @abstractmethod
    def cleanup(self) -> None: ...
