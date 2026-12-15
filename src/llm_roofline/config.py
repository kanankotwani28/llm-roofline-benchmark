"""Validated experiment configuration (pydantic) loaded from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class BenchmarkConfig(BaseModel):
    experiment_name: str = "primary24"
    mode: Literal["primary24", "full_factorial"] = "primary24"
    backend: Literal["pytorch", "llamacpp", "vllm"] = "pytorch"
    models: list[str] = Field(default_factory=lambda: ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"])
    weight_dtype: Literal["fp16", "bf16", "fp32"] = "fp16"
    batch_sizes: list[int] = Field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    input_lengths: list[int] = Field(default_factory=lambda: [512, 1024, 2048, 4096])
    kv_precisions: list[str] = Field(default_factory=lambda: ["fp16", "int8", "int4"])
    output_len: int = 128
    warmup_runs: int = Field(2, ge=0, le=5)
    repetitions: int = Field(7, ge=1)
    seed: int = 1234
    kv_group_size: int = 32
    protocol: Literal["naive", "controlled"] = "controlled"
    telemetry_interval_s: float = Field(0.2, ge=0.05)
    calibration_holdout_fraction: float = 0.4
    results_dir: str = "results"
    memory_safety_margin: float = 0.05

    @field_validator("batch_sizes", "input_lengths")
    @classmethod
    def _positive(cls, v: list[int]) -> list[int]:
        if not v or any(x < 1 for x in v):
            raise ValueError("values must be positive and non-empty")
        return v

    @field_validator("kv_precisions")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        from .modeling.kv_cache import KV_PRECISIONS

        bad = [p for p in v if p not in KV_PRECISIONS]
        if bad:
            raise ValueError(f"unknown KV precisions {bad}")
        return v


class QuantizationConfig(BaseModel):
    model: str = "Qwen/Qwen2.5-0.5B"
    kv_precisions: list[str] = Field(default_factory=lambda: ["fp16", "int8", "int4"])
    group_size: int = 32
    dataset: str = "wikitext-2-raw-v1"
    split: str = "test"
    mode: Literal["quick", "full"] = "quick"
    quick_windows: int = 16
    window: int = 512
    chunk: int = 64
    max_ppl_degradation_pct: float = 1.0
    capacity_input_len: int = 2048
    capacity_output_len: int = 128
    text_file: str | None = None


def load_yaml(path: str | Path, model: type[BaseModel]):
    return model.model_validate(yaml.safe_load(Path(path).read_text()) or {})
