"""Model architecture extraction from Hugging Face ``config.json`` files.

Nothing here is hardcoded per model: every quantity is derived from the config
(see ``ModelArch.from_config_dict``).  Parameter count is computed analytically
from the config so it works offline and can be cross-checked against a loaded
model in tests / the PyTorch backend.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# bytes per element for weight dtypes the analytical model understands
DTYPE_BYTES: dict[str, float] = {
    "fp32": 4.0, "float32": 4.0,
    "fp16": 2.0, "float16": 2.0, "half": 2.0,
    "bf16": 2.0, "bfloat16": 2.0,
    "fp8": 1.0, "int8": 1.0,
    "int4": 0.5,
}


def dtype_bytes(name: str) -> float:
    try:
        return DTYPE_BYTES[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown dtype {name!r}; known: {sorted(DTYPE_BYTES)}") from exc


@dataclass(frozen=True)
class ModelArch:
    """Decoder-only transformer (Llama/Qwen2 style: GQA + SwiGLU + RMSNorm)."""

    name: str
    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    max_context: int
    tie_embeddings: bool
    qkv_bias: bool
    config_dtype: str = "bfloat16"
    revision: str | None = None

    # ---- derived quantities -------------------------------------------------
    @property
    def q_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def gqa_group_size(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def embedding_params(self) -> int:
        return self.vocab_size * self.hidden_size

    @property
    def layer_params(self) -> int:
        h = self.hidden_size
        attn = h * self.q_dim + 2 * h * self.kv_dim + self.q_dim * h
        if self.qkv_bias:
            attn += self.q_dim + 2 * self.kv_dim
        mlp = 3 * h * self.intermediate_size  # gate, up, down (SwiGLU)
        norms = 2 * h
        return attn + mlp + norms

    @property
    def param_count(self) -> int:
        total = self.embedding_params + self.num_layers * self.layer_params + self.hidden_size
        if not self.tie_embeddings:
            total += self.embedding_params  # separate lm_head
        return total

    @property
    def lm_head_params(self) -> int:
        """Matrix read by the output projection each decode step (tied or not)."""
        return self.embedding_params

    def weight_bytes(self, weight_dtype: str = "fp16") -> float:
        return self.param_count * dtype_bytes(weight_dtype)

    # ---- construction -------------------------------------------------------
    @classmethod
    def from_config_dict(cls, cfg: dict[str, Any], name: str, revision: str | None = None) -> "ModelArch":
        heads = int(cfg["num_attention_heads"])
        hidden = int(cfg["hidden_size"])
        model_type = cfg.get("model_type", "")
        return cls(
            name=name,
            num_layers=int(cfg["num_hidden_layers"]),
            hidden_size=hidden,
            num_heads=heads,
            num_kv_heads=int(cfg.get("num_key_value_heads", heads)),
            head_dim=int(cfg.get("head_dim") or hidden // heads),
            intermediate_size=int(cfg["intermediate_size"]),
            vocab_size=int(cfg["vocab_size"]),
            max_context=int(cfg.get("max_position_embeddings", 0)),
            tie_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            qkv_bias=bool(cfg.get("attention_bias", model_type in {"qwen2"})),
            config_dtype=str(cfg.get("torch_dtype", cfg.get("dtype", "bfloat16"))),
            revision=revision,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(param_count=self.param_count, gqa_group_size=self.gqa_group_size)
        return d


def load_architecture(model: str, revision: str | None = None, cache_dir: str | None = None,
                      offline: bool = False) -> ModelArch:
    """Load architecture from a local ``config.json`` path/directory or a HF repo id.

    The resolved commit sha (when online) is stored in ``ModelArch.revision`` so every
    result record can be tied to an exact model revision.
    """
    path = Path(model)
    if path.is_dir():
        path = path / "config.json"
    if path.is_file():
        return ModelArch.from_config_dict(json.loads(path.read_text()), name=model, revision=revision)

    from huggingface_hub import hf_hub_download  # lazy: keeps core import light

    cfg_file = hf_hub_download(model, "config.json", revision=revision, cache_dir=cache_dir,
                               local_files_only=offline)
    sha = revision
    if not offline:
        try:
            from huggingface_hub import HfApi

            sha = HfApi().model_info(model, revision=revision).sha
        except Exception:  # network/metadata failure must not block offline-capable use
            pass
    return ModelArch.from_config_dict(json.loads(Path(cfg_file).read_text()), name=model, revision=sha)
