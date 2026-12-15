"""Shared fixtures.  Architecture constants here are *test data* (copied from the public Qwen2.5-0.5B
config.json) used only to check formulas against hand calculations."""

from __future__ import annotations

import pytest

from llm_roofline.modeling.architecture import ModelArch

QWEN05_CFG = {
    "hidden_size": 896, "intermediate_size": 4864, "max_position_embeddings": 32768, "model_type": "qwen2",
    "num_attention_heads": 14, "num_hidden_layers": 24, "num_key_value_heads": 2, "tie_word_embeddings": True,
    "torch_dtype": "bfloat16", "vocab_size": 151936,
}
TINY_ARCH_CFG = {  # hand-computable: see test_flops
    "hidden_size": 4, "intermediate_size": 8, "num_attention_heads": 2, "num_hidden_layers": 1,
    "num_key_value_heads": 1, "head_dim": 2, "vocab_size": 10, "tie_word_embeddings": True, "model_type": "llama",
}


@pytest.fixture
def qwen05() -> ModelArch:
    return ModelArch.from_config_dict(QWEN05_CFG, "Qwen/Qwen2.5-0.5B")


@pytest.fixture
def tiny_arch() -> ModelArch:
    return ModelArch.from_config_dict(TINY_ARCH_CFG, "tiny")


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    """A real (random-weight) Qwen2 checkpoint saved to disk: lets the full pipeline run offline on CPU."""
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    cfg = tf.Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=True)
    torch.manual_seed(0)
    m = tf.Qwen2ForCausalLM(cfg)
    d = tmp_path_factory.mktemp("tiny_qwen2")
    m.save_pretrained(d)
    return str(d)
