"""Model-shape presets and parameter accounting.

The presets describe ordinary dense decoder-only Transformers for experiments.
They are deliberately not claimed to reproduce any vendor's architecture or
checkpoint. Anvil-4B and Anvil-9B are scale targets, not trained models.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 512
    hidden_size: int = 256
    num_layers: int = 6
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    intermediate_size: int = 768
    max_seq_len: int = 2048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        positive = (
            self.vocab_size,
            self.hidden_size,
            self.num_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.intermediate_size,
            self.max_seq_len,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("all model dimensions must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for rotary embeddings")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def parameter_count(self) -> int:
        """Return an architecture-based count (no linear biases, tied output)."""
        h = self.hidden_size
        kv = self.num_key_value_heads * self.head_dim
        embedding = self.vocab_size * h
        attention_per_layer = h * h + 2 * h * kv + h * h
        swiglu_per_layer = 3 * h * self.intermediate_size
        norms_per_layer = 2 * h
        final_norm = h
        output = 0 if self.tie_embeddings else self.vocab_size * h
        return (
            embedding
            + self.num_layers * (attention_per_layer + swiglu_per_layer + norms_per_layer)
            + final_norm
            + output
        )


_PRESETS = {
    "tiny": ModelConfig(
        vocab_size=256,
        hidden_size=128,
        num_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=384,
        max_seq_len=256,
    ),
    "debug": ModelConfig(
        vocab_size=512,
        hidden_size=256,
        num_layers=6,
        num_attention_heads=8,
        num_key_value_heads=2,
        intermediate_size=768,
        max_seq_len=1024,
    ),
    # These are shape estimates for planning, not presets that should be
    # instantiated on an 8 GB device in full precision.
    "anvil-4b": ModelConfig(
        vocab_size=32_000,
        hidden_size=2_560,
        num_layers=40,
        num_attention_heads=20,
        num_key_value_heads=4,
        intermediate_size=10_240,
        max_seq_len=8_192,
    ),
    "anvil-9b": ModelConfig(
        vocab_size=32_000,
        hidden_size=4_096,
        num_layers=40,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=14_336,
        max_seq_len=8_192,
    ),
}


def preset_names() -> tuple[str, ...]:
    return tuple(_PRESETS)


def get_config(name: str, *, max_seq_len: int | None = None) -> ModelConfig:
    """Get a fresh immutable config by name."""
    try:
        config = _PRESETS[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown preset {name!r}; choose from {', '.join(_PRESETS)}") from exc
    if max_seq_len is not None:
        return ModelConfig(**{**config.__dict__, "max_seq_len": max_seq_len})
    return config
