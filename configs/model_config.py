from dataclasses import dataclass

@dataclass(frozen=True)
class ModelConfig:
    # Tokenizer
    vocab_size: int = 50_257
    # Context
    max_seq_len: int = 4_096
    # Transformer
    n_layers: int = 22
    d_model: int = 640
    # Attention
    n_heads: int = 10
    n_kv_heads: int = 10
    head_dim: int = 64
    qk_norm: bool = True
    # FFN
    d_ff: int = 1_920
    activation: str = "swiglu"
    # Normalization
    norm: str = "rmsnorm"
    norm_eps: float = 1e-5
    # Position encoding
    position_encoding: str = "rope"
    rope_theta: float = 10_000.0
    # Misc
    attention_bias: bool = False
    mlp_bias: bool = False
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError(
                "d_model must equal n_heads * head_dim: "
                f"{self.d_model} != {self.n_heads} * {self.head_dim}"
            )

        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads.")

        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")

        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

MODEL_CONFIG = ModelConfig()