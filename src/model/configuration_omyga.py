from __future__ import annotations

from transformers import PretrainedConfig


class OmygaConfig(PretrainedConfig):
    """Transformers configuration for the native Omyga architecture."""

    model_type = "omyga"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {
        "hidden_size": "d_model",
        "num_hidden_layers": "n_layers",
        "num_attention_heads": "n_heads",
        "num_key_value_heads": "n_kv_heads",
        "intermediate_size": "d_ff",
        "max_position_embeddings": "max_seq_len",
    }

    def __init__(
        self,
        vocab_size: int = 50_257,
        max_seq_len: int = 4_096,
        n_layers: int = 22,
        d_model: int = 640,
        n_heads: int = 10,
        n_kv_heads: int = 10,
        head_dim: int = 64,
        qk_norm: bool = True,
        d_ff: int = 1_920,
        activation: str = "swiglu",
        norm: str = "rmsnorm",
        norm_eps: float = 1e-5,
        position_encoding: str = "rope",
        rope_theta: float = 10_000.0,
        attention_bias: bool = False,
        mlp_bias: bool = False,
        dropout: float = 0.0,
        tie_embeddings: bool = True,
        bos_token_id: int | None = 50_256,
        eos_token_id: int | None = 50_256,
        pad_token_id: int | None = 50_256,
        **kwargs,
    ) -> None:
        saved_tie_value = kwargs.pop(
            "tie_word_embeddings",
            tie_embeddings,
        )
        if bool(saved_tie_value) != bool(tie_embeddings):
            raise ValueError(
                "tie_embeddings and tie_word_embeddings disagree."
            )

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_embeddings,
            is_encoder_decoder=False,
            **kwargs,
        )

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.qk_norm = qk_norm
        self.d_ff = d_ff
        self.activation = activation
        self.norm = norm
        self.norm_eps = norm_eps
        self.position_encoding = position_encoding
        self.rope_theta = rope_theta
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.dropout = dropout
        self.tie_embeddings = tie_embeddings
        self.use_cache = False

        self._validate()

    def _validate(self) -> None:
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError(
                "d_model must equal n_heads * head_dim: "
                f"{self.d_model} != {self.n_heads} * {self.head_dim}"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                "n_heads must be divisible by n_kv_heads."
            )
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")
        if self.activation != "swiglu":
            raise ValueError("Omyga currently supports activation='swiglu'.")
        if self.norm != "rmsnorm":
            raise ValueError("Omyga currently supports norm='rmsnorm'.")
        if self.position_encoding != "rope":
            raise ValueError(
                "Omyga currently supports position_encoding='rope'."
            )

