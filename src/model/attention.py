from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import RMSNorm
from .rope import RotaryEmbedding

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.q_proj = nn.Linear(
            config.d_model,
            config.n_heads * config.head_dim,
            bias=config.attention_bias,
        )

        self.k_proj = nn.Linear(
            config.d_model,
            config.n_kv_heads * config.head_dim,
            bias=config.attention_bias,
        )

        self.v_proj = nn.Linear(
            config.d_model,
            config.n_kv_heads * config.head_dim,
            bias=config.attention_bias,
        )

        self.out_proj = nn.Linear(
            config.n_heads * config.head_dim,
            config.d_model,
            bias=config.attention_bias,
        )

        if config.qk_norm:
            # Shared across heads, dimension = 64.
            self.q_norm = RMSNorm(
                config.head_dim,
                config.norm_eps,
            )
            self.k_norm = RMSNorm(
                config.head_dim,
                config.norm_eps,
            )
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

        self.rope = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        if attention_mask is not None:
            if attention_mask.shape != (batch_size, seq_len):
                raise ValueError(
                    "attention_mask must have shape [batch, sequence]: "
                    f"expected {(batch_size, seq_len)}, got "
                    f"{tuple(attention_mask.shape)}"
                )

            key_mask = attention_mask.to(
                device=x.device,
                dtype=torch.bool,
            )[:, None, None, :]
            causal_mask = torch.ones(
                (seq_len, seq_len),
                device=x.device,
                dtype=torch.bool,
            ).tril()[None, None, :, :]
            sdpa_mask = causal_mask & key_mask
        else:
            sdpa_mask = None

        q = self.q_proj(x).view(
            batch_size,
            seq_len,
            self.n_heads,
            self.head_dim,
        ).transpose(1, 2)

        k = self.k_proj(x).view(
            batch_size,
            seq_len,
            self.n_kv_heads,
            self.head_dim,
        ).transpose(1, 2)

        v = self.v_proj(x).view(
            batch_size,
            seq_len,
            self.n_kv_heads,
            self.head_dim,
        ).transpose(1, 2)

        # QK norm BEFORE RoPE.
        q = self.q_norm(q)
        k = self.k_norm(k)

        q, k = self.rope(q, k)

        # Supports GQA configs as well.
        if self.n_kv_heads != self.n_heads:
            repeats = self.n_heads // self.n_kv_heads

            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=attention_mask is None,
        )

        y = y.transpose(1, 2).contiguous().view(
            batch_size,
            seq_len,
            self.n_heads * self.head_dim,
        )

        return self.out_proj(y)
