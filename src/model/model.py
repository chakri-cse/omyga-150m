from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CausalSelfAttention
from .layers import RMSNorm, SwiGLU


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.attn_norm = RMSNorm(
            config.d_model,
            config.norm_eps,
        )

        self.attn = CausalSelfAttention(config)

        self.ffn_norm = RMSNorm(
            config.d_model,
            config.norm_eps,
        )

        self.mlp = SwiGLU(
            d_model=config.d_model,
            d_ff=config.d_ff,
            bias=config.mlp_bias,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.attn_norm(x),
            attention_mask=attention_mask,
        )
        x = x + self.mlp(self.ffn_norm(x))

        return x


class LLM(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model,
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(config)
                for _ in range(config.n_layers)
            ]
        )

        self.final_norm = RMSNorm(
            config.d_model,
            config.norm_eps,
        )

        if not config.tie_embeddings:
            self.lm_head = nn.Linear(
                config.d_model,
                config.vocab_size,
                bias=False,
            )
        else:
            self.lm_head = None

        self.apply(self._init_weights)
        self._init_residual_projections()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

    def _init_residual_projections(self) -> None:
        """
        Scale residual output projections by 1/sqrt(2L).
        """
        std = 0.02 / math.sqrt(2 * self.config.n_layers)

        for block in self.blocks:
            nn.init.normal_(
                block.attn.out_proj.weight,
                mean=0.0,
                std=std,
            )

            nn.init.normal_(
                block.mlp.down_proj.weight,
                mean=0.0,
                std=std,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch, sequence]."
            )

        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {input_ids.shape[1]} exceeds "
                f"max_seq_len={self.config.max_seq_len}."
            )

        if (
            attention_mask is not None
            and attention_mask.shape != input_ids.shape
        ):
            raise ValueError(
                "attention_mask must have the same shape as input_ids."
            )

        x = self.token_embedding(input_ids)

        for block in self.blocks:
            x = block(
                x,
                attention_mask=attention_mask,
            )

        x = self.final_norm(x)

        if self.config.tie_embeddings:
            logits = F.linear(
                x,
                self.token_embedding.weight,
            )
        else:
            logits = self.lm_head(x)

        loss = None

        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
            )

        return logits, loss


def count_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )
