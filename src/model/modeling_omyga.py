from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_omyga import OmygaConfig
from .model import LLM, TransformerBlock


class OmygaPreTrainedModel(PreTrainedModel):
    config_class = OmygaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _no_split_modules = ["TransformerBlock"]

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)


class OmygaForCausalLM(OmygaPreTrainedModel, GenerationMixin):
    """Hugging Face adapter around the original Omyga ``LLM``."""

    def __init__(self, config: OmygaConfig) -> None:
        super().__init__(config)
        self.model = LLM(config)
        self.post_init()
        # Preserve the native residual-projection initialization when a
        # model is constructed from a config instead of loaded from weights.
        self.model._init_residual_projections()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.token_embedding

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.token_embedding = value

    def get_output_embeddings(self) -> nn.Module:
        if self.config.tie_embeddings:
            return self.model.token_embedding
        return self.model.lm_head

    def set_output_embeddings(self, value: nn.Module) -> None:
        if self.config.tie_embeddings:
            if not isinstance(value, nn.Embedding):
                raise TypeError(
                    "Tied Omyga output embeddings must be nn.Embedding."
                )
            self.model.token_embedding = value
        else:
            self.model.lm_head = value

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Omyga has no KV cache yet, so each generation step uses the full
        # sequence. This is correct, though slower than cached generation.
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": False,
        }

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | tuple[torch.Tensor, ...]:
        if input_ids is None:
            raise ValueError("Omyga requires input_ids.")
        if inputs_embeds is not None:
            raise ValueError("Pass input_ids, not inputs_embeds, to Omyga.")
        if position_ids is not None:
            raise ValueError(
                "Custom position_ids are not supported by Omyga yet."
            )
        if past_key_values is not None:
            raise ValueError("Omyga does not implement a KV cache yet.")
        if use_cache:
            raise ValueError("Omyga does not implement use_cache=True yet.")
        if output_attentions:
            raise ValueError("Omyga does not return attention tensors.")
        if output_hidden_states:
            raise ValueError("Omyga does not return hidden states.")

        logits, _ = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError(
                    "labels must have the same shape as input_ids."
                )
            shifted_labels = labels[:, 1:].contiguous()
            if attention_mask is not None:
                shifted_labels = shifted_labels.masked_fill(
                    attention_mask[:, 1:].to(dtype=torch.bool).logical_not(),
                    -100,
                )
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().float().view(
                    -1,
                    self.config.vocab_size,
                ),
                shifted_labels.view(-1),
                ignore_index=-100,
            )

        return_dict = (
            self.config.return_dict
            if return_dict is None
            else return_dict
        )
        if not return_dict:
            result = (logits,)
            return ((loss,) + result) if loss is not None else result

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=None,
            hidden_states=None,
            attentions=None,
        )
