from __future__ import annotations

import torch

from transformers import GPT2TokenizerFast


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
) -> torch.Tensor:
    if temperature <= 0:
        return torch.argmax(
            logits,
            dim=-1,
            keepdim=True,
        )

    logits = logits / temperature

    # ---------------------------------------------------------
    # Top-k
    # ---------------------------------------------------------

    if top_k is not None:
        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        top_k = min(
            top_k,
            logits.size(-1),
        )

        values, _ = torch.topk(
            logits,
            top_k,
        )

        cutoff = values[:, -1:]

        logits = logits.masked_fill(
            logits < cutoff,
            float("-inf"),
        )

    # ---------------------------------------------------------
    # Top-p / nucleus sampling
    # ---------------------------------------------------------

    if top_p is not None:
        if not 0.0 < top_p <= 1.0:
            raise ValueError(
                "top_p must be in (0, 1]."
            )

        sorted_logits, sorted_indices = (
            torch.sort(
                logits,
                descending=True,
                dim=-1,
            )
        )

        sorted_probs = torch.softmax(
            sorted_logits,
            dim=-1,
        )

        cumulative_probs = (
            torch.cumsum(
                sorted_probs,
                dim=-1,
            )
        )

        remove = (
            cumulative_probs > top_p
        )

        # Keep at least the highest-probability token.
        remove[:, 1:] = remove[
            :, :-1
        ].clone()

        remove[:, 0] = False

        sorted_logits = (
            sorted_logits.masked_fill(
                remove,
                float("-inf"),
            )
        )

        filtered = torch.full_like(
            logits,
            float("-inf"),
        )

        filtered.scatter_(
            dim=-1,
            index=sorted_indices,
            src=sorted_logits,
        )

        logits = filtered

    probabilities = torch.softmax(
        logits,
        dim=-1,
    )

    return torch.multinomial(
        probabilities,
        num_samples=1,
    )


@torch.inference_mode()
def generate(
    model,
    tokenizer: GPT2TokenizerFast,
    prompt: str,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    device: str = "cuda",
    seed: int | None = None,
) -> str:
    if max_new_tokens <= 0:
        raise ValueError(
            "max_new_tokens must be positive."
        )

    if seed is not None:
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    token_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )

    if not token_ids:
        token_ids = [
            tokenizer.eos_token_id
        ]

    if (
        len(token_ids)
        >= model.config.max_seq_len
    ):
        raise ValueError(
            "Prompt is already as long as "
            "the model context window."
        )

    tokens = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device,
    )

    max_allowed = (
        model.config.max_seq_len
        - tokens.size(1)
    )

    max_new_tokens = min(
        max_new_tokens,
        max_allowed,
    )

    for _ in range(max_new_tokens):
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            logits, _ = model(
                input_ids=tokens,
            )

        next_logits = logits[
            :, -1, :
        ].float()

        next_token = _sample_next_token(
            next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        tokens = torch.cat(
            (
                tokens,
                next_token,
            ),
            dim=1,
        )

        if (
            next_token.item()
            == tokenizer.eos_token_id
        ):
            break

    return tokenizer.decode(
        tokens[0].tolist(),
        clean_up_tokenization_spaces=False,
    )