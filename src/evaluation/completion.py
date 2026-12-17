from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn.functional as F

@dataclass(frozen=True)
class CompletionScore:
    total_logprob: float
    normalized_logprob: float
    num_tokens: int


@torch.inference_mode()
def score_continuation(
    model,
    tokenizer,
    prompt: str,
    continuation: str,
    *,
    device: str = "cuda",
) -> CompletionScore:
    """
    Score P(continuation | prompt).

    Returns:
        total_logprob:
            Sum of continuation token log probabilities.

        normalized_logprob:
            Mean log probability per continuation token.
    """

    if not continuation:
        raise ValueError(
            "Continuation cannot be empty."
        )

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )

    continuation_ids = tokenizer.encode(
        continuation,
        add_special_tokens=False,
    )

    if not prompt_ids:
        prompt_ids = [
            tokenizer.eos_token_id
        ]

    if not continuation_ids:
        raise RuntimeError(
            "Continuation tokenized to zero tokens."
        )

    # ---------------------------------------------------------
    # Respect context limit.
    # Keep the entire continuation and trim old prompt tokens.
    # ---------------------------------------------------------

    total_length = (
        len(prompt_ids)
        + len(continuation_ids)
    )

    if total_length > model.config.max_seq_len:
        excess = (
            total_length
            - model.config.max_seq_len
        )

        if excess >= len(prompt_ids):
            raise ValueError(
                "Continuation itself is too long "
                "for the model context."
            )

        prompt_ids = prompt_ids[
            excess:
        ]

    all_ids = (
        prompt_ids
        + continuation_ids
    )

    tokens = torch.tensor(
        [all_ids],
        dtype=torch.long,
        device=device,
    )

    input_ids = tokens[:, :-1]
    targets = tokens[:, 1:]

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
    ):
        logits, _ = model(
            input_ids=input_ids,
        )

    log_probs = F.log_softmax(
        logits.float(),
        dim=-1,
    )

    target_log_probs = (
        log_probs.gather(
            dim=-1,
            index=targets.unsqueeze(-1),
        )
        .squeeze(-1)
    )

    # First continuation token is predicted from the final
    # prompt token.
    start = len(prompt_ids) - 1

    continuation_log_probs = (
        target_log_probs[
            0,
            start:
        ]
    )

    num_tokens = int(
        continuation_log_probs.numel()
    )

    if num_tokens != len(
        continuation_ids
    ):
        raise RuntimeError(
            "Continuation scoring length mismatch."
        )

    total_logprob = float(
        continuation_log_probs.sum().item()
    )

    normalized_logprob = (
        total_logprob / num_tokens
    )

    return CompletionScore(
        total_logprob=total_logprob,
        normalized_logprob=
            normalized_logprob,
        num_tokens=num_tokens,
    )


def choose_completion(
    model,
    tokenizer,
    prompt: str,
    choices: list[str],
    *,
    device: str = "cuda",
) -> dict:
    """
    Score all choices using both:

        raw:
            total continuation log likelihood

        normalized:
            mean log likelihood per continuation token
    """

    if len(choices) < 2:
        raise ValueError(
            "At least two choices are required."
        )

    scores = [
        score_continuation(
            model,
            tokenizer,
            prompt,
            choice,
            device=device,
        )
        for choice in choices
    ]

    raw_prediction = max(
        range(len(scores)),
        key=lambda i:
            scores[i].total_logprob,
    )

    normalized_prediction = max(
        range(len(scores)),
        key=lambda i:
            scores[i].normalized_logprob,
    )

    return {
        "raw_prediction":
            raw_prediction,

        "normalized_prediction":
            normalized_prediction,

        "scores":
            scores,
    }