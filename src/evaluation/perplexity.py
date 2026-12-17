from __future__ import annotations
import math
import torch

@torch.inference_mode()
def evaluate_perplexity(
    model,
    dataloader,
    *,
    device: str = "cuda",
) -> dict:
    """
    Compute token-weighted validation loss and perplexity.
    """

    model.eval()

    total_nll = 0.0
    total_tokens = 0

    for batch in dataloader:
        batch = batch.to(
            device,
            non_blocking=True,
        )

        input_ids = batch[:, :-1]
        labels = batch[:, 1:]

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            _, loss = model(
                input_ids=input_ids,
                labels=labels,
            )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite evaluation loss."
            )

        num_tokens = labels.numel()

        total_nll += (
            loss.item() * num_tokens
        )

        total_tokens += num_tokens

    if total_tokens == 0:
        raise RuntimeError(
            "No validation tokens evaluated."
        )

    mean_loss = (
        total_nll / total_tokens
    )

    perplexity = math.exp(
        mean_loss
    )

    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "tokens": total_tokens,
    }