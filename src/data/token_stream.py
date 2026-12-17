from __future__ import annotations
from collections.abc import Iterator
from transformers import GPT2TokenizerFast
from configs.data_config import DatasetSpec
from src.data.datasets import iter_texts
from src.data.partition import Partition
from src.tokenizer import encode_text

def iter_budgeted_documents(
    spec: DatasetSpec,
    tokenizer: GPT2TokenizerFast,
    *,
    partition: Partition,
    token_budget: int,
    shuffle: bool = False,
    seed: int = 42,
    shuffle_buffer_size: int = 10_000,
) -> Iterator[list[int]]:

    if token_budget <= 0:
        raise ValueError("token_budget must be positive.")

    remaining = token_budget
    eos_id = tokenizer.eos_token_id

    for text in iter_texts(
        spec,
        partition=partition,
        shuffle=shuffle,
        seed=seed,
        shuffle_buffer_size=shuffle_buffer_size,
    ):
        token_ids = encode_text(
            tokenizer,
            text,
        )

        if not token_ids:
            continue

        required = len(token_ids) + 1

        if required <= remaining:
            yield token_ids + [eos_id]
            remaining -= required
            continue

        # Only the final document may be truncated.
        if remaining == 1:
            yield [eos_id]
        else:
            yield (
                token_ids[: remaining - 1]
                + [eos_id]
            )

        remaining = 0
        return

    if remaining:
        raise RuntimeError(
            f"{spec.key!r}/{partition} exhausted "
            f"with {remaining:,} tokens remaining."
        )