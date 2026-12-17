from __future__ import annotations
from collections import Counter
from dataclasses import replace
from transformers import GPT2TokenizerFast
from configs.data_config import DatasetSpec
from src.data.mixing import mix_tokenized_sources
from src.data.packing import iter_training_windows

def run_pipeline_smoke_test(
    specs: tuple[DatasetSpec, ...],
    tokenizer: GPT2TokenizerFast,
    *,
    seq_len: int,
    budget_divisor: int = 10_000,
) -> dict:
    """
    Run the complete pipeline using a tiny proportional
    version of the real token mixture.
    """

    smoke_specs = tuple(
        replace(
            spec,
            token_budget=spec.token_budget // budget_divisor,
        )
        for spec in specs
    )

    chunks = list(
        mix_tokenized_sources(
            smoke_specs,
            tokenizer,
            shuffle=False,
        )
    )

    counts = Counter()

    for chunk in chunks:
        counts[chunk.source] += len(chunk.token_ids)

    for spec in smoke_specs:
        actual = counts[spec.key]

        if actual != spec.token_budget:
            raise RuntimeError(
                f"{spec.key}: got {actual:,}, "
                f"expected {spec.token_budget:,}"
            )

    total_tokens = sum(counts.values())

    windows = list(
        iter_training_windows(
            chunks,
            seq_len=seq_len,
        )
    )

    expected_windows = (total_tokens - 1) // seq_len

    if len(windows) != expected_windows:
        raise RuntimeError(
            f"Expected {expected_windows} windows, "
            f"got {len(windows)}."
        )

    if not all(
        len(window) == seq_len + 1
        for window in windows
    ):
        raise RuntimeError("Invalid window size.")

    prediction_tokens = len(windows) * seq_len

    return {
        "source_tokens": dict(counts),
        "total_tokens": total_tokens,
        "training_windows": len(windows),
        "prediction_tokens": prediction_tokens,
        "tail_tokens": total_tokens - prediction_tokens - 1,
    }