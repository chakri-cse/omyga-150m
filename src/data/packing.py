from __future__ import annotations
from collections.abc import Iterable, Iterator
from src.data.mixing import TokenChunk

def iter_training_windows(
    chunks: Iterable[TokenChunk],
    *,
    seq_len: int,
    max_sequences: int | None = None,
) -> Iterator[list[int]]:
    """
    Produce seq_len + 1 token windows.

    Training later uses:

        input_ids = window[:-1]   # 4096
        labels    = window[1:]    # 4096

    Windows advance by seq_len tokens, preserving the
    next-token target at sequence boundaries.
    """

    if seq_len <= 0:
        raise ValueError("seq_len must be positive.")

    if max_sequences is not None and max_sequences <= 0:
        raise ValueError("max_sequences must be positive.")

    required = seq_len + 1

    buffer: list[int] = []
    cursor = 0
    sequences_yielded = 0

    for chunk in chunks:
        buffer.extend(chunk.token_ids)

        while len(buffer) - cursor >= required:
            end = cursor + required

            window = buffer[cursor:end]

            if len(window) != required:
                raise RuntimeError(
                    "Invalid training window length."
                )

            yield window

            sequences_yielded += 1

            # Move by 4096, not 4097.
            #
            # The final token becomes the first input token
            # of the next training sequence.
            cursor += seq_len

            if (
                max_sequences is not None
                and sequences_yielded >= max_sequences
            ):
                return

        if cursor >= 1_000_000:
            buffer = buffer[cursor:]
            cursor = 0