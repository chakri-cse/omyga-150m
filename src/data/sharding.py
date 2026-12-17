from __future__ import annotations
import hashlib
import os
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm
from src.data.mixing import TokenChunk
import pickle

UINT16_MAX = np.iinfo(np.uint16).max

def write_token_shards(
    chunks: Iterable[TokenChunk],
    output_dir: Path,
    *,
    total_tokens: int,
    shard_token_capacity: int = 50_000_000,
    prefix: str,
) -> dict:
    """
    Write a continuous token stream as little-endian uint16 shards.

    Shards may split a document. This is fine because document
    boundaries are already represented by EOS tokens.
    """

    if total_tokens <= 0:
        raise ValueError("total_tokens must be positive.")

    if shard_token_capacity <= 0:
        raise ValueError("shard_token_capacity must be positive.")

    output_dir.mkdir(parents=True, exist_ok=True)

    capacity = min(
        shard_token_capacity,
        total_tokens,
    )

    buffer = np.empty(
        capacity,
        dtype="<u2",
    )

    buffer_fill = 0
    shard_index = 0
    total_written = 0

    source_counts: Counter[str] = Counter()
    shard_records: list[dict] = []

    progress = tqdm(
        total=total_tokens,
        unit="tok",
        unit_scale=True,
        desc=prefix,
    )

    def flush_shard() -> None:
        nonlocal buffer_fill
        nonlocal shard_index
        nonlocal total_written

        if buffer_fill == 0:
            return

        filename = f"{prefix}_{shard_index:05d}.bin"

        final_path = output_dir / filename
        temp_path = output_dir / f"{filename}.tmp"

        data = buffer[:buffer_fill]

        byte_view = memoryview(data).cast("B")

        sha256 = hashlib.sha256()
        sha256.update(byte_view)

        with open(temp_path, "wb") as file:
            file.write(byte_view)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temp_path, final_path)

        byte_size = buffer_fill * 2

        shard_records.append(
            {
                "file": filename,
                "tokens": buffer_fill,
                "bytes": byte_size,
                "sha256": sha256.hexdigest(),
            }
        )

        total_written += buffer_fill
        shard_index += 1
        buffer_fill = 0

    for chunk in chunks:
        if not chunk.token_ids:
            continue

        # Token IDs are expected to come from GPT-2 BPE.
        max_token = max(chunk.token_ids)
        min_token = min(chunk.token_ids)

        if min_token < 0 or max_token > UINT16_MAX:
            raise RuntimeError(
                f"Token ID outside uint16 range: "
                f"{min_token}..{max_token}"
            )

        source_counts[chunk.source] += len(
            chunk.token_ids
        )

        tokens = np.asarray(
            chunk.token_ids,
            dtype="<u2",
        )

        offset = 0

        while offset < len(tokens):
            available = capacity - buffer_fill
            remaining = len(tokens) - offset

            take = min(
                available,
                remaining,
            )

            buffer[
                buffer_fill : buffer_fill + take
            ] = tokens[offset : offset + take]

            buffer_fill += take
            offset += take

            progress.update(take)

            if buffer_fill == capacity:
                flush_shard()

    flush_shard()
    progress.close()

    if total_written != total_tokens:
        raise RuntimeError(
            f"Wrote {total_written:,} tokens, "
            f"expected {total_tokens:,}."
        )

    return {
        "total_tokens": total_written,
        "source_tokens": dict(source_counts),
        "dtype": "uint16",
        "byte_order": "little",
        "shard_token_capacity": shard_token_capacity,
        "num_shards": len(shard_records),
        "shards": shard_records,
    }

def _save_pickle_atomic(
    path: Path,
    state: dict,
) -> None:
    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(temp, "wb") as f:
        pickle.dump(
            state,
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        f.flush()
        os.fsync(f.fileno())

    os.replace(temp, path)


def write_resumable_shards(
    mixer,
    output_dir: Path,
    *,
    total_tokens: int,
    shard_token_capacity: int,
    prefix: str,
    resume: bool = True,
) -> dict:
    """
    Write exact-size uint16 shards with a checkpoint after
    every completed shard.

    If a shard boundary occurs in the middle of a document,
    the unwritten document remainder is stored in the
    checkpoint.
    """

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        output_dir
        / "preprocess_checkpoint.pkl"
    )

    shard_records = []
    source_counts = Counter()
    total_written = 0
    next_shard_index = 0

    pending_source = None
    pending_tokens = None
    pending_offset = 0

    if resume and checkpoint_path.exists():
        print(
            f"Resuming {prefix} preprocessing..."
        )

        with open(
            checkpoint_path,
            "rb",
        ) as f:
            checkpoint = pickle.load(f)

        mixer.load_state_dict(
            checkpoint["mixer_state"]
        )

        shard_records = checkpoint[
            "shards"
        ]

        source_counts.update(
            checkpoint[
                "source_tokens"
            ]
        )

        total_written = checkpoint[
            "total_written"
        ]

        next_shard_index = checkpoint[
            "next_shard_index"
        ]

        pending_source = checkpoint[
            "pending_source"
        ]

        raw_pending = checkpoint[
            "pending_tokens"
        ]

        if raw_pending is not None:
            pending_tokens = np.asarray(
                raw_pending,
                dtype="<u2",
            )

        # Anything newer than the checkpoint is orphaned
        # from an interrupted write and must be replayed.
        for path in output_dir.glob(
            f"{prefix}_*.tmp"
        ):
            path.unlink()

        for path in output_dir.glob(
            f"{prefix}_*.bin"
        ):
            index = int(
                path.stem.rsplit(
                    "_",
                    1,
                )[1]
            )

            if index >= next_shard_index:
                path.unlink()

    progress = tqdm(
        total=total_tokens,
        initial=total_written,
        unit="tok",
        unit_scale=True,
        desc=prefix,
    )

    while total_written < total_tokens:
        remaining_total = (
            total_tokens
            - total_written
        )

        shard_target = min(
            shard_token_capacity,
            remaining_total,
        )

        filename = (
            f"{prefix}_"
            f"{next_shard_index:05d}.bin"
        )

        final_path = (
            output_dir / filename
        )

        temp_path = (
            output_dir
            / f"{filename}.tmp"
        )

        shard_written = 0

        import hashlib

        sha256 = hashlib.sha256()

        with open(temp_path, "wb") as f:
            while (
                shard_written
                < shard_target
            ):
                if pending_tokens is None:
                    chunk = mixer.next_chunk()

                    pending_source = (
                        chunk.source
                    )

                    pending_tokens = (
                        np.asarray(
                            chunk.token_ids,
                            dtype="<u2",
                        )
                    )

                    pending_offset = 0

                available = (
                    shard_target
                    - shard_written
                )

                pending_remaining = (
                    len(pending_tokens)
                    - pending_offset
                )

                take = min(
                    available,
                    pending_remaining,
                )

                piece = pending_tokens[
                    pending_offset:
                    pending_offset + take
                ]

                raw = memoryview(
                    piece
                ).cast("B")

                f.write(raw)
                sha256.update(raw)

                shard_written += take
                total_written += take

                source_counts[
                    pending_source
                ] += take

                pending_offset += take

                progress.update(take)

                if (
                    pending_offset
                    == len(pending_tokens)
                ):
                    pending_source = None
                    pending_tokens = None
                    pending_offset = 0

            f.flush()
            os.fsync(f.fileno())

        os.replace(
            temp_path,
            final_path,
        )

        shard_records.append(
            {
                "file": filename,
                "tokens": shard_written,
                "bytes": shard_written * 2,
                "sha256":
                    sha256.hexdigest(),
            }
        )

        next_shard_index += 1

        if pending_tokens is None:
            checkpoint_pending = None
        else:
            checkpoint_pending = (
                pending_tokens[
                    pending_offset:
                ].copy()
            )

        checkpoint = {
            "format_version": 1,
            "total_written":
                total_written,
            "next_shard_index":
                next_shard_index,
            "source_tokens":
                dict(source_counts),
            "shards":
                shard_records,
            "pending_source":
                pending_source,
            "pending_tokens":
                checkpoint_pending,
            "mixer_state":
                mixer.state_dict(),
        }

        _save_pickle_atomic(
            checkpoint_path,
            checkpoint,
        )

    progress.close()

    if not mixer.finished:
        raise RuntimeError(
            "Reached total token count but "
            "source mixer is not finished."
        )

    if pending_tokens is not None:
        raise RuntimeError(
            "Unexpected pending tokens at "
            "end of preprocessing."
        )

    metadata = {
        "total_tokens":
            total_written,
        "source_tokens":
            dict(source_counts),
        "dtype": "uint16",
        "byte_order": "little",
        "shard_token_capacity":
            shard_token_capacity,
        "num_shards":
            len(shard_records),
        "shards":
            shard_records,
    }

    # Preprocessing is now fully complete.
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    return metadata