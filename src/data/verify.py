from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

def verify_partition(
    partition_dir: str | Path,
    *,
    vocab_size: int = 50_257,
) -> dict:
    partition_dir = Path(
        partition_dir
    )

    metadata_path = (
        partition_dir
        / "metadata.json"
    )

    if not metadata_path.exists():
        raise FileNotFoundError(
            metadata_path
        )

    with open(
        metadata_path,
        "r",
        encoding="utf-8",
    ) as f:
        metadata = json.load(f)

    total_tokens = 0

    for shard in metadata["shards"]:
        path = (
            partition_dir
            / shard["file"]
        )

        if not path.exists():
            raise FileNotFoundError(
                path
            )

        expected_bytes = (
            shard["tokens"] * 2
        )

        actual_bytes = (
            path.stat().st_size
        )

        if actual_bytes != expected_bytes:
            raise RuntimeError(
                f"{path.name}: "
                f"{actual_bytes} bytes, "
                f"expected "
                f"{expected_bytes}."
            )

        sha256 = hashlib.sha256()

        with open(path, "rb") as f:
            while True:
                block = f.read(
                    8 * 1024 * 1024
                )

                if not block:
                    break

                sha256.update(block)

        actual_hash = (
            sha256.hexdigest()
        )

        if (
            actual_hash
            != shard["sha256"]
        ):
            raise RuntimeError(
                f"Checksum mismatch: "
                f"{path.name}"
            )

        tokens = np.memmap(
            path,
            dtype="<u2",
            mode="r",
        )

        if len(tokens):
            max_token = int(
                tokens.max()
            )

            if max_token >= vocab_size:
                raise RuntimeError(
                    f"{path.name}: token "
                    f"{max_token} exceeds "
                    f"vocab size."
                )

        total_tokens += len(tokens)

    if (
        total_tokens
        != metadata["total_tokens"]
    ):
        raise RuntimeError(
            f"Total token mismatch: "
            f"{total_tokens:,} vs "
            f"{metadata['total_tokens']:,}"
        )

    return {
        "valid": True,
        "partition":
            metadata["partition"],
        "total_tokens":
            total_tokens,
        "num_shards":
            metadata["num_shards"],
    }