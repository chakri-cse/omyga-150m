from __future__ import annotations
import json
import pickle
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Literal
from huggingface_hub import HfApi
from configs.data_config import DATASETS, DatasetSpec
from src.data.resumable import ResumableSourceMixer
from src.data.sharding import write_resumable_shards
from src.tokenizer import (
    EXPECTED_EOS_TOKEN_ID,
    EXPECTED_VOCAB_SIZE,
    GPT2_TOKENIZER_NAME,
    load_tokenizer,
)


PrepareMode = Literal["smoke", "full"]
Partition = Literal["train", "validation", "all"]


# ---------------------------------------------------------------------
# Corpus sizes
# ---------------------------------------------------------------------

FULL_TRAIN_TOKENS = 3_000_000_000
FULL_VALIDATION_TOKENS = 3_000_000

# smoke:
# train      = 300,000
# validation = 30,000
SMOKE_TRAIN_DIVISOR = 10_000
SMOKE_VALIDATION_DIVISOR = 100


# ---------------------------------------------------------------------
# Shard sizes
# ---------------------------------------------------------------------

FULL_SHARD_TOKENS = 50_000_000
SMOKE_SHARD_TOKENS = 100_000


# ---------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------

def _write_json_atomic(
    path: Path,
    data: dict,
) -> None:
    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temp_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            data,
            f,
            indent=2,
            sort_keys=True,
        )
        f.write("\n")

    temp_path.replace(path)


def _read_json(
    path: Path,
) -> dict:
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


# ---------------------------------------------------------------------
# Dataset revision pinning
# ---------------------------------------------------------------------

def _revision_manifest_path(
    output_root: Path,
) -> Path:
    return (
        output_root
        / "dataset_revisions.json"
    )


def _pin_dataset_revisions(
    output_root: Path,
    *,
    refresh: bool = False,
) -> tuple[DatasetSpec, ...]:
    """
    Resolve Hugging Face datasets to immutable commit SHAs.

    Once written, the revisions are reused on resume so a long
    preprocessing run cannot silently switch dataset versions.
    """

    manifest_path = (
        _revision_manifest_path(
            output_root
        )
    )

    # ---------------------------------------------------------
    # Reuse already-pinned revisions
    # ---------------------------------------------------------

    if (
        manifest_path.exists()
        and not refresh
    ):
        manifest = _read_json(
            manifest_path
        )

        pinned_specs = []

        print(
            "Using pinned dataset "
            "revisions:\n"
        )

        for spec in DATASETS:
            try:
                record = (
                    manifest["datasets"][
                        spec.key
                    ]
                )
            except KeyError as exc:
                raise RuntimeError(
                    "Dataset revision manifest "
                    "is incomplete."
                ) from exc

            if (
                record["repo"]
                != spec.path
            ):
                raise RuntimeError(
                    f"Dataset repo mismatch "
                    f"for {spec.key}."
                )

            if (
                record.get("config")
                != spec.name
            ):
                raise RuntimeError(
                    f"Dataset config mismatch "
                    f"for {spec.key}."
                )

            revision = record[
                "revision"
            ]

            pinned_specs.append(
                replace(
                    spec,
                    revision=revision,
                )
            )

            print(
                f"{spec.key:15s} "
                f"{revision}"
            )

        return tuple(
            pinned_specs
        )

    # ---------------------------------------------------------
    # Resolve current Hub revisions
    # ---------------------------------------------------------

    api = HfApi()

    pinned_specs = []
    records = {}

    print(
        "Resolving dataset "
        "revisions:\n"
    )

    for spec in DATASETS:
        info = api.dataset_info(
            repo_id=spec.path,
        )

        revision = info.sha

        if not revision:
            raise RuntimeError(
                f"Could not resolve "
                f"revision for "
                f"{spec.path}"
            )

        pinned_specs.append(
            replace(
                spec,
                revision=revision,
            )
        )

        records[spec.key] = {
            "repo": spec.path,
            "config": spec.name,
            "revision": revision,
        }

        print(
            f"{spec.key:15s} "
            f"{revision}"
        )

    manifest = {
        "format_version": 1,
        "datasets": records,
    }

    _write_json_atomic(
        manifest_path,
        manifest,
    )

    return tuple(
        pinned_specs
    )


# ---------------------------------------------------------------------
# Smoke/full budgets
# ---------------------------------------------------------------------

def _build_specs(
    specs: tuple[DatasetSpec, ...],
    mode: PrepareMode,
) -> tuple[DatasetSpec, ...]:

    if mode == "full":
        return specs

    if mode != "smoke":
        raise ValueError(
            f"Unknown mode: {mode}"
        )

    scaled = []

    for spec in specs:
        scaled.append(
            replace(
                spec,

                token_budget=max(
                    1,
                    spec.token_budget
                    // SMOKE_TRAIN_DIVISOR,
                ),

                validation_token_budget=max(
                    1,
                    spec.validation_token_budget
                    // SMOKE_VALIDATION_DIVISOR,
                ),
            )
        )

    return tuple(scaled)


# ---------------------------------------------------------------------
# Budget helpers
# ---------------------------------------------------------------------

def _expected_source_counts(
    specs: tuple[DatasetSpec, ...],
    partition: str,
) -> dict[str, int]:

    if partition == "train":
        return {
            spec.key:
                spec.token_budget
            for spec in specs
        }

    if partition == "validation":
        return {
            spec.key:
                spec.validation_token_budget
            for spec in specs
        }

    raise ValueError(
        f"Invalid partition: "
        f"{partition}"
    )


def _total_tokens(
    specs: tuple[DatasetSpec, ...],
    partition: str,
) -> int:
    return sum(
        _expected_source_counts(
            specs,
            partition,
        ).values()
    )


# ---------------------------------------------------------------------
# Resume helpers
# ---------------------------------------------------------------------

def _checkpoint_path(
    output_root: Path,
    partition: str,
) -> Path:
    return (
        output_root
        / partition
        / "preprocess_checkpoint.pkl"
    )


def _completed_metadata_path(
    output_root: Path,
    partition: str,
) -> Path:
    return (
        output_root
        / partition
        / "metadata.json"
    )


def _checkpoint_written_tokens(
    checkpoint_path: Path,
) -> int:
    if not checkpoint_path.exists():
        return 0

    with open(
        checkpoint_path,
        "rb",
    ) as f:
        checkpoint = pickle.load(f)

    return int(
        checkpoint[
            "total_written"
        ]
    )


def _remaining_tokens(
    output_root: Path,
    specs: tuple[DatasetSpec, ...],
    partitions: tuple[str, ...],
) -> int:
    """
    Calculate how many tokens still need to be written.

    Completed partitions contribute zero.
    Resumable partitions contribute only their remainder.
    """

    remaining = 0

    for partition in partitions:
        total = _total_tokens(
            specs,
            partition,
        )

        metadata_path = (
            _completed_metadata_path(
                output_root,
                partition,
            )
        )

        checkpoint_path = (
            _checkpoint_path(
                output_root,
                partition,
            )
        )

        if (
            metadata_path.exists()
            and not checkpoint_path.exists()
        ):
            metadata = _read_json(
                metadata_path
            )

            if (
                metadata.get(
                    "total_tokens"
                )
                == total
            ):
                continue

        written = (
            _checkpoint_written_tokens(
                checkpoint_path
            )
        )

        if written > total:
            raise RuntimeError(
                f"{partition}: checkpoint "
                f"contains more tokens than "
                f"the configured budget."
            )

        remaining += (
            total - written
        )

    return remaining


# ---------------------------------------------------------------------
# Disk-space check
# ---------------------------------------------------------------------

def _check_disk_space(
    output_root: Path,
    remaining_tokens: int,
) -> None:

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    free_bytes = shutil.disk_usage(
        output_root
    ).free

    payload_bytes = (
        remaining_tokens * 2
    )

    safety_margin = max(
        100_000_000,
        int(
            payload_bytes * 0.10
        ),
    )

    required = (
        payload_bytes
        + safety_margin
    )

    print(
        "\nRemaining binary payload: "
        f"{payload_bytes / 1e9:.3f} GB"
    )

    print(
        "Available disk:           "
        f"{free_bytes / 1e9:.3f} GB"
    )

    if free_bytes < required:
        raise RuntimeError(
            "Insufficient disk space. "
            "Approximately "
            f"{required / 1e9:.2f} GB "
            "free is required."
        )


# ---------------------------------------------------------------------
# Existing partition handling
# ---------------------------------------------------------------------

def _load_completed_partition(
    partition_dir: Path,
    *,
    expected_tokens: int,
    expected_counts: dict[str, int],
) -> dict | None:

    metadata_path = (
        partition_dir
        / "metadata.json"
    )

    checkpoint_path = (
        partition_dir
        / "preprocess_checkpoint.pkl"
    )

    if not metadata_path.exists():
        return None

    # A checkpoint plus final metadata is inconsistent.
    if checkpoint_path.exists():
        raise RuntimeError(
            f"{partition_dir}: both "
            "metadata.json and a preprocessing "
            "checkpoint exist. Use "
            "overwrite=True to rebuild."
        )

    metadata = _read_json(
        metadata_path
    )

    if (
        metadata.get("total_tokens")
        != expected_tokens
    ):
        raise RuntimeError(
            f"{partition_dir}: existing "
            "metadata has a different token "
            "budget. Use overwrite=True."
        )

    if (
        metadata.get(
            "source_tokens"
        )
        != expected_counts
    ):
        raise RuntimeError(
            f"{partition_dir}: existing "
            "source counts differ from the "
            "current configuration."
        )

    return metadata


# ---------------------------------------------------------------------
# Partition preparation
# ---------------------------------------------------------------------

def _prepare_partition(
    *,
    specs: tuple[DatasetSpec, ...],
    tokenizer,
    output_root: Path,
    partition: str,
    mode: PrepareMode,
    shard_tokens: int,
    overwrite: bool,
) -> dict:

    partition_dir = (
        output_root
        / partition
    )

    expected_counts = (
        _expected_source_counts(
            specs,
            partition,
        )
    )

    total_tokens = (
        _total_tokens(
            specs,
            partition,
        )
    )

    # ---------------------------------------------------------
    # Explicit rebuild
    # ---------------------------------------------------------

    if (
        overwrite
        and partition_dir.exists()
    ):
        print(
            f"\nRemoving existing "
            f"{partition} data..."
        )

        shutil.rmtree(
            partition_dir
        )

    partition_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------
    # Already fully prepared?
    # ---------------------------------------------------------

    completed = (
        _load_completed_partition(
            partition_dir,
            expected_tokens=
                total_tokens,
            expected_counts=
                expected_counts,
        )
    )

    if completed is not None:
        print(
            f"\n{partition} is already "
            f"complete: "
            f"{total_tokens:,} tokens"
        )

        return completed

    # ---------------------------------------------------------
    # Detect broken/incomplete directories
    # ---------------------------------------------------------

    checkpoint_path = (
        partition_dir
        / "preprocess_checkpoint.pkl"
    )

    existing_bins = list(
        partition_dir.glob(
            f"{partition}_*.bin"
        )
    )

    if (
        existing_bins
        and not checkpoint_path.exists()
    ):
        raise RuntimeError(
            f"{partition_dir} contains "
            "binary shards but no final "
            "metadata or resume checkpoint.\n"
            "Use overwrite=True to rebuild "
            "this partition."
        )

    # ---------------------------------------------------------
    # Start/resume
    # ---------------------------------------------------------

    if checkpoint_path.exists():
        written = (
            _checkpoint_written_tokens(
                checkpoint_path
            )
        )

        print(
            f"\nResuming {partition}"
        )

        print(
            f"Already written: "
            f"{written:,} / "
            f"{total_tokens:,}"
        )

    else:
        print(
            f"\nPreparing {partition}"
        )

        print(
            f"Target tokens: "
            f"{total_tokens:,}"
        )

    # No remote streaming shuffle.
    #
    # Exact local-window shuffling will happen
    # in the training data loader.
    mixer = ResumableSourceMixer(
        specs=specs,
        tokenizer=tokenizer,
        partition=partition,
    )

    metadata = (
        write_resumable_shards(
            mixer,
            partition_dir,
            total_tokens=
                total_tokens,
            shard_token_capacity=
                shard_tokens,
            prefix=partition,
            resume=True,
        )
    )

    # ---------------------------------------------------------
    # Verify logical counts
    # ---------------------------------------------------------

    actual_counts = metadata[
        "source_tokens"
    ]

    if (
        actual_counts
        != expected_counts
    ):
        raise RuntimeError(
            f"{partition} source "
            "counts mismatch.\n"
            f"Expected: "
            f"{expected_counts}\n"
            f"Actual:   "
            f"{actual_counts}"
        )

    if (
        metadata[
            "total_tokens"
        ]
        != total_tokens
    ):
        raise RuntimeError(
            f"{partition}: "
            f"expected "
            f"{total_tokens:,} tokens, "
            f"got "
            f"{metadata['total_tokens']:,}."
        )

    # ---------------------------------------------------------
    # Add corpus metadata
    # ---------------------------------------------------------

    metadata.update(
        {
            "partition":
                partition,

            "mode":
                mode,

            # Remote preprocessing is deliberately
            # deterministic.
            "shuffle":
                False,

            "tokenizer":
                GPT2_TOKENIZER_NAME,

            "vocab_size":
                EXPECTED_VOCAB_SIZE,

            "eos_token_id":
                EXPECTED_EOS_TOKEN_ID,

            "datasets": {
                spec.key: {
                    "repo":
                        spec.path,
                    "config":
                        spec.name,
                    "revision":
                        spec.revision,
                }
                for spec in specs
            },
        }
    )

    _write_json_atomic(
        partition_dir
        / "metadata.json",
        metadata,
    )

    print(
        f"{partition} complete: "
        f"{metadata['total_tokens']:,} "
        f"tokens in "
        f"{metadata['num_shards']} "
        f"shard(s)"
    )

    return metadata


# ---------------------------------------------------------------------
# Root metadata
# ---------------------------------------------------------------------

def _collect_partition_summaries(
    output_root: Path,
) -> dict:

    summaries = {}

    for partition in (
        "train",
        "validation",
    ):
        path = (
            output_root
            / partition
            / "metadata.json"
        )

        if not path.exists():
            continue

        metadata = _read_json(
            path
        )

        summaries[
            partition
        ] = {
            "total_tokens":
                metadata[
                    "total_tokens"
                ],
            "num_shards":
                metadata[
                    "num_shards"
                ],
        }

    return summaries


# ---------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------

def prepare_dataset(
    *,
    output_dir: str | Path,
    mode: PrepareMode = "smoke",
    partition: Partition = "all",
    shard_tokens: int | None = None,
    overwrite: bool = False,
    refresh_revisions: bool = False,
) -> dict:
    """
    Prepare local uint16 training/validation shards.

    SMOKE
    -----
    train:
        300,000 tokens

    validation:
        30,000 tokens


    FULL
    ----
    train:
        3,000,000,000 tokens

    validation:
        3,000,000 tokens


    Resume behavior
    ---------------
    If preprocessing stops after a completed shard,
    call prepare_dataset() again with the same arguments.

    Do NOT set overwrite=True when resuming.
    """

    if mode not in (
        "smoke",
        "full",
    ):
        raise ValueError(
            "mode must be "
            "'smoke' or 'full'."
        )

    if partition not in (
        "train",
        "validation",
        "all",
    ):
        raise ValueError(
            "partition must be "
            "'train', 'validation', "
            "or 'all'."
        )

    output_root = Path(
        output_dir
    )

    # ---------------------------------------------------------
    # Protect against mixing smoke/full corpora
    # ---------------------------------------------------------

    root_metadata_path = (
        output_root
        / "metadata.json"
    )

    if root_metadata_path.exists():
        old_root = _read_json(
            root_metadata_path
        )

        old_mode = old_root.get(
            "mode"
        )

        if (
            old_mode is not None
            and old_mode != mode
        ):
            if not overwrite:
                raise RuntimeError(
                    f"{output_root} already "
                    f"contains mode={old_mode!r}, "
                    f"but mode={mode!r} was "
                    "requested.\nUse a different "
                    "output directory or "
                    "overwrite=True."
                )

            shutil.rmtree(
                output_root
            )

    # ---------------------------------------------------------
    # Changing revisions requires a clean rebuild
    # ---------------------------------------------------------

    if (
        refresh_revisions
        and output_root.exists()
    ):
        has_corpus_data = any(
            (
                output_root
                / name
            ).exists()
            for name in (
                "train",
                "validation",
            )
        )

        if has_corpus_data:
            if not overwrite:
                raise RuntimeError(
                    "refresh_revisions=True "
                    "cannot be used with existing "
                    "corpus shards unless "
                    "overwrite=True."
                )

            shutil.rmtree(
                output_root
            )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Preparation mode: {mode}"
    )

    # ---------------------------------------------------------
    # Pin/reuse exact dataset commits
    # ---------------------------------------------------------

    pinned_specs = (
        _pin_dataset_revisions(
            output_root,
            refresh=
                refresh_revisions,
        )
    )

    # ---------------------------------------------------------
    # Apply smoke budgets when requested
    # ---------------------------------------------------------

    specs = _build_specs(
        pinned_specs,
        mode,
    )

    # ---------------------------------------------------------
    # Shard size
    # ---------------------------------------------------------

    if shard_tokens is None:
        shard_tokens = (
            SMOKE_SHARD_TOKENS
            if mode == "smoke"
            else FULL_SHARD_TOKENS
        )

    if shard_tokens <= 0:
        raise ValueError(
            "shard_tokens must be "
            "positive."
        )

    # ---------------------------------------------------------
    # Requested partitions
    # ---------------------------------------------------------

    if partition == "all":
        # Validation first:
        # it is small and catches problems early.
        requested_partitions = (
            "validation",
            "train",
        )
    else:
        requested_partitions = (
            partition,
        )

    # ---------------------------------------------------------
    # Check only disk still required on resume
    # ---------------------------------------------------------

    remaining_tokens = (
        _remaining_tokens(
            output_root,
            specs,
            requested_partitions,
        )
    )

    _check_disk_space(
        output_root,
        remaining_tokens,
    )

    tokenizer = load_tokenizer()

    results = {}

    # ---------------------------------------------------------
    # Prepare / resume partitions
    # ---------------------------------------------------------

    for name in requested_partitions:
        results[name] = (
            _prepare_partition(
                specs=specs,
                tokenizer=tokenizer,
                output_root=
                    output_root,
                partition=name,
                mode=mode,
                shard_tokens=
                    shard_tokens,
                overwrite=
                    overwrite,
            )
        )

    # ---------------------------------------------------------
    # Root metadata
    # ---------------------------------------------------------

    summaries = (
        _collect_partition_summaries(
            output_root
        )
    )

    root_metadata = {
        "format_version": 2,

        "mode":
            mode,

        "dtype":
            "uint16",

        "byte_order":
            "little",

        "tokenizer":
            GPT2_TOKENIZER_NAME,

        "vocab_size":
            EXPECTED_VOCAB_SIZE,

        "eos_token_id":
            EXPECTED_EOS_TOKEN_ID,

        "remote_stream_shuffle":
            False,

        "partitions":
            summaries,
    }

    _write_json_atomic(
        root_metadata_path,
        root_metadata,
    )

    print(
        "\nPreparation completed "
        "successfully."
    )

    return {
        "summary":
            root_metadata,

        "partitions":
            results,
    }