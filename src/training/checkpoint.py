from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import torch


_TRAINING_CRITICAL_FIELDS = (
    "seed",
    "micro_batch_size",
    "grad_accum_steps",
    "peak_lr",
    "min_lr",
    "beta1",
    "beta2",
    "adam_eps",
    "weight_decay",
    "grad_clip",
    "warmup_steps",
    "dtype",
)


def _training_signature(config) -> dict:
    return {
        name: getattr(config, name)
        for name in _TRAINING_CRITICAL_FIELDS
    }


def save_checkpoint(
    path: str | Path,
    *,
    model,
    optimizer,
    model_config,
    train_config,
    completed_steps: int,
    best_val_loss: float | None,
    last_val_loss: float | None,
    train_total_tokens: int,
    validation_total_tokens: int,
) -> None:
    """
    Atomic training checkpoint.

    `completed_steps` means fully completed optimizer steps.
    """

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = path.with_name(
        path.name + ".tmp"
    )

    checkpoint = {
        "format_version": 1,

        "completed_steps":
            completed_steps,

        "best_val_loss":
            best_val_loss,

        "last_val_loss":
            last_val_loss,

        "model_config":
            asdict(model_config),

        "train_signature":
            _training_signature(
                train_config
            ),

        "max_steps":
            train_config.max_steps,

        "train_sequences":
            train_config.train_sequences,

        "train_total_tokens":
            train_total_tokens,

        "validation_total_tokens":
            validation_total_tokens,

        "model":
            model.state_dict(),

        "optimizer":
            optimizer.state_dict(),

        "cpu_rng_state":
            torch.get_rng_state(),

        "cuda_rng_states":
            (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
    }

    torch.save(
        checkpoint,
        temp_path,
    )

    os.replace(
        temp_path,
        path,
    )


def load_checkpoint(
    path: str | Path,
    *,
    model,
    optimizer,
    model_config,
    train_config,
) -> dict:
    path = Path(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if (
        checkpoint["model_config"]
        != asdict(model_config)
    ):
        raise RuntimeError(
            "Checkpoint model configuration "
            "does not match current MODEL_CONFIG."
        )

    if (
        checkpoint["train_signature"]
        != _training_signature(
            train_config
        )
    ):
        raise RuntimeError(
            "Checkpoint training configuration "
            "does not match the current training recipe."
        )

    if (
        checkpoint["max_steps"]
        != train_config.max_steps
    ):
        raise RuntimeError(
            "Checkpoint max_steps mismatch."
        )

    if (
        checkpoint["train_sequences"]
        != train_config.train_sequences
    ):
        raise RuntimeError(
            "Checkpoint train_sequences mismatch."
        )

    model.load_state_dict(
        checkpoint["model"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    torch.set_rng_state(
        checkpoint["cpu_rng_state"]
    )

    cuda_states = checkpoint[
        "cuda_rng_states"
    ]

    if (
        cuda_states is not None
        and torch.cuda.is_available()
    ):
        torch.cuda.set_rng_state_all(
            cuda_states
        )

    result = {
        "completed_steps":
            int(
                checkpoint[
                    "completed_steps"
                ]
            ),

        "best_val_loss":
            checkpoint[
                "best_val_loss"
            ],

        "last_val_loss":
            checkpoint[
                "last_val_loss"
            ],

        "train_total_tokens":
            checkpoint[
                "train_total_tokens"
            ],

        "validation_total_tokens":
            checkpoint[
                "validation_total_tokens"
            ],
    }

    del checkpoint

    return result