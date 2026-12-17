from __future__ import annotations
import json
from pathlib import Path
import matplotlib.pyplot as plt

def load_training_metrics(
    metrics_path: str | Path,
) -> tuple[list[dict], list[dict]]:
    """
    Load train and validation records from metrics.jsonl.
    """

    metrics_path = Path(metrics_path)

    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)

    train_records = []
    validation_records = []

    with open(
        metrics_path,
        "r",
        encoding="utf-8",
    ) as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            record = json.loads(line)

            if record["type"] == "train":
                train_records.append(record)

            elif record["type"] == "validation":
                validation_records.append(record)

    if not train_records:
        raise RuntimeError(
            "No training metrics found."
        )

    if not validation_records:
        raise RuntimeError(
            "No validation metrics found."
        )

    return (
        train_records,
        validation_records,
    )


def _moving_average(
    values: list[float],
    window: int,
) -> list[float]:
    if window <= 1:
        return values.copy()

    output = []

    running_sum = 0.0

    for i, value in enumerate(values):
        running_sum += value

        if i >= window:
            running_sum -= values[
                i - window
            ]

        count = min(
            i + 1,
            window,
        )

        output.append(
            running_sum / count
        )

    return output


def plot_loss_curves(
    metrics_path: str | Path,
    *,
    smoothing_window: int = 10,
):
    """
    Plot training and validation loss versus optimizer step.
    """

    (
        train_records,
        validation_records,
    ) = load_training_metrics(
        metrics_path
    )

    train_steps = [
        record["step"]
        for record in train_records
    ]

    train_losses = [
        record["loss"]
        for record in train_records
    ]

    smoothed_train_losses = (
        _moving_average(
            train_losses,
            smoothing_window,
        )
    )

    val_steps = [
        record["step"]
        for record in validation_records
    ]

    val_losses = [
        record["loss"]
        for record in validation_records
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        train_steps,
        train_losses,
        alpha=0.25,
        label="Training loss",
    )

    ax.plot(
        train_steps,
        smoothed_train_losses,
        linewidth=2,
        label=(
            f"Training loss "
            f"(moving avg {smoothing_window})"
        ),
    )

    ax.plot(
        val_steps,
        val_losses,
        marker="o",
        linewidth=2,
        label="Validation loss",
    )

    ax.set_title(
        "150M LLM Pretraining Loss"
    )

    ax.set_xlabel(
        "Optimizer step"
    )

    ax.set_ylabel(
        "Cross-entropy loss"
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend()

    fig.tight_layout()

    return fig