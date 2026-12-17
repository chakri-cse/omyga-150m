from __future__ import annotations

from pathlib import Path

import torch

from configs.model_config import ModelConfig
from src.model.model import LLM


def load_trained_model(
    checkpoint_path: str | Path,
    model_config: ModelConfig,
    *,
    device: str = "cuda",
) -> LLM:
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    print(f"Loading checkpoint: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model" not in checkpoint:
        raise RuntimeError(
            "Checkpoint does not contain model weights."
        )

    model = LLM(model_config)

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    completed_steps = checkpoint.get(
        "completed_steps"
    )

    if completed_steps is not None:
        print(
            f"Checkpoint step: "
            f"{completed_steps:,}"
        )

    del checkpoint

    return model