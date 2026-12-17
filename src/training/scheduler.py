import math
from configs.train_config import TrainConfig

def get_learning_rate(
    step: int,
    config: TrainConfig,
) -> float:
    """
    Linear warmup followed by cosine decay.
    """

    # Linear warmup
    if step < config.warmup_steps:
        return config.peak_lr * (
            (step + 1) / config.warmup_steps
        )

    # Finished training
    if step >= config.max_steps:
        return config.min_lr

    decay_steps = (
        config.max_steps
        - config.warmup_steps
    )

    progress = (
        (step - config.warmup_steps)
        / decay_steps
    )

    cosine = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return (
        config.min_lr
        + cosine
        * (config.peak_lr - config.min_lr)
    )


def set_learning_rate(
    optimizer,
    lr: float,
) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr