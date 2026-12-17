import torch
import torch.nn as nn
from configs.train_config import TrainConfig

def build_optimizer(
    model: nn.Module,
    config: TrainConfig,
) -> torch.optim.AdamW:
    """
    AdamW with weight decay on matrix parameters only.

    Decay:
        Linear weights
        Embedding weights

    No decay:
        RMSNorm weights
        Other 1D parameters
    """

    decay_params = []
    no_decay_params = []

    for param in model.parameters():
        if not param.requires_grad:
            continue

        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {
            "params": decay_params,
            "weight_decay": config.weight_decay,
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0,
        },
    ]

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.peak_lr,
        betas=(config.beta1, config.beta2),
        eps=config.adam_eps,
        fused=True,
    )

    return optimizer