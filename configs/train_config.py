from dataclasses import dataclass
from configs.data_config import TOTAL_TOKEN_BUDGET
from configs.model_config import MODEL_CONFIG


@dataclass(frozen=True)
class TrainConfig:
    # Reproducibility
    seed: int = 42

    # Batch
    micro_batch_size: int = 4
    grad_accum_steps: int = 32

    # Optimizer
    peak_lr: float = 6e-4
    min_lr: float = 6e-5

    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8

    weight_decay: float = 0.1
    grad_clip: float = 1.0

    # LR schedule
    warmup_steps: int = 200

    # Precision
    dtype: str = "bfloat16"

    # Logging/checkpoints
    log_interval: int = 10
    eval_interval: int = 250
    checkpoint_interval: int = 500

    @property
    def tokens_per_micro_batch(self) -> int:
        return (
            self.micro_batch_size
            * MODEL_CONFIG.max_seq_len
        )

    @property
    def global_batch_tokens(self) -> int:
        return (
            self.tokens_per_micro_batch
            * self.grad_accum_steps
        )

    @property
    def available_prediction_tokens(self) -> int:
        """
        Number of prediction targets obtainable from the
        3B-token stream using 4096-token training windows.
        """
        return (
            (TOTAL_TOKEN_BUDGET - 1)
            // MODEL_CONFIG.max_seq_len
            * MODEL_CONFIG.max_seq_len
        )

    @property
    def max_steps(self) -> int:
        """
        Only full optimizer steps.
        """
        return (
            self.available_prediction_tokens
            // self.global_batch_tokens
        )

    @property
    def trained_tokens(self) -> int:
        return self.max_steps * self.global_batch_tokens

    @property
    def train_sequences(self) -> int:
        return (
            self.max_steps
            * self.grad_accum_steps
            * self.micro_batch_size
        )


TRAIN_CONFIG = TrainConfig()