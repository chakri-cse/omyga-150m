from __future__ import annotations
import json
import math
import time
from pathlib import Path
import torch
from torch.nn.utils import clip_grad_norm_
from configs.model_config import ModelConfig
from configs.train_config import TrainConfig
from src.data.local_dataset import (
    build_train_loader,
    build_validation_loader,
)
from src.model.model import LLM
from src.training.checkpoint import (
    load_checkpoint,
    save_checkpoint,
)
from src.training.optimizer import (
    build_optimizer,
)
from src.training.scheduler import (
    get_learning_rate,
    set_learning_rate,
)


def _append_jsonl(
    path: Path,
    record: dict,
) -> None:
    with open(
        path,
        "a",
        encoding="utf-8",
    ) as file:
        json.dump(
            record,
            file,
            sort_keys=True,
        )
        file.write("\n")


def _format_duration(
    seconds: float,
) -> str:
    if not math.isfinite(seconds):
        return "?"

    seconds = max(
        0,
        int(seconds),
    )

    hours, remainder = divmod(
        seconds,
        3600,
    )

    minutes, seconds = divmod(
        remainder,
        60,
    )

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:02d}"
    )


@torch.inference_mode()
def evaluate(
    model,
    val_loader,
    *,
    device: str,
) -> float:
    """
    Evaluate the complete held-out validation corpus.
    """

    model.eval()

    total_nll = 0.0
    total_prediction_tokens = 0

    for batch in val_loader:
        batch = batch.to(
            device,
            non_blocking=True,
        )

        input_ids = batch[:, :-1]
        labels = batch[:, 1:]

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            _, loss = model(
                input_ids=input_ids,
                labels=labels,
            )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite validation loss."
            )

        prediction_tokens = (
            labels.numel()
        )

        total_nll += (
            loss.item()
            * prediction_tokens
        )

        total_prediction_tokens += (
            prediction_tokens
        )

    model.train()

    if total_prediction_tokens == 0:
        raise RuntimeError(
            "Validation corpus produced "
            "zero prediction tokens."
        )

    return (
        total_nll
        / total_prediction_tokens
    )


def run_pretraining(
    *,
    data_root: str | Path,
    output_dir: str | Path,
    model_config: ModelConfig,
    train_config: TrainConfig,
    resume: bool = True,
    device: str = "cuda",
) -> dict:
    """
    Full single-GPU pretraining entry point.

    main.ipynb should call this function directly.
    """

    if device != "cuda":
        raise ValueError(
            "This training recipe expects CUDA."
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "GPU does not support BF16."
        )

    data_root = Path(data_root)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        output_dir
        / "latest.pt"
    )

    metrics_path = (
        output_dir
        / "metrics.jsonl"
    )

    # ---------------------------------------------------------
    # Seed before fresh model initialization.
    # Resume restores checkpoint RNG state later.
    # ---------------------------------------------------------

    torch.manual_seed(
        train_config.seed
    )

    torch.cuda.manual_seed_all(
        train_config.seed
    )

    # ---------------------------------------------------------
    # Model + optimizer
    # ---------------------------------------------------------

    model = LLM(
        model_config
    ).to(device)

    optimizer = build_optimizer(
        model,
        train_config,
    )

    completed_steps = 0
    best_val_loss = None
    last_val_loss = None
    checkpoint_info = None

    # ---------------------------------------------------------
    # Resume
    # ---------------------------------------------------------

    if (
        resume
        and checkpoint_path.exists()
    ):
        print(
            f"Loading checkpoint: "
            f"{checkpoint_path}"
        )

        checkpoint_info = (
            load_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                model_config=
                    model_config,
                train_config=
                    train_config,
            )
        )

        completed_steps = (
            checkpoint_info[
                "completed_steps"
            ]
        )

        best_val_loss = (
            checkpoint_info[
                "best_val_loss"
            ]
        )

        last_val_loss = (
            checkpoint_info[
                "last_val_loss"
            ]
        )

        print(
            f"Resuming from optimizer "
            f"step {completed_steps:,} "
            f"/ {train_config.max_steps:,}"
        )

    # ---------------------------------------------------------
    # Finished already?
    # ---------------------------------------------------------

    if (
        completed_steps
        >= train_config.max_steps
    ):
        print(
            "Training is already complete."
        )

        return {
            "completed_steps":
                completed_steps,

            "trained_tokens":
                train_config.trained_tokens,

            "best_val_loss":
                best_val_loss,

            "last_val_loss":
                last_val_loss,

            "checkpoint":
                str(checkpoint_path),
        }

    # ---------------------------------------------------------
    # Exact training-window resume position
    # ---------------------------------------------------------

    start_sample = (
        completed_steps
        * train_config.grad_accum_steps
        * train_config.micro_batch_size
    )

    train_dataset, train_loader = (
        build_train_loader(
            data_root / "train",
            seq_len=
                model_config.max_seq_len,
            micro_batch_size=
                train_config.micro_batch_size,
            seed=
                train_config.seed,
            num_samples=
                train_config.train_sequences,
            start_sample=
                start_sample,
        )
    )

    val_dataset, val_loader = (
        build_validation_loader(
            data_root / "validation",
            seq_len=
                model_config.max_seq_len,
            micro_batch_size=
                train_config.micro_batch_size,
        )
    )

    # ---------------------------------------------------------
    # Verify resumed checkpoint belongs to this corpus.
    # ---------------------------------------------------------

    if checkpoint_info is not None:
        if (
            checkpoint_info[
                "train_total_tokens"
            ]
            != train_dataset.total_tokens
        ):
            raise RuntimeError(
                "Training corpus token count "
                "differs from checkpoint."
            )

        if (
            checkpoint_info[
                "validation_total_tokens"
            ]
            != val_dataset.total_tokens
        ):
            raise RuntimeError(
                "Validation corpus token count "
                "differs from checkpoint."
            )

    print()
    print(
        f"Model parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    print(
        f"Train tokens:     "
        f"{train_dataset.total_tokens:,}"
    )

    print(
        f"Validation tokens:"
        f" {val_dataset.total_tokens:,}"
    )

    print(
        f"Global batch:     "
        f"{train_config.global_batch_tokens:,} tokens"
    )

    print(
        f"Optimizer steps:  "
        f"{train_config.max_steps:,}"
    )

    print(
        f"Starting step:    "
        f"{completed_steps:,}"
    )

    print()

    # ---------------------------------------------------------
    # Training
    # ---------------------------------------------------------

    model.train()

    train_iterator = iter(
        train_loader
    )

    torch.cuda.reset_peak_memory_stats()

    window_train_seconds = 0.0
    window_steps = 0

    last_eval_step = None

    for step_index in range(
        completed_steps,
        train_config.max_steps,
    ):
        step_start = (
            time.perf_counter()
        )

        # Zero-based scheduler step.
        lr = get_learning_rate(
            step_index,
            train_config,
        )

        set_learning_rate(
            optimizer,
            lr,
        )

        optimizer.zero_grad(
            set_to_none=True,
        )

        loss_sum = torch.zeros(
            (),
            dtype=torch.float32,
            device=device,
        )

        # -----------------------------------------------------
        # Gradient accumulation
        # -----------------------------------------------------

        for _ in range(
            train_config.grad_accum_steps
        ):
            try:
                batch = next(
                    train_iterator
                )
            except StopIteration as exc:
                raise RuntimeError(
                    "Training loader exhausted "
                    "before max_steps."
                ) from exc

            batch = batch.to(
                device,
                non_blocking=True,
            )

            input_ids = (
                batch[:, :-1]
            )

            labels = (
                batch[:, 1:]
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                _, loss = model(
                    input_ids=input_ids,
                    labels=labels,
                )

                if not torch.isfinite(
                    loss
                ):
                    raise RuntimeError(
                        "Non-finite training "
                        f"loss at step "
                        f"{step_index + 1}."
                    )

                scaled_loss = (
                    loss
                    / train_config.grad_accum_steps
                )

            scaled_loss.backward()

            loss_sum += (
                loss.detach().float()
            )

        # -----------------------------------------------------
        # Gradient clipping + optimizer
        # -----------------------------------------------------

        grad_norm = clip_grad_norm_(
            model.parameters(),
            train_config.grad_clip,
        )

        if not torch.isfinite(
            grad_norm
        ):
            raise RuntimeError(
                "Non-finite gradient norm at "
                f"step {step_index + 1}."
            )

        optimizer.step()

        torch.cuda.synchronize()

        step_seconds = (
            time.perf_counter()
            - step_start
        )

        window_train_seconds += (
            step_seconds
        )

        window_steps += 1

        completed_steps = (
            step_index + 1
        )

        avg_loss = (
            loss_sum.item()
            / train_config.grad_accum_steps
        )

        # -----------------------------------------------------
        # Logging
        # -----------------------------------------------------

        should_log = (
            completed_steps == 1
            or completed_steps
                % train_config.log_interval
                == 0
            or completed_steps
                == train_config.max_steps
        )

        if should_log:
            window_tokens = (
                window_steps
                * train_config.global_batch_tokens
            )

            tokens_per_second = (
                window_tokens
                / window_train_seconds
            )

            remaining_steps = (
                train_config.max_steps
                - completed_steps
            )

            eta_seconds = (
                remaining_steps
                * train_config.global_batch_tokens
                / tokens_per_second
            )

            tokens_seen = (
                completed_steps
                * train_config.global_batch_tokens
            )

            progress = (
                completed_steps
                / train_config.max_steps
            )

            peak_memory_gb = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )

            print(
                f"step "
                f"{completed_steps:>4d}"
                f"/{train_config.max_steps} | "
                f"{progress * 100:6.2f}% | "
                f"loss {avg_loss:.4f} | "
                f"lr {lr:.2e} | "
                f"grad "
                f"{grad_norm.item():.3f} | "
                f"{tokens_per_second:,.0f} tok/s | "
                f"tokens {tokens_seen / 1e9:.3f}B | "
                f"VRAM {peak_memory_gb:.2f} GB | "
                f"ETA "
                f"{_format_duration(eta_seconds)}"
            )

            _append_jsonl(
                metrics_path,
                {
                    "type": "train",
                    "step":
                        completed_steps,
                    "loss":
                        avg_loss,
                    "lr":
                        lr,
                    "grad_norm":
                        grad_norm.item(),
                    "tokens_seen":
                        tokens_seen,
                    "tokens_per_second":
                        tokens_per_second,
                    "peak_memory_gb":
                        peak_memory_gb,
                },
            )

            window_train_seconds = 0.0
            window_steps = 0

        # -----------------------------------------------------
        # Full validation
        # -----------------------------------------------------

        should_eval = (
            completed_steps
            % train_config.eval_interval
            == 0
        )

        if should_eval:
            print(
                f"\nEvaluating at step "
                f"{completed_steps:,}..."
            )

            val_start = (
                time.perf_counter()
            )

            val_loss = evaluate(
                model,
                val_loader,
                device=device,
            )

            val_seconds = (
                time.perf_counter()
                - val_start
            )

            last_val_loss = (
                val_loss
            )

            if (
                best_val_loss is None
                or val_loss
                    < best_val_loss
            ):
                best_val_loss = (
                    val_loss
                )

            last_eval_step = (
                completed_steps
            )

            print(
                f"validation loss: "
                f"{val_loss:.4f} | "
                f"best: "
                f"{best_val_loss:.4f} | "
                f"time: "
                f"{_format_duration(val_seconds)}"
                "\n"
            )

            _append_jsonl(
                metrics_path,
                {
                    "type":
                        "validation",
                    "step":
                        completed_steps,
                    "loss":
                        val_loss,
                    "best_loss":
                        best_val_loss,
                    "seconds":
                        val_seconds,
                },
            )

        # -----------------------------------------------------
        # Periodic resumable checkpoint
        # -----------------------------------------------------

        should_checkpoint = (
            completed_steps
            % train_config.checkpoint_interval
            == 0
        )

        if should_checkpoint:
            print(
                f"Saving checkpoint at "
                f"step {completed_steps:,}..."
            )

            save_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                model_config=
                    model_config,
                train_config=
                    train_config,
                completed_steps=
                    completed_steps,
                best_val_loss=
                    best_val_loss,
                last_val_loss=
                    last_val_loss,
                train_total_tokens=
                    train_dataset.total_tokens,
                validation_total_tokens=
                    val_dataset.total_tokens,
            )

    # ---------------------------------------------------------
    # Final validation if final step wasn't already evaluated.
    # ---------------------------------------------------------

    if (
        last_eval_step
        != completed_steps
    ):
        print(
            "\nRunning final validation..."
        )

        val_start = (
            time.perf_counter()
        )

        last_val_loss = evaluate(
            model,
            val_loader,
            device=device,
        )

        val_seconds = (
            time.perf_counter()
            - val_start
        )

        if (
            best_val_loss is None
            or last_val_loss
                < best_val_loss
        ):
            best_val_loss = (
                last_val_loss
            )

        print(
            f"final validation loss: "
            f"{last_val_loss:.4f}"
        )

        _append_jsonl(
            metrics_path,
            {
                "type":
                    "validation",
                "step":
                    completed_steps,
                "loss":
                    last_val_loss,
                "best_loss":
                    best_val_loss,
                "seconds":
                    val_seconds,
                "final":
                    True,
            },
        )

    # ---------------------------------------------------------
    # Final checkpoint
    # ---------------------------------------------------------

    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        model_config=
            model_config,
        train_config=
            train_config,
        completed_steps=
            completed_steps,
        best_val_loss=
            best_val_loss,
        last_val_loss=
            last_val_loss,
        train_total_tokens=
            train_dataset.total_tokens,
        validation_total_tokens=
            val_dataset.total_tokens,
    )

    print()
    print(
        "Training completed."
    )

    print(
        f"Tokens trained: "
        f"{train_config.trained_tokens:,}"
    )

    print(
        f"Best validation loss: "
        f"{best_val_loss:.4f}"
    )

    print(
        f"Checkpoint: "
        f"{checkpoint_path}"
    )

    return {
        "completed_steps":
            completed_steps,

        "trained_tokens":
            train_config.trained_tokens,

        "best_val_loss":
            best_val_loss,

        "last_val_loss":
            last_val_loss,

        "checkpoint":
            str(checkpoint_path),

        "metrics":
            str(metrics_path),
    }