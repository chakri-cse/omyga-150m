from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import GPT2TokenizerFast

from src.model.configuration_omyga import OmygaConfig
from src.model.model import LLM
from src.model.modeling_omyga import OmygaForCausalLM
from src.tokenizer import _validate_tokenizer, load_tokenizer


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _checked_load(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
    *,
    description: str,
) -> None:
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"{description} state-dict mismatch. "
            f"Missing keys: {incompatible.missing_keys or 'none'}; "
            f"unexpected keys: {incompatible.unexpected_keys or 'none'}."
        )


def _make_hf_config(model_config, tokenizer) -> OmygaConfig:
    return OmygaConfig(
        **asdict(model_config),
        # Omyga used GPT-2 EOS as the document separator. Pretraining had no
        # padding; reusing EOS for padding adds no token, while attention_mask
        # still distinguishes padding in Trainer/TRL batches.
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )


def _load_export_tokenizer(
    export_dir: Path,
    tokenizer_path: str | Path | None,
):
    candidates = []
    if tokenizer_path is not None:
        candidates.append(Path(tokenizer_path))
    # Support both the old nested export and a previously generated new
    # root-level Transformers export without requiring another download.
    candidates.extend((export_dir, export_dir / "tokenizer"))
    for candidate in candidates:
        if (candidate / "tokenizer.json").is_file():
            tokenizer = GPT2TokenizerFast.from_pretrained(
                candidate,
                local_files_only=True,
                add_prefix_space=False,
            )
            _validate_tokenizer(tokenizer)
            return tokenizer
    return load_tokenizer()


def export_base_model(
    *,
    checkpoint_path: str | Path,
    export_dir: str | Path,
    model_config,
    metrics_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Export a native Omyga checkpoint as a Transformers model repo."""

    checkpoint_path = Path(checkpoint_path)
    export_dir = Path(export_dir)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if export_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Export directory already exists: {export_dir}. "
            "Choose a new directory or pass overwrite=True explicitly."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    native_state = checkpoint.get("model")
    if not isinstance(native_state, dict):
        raise RuntimeError(
            "Checkpoint does not contain a 'model' state dictionary."
        )

    # Validate against the exact pretraining architecture first.
    native_model = LLM(model_config)
    _checked_load(
        native_model,
        native_state,
        description="Native checkpoint",
    )

    tokenizer = _load_export_tokenizer(
        export_dir,
        tokenizer_path,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = model_config.max_seq_len

    hf_config = _make_hf_config(model_config, tokenizer)
    hf_model = OmygaForCausalLM(hf_config)

    # The adapter owns the unchanged native model under ``model``. Prefixing
    # is the only conversion; every trained tensor must load exactly once.
    converted_state = {
        f"model.{key}": value
        for key, value in native_state.items()
    }
    _checked_load(
        hf_model,
        converted_state,
        description="Transformers conversion",
    )
    expected_keys = set(hf_model.state_dict())
    converted_keys = set(converted_state)
    if converted_keys != expected_keys:
        raise RuntimeError(
            "Converted state keys do not exactly match the Transformers "
            f"model. Missing: {sorted(expected_keys - converted_keys)}; "
            f"unexpected: {sorted(converted_keys - expected_keys)}."
        )
    hf_model.eval()

    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=False)

    OmygaConfig.register_for_auto_class("AutoConfig")
    OmygaForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    hf_model.save_pretrained(
        export_dir,
        safe_serialization=True,
    )
    tokenizer.save_pretrained(export_dir)

    # Retain the old architecture file for existing project utilities.
    (export_dir / "model_config.json").write_text(
        json.dumps(asdict(model_config), indent=2) + "\n",
        encoding="utf-8",
    )

    training_summary = {
        "parameters": sum(
            parameter.numel()
            for parameter in native_model.parameters()
        ),
        "completed_steps": checkpoint.get("completed_steps"),
        "best_val_loss": checkpoint.get("best_val_loss"),
        "last_val_loss": checkpoint.get("last_val_loss"),
        "trained_tokens": 2_999_975_936,
        "tokenizer": "GPT-2 byte-level BPE",
        "vocab_size": model_config.vocab_size,
        "context_length": model_config.max_seq_len,
    }
    (export_dir / "training_summary.json").write_text(
        json.dumps(training_summary, indent=2) + "\n",
        encoding="utf-8",
    )

    if metrics_path is not None:
        metrics_path = Path(metrics_path)
        if metrics_path.exists():
            shutil.copy2(metrics_path, export_dir / "metrics.jsonl")

    last_val_loss = training_summary["last_val_loss"]
    loss_text = (
        f"{last_val_loss:.4f}"
        if last_val_loss is not None
        else "not recorded"
    )
    readme = f"""---
library_name: transformers
tags:
- causal-lm
- pretrained
- from-scratch
- 150m
language:
- en
---

# Omyga-150M Base

Decoder-only language model trained from scratch.

## Architecture

- Parameters: {training_summary["parameters"]:,}
- Layers: {model_config.n_layers}
- Hidden size: {model_config.d_model}
- Attention heads: {model_config.n_heads}
- KV heads: {model_config.n_kv_heads}
- Context length: {model_config.max_seq_len}
- FFN size: {model_config.d_ff}
- Activation: SwiGLU
- Normalization: RMSNorm
- Position encoding: RoPE
- QK normalization: {model_config.qk_norm}
- Tokenizer: GPT-2 byte-level BPE
- Vocabulary: {model_config.vocab_size:,}

## Pretraining

Approximately 3B tokens from FineWeb-Edu, DCLM Baseline 1.0,
FineMath 4+, English Wikipedia, and OpenWebMath.

Peak learning rate: 6e-4. Final validation loss: {loss_text}.

## Loading

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "ChakradharS/Omyga-150m-base",
    trust_remote_code=True,
)
model = AutoModelForCausalLM.from_pretrained(
    "ChakradharS/Omyga-150m-base",
    trust_remote_code=True,
)
```

This repository contains custom Transformers code. Review it and pin a
specific Hub revision when loading in production. Omyga currently performs
generation without a KV cache, so generation is correct but slower than a
cached implementation.

This is a pretrained base language model, not an instruction-tuned
assistant. It can generate incorrect or fabricated information.
"""
    (export_dir / "README.md").write_text(readme, encoding="utf-8")

    weights_paths = sorted(export_dir.glob("*.safetensors"))
    manifest = {
        path.name: {
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in weights_paths
    }
    (export_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    del checkpoint, native_state, native_model, converted_state
    return export_dir


def upload_base_model(
    *,
    export_dir: str | Path,
    repo_id: str,
    private: bool = True,
):
    api = HfApi()
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    return api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload pretrained 150M base model",
    )
