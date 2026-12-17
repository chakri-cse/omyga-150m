from __future__ import annotations

import argparse
import ast
import math
import os
import tempfile
from pathlib import Path

import torch
from datasets import Dataset

# Keep dynamically loaded custom modules out of the source/export directory.
os.environ.setdefault(
    "HF_MODULES_CACHE",
    str(Path(tempfile.gettempdir()) / "omyga_hf_modules"),
)

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke-test an exported Omyga Transformers directory."
    )
    parser.add_argument("export_dir", type=Path)
    parser.add_argument(
        "--skip-sft",
        action="store_true",
        help="Run AutoModel tests without the optional TRL smoke test.",
    )
    parser.add_argument(
        "--sft-output-dir",
        type=Path,
        default=Path("omyga_sft_test"),
        help="TRL smoke-test output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_dir = args.export_dir.resolve()
    if not (export_dir / "config.json").is_file():
        raise FileNotFoundError(export_dir / "config.json")

    # Hub remote-code loading cannot resolve imports from the source project.
    # Dependencies between exported implementation files must be relative.
    for filename in (
        "configuration_omyga.py",
        "modeling_omyga.py",
        "model.py",
        "attention.py",
        "layers.py",
        "rope.py",
    ):
        source_path = export_dir / filename
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        forbidden = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                root = (node.module or "").split(".", 1)[0]
                if root in {"configs", "src"}:
                    forbidden.append(node.module)
            elif isinstance(node, ast.Import):
                forbidden.extend(
                    alias.name
                    for alias in node.names
                    if alias.name.split(".", 1)[0] in {"configs", "src"}
                )
        assert not forbidden, (
            f"{filename} contains nonportable project imports: {forbidden}"
        )

    config = AutoConfig.from_pretrained(
        export_dir,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        export_dir,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        export_dir,
        trust_remote_code=True,
    )
    assert config.model_type == "omyga"
    assert tokenizer.eos_token_id == 50_256
    assert tokenizer.pad_token_id == tokenizer.eos_token_id
    assert tokenizer.chat_template is None

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model.to(device)
    batch = tokenizer(
        ["Omyga is", "A small language model"],
        padding=True,
        return_tensors="pt",
    ).to(device)
    outputs = model(
        **batch,
        labels=batch["input_ids"].clone(),
    )
    expected_shape = (
        batch["input_ids"].shape[0],
        batch["input_ids"].shape[1],
        config.vocab_size,
    )
    assert tuple(outputs.logits.shape) == expected_shape
    assert outputs.loss is not None and torch.isfinite(outputs.loss)
    single = tokenizer("Omyga is", return_tensors="pt").to(device)
    with torch.inference_mode():
        single_logits = model(**single).logits
    real_length = int(batch["attention_mask"][0].sum())
    assert torch.allclose(
        outputs.logits[0, :real_length].detach(),
        single_logits[0, :real_length],
        atol=2e-5,
        rtol=2e-5,
    ), "Padding changed logits at real token positions."
    outputs.loss.backward()
    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    print("PASS: AutoConfig, AutoTokenizer, AutoModel, forward/loss/backward")

    model.zero_grad(set_to_none=True)
    model.eval()
    prompt = tokenizer("The capital of France is", return_tensors="pt").to(
        device
    )
    with torch.inference_mode():
        generated = model.generate(
            **prompt,
            max_new_tokens=3,
            do_sample=False,
        )
    assert generated.shape[1] > prompt["input_ids"].shape[1]
    assert generated.shape[1] <= prompt["input_ids"].shape[1] + 3
    print("PASS: generate", tokenizer.decode(generated[0]))

    if args.skip_sft:
        print("SKIP: SFTTrainer (--skip-sft)")
        return

    from trl import SFTConfig, SFTTrainer

    train_dataset = Dataset.from_dict(
        {
            "text": [
                "Question: What is 2 + 2?\nAnswer: 4",
                "Question: Capital of France?\nAnswer: Paris",
                "Question: Opposite of hot?\nAnswer: Cold",
            ]
        }
    )
    sft_args = SFTConfig(
        output_dir=str(args.sft_output_dir.resolve()),
        max_steps=2,
        per_device_train_batch_size=1,
        max_length=128,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        gradient_checkpointing=False,
        use_cpu=device.type == "cpu",
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    result = trainer.train()
    assert trainer.state.global_step == 2
    assert math.isfinite(result.training_loss)
    print("PASS: SFTTrainer completed two optimizer steps")


if __name__ == "__main__":
    main()
