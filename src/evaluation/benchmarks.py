from __future__ import annotations
import re
from collections.abc import Callable
import torch
from datasets import load_dataset
from tqdm.auto import tqdm

from src.evaluation.completion import (
    choose_completion,
)


def _ensure_leading_space(
    text: str,
) -> str:
    text = text.strip()

    if not text:
        return " "

    return " " + text


# ============================================================
# Generic multiple-choice evaluator
# ============================================================

def _evaluate_examples(
    *,
    name: str,
    examples,
    parse_example: Callable,
    model,
    tokenizer,
    limit: int | None,
    device: str,
) -> dict:
    raw_correct = 0
    normalized_correct = 0
    total = 0

    if limit is not None:
        examples = examples.select(
            range(
                min(
                    limit,
                    len(examples),
                )
            )
        )

    for example in tqdm(
        examples,
        desc=name,
    ):
        (
            prompt,
            choices,
            answer,
        ) = parse_example(
            example
        )

        result = choose_completion(
            model,
            tokenizer,
            prompt,
            choices,
            device=device,
        )

        raw_correct += int(
            result[
                "raw_prediction"
            ]
            == answer
        )

        normalized_correct += int(
            result[
                "normalized_prediction"
            ]
            == answer
        )

        total += 1

    return {
        "benchmark":
            name,

        "total":
            total,

        "raw_correct":
            raw_correct,

        "acc":
            (
                raw_correct / total
                if total
                else 0.0
            ),

        "normalized_correct":
            normalized_correct,

        "acc_norm":
            (
                normalized_correct / total
                if total
                else 0.0
            ),
    }


# ============================================================
# HellaSwag
# ============================================================

def _parse_hellaswag(
    example: dict,
):
    prompt = example[
        "ctx"
    ].strip()

    choices = [
        _ensure_leading_space(
            ending
        )
        for ending in example[
            "endings"
        ]
    ]

    answer = int(
        example["label"]
    )

    return (
        prompt,
        choices,
        answer,
    )


def evaluate_hellaswag(
    model,
    tokenizer,
    *,
    limit: int | None = None,
    device: str = "cuda",
) -> dict:
    dataset = load_dataset(
        "Rowan/hellaswag",
        split="validation",
    )

    return _evaluate_examples(
        name="HellaSwag",
        examples=dataset,
        parse_example=
            _parse_hellaswag,
        model=model,
        tokenizer=tokenizer,
        limit=limit,
        device=device,
    )


# ============================================================
# PIQA
# ============================================================

def _parse_piqa(
    example: dict,
):
    prompt = (
        "Question: "
        + example[
            "goal"
        ].strip()
        + "\nAnswer:"
    )

    choices = [
        _ensure_leading_space(
            example["sol1"]
        ),
        _ensure_leading_space(
            example["sol2"]
        ),
    ]

    answer = int(
        example["label"]
    )

    return (
        prompt,
        choices,
        answer,
    )


def evaluate_piqa(
    model,
    tokenizer,
    *,
    limit: int | None = None,
    device: str = "cuda",
) -> dict:
    dataset = load_dataset(
        "baber/piqa",
        split="validation",
    )

    return _evaluate_examples(
        name="PIQA",
        examples=dataset,
        parse_example=_parse_piqa,
        model=model,
        tokenizer=tokenizer,
        limit=limit,
        device=device,
    )


# ============================================================
# ARC-Easy
# ============================================================

def _parse_arc_easy(
    example: dict,
):
    prompt = (
        example[
            "question"
        ].strip()
        + "\nAnswer:"
    )

    choice_texts = (
        example[
            "choices"
        ]["text"]
    )

    choice_labels = (
        example[
            "choices"
        ]["label"]
    )

    choices = [
        _ensure_leading_space(
            text
        )
        for text in choice_texts
    ]

    answer_key = str(
        example[
            "answerKey"
        ]
    )

    try:
        answer = (
            choice_labels.index(
                answer_key
            )
        )
    except ValueError as exc:
        raise RuntimeError(
            f"ARC answer key "
            f"{answer_key!r} "
            "not found in "
            f"{choice_labels!r}"
        ) from exc

    return (
        prompt,
        choices,
        answer,
    )


def evaluate_arc_easy(
    model,
    tokenizer,
    *,
    limit: int | None = None,
    device: str = "cuda",
) -> dict:
    dataset = load_dataset(
        "allenai/ai2_arc",
        "ARC-Easy",
        split="test",
    )

    return _evaluate_examples(
        name="ARC-Easy",
        examples=dataset,
        parse_example=
            _parse_arc_easy,
        model=model,
        tokenizer=tokenizer,
        limit=limit,
        device=device,
    )


# ============================================================
# WinoGrande
# ============================================================

def _parse_winogrande(
    example: dict,
):
    sentence = example[
        "sentence"
    ]

    if "_" not in sentence:
        raise RuntimeError(
            "WinoGrande sentence "
            "does not contain '_'."
        )

    prefix, suffix = sentence.split(
        "_",
        maxsplit=1,
    )

    prompt = prefix.rstrip()

    choices = [
        _ensure_leading_space(
            example[
                "option1"
            ]
            + suffix
        ),
        _ensure_leading_space(
            example[
                "option2"
            ]
            + suffix
        ),
    ]

    answer = (
        int(
            example["answer"]
        )
        - 1
    )

    return (
        prompt,
        choices,
        answer,
    )


def evaluate_winogrande(
    model,
    tokenizer,
    *,
    limit: int | None = None,
    device: str = "cuda",
) -> dict:
    dataset = load_dataset(
        "allenai/winogrande",
        "winogrande_xl",
        split="validation",
    )

    return _evaluate_examples(
        name="WinoGrande",
        examples=dataset,
        parse_example=
            _parse_winogrande,
        model=model,
        tokenizer=tokenizer,
        limit=limit,
        device=device,
    )


# ============================================================
# Arithmetic diagnostic
# ============================================================

@torch.inference_mode()
def evaluate_arithmetic(
    model,
    tokenizer,
    *,
    max_value: int = 20,
    device: str = "cuda",
) -> dict:
    """
    Simple greedy arithmetic diagnostic.

    This is not a standard benchmark.
    """

    tests = []

    for a in range(
        max_value + 1
    ):
        for b in range(
            max_value + 1
        ):
            tests.append(
                (
                    f"{a} + {b} =",
                    a + b,
                )
            )

            if a >= b:
                tests.append(
                    (
                        f"{a} - {b} =",
                        a - b,
                    )
                )

    correct = 0

    for prompt, answer in tqdm(
        tests,
        desc="Arithmetic",
    ):
        prompt_ids = (
            tokenizer.encode(
                prompt,
                add_special_tokens=False,
            )
        )

        tokens = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=device,
        )

        generated = []

        for _ in range(4):
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                logits, _ = model(
                    input_ids=tokens,
                )

            next_token = (
                logits[
                    :, -1, :
                ]
                .argmax(
                    dim=-1,
                    keepdim=True,
                )
            )

            generated.append(
                next_token.item()
            )

            tokens = torch.cat(
                (
                    tokens,
                    next_token,
                ),
                dim=1,
            )

        text = tokenizer.decode(
            generated,
            clean_up_tokenization_spaces=False,
        )

        match = re.search(
            r"-?\d+",
            text,
        )

        prediction = (
            int(
                match.group()
            )
            if match
            else None
        )

        correct += int(
            prediction == answer
        )

    total = len(tests)

    return {
        "benchmark":
            "Arithmetic",

        "correct":
            correct,

        "total":
            total,

        "accuracy":
            correct / total,
    }


# ============================================================
# Combined runner
# ============================================================

def evaluate_benchmarks(
    model,
    tokenizer,
    *,
    limit: int | None = None,
    device: str = "cuda",
    include_arithmetic: bool = True,
) -> list[dict]:
    """
    limit=None:
        evaluate complete benchmark splits.

    limit=N:
        evaluate only first N examples.
    """

    results = [
        evaluate_hellaswag(
            model,
            tokenizer,
            limit=limit,
            device=device,
        ),

        evaluate_piqa(
            model,
            tokenizer,
            limit=limit,
            device=device,
        ),

        evaluate_arc_easy(
            model,
            tokenizer,
            limit=limit,
            device=device,
        ),

        evaluate_winogrande(
            model,
            tokenizer,
            limit=limit,
            device=device,
        ),
    ]

    if include_arithmetic:
        results.append(
            evaluate_arithmetic(
                model,
                tokenizer,
                device=device,
            )
        )

    return results