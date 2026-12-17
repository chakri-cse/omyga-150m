from __future__ import annotations
from collections.abc import Sequence
from transformers import GPT2TokenizerFast

GPT2_TOKENIZER_NAME = "openai-community/gpt2"
EXPECTED_VOCAB_SIZE = 50_257
EXPECTED_EOS_TOKEN_ID = 50_256

def load_tokenizer() -> GPT2TokenizerFast:
    tokenizer = GPT2TokenizerFast.from_pretrained(
        GPT2_TOKENIZER_NAME,
        add_prefix_space=False,
    )
    # We handle document boundaries ourselves.
    tokenizer.model_max_length = int(1e30)
    _validate_tokenizer(tokenizer)
    return tokenizer

def _validate_tokenizer(tokenizer: GPT2TokenizerFast) -> None:
    if len(tokenizer) != EXPECTED_VOCAB_SIZE:
        raise RuntimeError(
            f"Unexpected GPT-2 vocabulary size: {len(tokenizer)} "
            f"(expected {EXPECTED_VOCAB_SIZE})"
        )

    if tokenizer.eos_token_id != EXPECTED_EOS_TOKEN_ID:
        raise RuntimeError(
            f"Unexpected EOS token id: {tokenizer.eos_token_id} "
            f"(expected {EXPECTED_EOS_TOKEN_ID})"
        )

    if tokenizer.eos_token != "<|endoftext|>":
        raise RuntimeError(
            f"Unexpected EOS token: {tokenizer.eos_token!r}"
        )

def encode_text(
    tokenizer: GPT2TokenizerFast,
    text: str,
) -> list[int]:
    """
    Encode raw text without padding, truncation, BOS, or EOS.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")

    if not text:
        return []

    return tokenizer.encode(
        text,
        add_special_tokens=False,
    )

def encode_document(
    tokenizer: GPT2TokenizerFast,
    text: str,
) -> list[int]:
    """
    Encode one document and append exactly one EOS document separator.
    """
    token_ids = encode_text(tokenizer, text)
    token_ids.append(tokenizer.eos_token_id)

    return token_ids

def decode_tokens(
    tokenizer: GPT2TokenizerFast,
    token_ids: Sequence[int],
) -> str:
    return tokenizer.decode(
        list(token_ids),
        clean_up_tokenization_spaces=False,
    )