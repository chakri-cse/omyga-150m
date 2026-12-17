from __future__ import annotations
import hashlib
from typing import Literal

Partition = Literal["train", "validation"]

# 1.00% of documents are eligible for validation.
VALIDATION_BUCKETS = 100
TOTAL_BUCKETS = 10_000

def _normalize_for_hash(text: str) -> str:
    """
    Normalize whitespace only for split assignment.

    The original text is still used for tokenization.
    """
    return " ".join(text.split())

def document_bucket(text: str) -> int:
    normalized = _normalize_for_hash(text)

    digest = hashlib.blake2b(
        normalized.encode("utf-8"),
        digest_size=8,
        person=b"llm-split",
    ).digest()

    value = int.from_bytes(
        digest,
        byteorder="big",
        signed=False,
    )

    return value % TOTAL_BUCKETS

def get_partition(text: str) -> Partition:
    if document_bucket(text) < VALIDATION_BUCKETS:
        return "validation"

    return "train"

def belongs_to_partition(
    text: str,
    partition: Partition,
) -> bool:
    return get_partition(text) == partition