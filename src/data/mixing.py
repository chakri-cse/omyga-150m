from __future__ import annotations
from collections.abc import Iterator
from dataclasses import dataclass
from transformers import GPT2TokenizerFast
from configs.data_config import DatasetSpec
from src.data.partition import Partition
from src.data.token_stream import iter_budgeted_documents

@dataclass(frozen=True)
class TokenChunk:
    source: str
    token_ids: list[int]


@dataclass
class _SourceState:
    spec: DatasetSpec
    iterator: Iterator[list[int]]
    budget: int
    consumed_tokens: int = 0


def _least_complete_source(
    states: list[_SourceState],
) -> _SourceState:

    best = states[0]

    for candidate in states[1:]:
        candidate_score = (
            candidate.consumed_tokens
            * best.budget
        )

        best_score = (
            best.consumed_tokens
            * candidate.budget
        )

        if candidate_score < best_score:
            best = candidate

    return best


def mix_tokenized_sources(
    specs: tuple[DatasetSpec, ...],
    tokenizer: GPT2TokenizerFast,
    *,
    partition: Partition,
    shuffle: bool,
    seed: int = 42,
    shuffle_buffer_size: int = 10_000,
) -> Iterator[TokenChunk]:

    states: list[_SourceState] = []

    for index, spec in enumerate(specs):
        if partition == "train":
            budget = spec.token_budget
        else:
            budget = spec.validation_token_budget

        iterator = iter_budgeted_documents(
            spec,
            tokenizer,
            partition=partition,
            token_budget=budget,
            shuffle=shuffle,
            seed=seed + index,
            shuffle_buffer_size=shuffle_buffer_size,
        )

        states.append(
            _SourceState(
                spec=spec,
                iterator=iterator,
                budget=budget,
            )
        )

    while states:
        state = _least_complete_source(states)

        try:
            token_ids = next(state.iterator)
        except StopIteration as exc:
            raise RuntimeError(
                f"{state.spec.key}/{partition} stopped at "
                f"{state.consumed_tokens:,}; "
                f"expected {state.budget:,}."
            ) from exc

        state.consumed_tokens += len(token_ids)

        if state.consumed_tokens > state.budget:
            raise RuntimeError(
                f"{state.spec.key} exceeded its budget."
            )

        yield TokenChunk(
            source=state.spec.key,
            token_ids=token_ids,
        )

        if state.consumed_tokens == state.budget:
            states.remove(state)