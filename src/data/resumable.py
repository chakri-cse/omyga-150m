from __future__ import annotations
from dataclasses import dataclass
from transformers import GPT2TokenizerFast
from configs.data_config import DatasetSpec
from src.data.datasets import load_stream
from src.data.mixing import TokenChunk
from src.data.partition import Partition, belongs_to_partition
from src.tokenizer import encode_text


class ResumableBudgetedSource:
    """
    Stateful token source backed by a Hugging Face IterableDataset.

    The HF dataset state is checkpointed so preprocessing can
    continue close to where it stopped instead of starting over.
    """

    def __init__(
        self,
        spec: DatasetSpec,
        tokenizer: GPT2TokenizerFast,
        *,
        partition: Partition,
    ):
        self.spec = spec
        self.tokenizer = tokenizer
        self.partition = partition

        self.budget = (
            spec.token_budget
            if partition == "train"
            else spec.validation_token_budget
        )

        self.consumed_tokens = 0

        # IMPORTANT:
        # Do not shuffle remote streaming data here.
        self.dataset = load_stream(
            spec,
            shuffle=False,
        )

        self.iterator = iter(self.dataset)

    @property
    def finished(self) -> bool:
        return self.consumed_tokens >= self.budget

    def next_tokens(self) -> list[int]:
        if self.finished:
            raise StopIteration

        remaining = (
            self.budget
            - self.consumed_tokens
        )

        while True:
            try:
                example = next(self.iterator)
            except StopIteration as exc:
                raise RuntimeError(
                    f"{self.spec.key}/{self.partition} "
                    f"exhausted with "
                    f"{remaining:,} tokens remaining."
                ) from exc

            if self.spec.text_field not in example:
                raise KeyError(
                    f"{self.spec.key} missing "
                    f"{self.spec.text_field!r}."
                )

            text = example[
                self.spec.text_field
            ]

            if not isinstance(text, str):
                continue

            if not text.strip():
                continue

            if not belongs_to_partition(
                text,
                self.partition,
            ):
                continue

            token_ids = encode_text(
                self.tokenizer,
                text,
            )

            if not token_ids:
                continue

            eos = self.tokenizer.eos_token_id

            required = len(token_ids) + 1

            if required <= remaining:
                output = token_ids + [eos]
            elif remaining == 1:
                output = [eos]
            else:
                output = (
                    token_ids[
                        : remaining - 1
                    ]
                    + [eos]
                )

            self.consumed_tokens += len(
                output
            )

            return output

    def state_dict(self) -> dict:
        return {
            "key": self.spec.key,
            "partition": self.partition,
            "budget": self.budget,
            "consumed_tokens":
                self.consumed_tokens,
            "revision":
                self.spec.revision,
            "dataset_state":
                self.dataset.state_dict(),
        }

    def load_state_dict(
        self,
        state: dict,
    ) -> None:
        if state["key"] != self.spec.key:
            raise RuntimeError(
                "Source key mismatch."
            )

        if (
            state["partition"]
            != self.partition
        ):
            raise RuntimeError(
                "Partition mismatch."
            )

        if state["budget"] != self.budget:
            raise RuntimeError(
                "Token budget mismatch."
            )

        if (
            state["revision"]
            != self.spec.revision
        ):
            raise RuntimeError(
                "Dataset revision changed."
            )

        self.dataset.load_state_dict(
            state["dataset_state"]
        )

        self.consumed_tokens = state[
            "consumed_tokens"
        ]

        self.iterator = iter(
            self.dataset
        )


@dataclass
class ResumableSourceMixer:
    specs: tuple[DatasetSpec, ...]
    tokenizer: GPT2TokenizerFast
    partition: Partition

    def __post_init__(self):
        self.sources = {
            spec.key:
                ResumableBudgetedSource(
                    spec,
                    self.tokenizer,
                    partition=self.partition,
                )
            for spec in self.specs
        }

    def _active_sources(self):
        return [
            source
            for source
            in self.sources.values()
            if not source.finished
        ]

    def _least_complete_source(self):
        active = self._active_sources()

        if not active:
            raise StopIteration

        best = active[0]

        for candidate in active[1:]:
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

    def next_chunk(self) -> TokenChunk:
        source = (
            self._least_complete_source()
        )

        token_ids = source.next_tokens()

        return TokenChunk(
            source=source.spec.key,
            token_ids=token_ids,
        )

    @property
    def finished(self) -> bool:
        return all(
            source.finished
            for source
            in self.sources.values()
        )

    def state_dict(self) -> dict:
        return {
            key: source.state_dict()
            for key, source
            in self.sources.items()
        }

    def load_state_dict(
        self,
        state: dict,
    ) -> None:
        for key, source_state in state.items():
            self.sources[
                key
            ].load_state_dict(
                source_state
            )