from __future__ import annotations
from collections.abc import Iterator
from datasets import IterableDataset, load_dataset
from configs.data_config import DatasetSpec
from src.data.partition import Partition, belongs_to_partition

def load_stream(
    spec: DatasetSpec,
    *,
    shuffle: bool = False,
    seed: int = 42,
    shuffle_buffer_size: int = 10_000,
) -> IterableDataset:

    kwargs = {
        "path": spec.path,
        "split": spec.split,
        "streaming": True,
    }

    if spec.name is not None:
        kwargs["name"] = spec.name
    if spec.revision is not None:
        kwargs["revision"] = spec.revision

    dataset = load_dataset(**kwargs)

    if shuffle:
        dataset = dataset.shuffle(
            seed=seed,
            buffer_size=shuffle_buffer_size,
        )

    return dataset


def iter_texts(
    spec: DatasetSpec,
    *,
    partition: Partition,
    shuffle: bool = False,
    seed: int = 42,
    shuffle_buffer_size: int = 10_000,
) -> Iterator[str]:

    dataset = load_stream(
        spec,
        shuffle=shuffle,
        seed=seed,
        shuffle_buffer_size=shuffle_buffer_size,
    )

    for example in dataset:
        if spec.text_field not in example:
            raise KeyError(
                f"{spec.key!r} missing text field "
                f"{spec.text_field!r}."
            )

        text = example[spec.text_field]

        if not isinstance(text, str):
            continue

        if not text.strip():
            continue

        if not belongs_to_partition(
            text,
            partition,
        ):
            continue

        # Preserve original text exactly.
        yield text