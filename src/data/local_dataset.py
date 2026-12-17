from __future__ import annotations
import bisect
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

class BinaryTokenDataset(Dataset):
    """
    Memory-mapped contiguous uint16 token corpus.

    One item contains seq_len + 1 tokens:

        input_ids = window[:-1]
        labels    = window[1:]
    """

    def __init__(
        self,
        partition_dir: str | Path,
        *,
        seq_len: int,
    ):
        self.partition_dir = Path(partition_dir)
        self.seq_len = seq_len
        self.window_size = seq_len + 1

        metadata_path = (
            self.partition_dir / "metadata.json"
        )

        with open(
            metadata_path,
            "r",
            encoding="utf-8",
        ) as f:
            self.metadata = json.load(f)

        if self.metadata["dtype"] != "uint16":
            raise RuntimeError(
                "Expected uint16 token data."
            )

        self.shards = self.metadata["shards"]

        self.total_tokens = int(
            self.metadata["total_tokens"]
        )

        # Global starting token of each shard.
        self.shard_starts: list[int] = []

        offset = 0

        for shard in self.shards:
            self.shard_starts.append(offset)
            offset += int(shard["tokens"])

        if offset != self.total_tokens:
            raise RuntimeError(
                f"Shard tokens sum to {offset:,}, "
                f"metadata says {self.total_tokens:,}."
            )

        # Lazy memory maps.
        # Each DataLoader worker gets its own cache.
        self._maps: dict[int, np.memmap] = {}

        # Windows advance by seq_len tokens:
        #
        # window 0: 0 ... 4096
        # window 1: 4096 ... 8192
        #
        # Therefore the boundary target is preserved.
        self.num_windows = (
            (self.total_tokens - 1)
            // self.seq_len
        )

    def __len__(self) -> int:
        return self.num_windows

    def _get_memmap(
        self,
        shard_index: int,
    ) -> np.memmap:
        if shard_index not in self._maps:
            shard = self.shards[shard_index]

            path = (
                self.partition_dir
                / shard["file"]
            )

            self._maps[shard_index] = np.memmap(
                path,
                dtype="<u2",
                mode="r",
            )

        return self._maps[shard_index]

    def _find_shard(
        self,
        global_token_index: int,
    ) -> int:
        index = (
            bisect.bisect_right(
                self.shard_starts,
                global_token_index,
            )
            - 1
        )

        if index < 0:
            raise IndexError(
                global_token_index
            )

        return index

    def _read_tokens(
        self,
        start: int,
        length: int,
    ) -> np.ndarray:
        end = start + length

        if start < 0 or end > self.total_tokens:
            raise IndexError(
                f"Token slice [{start}:{end}] "
                "is outside corpus."
            )

        shard_index = self._find_shard(start)

        shard_start = self.shard_starts[
            shard_index
        ]

        shard = self._get_memmap(
            shard_index
        )

        local_start = start - shard_start

        # -----------------------------------------------------
        # Fast path: window is entirely inside one shard.
        # -----------------------------------------------------

        if (
            local_start + length
            <= len(shard)
        ):
            # Convert uint16 -> int64 because nn.Embedding
            # expects integer indices.
            return np.asarray(
                shard[
                    local_start:
                    local_start + length
                ],
                dtype=np.int64,
            )

        # -----------------------------------------------------
        # Slow path: window crosses a shard boundary.
        # This is rare.
        # -----------------------------------------------------

        output = np.empty(
            length,
            dtype=np.int64,
        )

        output_offset = 0
        global_position = start

        while output_offset < length:
            current_shard_index = (
                self._find_shard(
                    global_position
                )
            )

            current_shard_start = (
                self.shard_starts[
                    current_shard_index
                ]
            )

            current_shard = (
                self._get_memmap(
                    current_shard_index
                )
            )

            local_position = (
                global_position
                - current_shard_start
            )

            available = (
                len(current_shard)
                - local_position
            )

            remaining = (
                length - output_offset
            )

            take = min(
                available,
                remaining,
            )

            output[
                output_offset:
                output_offset + take
            ] = current_shard[
                local_position:
                local_position + take
            ]

            output_offset += take
            global_position += take

        return output

    def __getitem__(
        self,
        index: int,
    ) -> torch.Tensor:
        if index < 0:
            index += self.num_windows

        if (
            index < 0
            or index >= self.num_windows
        ):
            raise IndexError(index)

        start = index * self.seq_len

        tokens = self._read_tokens(
            start,
            self.window_size,
        )

        return torch.from_numpy(tokens)

    def __getstate__(self):
        """
        Do not pickle active mmap handles into DataLoader
        worker processes.
        """
        state = self.__dict__.copy()
        state["_maps"] = {}

        return state


class DeterministicWindowSampler(Sampler[int]):
    """
    Deterministic random permutation of training windows.

    `start_sample` will later allow exact checkpoint resume.
    """

    def __init__(
        self,
        dataset_size: int,
        *,
        seed: int,
        num_samples: int | None = None,
        start_sample: int = 0,
    ):
        if dataset_size <= 0:
            raise ValueError(
                "dataset_size must be positive."
            )

        if num_samples is None:
            num_samples = dataset_size

        if (
            num_samples <= 0
            or num_samples > dataset_size
        ):
            raise ValueError(
                "Invalid num_samples."
            )

        if (
            start_sample < 0
            or start_sample > num_samples
        ):
            raise ValueError(
                "Invalid start_sample."
            )

        self.dataset_size = dataset_size
        self.seed = seed
        self.num_samples = num_samples
        self.start_sample = start_sample

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed)

        permutation = torch.randperm(
            self.dataset_size,
            generator=generator,
        )

        selected = permutation[
            self.start_sample:
            self.num_samples
        ]

        return iter(selected.tolist())

    def __len__(self) -> int:
        return (
            self.num_samples
            - self.start_sample
        )


def build_train_loader(
    partition_dir: str | Path,
    *,
    seq_len: int,
    micro_batch_size: int,
    seed: int,
    num_samples: int,
    start_sample: int = 0,
    num_workers: int = 4,
) -> tuple[BinaryTokenDataset, DataLoader]:

    dataset = BinaryTokenDataset(
        partition_dir,
        seq_len=seq_len,
    )

    sampler = DeterministicWindowSampler(
        len(dataset),
        seed=seed,
        num_samples=num_samples,
        start_sample=start_sample,
    )

    loader = DataLoader(
        dataset,
        batch_size=micro_batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(
            num_workers > 0
        ),
        prefetch_factor=(
            4 if num_workers > 0 else None
        ),
        drop_last=True,
    )

    return dataset, loader


def build_validation_loader(
    partition_dir: str | Path,
    *,
    seq_len: int,
    micro_batch_size: int,
    num_workers: int = 2,
) -> tuple[BinaryTokenDataset, DataLoader]:

    dataset = BinaryTokenDataset(
        partition_dir,
        seq_len=seq_len,
    )

    loader = DataLoader(
        dataset,
        batch_size=micro_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(
            num_workers > 0
        ),
        prefetch_factor=(
            4 if num_workers > 0 else None
        ),
        drop_last=False,
    )

    return dataset, loader