# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING, List, Sequence, cast

import numpy as np
import torch
from transformers import PreTrainedTokenizer
from torch.utils.data import Dataset, Sampler

from .episode_encoding import EncodedBCEpisode
from .single_episode import (
    BCDemoDataset,
    CombinedBCDemoDataset,
    apply_saved_validation_split,
)


if TYPE_CHECKING:
    from transformers.image_processing_utils import BaseImageProcessor
    from ttte2enav.train.config import DataArguments


def batch_sequence_ids_by_length(
    sequence_ids: Sequence[int],
    lengths: Sequence[int],
    *,
    sort_buffer_size: int,
    global_batch_size: int,
    rng: np.random.Generator,
) -> List[int]:
    """Group sequences by estimated compute cost to reduce GPU idle time.

    A larger sort buffer groups sequences more tightly by length. Sorting the
    full sequence list gives the tightest grouping, but separates short and long
    sequences more strongly across batches. Smaller buffers allow more length
    variation within a batch. Shuffle the order of global batches to avoid a
    short-to-long curriculum while preserving each batch's contents.

    1. Take `sort_buffer_size` consecutive sequence IDs at a time. Sort them by
       estimated compute cost and split them into batches of `global_batch_size`
       sequences across all GPUs and gradient accumulation steps.
    2. Shuffle the sequence IDs within each global batch.
    3. After processing all sort buffers, shuffle the full list of global
       batches and concatenate their sequence IDs in that order.

    The caller supplies the RNG and pads the input to a whole number of batches.
    Repeated IDs from padding are preserved.
    """

    sequence_ids = [int(sequence_id) for sequence_id in sequence_ids]
    lengths = np.asarray(lengths)
    if sort_buffer_size <= 0 or global_batch_size <= 0:
        raise ValueError("sort buffer size and global batch size must be positive")
    if sort_buffer_size % global_batch_size:
        raise ValueError("bc_sort_buffer_size must be a multiple of the global batch size")
    if len(sequence_ids) % global_batch_size:
        raise ValueError("number of sequence IDs must be divisible by the global batch size")

    batches: List[List[int]] = []
    for start in range(0, len(sequence_ids), sort_buffer_size):
        window = sequence_ids[start : start + sort_buffer_size]
        window.sort(key=lambda sequence_id: int(lengths[sequence_id]))
        for batch_start in range(0, len(window), global_batch_size):
            batch = window[batch_start : batch_start + global_batch_size]
            permutation = rng.permutation(len(batch))
            batches.append([batch[int(position)] for position in permutation])
    batch_permutation = rng.permutation(len(batches))
    return [
        sequence_id
        for position in batch_permutation
        for sequence_id in batches[int(position)]
    ]


@dataclass
class BCEpisodeSequence:
    """Keep episodes on CPU during batch transfer. The model stages one episode at a time."""

    episodes: tuple[EncodedBCEpisode, ...]

    def pin_memory(self) -> "BCEpisodeSequence":
        return BCEpisodeSequence(tuple(cast(EncodedBCEpisode, {
            key: value.pin_memory() if torch.is_tensor(value) else value
            for key, value in episode.items()
        }) for episode in self.episodes))


class MultiEpisodeSequenceDataset(Dataset):
    """Fetch the segments in a sampler group or a saved validation group."""

    def __init__(self, dataset, episodes_per_sequence=4, seed=42, *, fixed_sequences=None):
        if isinstance(episodes_per_sequence, bool) or int(episodes_per_sequence) != episodes_per_sequence or episodes_per_sequence < 1:
            raise ValueError("bc_data_episodes_per_sequence must be a positive integer")
        self.dataset = dataset
        self.episodes_per_sequence, self.seed = int(episodes_per_sequence), int(seed)
        self.segment_turn_counts = np.asarray(dataset.segment_turn_counts)
        scene_keys = dataset.segment_scene_keys
        if len(scene_keys) != len(dataset) or self.segment_turn_counts.shape != (len(dataset),):
            raise ValueError("multi-episode metadata must align with segments")
        grouped = {}
        for index, key in enumerate(scene_keys):
            grouped.setdefault(key, []).append(index)
        self.scene_segments = tuple(
            np.asarray(grouped[key], dtype=np.int64) for key in sorted(grouped)
        )
        self.sequence_count = sum(math.ceil(len(indices) / self.episodes_per_sequence) for indices in self.scene_segments)
        if not self.sequence_count:
            raise ValueError("multi-episode dataset must be non-empty")
        self.fixed_sequences = tuple(tuple(group) for group in fixed_sequences) if fixed_sequences is not None else None
        if self.fixed_sequences is not None:
            if sorted(i for group in self.fixed_sequences for i in group) != list(range(len(dataset))):
                raise ValueError("fixed sequences must cover every segment exactly once")
            if any(not 1 <= len(group) <= self.episodes_per_sequence or len({scene_keys[i] for i in group}) != 1
                   for group in self.fixed_sequences):
                raise ValueError("fixed sequences must contain same-scene episodes")
            self.sequence_count = len(self.fixed_sequences)

    def __len__(self):
        return self.sequence_count

    def __getitem__(self, index):
        # Training indices contain the complete ordered segment list. Workers
        # therefore never need mutable epoch state, including after resume.
        if not isinstance(index, tuple):
            if self.fixed_sequences is None:
                raise TypeError("training samples require a group of segment indices from MultiEpisodeSequenceSampler")
            index = self.fixed_sequences[index]
        return {"episodes": tuple(self.dataset[segment] for segment in index)}


class MultiEpisodeSequenceCollator:
    def __call__(self, instances):
        if len(instances) != 1:
            raise ValueError("BC requires one sequence per device microbatch")
        episodes = instances[0]["episodes"]
        if any(bool(episode["labels"][:, 0].ne(-100).any()) for episode in episodes):
            raise ValueError("episode initial tokens must be unsupervised")
        return {
            "ttt_episodes": BCEpisodeSequence(episodes),
            # Small metadata may move to GPU. Ignored episode-leading labels
            # make concatenated causal-token counting equal the per-episode sum.
            "labels": torch.cat([episode["labels"] for episode in episodes], dim=1),
        }


class MultiEpisodeSequenceSampler(Sampler):
    """Choose same-scene training groups and their order for one epoch."""

    def __init__(
        self, dataset, *, global_batch_size, buffer_size=0,
    ):
        self.dataset = dataset
        self.epoch = 0
        self.global_batch_size = int(global_batch_size)
        self.buffer_size = int(buffer_size)
        if self.global_batch_size < 1:
            raise ValueError("global sequence batch size must be positive")
        self.padded_size = math.ceil(len(dataset) / self.global_batch_size) * self.global_batch_size
        if self.buffer_size < 0:
            raise ValueError("bc_sort_buffer_size must be non-negative")
        if self.buffer_size and self.buffer_size % self.global_batch_size:
            raise ValueError("bucket buffer must be divisible by global sequence batch size")

    def _build_epoch_sequences(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.dataset.seed, self.epoch]))
        sequences = []
        for indices in self.dataset.scene_segments:
            shuffled = rng.permutation(indices)
            sequences.extend(
                tuple(int(index) for index in shuffled[start:start + self.dataset.episodes_per_sequence])
                for start in range(0, len(shuffled), self.dataset.episodes_per_sequence)
            )
        rng.shuffle(sequences)
        return sequences

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.padded_size

    def __iter__(self):
        sequences = self._build_epoch_sequences()
        sequence_ids = [index % len(sequences) for index in range(self.padded_size)]
        if self.buffer_size:
            # Weight each action by 7 for BC, plus 1 for adaptation in each nonfinal episode.
            costs = [
                8 * int(self.dataset.segment_turn_counts[list(sequence)].sum())
                - int(self.dataset.segment_turn_counts[sequence[-1]])
                for sequence in sequences
            ]
            sequence_ids = batch_sequence_ids_by_length(
                sequence_ids, costs, sort_buffer_size=self.buffer_size,
                global_batch_size=self.global_batch_size,
                rng=np.random.default_rng(np.random.SeedSequence([self.dataset.seed, self.epoch, 1])),
            )
        return iter(sequences[sequence_id] for sequence_id in sequence_ids)


def build_bc_data_module(
    tokenizer: PreTrainedTokenizer, image_processor: "BaseImageProcessor", data_args: "DataArguments",
) -> dict:
    """Split demonstration segments, then expose same-scene groups as TTT training samples."""
    source_names = [source["name"] for source in data_args.bc_datasets]
    roots = [source["root"] for source in data_args.bc_datasets]
    if not roots or not all(roots) or not all(source_names):
        raise ValueError("BC datasets need a source name and root")
    roots = [Path(root).resolve() for root in roots]
    if len(set(roots)) != len(roots) or len(set(source_names)) != len(source_names):
        raise ValueError("BC dataset names and roots must be distinct")

    datasets = [
        BCDemoDataset(tokenizer, image_processor, root, max_segment_turns=data_args.bc_data_max_segment_turns)
        for root in roots
    ]
    dataset = CombinedBCDemoDataset(datasets) if len(datasets) > 1 else datasets[0]
    episodes_per_sequence = data_args.bc_data_episodes_per_sequence
    train_view, validation_view, validation_groups = apply_saved_validation_split(
        dataset, data_args.bc_data_split_manifest, source_names=source_names, episodes_per_sequence=episodes_per_sequence,
    )
    seed = data_args.data_seed
    train_sequences = MultiEpisodeSequenceDataset(train_view, episodes_per_sequence, seed)
    validation_sequences = MultiEpisodeSequenceDataset(
        validation_view, episodes_per_sequence, seed, fixed_sequences=validation_groups,
    )
    return dict(
        train_dataset=train_sequences,
        eval_dataset=validation_sequences,
        data_collator=MultiEpisodeSequenceCollator(),
    )
