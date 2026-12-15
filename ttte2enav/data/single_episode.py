# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import os
from collections import OrderedDict
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Mapping, Sequence, Tuple, TYPE_CHECKING

import numpy as np
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

from .episode_encoding import OBJECTNAV_ACTION_TEXT, EncodedBCEpisode, EpisodeEncoder

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer
    from transformers.image_processing_utils import BaseImageProcessor


class FileDescriptorCache:
    """Per-process LRU cache for JSONL manifests and JPEG tar shards."""

    # Python 3.10 os.pread documentation guarantees positional reads
    # without changing the descriptor offset, which is required by workers:
    # https://docs.python.org/3.10/library/os.html#os.pread

    def __init__(self, max_open: int = 8):
        if max_open <= 0:
            raise ValueError("max_open must be positive")
        self.max_open = max_open
        self._pid = os.getpid()
        self._fds: OrderedDict[str, int] = OrderedDict()

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        self._pid = pid

    def __getstate__(self):
        return {"max_open": self.max_open}

    def __setstate__(self, state):
        self.__init__(max_open=state["max_open"])

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def get(self, path: Path) -> int:
        self._reset_after_fork()
        key = os.fspath(path)
        fd = self._fds.pop(key, None)
        if fd is None:
            fd = os.open(key, os.O_RDONLY)
        self._fds[key] = fd
        while len(self._fds) > self.max_open:
            _, old_fd = self._fds.popitem(last=False)
            os.close(old_fd)
        return fd

    def pread(self, path: Path, size: int, offset: int) -> bytes:
        if size < 0 or offset < 0:
            raise ValueError("pread size and offset must be non-negative")
        payload = os.pread(self.get(path), size, offset)
        if len(payload) != size:
            raise OSError(f"short read from {path}: expected {size} bytes at {offset}, got {len(payload)}")
        return payload

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


class BCDemoDataset(Dataset):
    """Non-overlapping demonstration segments backed by uncompressed tar byte ranges."""

    def __init__(
        self, tokenizer: PreTrainedTokenizer, image_processor: BaseImageProcessor, root: str | Path,
        *, max_segment_turns: int,
    ) -> None:
        self.root = Path(root).resolve()
        self.max_segment_turns = int(max_segment_turns)
        if self.max_segment_turns < 1:
            raise ValueError("bc_data_max_segment_turns must be positive")
        self.fd_cache = FileDescriptorCache()
        self._shard_paths: Dict[str, Path] = {}
        self._shard_sizes: Dict[Path, int] = {}
        self.manifest_path = self.root / "train.jsonl"
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"missing BC demonstration manifest: {self.manifest_path}")

        (
            self._manifest_offsets,
            self._manifest_lengths,
            self._trajectory_turn_counts,
        ) = self._index_trajectory_manifest()
        if not self._trajectory_turn_counts:
            raise ValueError(f"BC demonstration manifest is empty: {self.manifest_path}")
        self._build_segments()
        self.encoder = EpisodeEncoder(tokenizer, image_processor)

    def _resolve_shard_path(self, relative: Any) -> Path:
        if not isinstance(relative, str):
            raise ValueError("shard must be a string")
        cached = self._shard_paths.get(relative)
        if cached is not None:
            return cached
        logical = PurePosixPath(relative)
        if logical.is_absolute() or ".." in logical.parts or not logical.parts or logical.parts[0] != "shards":
            raise ValueError(f"invalid BC shard path: {relative!r}")
        path = (self.root / Path(*logical.parts)).resolve()
        try:
            path.relative_to(self.root / "shards")
        except ValueError as exc:
            raise ValueError(f"BC shard escapes the shard root: {relative!r}") from exc
        if not path.is_file():
            raise FileNotFoundError(f"missing BC tar shard: {path}")
        self._shard_paths[relative] = path
        self._shard_sizes[path] = path.stat().st_size
        return path

    def _validate_trajectory_record(self, record: Mapping[str, Any], line_number: int | None = None) -> None:
        where = f" at line {line_number}" if line_number is not None else ""
        if not isinstance(record.get("episode_id"), str) or not record["episode_id"]:
            raise ValueError(f"invalid episode_id{where}")
        if not isinstance(record.get("object_category"), str) or not record["object_category"].strip():
            raise ValueError(f"invalid object_category{where}")
        actions = record.get("actions")
        frames = record.get("frames")
        if not isinstance(actions, list) or not actions:
            raise ValueError(f"missing trajectory actions{where}")
        if any(type(action) is not int or action not in OBJECTNAV_ACTION_TEXT for action in actions):
            raise ValueError(f"invalid Habitat action ID{where}")
        if actions[-1] != 0 or actions.count(0) != 1:
            raise ValueError(f"trajectory must contain exactly one final STOP{where}")
        if not isinstance(frames, list) or len(frames) != len(actions):
            raise ValueError(f"frame/action alignment mismatch{where}")
        shard = self._resolve_shard_path(record.get("shard"))
        shard_size = self._shard_sizes[shard]
        previous_end = 0
        for frame in frames:
            if not isinstance(frame, list) or len(frame) != 2:
                raise ValueError(f"invalid frame byte range{where}")
            offset, size = frame
            if type(offset) is not int or offset < 0:
                raise ValueError(f"invalid RGB offset{where}")
            if type(size) is not int or size <= 0:
                raise ValueError(f"invalid RGB size{where}")
            if offset < previous_end:
                raise ValueError(f"RGB byte ranges overlap or are out of order{where}")
            previous_end = offset + size
            if previous_end > shard_size:
                raise ValueError(f"RGB byte range exceeds tar bounds{where}")

    def _index_trajectory_manifest(self) -> Tuple[List[int], List[int], List[int]]:
        offsets, payload_lengths, lengths = [], [], []
        self._trajectory_scenes = []
        episode_indices: Dict[str, int] = {}
        offset = 0
        with self.manifest_path.open("rb") as handle:
            for line_number, payload in enumerate(handle, start=1):
                record_offset = offset
                offset += len(payload)
                try:
                    record = json.loads(payload)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON in {self.manifest_path}:{line_number}") from exc
                self._validate_trajectory_record(record, line_number)
                episode_id = record["episode_id"]
                if episode_id in episode_indices:
                    raise ValueError(f"duplicate episode_id at line {line_number}: {episode_id}")
                episode_indices[episode_id] = len(lengths)
                scene = record.get("scene_id")
                if not isinstance(scene, str) or not scene:
                    raise ValueError(f"multi-episode training requires scene_id at line {line_number}")
                self._trajectory_scenes.append(scene)
                offsets.append(record_offset)
                payload_lengths.append(len(payload))
                lengths.append(len(record["actions"]))
        self._episode_indices = episode_indices
        return offsets, payload_lengths, lengths

    def _build_segments(self) -> None:
        starts_by_trajectory = [range(0, length, self.max_segment_turns) for length in self._trajectory_turn_counts]
        count = sum(len(starts) for starts in starts_by_trajectory)
        self._segment_trajectories = np.empty(count, dtype=np.int32)
        self._segment_starts = np.empty(count, dtype=np.int32)
        cursor = 0
        for trajectory, starts in enumerate(starts_by_trajectory):
            for start in starts:
                self._segment_trajectories[cursor] = trajectory
                self._segment_starts[cursor] = start
                cursor += 1
        if cursor != count:
            raise AssertionError(f"segment index size mismatch: {cursor} != {count}")

    def _read_trajectory_record(self, index: int) -> Dict[str, Any]:
        offset = self._manifest_offsets[index]
        payload = self.fd_cache.pread(
            self.manifest_path, self._manifest_lengths[index], offset
        )
        try:
            record = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON for BC trajectory {index} at byte {offset}") from exc
        return record

    def _read_jpeg_frame(self, shard_path: Path, offset: int, size: int) -> Image.Image:
        try:
            payload = self.fd_cache.pread(shard_path, size, offset)
            with Image.open(io.BytesIO(payload)) as image:
                if image.format != "JPEG":
                    raise ValueError(f"expected JPEG payload, got {image.format}")
                image.verify()
            with Image.open(io.BytesIO(payload)) as image:
                return image.convert("RGB").copy()
        except (OSError, ValueError) as exc:
            raise ValueError(f"corrupt JPEG at {shard_path}:{offset}+{size}") from exc

    @property
    def trajectory_count(self) -> int:
        return len(self._trajectory_turn_counts)

    def resolve_validation_group(self, episode_ids: list[str]) -> list[int]:
        """Resolve an ordered group of same-scene episodes that each fit in one segment."""
        indices = []
        for episode_id in episode_ids:
            if episode_id not in self._episode_indices:
                raise ValueError(f"validation episode {episode_id!r} is missing from {self.manifest_path}")
            index = self._episode_indices[episode_id]
            if self._trajectory_turn_counts[index] > self.max_segment_turns:
                raise ValueError(f"validation episode {episode_id!r} exceeds bc_data_max_segment_turns")
            indices.append(index)
        if len({self._trajectory_scenes[index] for index in indices}) != 1:
            raise ValueError("saved validation groups must have same-scene episodes")
        return indices

    def segment_indices_for_trajectories(self, trajectory_indices: Sequence[int]) -> np.ndarray:
        """Return every segment belonging to the selected trajectory IDs."""
        selected = np.zeros(self.trajectory_count, dtype=bool)
        trajectory_indices = np.asarray(trajectory_indices, dtype=np.int64)
        if trajectory_indices.size and (
            int(trajectory_indices.min()) < 0 or int(trajectory_indices.max()) >= self.trajectory_count
        ):
            raise IndexError("trajectory index out of range")
        selected[trajectory_indices] = True
        return np.flatnonzero(selected[self._segment_trajectories])

    def __len__(self) -> int:
        return len(self._segment_trajectories)

    def read_segment_metadata(self, index: int) -> Dict[str, Any]:
        """Return segment metadata without decoding media, for auditing/tests."""
        trajectory = int(self._segment_trajectories[index])
        start = int(self._segment_starts[index])
        end = min(start + self.max_segment_turns, self._trajectory_turn_counts[trajectory])
        record = self._read_trajectory_record(trajectory)
        return {"trajectory_index": trajectory, "start": start, "end": end, "record": record}

    def __getitem__(self, index: int) -> EncodedBCEpisode:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        segment = self.read_segment_metadata(index)
        record, start, end = segment["record"], segment["start"], segment["end"]
        shard_path = self._resolve_shard_path(record["shard"])
        images = (
            self._read_jpeg_frame(shard_path, offset, size)
            for offset, size in record["frames"][start:end]
        )
        return self.encoder.encode(segment, images)

    @property
    def segment_scene_keys(self):
        return [self._trajectory_scenes[int(index)] for index in self._segment_trajectories]

    @property
    def segment_turn_counts(self) -> np.ndarray:
        trajectory_lengths = np.asarray(self._trajectory_turn_counts, dtype=np.int64)
        lengths = trajectory_lengths[self._segment_trajectories] - self._segment_starts
        lengths = np.minimum(lengths, self.max_segment_turns)
        return lengths.astype(np.int32, copy=False)


class CombinedBCDemoDataset(ConcatDataset):
    """Concatenate ObjectNav demonstration datasets with trajectory indexing."""

    def __init__(self, datasets: Sequence[BCDemoDataset]):
        if len(datasets) < 2:
            raise ValueError("combining BC demonstration data requires at least two roots")
        super().__init__(datasets)
        self.trajectory_cumulative_sizes = np.cumsum(
            [dataset.trajectory_count for dataset in datasets], dtype=np.int64
        )

    @property
    def trajectory_count(self) -> int:
        return int(self.trajectory_cumulative_sizes[-1])

    def segment_indices_for_trajectories(self, trajectory_indices: Sequence[int]) -> np.ndarray:
        selected = np.asarray(trajectory_indices, dtype=np.int64)
        if selected.size and (
            int(selected.min()) < 0 or int(selected.max()) >= self.trajectory_count
        ):
            raise IndexError("trajectory index out of range")
        parts = []
        trajectory_offset = 0
        segment_offset = 0
        for dataset in self.datasets:
            local = selected[
                (selected >= trajectory_offset)
                & (selected < trajectory_offset + dataset.trajectory_count)
            ] - trajectory_offset
            local_segments = np.asarray(
                dataset.segment_indices_for_trajectories(local), dtype=np.int64
            )
            parts.append(local_segments + segment_offset)
            trajectory_offset += dataset.trajectory_count
            segment_offset += len(dataset)
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    @property
    def segment_scene_keys(self):
        return [(source_index, scene) for source_index, dataset in enumerate(self.datasets)
                for scene in dataset.segment_scene_keys]

    @property
    def segment_turn_counts(self) -> np.ndarray:
        return np.concatenate(
            [np.asarray(dataset.segment_turn_counts) for dataset in self.datasets]
        )


class IndexedDatasetView(Dataset):
    """A compact immutable index view over another map-style dataset."""

    def __init__(self, dataset: Dataset, indices: Sequence[int]):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, index: int):
        return self.dataset[int(self.indices[index])]

    @property
    def segment_scene_keys(self):
        keys = self.dataset.segment_scene_keys
        return [keys[int(index)] for index in self.indices]

    @property
    def segment_turn_counts(self) -> np.ndarray:
        return np.asarray(self.dataset.segment_turn_counts)[self.indices]


def apply_saved_validation_split(dataset, manifest_path, *, source_names, episodes_per_sequence):
    """Split by source and episode ID and keep the saved validation group order."""
    groups = json.loads(Path(manifest_path).read_text())["validation_sequences"]
    datasets = getattr(dataset, "datasets", [dataset])
    by_source = {}
    trajectory_offset = 0
    for source, part in zip(source_names, datasets, strict=True):
        by_source[source] = (part, trajectory_offset)
        trajectory_offset += part.trajectory_count
    if {group["source"] for group in groups} != by_source.keys():
        raise ValueError("saved validation split dataset sources do not match")

    trajectory_groups = []
    for group in groups:
        episode_ids = group["episode_ids"]
        if len(episode_ids) != episodes_per_sequence:
            raise ValueError("configured episodes_per_sequence does not match the validation group size")
        part, offset = by_source[group["source"]]
        trajectory_groups.append([offset + index for index in part.resolve_validation_group(episode_ids)])

    selected = [index for group in trajectory_groups for index in group]
    if len(selected) != len(set(selected)):
        raise ValueError("saved validation groups contain duplicate episodes")
    eval_segments = dataset.segment_indices_for_trajectories(selected)
    # The view follows source order. The groups keep the episode order in the manifest.
    selected_to_view = {trajectory: index for index, trajectory in enumerate(sorted(selected))}
    fixed_sequences = [tuple(selected_to_view[index] for index in group) for group in trajectory_groups]
    train_trajectories = np.setdiff1d(np.arange(dataset.trajectory_count), selected)
    return (
        IndexedDatasetView(dataset, dataset.segment_indices_for_trajectories(train_trajectories)),
        IndexedDatasetView(dataset, eval_segments), fixed_sequences,
    )
