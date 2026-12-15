# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Any
import uuid

from ..util import atomic_json, read_json, sync_directory
from .util import (
    DatasetConfig, EpisodeSpec, InventoryStreamReference, load_scene_annotations, load_streams_from_inventory,
    locate_scene_glb_and_config,
)
from .recording import frame_references, publish_recording


if TYPE_CHECKING:
    import torch
    from ttte2enav.eval.policy import BatchedPolicyState

    from ..config import EvalConfig
    from .session import EpisodeSessionResult


ROLLOUT_FILENAME = "rollout.json"
DAGGER_DIRECTORY = "dagger"
DAGGER_TRAJECTORY_FILENAME = "trajectory_after_dagger.json"


@dataclass(frozen=True)
class EpisodeStreamState:
    stream_id: str
    next_episode_index: int = 0
    fast_weights_file: str | None = None
    # Artifacts for the current episode, used until its index advances.
    rollout: dict[str, Any] | None = field(default=None, repr=False)
    dagger_trajectory: dict[str, Any] | None = field(default=None, repr=False)
    # Assigned when the worker initializes the live policy batch.
    index_in_batch: int | None = field(default=None, compare=False)

    def batch_index(self) -> int:
        """Return the stream’s index in the worker batch."""
        assert self.index_in_batch is not None
        return self.index_in_batch


class EpisodeStreamingLoader:
    """Look up episodes in inventory order and load their scene inputs on demand."""

    def __init__(self, dataset: DatasetConfig, pending_streams: list[InventoryStreamReference]) -> None:
        self._dataset = dataset
        self._streams = {
            stream["stream_id"]: (
                stream["scene_id"],
                stream["source_episode_indices"],
            )
            for stream in pending_streams
        }

    def episode_count(self, state: EpisodeStreamState) -> int:
        _, source_indices = self._streams[state.stream_id]
        return len(source_indices)

    def episode_at(self, state: EpisodeStreamState) -> EpisodeSpec:
        scene_id, source_indices = self._streams[state.stream_id]
        source_index = source_indices[state.next_episode_index]
        dataset = self._dataset
        annotation = load_scene_annotations(dataset, scene_id)[source_index]
        scene_glb, habitat_config = locate_scene_glb_and_config(dataset, scene_id)
        return EpisodeSpec(
            object_category=annotation["object_category"],
            start_position=annotation["start_position"],
            start_rotation=annotation["start_rotation"],
            goal_positions=annotation["goal_positions"],
            scene_glb=scene_glb,
            habitat_config=habitat_config,
        )


class EvalStatesManager:
    """Read and publish durable state for the streams assigned to this worker."""

    def __init__(self, run_dir: str | Path) -> None:
        self._directory = Path(run_dir) / "episode_streams"

    def _stream_directory(self, stream_id: str) -> Path:
        return self._directory / stream_id

    def _set_state(self, state: EpisodeStreamState) -> None:
        atomic_json(self._stream_directory(state.stream_id) / "state.json", {
            "next_episode_index": state.next_episode_index, "weights": state.fast_weights_file,
        })

    def _snapshot(self, stream_id: str, weights: dict[str, torch.Tensor], next_episode_index: int) -> str:
        from safetensors.torch import save_file

        path = self._stream_directory(stream_id) / f"fast-weights-episode-{next_episode_index:04d}.safetensors"
        temporary = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
        try:
            save_file({name: weight.detach().cpu().contiguous() for name, weight in weights.items()}, str(temporary))
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            sync_directory(self._stream_directory(stream_id))
        finally:
            temporary.unlink(missing_ok=True)
        return path.name

    def _remove_frames(self, stream_id: str, index: int) -> None:
        directory = self.episode_output_directory(stream_id, index)
        for relative in ("frames.zip", f"{DAGGER_DIRECTORY}/frames.zip"):
            (directory / relative).unlink(missing_ok=True)

    def episode_output_directory(self, stream_id: str, index: int) -> Path:
        return self._stream_directory(stream_id) / "episodes" / f"{index:04d}"

    def load_state(self, stream_id: str) -> EpisodeStreamState:
        path = self._stream_directory(stream_id) / "state.json"
        if not path.exists():
            return EpisodeStreamState(stream_id)
        saved = read_json(path)
        return EpisodeStreamState(
            stream_id, next_episode_index=saved["next_episode_index"], fast_weights_file=saved["weights"],
        )

    def load_fast_weights(self, state: EpisodeStreamState) -> dict[str, torch.Tensor] | None:
        if state.fast_weights_file:
            from safetensors.torch import load_file

            return load_file(str(self._stream_directory(state.stream_id) / state.fast_weights_file), device="cpu")
        return None

    def load_rollout(self, stream_id: str, index: int) -> dict[str, Any] | None:
        path = self.episode_output_directory(stream_id, index) / ROLLOUT_FILENAME
        return read_json(path) if path.exists() else None

    def clean_up_incomplete_writes(self, state: EpisodeStreamState) -> None:
        """Remove files left over from an interrupted episode save."""
        stream_id = state.stream_id
        stream_directory = self._stream_directory(stream_id)
        for path in stream_directory.glob("_attempt-*"):
            if path.is_dir():
                shutil.rmtree(path)
        for path in stream_directory.glob("*.tmp"):
            path.unlink()
        for path in stream_directory.glob("*.safetensors"):
            if path.name != state.fast_weights_file:
                path.unlink()
        index = state.next_episode_index
        if index:
            self._remove_frames(stream_id, index - 1)
        episode_directory = self.episode_output_directory(stream_id, index)
        for path in episode_directory.glob("*.tmp"):
            path.unlink()

    def restore_current_episode(self, state: EpisodeStreamState) -> EpisodeStreamState:
        """Clean up interrupted writes and restore any published results at the cursor."""
        self.clean_up_incomplete_writes(state)
        stream_id = state.stream_id
        index = state.next_episode_index
        rollout = self.load_rollout(stream_id, index)
        dagger_path = self.episode_output_directory(stream_id, index) / DAGGER_DIRECTORY / DAGGER_TRAJECTORY_FILENAME
        dagger = None
        if rollout is not None and dagger_path.exists():
            dagger = read_json(dagger_path)
            if dagger["status"] not in ("success", "skipped"):
                raise ValueError(f"Unsupported DAgger status {dagger['status']!r} in {dagger_path}")
        return replace(state, rollout=rollout, dagger_trajectory=dagger)

    def save_rollout_or_dagger(
        self,
        state: EpisodeStreamState,
        episode_result: EpisodeSessionResult,
        *,
        is_dagger: bool,
    ) -> EpisodeStreamState:
        """Publish a rollout or DAgger result and attach it to the stream state."""
        result = episode_result.result
        staged_frame_directory = episode_result.staged_frame_directory
        target = self.episode_output_directory(state.stream_id, state.next_episode_index)
        recorded_frames: list[dict[str, str]] = []
        if is_dagger:
            assert staged_frame_directory is not None
            target = target / DAGGER_DIRECTORY
            filename = DAGGER_TRAJECTORY_FILENAME
            trajectory_frames = []
            if result["status"] == "success":
                recorded_frames = frame_references(episode_result.staged_frame_count)
                trajectory_frames = list(episode_result.original_rollout_frames) + [
                    {"path": f"{DAGGER_DIRECTORY}/{frame['path']}"} for frame in recorded_frames
                ]
            payload = {**result, "frames": trajectory_frames}
            saved_state = replace(state, dagger_trajectory=payload)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            filename = ROLLOUT_FILENAME
            payload = {"result": result}
            if staged_frame_directory is not None:
                recorded_frames = frame_references(min(episode_result.staged_frame_count, len(result["actions"])))
                payload = {**payload, "frames": recorded_frames}
            saved_state = replace(state, rollout=payload)

        if staged_frame_directory is None:
            atomic_json(target / filename, payload)
            sync_directory(target.parent)
        else:
            publish_recording(
                self._stream_directory(state.stream_id), target, filename, payload,
                staged_frame_directory=staged_frame_directory, frames=recorded_frames,
            )
        return saved_state

    def snapshot_and_advance_index(
        self,
        state: EpisodeStreamState,
        *,
        keep_fast_weights: bool,
        updated_policy_state: BatchedPolicyState | None = None,
    ) -> EpisodeStreamState:
        """Save any new fast weights, advance the saved index, and clear old files."""
        stream_id = state.stream_id
        index = state.next_episode_index
        next_index = index + 1
        reference = state.fast_weights_file if keep_fast_weights else None
        if keep_fast_weights and updated_policy_state is not None:
            assert state.index_in_batch is not None
            fast_weights = updated_policy_state.fast_weights_for_stream(state.index_in_batch)
            reference = self._snapshot(stream_id, fast_weights, next_index)

        # The snapshot must exist before publishing the cursor that references it.
        next_state = replace(
            state, next_episode_index=next_index, fast_weights_file=reference, rollout=None, dagger_trajectory=None,
        )
        self._set_state(next_state)
        if state.fast_weights_file and state.fast_weights_file != reference:
            (self._stream_directory(stream_id) / state.fast_weights_file).unlink(missing_ok=True)
        self._remove_frames(stream_id, index)
        return next_state


def batch_pending_streams(
    pending_stream_states: list[EpisodeStreamState], batch_size: int,
) -> Iterator[dict[str, EpisodeStreamState]]:
    """Assign GPU row indices in queue order for each worker batch."""
    for start in range(0, len(pending_stream_states), batch_size):
        yield {
            state.stream_id: replace(state, index_in_batch=index)
            for index, state in enumerate(pending_stream_states[start:start + batch_size])
        }


def load_pending_worker_streams(
    eval_config: EvalConfig,
    state_manager: EvalStatesManager,
    *,
    rank: int,
    worker_gpu_count: int,
) -> tuple[list[EpisodeStreamState], EpisodeStreamingLoader]:
    """Load the assigned streams' saved progress and build a loader for pending work."""
    if not 0 <= rank < worker_gpu_count:
        raise ValueError("invalid model GPU rank")
    episode_streams = load_streams_from_inventory(eval_config.inventory_path, eval_config.first_n_streams)
    pending_stream_entries: list[InventoryStreamReference] = []
    pending_stream_states: list[EpisodeStreamState] = []
    # Assign streams from the full inventory before filtering completed work.
    for stream in episode_streams[rank::worker_gpu_count]:
        stream_state = state_manager.load_state(stream["stream_id"])
        if stream_state.next_episode_index == len(stream["source_episode_indices"]):
            # Remove files left by an interruption after the last episode index advanced.
            state_manager.clean_up_incomplete_writes(stream_state)
        else:
            pending_stream_entries.append(stream)
            pending_stream_states.append(stream_state)
    return pending_stream_states, EpisodeStreamingLoader(eval_config.dataset, pending_stream_entries)
