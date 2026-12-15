# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import defaultdict
from collections.abc import Generator, Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager
import json
import os
from pathlib import Path
import traceback
from typing import TYPE_CHECKING, Any
import uuid
import zipfile

if TYPE_CHECKING:
    from .config import EvalLayout, EvalConfig
    from .episode.util import InventoryStreamReference


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path: str | Path, value: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('w') as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def iter_frame_bytes(directory: Path, frames: Iterable[dict[str, str]]) -> Iterator[bytes]:
    with ExitStack() as stack:
        archives = {}
        for frame in frames:
            path = Path(frame["path"])
            folder = path.parent
            if folder not in archives:
                archives[folder] = stack.enter_context(zipfile.ZipFile(directory / folder.with_suffix(".zip")))
            yield archives[folder].read(f"frames/{path.name}")


def read_frame(directory: Path, frame: dict[str, str]) -> bytes:
    with closing(iter_frame_bytes(directory, [frame])) as frames:
        return next(frames)


def report_episode_failure(stream_id: str, error: Exception) -> str:
    traceback.print_exception(error)
    print(f"Episode stream {stream_id} failed: {error}", flush=True)
    return stream_id


@contextmanager
def capture_step_error() -> Generator[list[Exception], None, None]:
    """Capture one operation's error for the worker to handle."""
    errors: list[Exception] = []
    try:
        yield errors
    except Exception as error:
        errors.append(error)


def nodes_with_unfinished_streams(
    directory: Path, eval_config: EvalConfig, layout: EvalLayout,
) -> list[int]:
    from .episode.stream import EvalStatesManager
    from .episode.util import load_streams_from_inventory

    state_manager = EvalStatesManager(directory)
    pending_nodes = set()
    episode_streams = load_streams_from_inventory(eval_config.inventory_path, eval_config.first_n_streams)
    for stream_index, record in enumerate(episode_streams):
        # Use the same inventory-to-rank assignment as the worker loop.
        rank = stream_index % layout.worker_gpu_count
        node_index = rank // layout.worker_gpus_per_node
        if node_index not in pending_nodes:
            stream_state = state_manager.load_state(record["stream_id"])
            if stream_state.next_episode_index != len(record["source_episode_indices"]):
                pending_nodes.add(node_index)
    return sorted(pending_nodes)


def aggregate_result(directory: Path, episode_stream_records: list[InventoryStreamReference]) -> dict[str, Any]:
    from .episode.stream import EvalStatesManager

    state_manager = EvalStatesManager(directory)
    scores_by_episode_index = defaultdict(list)
    expected = defaultdict(int)
    pending_episode_streams = 0
    for episode_stream_record in episode_stream_records:
        stream_id = episode_stream_record["stream_id"]
        episode_count = len(episode_stream_record["source_episode_indices"])
        stream_state = state_manager.load_state(stream_id)
        if stream_state.next_episode_index != episode_count:
            pending_episode_streams += 1
        for index in range(episode_count):
            expected[index] += 1
            rollout = state_manager.load_rollout(stream_id, index)
            if rollout is not None:
                result = rollout["result"]
                scores_by_episode_index[index].append((result["success"], result["spl"]))

    def summarize(results: list[tuple[bool, float]], count: int) -> dict[str, int | float | None]:
        return {
            "expected_episodes": count,
            "completed_episodes": len(results),
            "missing_episodes": count - len(results),
            "success_rate": sum(success for success, _ in results) / len(results) if results else None,
            "spl": sum(spl for _, spl in results) / len(results) if results else None,
        }

    overall = summarize([score for episode_scores in scores_by_episode_index.values() for score in episode_scores], sum(expected.values()))
    metrics = {
        "complete": pending_episode_streams == 0 and overall["missing_episodes"] == 0,
        "pending_episode_streams": pending_episode_streams,
        "overall": overall,
        "by_episode_index": {str(index + 1): summarize(scores_by_episode_index[index], count) for index, count in expected.items()},
    }
    atomic_json(directory / "METRICS.json", metrics)
    return metrics
