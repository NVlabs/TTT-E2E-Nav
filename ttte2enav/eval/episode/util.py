# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from typing import Any, TypedDict

from ..util import read_json

@dataclass(frozen=True)
class DatasetConfig:
    name: str
    annotation_root: Path
    scene_root: Path


@dataclass(frozen=True)
class EpisodeSpec:
    """Simulator and policy inputs for an episode."""

    object_category: str
    start_position: list[float]
    start_rotation: list[float]
    goal_positions: list[list[float]]
    scene_glb: Path
    habitat_config: Path | None


def load_scene_annotations(dataset: DatasetConfig, scene_id: str) -> list[dict[str, Any]]:
    """Read one scene in annotation order so inventory indices address the source directly."""
    source = dataset.annotation_root / "val" / "content" / f"{scene_id}.json.gz"
    with gzip.open(source, "rt", encoding="utf-8") as handle:
        annotations = json.load(handle)

    is_mp3d = dataset.name == "mp3d"
    goal_suffix = ".glb" if is_mp3d else ".basis.glb"
    hm3d_scene_names = {f"{scene_id}.glb", f"{scene_id}.basis.glb"}
    goal_positions_by_category: dict[str, list[list[float]]] = {}
    episodes: list[dict[str, Any]] = []
    for episode_annotation in annotations["episodes"]:
        scene_path = Path(episode_annotation["scene_id"])
        if is_mp3d:
            valid_scene = scene_path.name == f"{scene_id}.glb" and scene_path.parent.name == scene_id
        else:
            valid_scene = scene_path.name in hm3d_scene_names
        if not valid_scene:
            raise ValueError(f"scene mismatch between {source} and {scene_path}")

        category = episode_annotation["object_category"]
        if category not in goal_positions_by_category:
            goal_key = f"{scene_id}{goal_suffix}_{category}"
            viewpoints = [
                [float(value) for value in viewpoint["agent_state"]["position"]]
                for goal in annotations["goals_by_category"].get(goal_key, [])
                for viewpoint in goal.get("view_points", [])
            ]
            if not viewpoints:
                raise ValueError(f"official goals have no viewpoints for {goal_key} in {source}")
            goal_positions_by_category[category] = viewpoints

        episodes.append({
            "object_category": category,
            "start_position": [float(value) for value in episode_annotation["start_position"]],
            "start_rotation": [float(value) for value in episode_annotation["start_rotation"]],
            "goal_positions": goal_positions_by_category[category],
        })
    return episodes


class InventoryStreamReference(TypedDict):
    stream_id: str
    scene_id: str
    source_episode_indices: list[int]


def load_streams_from_inventory(path: str | Path, first_n_streams: int | None = None) -> list[InventoryStreamReference]:
    """Read the published inventory in its original stream and episode order."""
    inventory = read_json(path)
    return [
        InventoryStreamReference(
            stream_id=entry["stream_id"],
            scene_id=entry["scene_id"],
            source_episode_indices=[episode[1] for episode in entry["episodes"]],
        )
        for entry in inventory["episode_streams"][:first_n_streams]
    ]


def locate_scene_glb_and_config(dataset: DatasetConfig, scene_id: str) -> tuple[Path, Path | None]:
    """Return the scene GLB and optional Habitat dataset config."""
    root = dataset.scene_root.resolve()
    # Habitat-Lab DATASETS.md (Scenes datasets): MP3D and HM3D use different extract paths.
    if dataset.name == "mp3d":
        glb_pattern = f"{scene_id}/{scene_id}.glb"
        habitat_config = None
    elif dataset.name == "hm3d-v1":
        glb_pattern = f"val/*-{scene_id}/{scene_id}.basis.glb"
        habitat_config = root / "val/hm3d_annotated_val_basis.scene_dataset_config.json"
    elif dataset.name == "hm3d-v2":
        glb_pattern = f"val/*-{scene_id}/{scene_id}.basis.glb"
        habitat_config = root / "val/hm3d_annotated_val_basis.scene_dataset_config.json"
    else:
        raise ValueError(f"unsupported dataset: {dataset.name}")

    scene_glb = next(root.glob(glb_pattern), None)
    if scene_glb is None or not scene_glb.is_file():
        raise FileNotFoundError(f"scene GLB is missing: {root / glb_pattern}")
    if habitat_config is not None and not habitat_config.is_file():
        raise FileNotFoundError(f"Habitat config is missing: {habitat_config}")
    return scene_glb, habitat_config
