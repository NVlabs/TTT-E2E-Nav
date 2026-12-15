# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ttte2enav.runtime import REPO_ROOT

from .episode.util import DatasetConfig
from .util import atomic_json, read_json


if TYPE_CHECKING:
    from omegaconf import DictConfig
    from ttte2enav.model.config import TTTE2ENavConfig


# Action cap for the policy rollout and for policy and sparse recovery attempts during DAgger.
MAX_ACTIONS = 500

# DAgger sparse recovery length and the window and movement threshold for detecting stalls.
INTERVENTION_ACTIONS = 20
STUCK_WINDOW = 40
STUCK_TRAVEL_M = .01

# Goal distance thresholds for scoring End and handing control to the oracle.
SUCCESS_DISTANCE_M = 0.1
# HM3D-v2 matches the robot dimensions and camera geometry used by ApexNav
# and RTNav, which differ from the official Habitat 2023 Stretch setup.
# The <0.2 m threshold follows ApexNav and the RTNav paper.
HM3D_V2_SUCCESS_DISTANCE_M = 0.2


# Model loading and observation preprocessing.
ATTENTION_IMPLEMENTATION = "flash_attention_2"
JPEG_QUALITY = 90
JPEG_CHROMA_SUBSAMPLING = 2

# Camera and robot geometry sent to the simulator.
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
SIMULATOR_GEOMETRY = {
    "width": FRAME_WIDTH,
    "height": FRAME_HEIGHT,
    "hfov": 79.0,
    "camera_height": 0.88,
    "agent_height": 0.88,
    "agent_radius": 0.18,
    "forward_step": 0.25,
    "turn_angle": 30.0,
}

# Retry budget and request timeout for transient simulator failures.
EPISODE_RETRIES = 2
SIMULATOR_REQUEST_TIMEOUT_SECONDS = 120.0


@dataclass(frozen=True)
class EvalConfig:
    dataset: DatasetConfig
    model_path: str
    trajectory_gd_lr: float
    ttt_suffix_layers: int | None
    inventory_path: Path
    first_n_streams: int | None

    @property
    def success_distance(self) -> float:
        return HM3D_V2_SUCCESS_DISTANCE_M if self.dataset.name == "hm3d-v2" else SUCCESS_DISTANCE_M


@dataclass(frozen=True)
class EvalLayout:
    """Resources and per-worker batch limit for this rollout launch."""

    nodes: int
    gpus_per_node: int
    cpus_per_gpu: int
    episode_stream_batch_size: int

    @property
    def total_gpu_count(self) -> int:
        return self.nodes * self.gpus_per_node

    @property
    def worker_gpus_per_node(self) -> int:
        # Each node reserves one GPU for the shared renderer.
        return self.gpus_per_node - 1

    @property
    def worker_gpu_count(self) -> int:
        return self.nodes * self.worker_gpus_per_node

    @property
    def cpus_per_node(self) -> int:
        return self.gpus_per_node * self.cpus_per_gpu


def ttt_checkpoint_config(eval_config: EvalConfig) -> TTTE2ENavConfig:
    from ttte2enav.model.config import TTTE2ENavConfig

    raw, _ = TTTE2ENavConfig.get_config_dict(eval_config.model_path)
    assert raw.get("model_type") == TTTE2ENavConfig.model_type, "rollout requires a TTTE2ENav checkpoint"
    for key in ("ttt_mini_batch_size", "sliding_window_size"):
        if key not in raw:
            raise ValueError(f"evaluation checkpoint config must specify {key}")

    suffix = eval_config.ttt_suffix_layers
    if suffix is None and "ttt_suffix_layers" in raw:
        # Config construction coerces the saved value to int, including JSON booleans.
        assert type(raw["ttt_suffix_layers"]) is int, "invalid evaluation fast-weight suffix"
    config = TTTE2ENavConfig.from_dict(raw)
    if suffix is not None:
        assert type(suffix) is int and 0 < suffix < config.num_hidden_layers, "invalid evaluation fast-weight suffix"
        if config.ttt_fast_weight_mode == "parallel_mlp":
            assert suffix <= config.ttt_suffix_layers, (
                f"evaluation suffix {suffix} exceeds parallel-MLP checkpoint suffix {config.ttt_suffix_layers}"
            )
    return config


def resolve_eval_layout(cfg: DictConfig) -> EvalLayout:
    deploy = cfg.deploy
    if (type(cfg.nodes) is not int or cfg.nodes < 1 or
            type(deploy.gpus_per_node) is not int or not 2 <= deploy.gpus_per_node <= 8):
        raise ValueError("set at least one node and 2–8 GPUs per node (one renderer GPU)")
    cpus_per_gpu = deploy.cpus_per_gpu
    if type(cpus_per_gpu) is not int or cpus_per_gpu < 1:
        raise ValueError("cpus_per_gpu must be positive")
    batch_size = cfg.episode_stream.batch_size
    if type(batch_size) is not int or not 1 <= batch_size <= 16:
        raise ValueError("episode_stream.batch_size must be between 1 and 16")
    return EvalLayout(
        nodes=cfg.nodes,
        gpus_per_node=deploy.gpus_per_node,
        cpus_per_gpu=cpus_per_gpu,
        episode_stream_batch_size=batch_size,
    )



def resolve_eval_config(cfg: DictConfig) -> EvalConfig:
    """Resolve the evaluation inputs that stay fixed across launches."""
    if not cfg.checkpoint:
        raise ValueError("Set checkpoint to a local directory or a Hugging Face model ID")
    checkpoint = Path(cfg.checkpoint).expanduser()
    model_path = str(checkpoint.resolve()) if checkpoint.is_dir() else cfg.checkpoint
    if not math.isfinite(cfg.trajectory_gd.lr) or cfg.trajectory_gd.lr < 0:
        raise ValueError("trajectory_gd.lr must be finite and non-negative")
    first_n_streams = cfg.episode_stream.first_n_streams
    if first_n_streams is not None and first_n_streams < 1:
        raise ValueError("episode_stream.first_n_streams must be positive")

    dataset_name = cfg.dataset.name
    inventory = REPO_ROOT / cfg.inventory_path
    return EvalConfig(
        dataset=DatasetConfig(
            name=dataset_name,
            annotation_root=Path(cfg.dataset.annotation_root).resolve(strict=True),
            scene_root=Path(cfg.dataset.scene_root).resolve(strict=True),
        ),
        model_path=model_path,
        trajectory_gd_lr=cfg.trajectory_gd.lr,
        ttt_suffix_layers=cfg.trajectory_gd.suffix_layers,
        inventory_path=inventory,
        first_n_streams=first_n_streams,
    )


def _read_saved_eval_config(path: Path) -> dict[str, Any]:
    saved = read_json(path)
    # Earlier runs stored the per-worker batch limit with the evaluation settings.
    saved.pop("episode_stream_batch_size", None)
    return saved


def load_eval_config(directory: str | Path) -> EvalConfig:
    saved = _read_saved_eval_config(Path(directory) / "eval_config.json")
    dataset = saved["dataset"]
    return EvalConfig(**{
        **saved,
        "inventory_path": Path(saved["inventory_path"]),
        "dataset": DatasetConfig(
            name=dataset["name"],
            annotation_root=Path(dataset["annotation_root"]),
            scene_root=Path(dataset["scene_root"]),
        ),
    })


def save_eval_config(directory: Path, eval_config: EvalConfig, *, dry_run: bool) -> None:
    path = directory / "eval_config.json"
    dataset = eval_config.dataset
    saved = {
        **vars(eval_config),
        "inventory_path": str(eval_config.inventory_path),
        "dataset": {
            "name": dataset.name,
            "annotation_root": str(dataset.annotation_root),
            "scene_root": str(dataset.scene_root),
        },
    }
    if path.exists():
        if _read_saved_eval_config(path) != saved:
            raise ValueError("run configuration changed; choose a fresh output directory")
    elif not dry_run:
        atomic_json(path, saved)
