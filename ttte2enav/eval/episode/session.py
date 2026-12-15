# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from pathlib import Path
import tempfile
from typing import Any, NamedTuple, Sequence

import numpy as np

from ttte2enav.eval.config import (
    EPISODE_RETRIES,
    HM3D_V2_SUCCESS_DISTANCE_M,
    INTERVENTION_ACTIONS,
    JPEG_QUALITY,
    MAX_ACTIONS,
    STUCK_TRAVEL_M,
    STUCK_WINDOW,
    SUCCESS_DISTANCE_M,
)
from ttte2enav.eval.simulator import client

from ..util import read_frame
from .util import EpisodeSpec
from .recording import discard_recording, encode_jpeg, record_frame, start_recording


def distance_xyz(left: list[float], right: list[float]) -> float:
    if len(left) != 3 or len(right) != 3:
        raise ValueError("expected XYZ positions")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def _rotation_error(left: Sequence[float], right: Sequence[float]) -> float:
    """Compare unit quaternions, treating q and -q as the same rotation."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    return float(min(np.linalg.norm(left - right), np.linalg.norm(left + right)))


def check_pose(actual: dict[str, list[float]], expected: dict[str, list[float]]) -> None:
    if distance_xyz(actual['position'], expected['position']) > 1e-3:
        raise RuntimeError('Original rollout position mismatch')
    if _rotation_error(actual['rotation_xyzw'], expected['rotation_xyzw']) > 1e-4:
        raise RuntimeError('Original rollout rotation mismatch')


def episode_metrics(
    *, stopped: bool, final_distance: float, initial_distance: float,
    path_length: float, action_count: int,
    success_distance: float = SUCCESS_DISTANCE_M,
) -> dict[str, Any]:
    """Compute the pinned PIRLNav/Habitat Success and SPL metrics."""
    # PIRLNav commit 8235b0e, configs/tasks/objectnav_hm3d.yaml uses
    # VIEW_POINTS, SUCCESS_DISTANCE=0.1, and MAX_EPISODE_STEPS=500.
    # Habitat-Lab commit bundled by PIRLNav, habitat/tasks/nav/nav.py
    # defines Success as explicit STOP with distance < threshold and SPL from
    # initial geodesic distance and Euclidean path length.
    if success_distance not in (SUCCESS_DISTANCE_M, HM3D_V2_SUCCESS_DISTANCE_M):
        raise ValueError("success_distance must be 0.1 or 0.2 metres")
    if not 0 <= action_count <= MAX_ACTIONS:
        raise ValueError("action_count exceeds max_actions or is negative")
    success = bool(stopped and float(final_distance) < success_distance)
    denominator = max(float(initial_distance), float(path_length))
    spl = (float(initial_distance) / denominator if denominator > 0 else 1.0) if success else 0.0
    return {
        "success": success,
        "spl": spl,
        "stopped": bool(stopped),
        "premature_stop": bool(stopped and not success),
        "timeout": bool(not stopped and action_count >= MAX_ACTIONS),
        "path_length": float(path_length),
        "initial_distance": float(initial_distance),
        "final_distance": float(final_distance),
    }


def pose(observation: client.SimulatorTelemetry) -> dict[str, list[float]]:
    return {"position": observation["position"], "rotation_xyzw": observation["rotation_xyzw"]}


DAGGER_SPARSE_RECOVERY = "dagger_sparse_recovery"
DAGGER_FINAL_SHORTEST_PATH = "dagger_final_shortest_path"


def get_loss_mask(correction: dict[str, Any]) -> list[bool]:
    """Select the DAgger actions that supervise the weight update."""
    update_sources = (DAGGER_SPARSE_RECOVERY, DAGGER_FINAL_SHORTEST_PATH)
    if len(correction['action_sources']) != len(correction['actions']):
        raise ValueError('DAgger requires one supervision source per action')
    return [source in update_sources for source in correction['action_sources']]


class EpisodeSessionResult(NamedTuple):
    result: dict[str, Any]
    staged_frame_directory: Path | None
    staged_frame_count: int
    original_rollout_frames: tuple[dict[str, str], ...] = ()


class DaggerSpecs(NamedTuple):
    prescribed_action: int | None
    is_final_shortest_path: bool


@dataclass(kw_only=True, repr=False, eq=False)
class _SimulatorSession(ABC):
    """Own the simulator and recordings for the current episode attempt."""

    _attempts: int = field(init=False, default=0)
    _staged_frame_directory: Path | None = field(init=False, default=None)
    _staged_frame_count: int = field(init=False, default=0)
    _current_frame: bytes | None = field(init=False, default=None)
    _simulator: client.SimulatorClient = field(init=False)
    _actions: list[int] = field(init=False)
    _directory: tempfile.TemporaryDirectory | None = field(init=False, default=None)
    _force_close = False
    open_simulator: client.SimulatorFactory
    success_distance: float
    episode_spec: EpisodeSpec
    record_trajectory: bool = False
    simulator_observation: client.SimulatorTelemetry = field(init=False)

    @abstractmethod
    def _initialize_attempt(self) -> None:
        """Initialize episode-specific state after resetting the simulator."""

    def _reset_simulator(self) -> None:
        spec = self.episode_spec
        directory = tempfile.TemporaryDirectory(prefix="eval-episode-")
        try:
            self._simulator = self.open_simulator(
                Path(directory.name), spec.scene_glb, spec.habitat_config,
            )
        except BaseException:
            directory.cleanup()
            raise
        self._directory = directory
        self.simulator_observation = self._simulator.reset(
            position=spec.start_position, rotation_xyzw=spec.start_rotation, goal_positions=spec.goal_positions,
        )
        self._actions = []

    @property
    def _stopped(self) -> bool:
        return bool(self._actions and self._actions[-1] == 0)

    def _capture_current_frame(self) -> bytes:
        jpeg = encode_jpeg(self._simulator.rgb(), quality=JPEG_QUALITY)
        if self._staged_frame_directory is not None:
            record_frame(self._staged_frame_directory, self._staged_frame_count, jpeg)
            self._staged_frame_count += 1
        return jpeg

    def close(self, *, force: bool = False) -> None:
        """Close the simulator client and discard the attempt's temporary frames."""
        try:
            if self._directory is not None:
                try:
                    self._simulator.close(force=force or self._force_close)
                finally:
                    del self._simulator
                    self._directory.cleanup()
                    self._directory = None
        finally:
            discard_recording(self._staged_frame_directory)
            self._staged_frame_directory = None
            self._current_frame = None

    def get_current_frame(self) -> bytes:
        """Return the camera JPEG for the next action."""
        if self._current_frame is None:
            self._current_frame = self._capture_current_frame()
        return self._current_frame

    def start(self) -> None:
        while True:
            self._attempts += 1
            try:
                self._reset_simulator()
                self._initialize_attempt()
                self._staged_frame_count = 0
                if self.record_trajectory:
                    self._staged_frame_directory = start_recording()
                self._current_frame = self._capture_current_frame()
                return
            except BaseException as error:
                self.close(force=True)
                if not isinstance(error, client.SimulatorError) or self._attempts > EPISODE_RETRIES:
                    raise

    def restart_after_simulator_error(self, error: Exception) -> None:
        self.close(force=True)
        if not isinstance(error, client.SimulatorError) or self._attempts > EPISODE_RETRIES:
            raise error
        self.start()


@dataclass(kw_only=True, repr=False, eq=False)
class EpisodeRolloutSession(_SimulatorSession):
    _initial_distance: float = field(init=False)
    _poses: list[dict[str, list[float]]] = field(init=False)

    def _initialize_attempt(self) -> None:
        self._initial_distance = float(self.simulator_observation["goal_distance"])
        self._poses = [pose(self.simulator_observation)] if self.record_trajectory else []

    def is_finished(self) -> bool:
        return self._stopped or len(self._actions) >= MAX_ACTIONS

    def apply_action(self, action: int) -> None:
        if action != 0:
            self.simulator_observation = self._simulator.step(action)
            self._current_frame = self._capture_current_frame()
        if self.record_trajectory:
            self._poses.append(pose(self.simulator_observation))
        self._actions.append(action)

    def get_result(self) -> EpisodeSessionResult:
        metrics = episode_metrics(
            stopped=self._stopped,
            final_distance=float(self.simulator_observation["goal_distance"]),
            initial_distance=self._initial_distance,
            path_length=float(self.simulator_observation["path_length"]),
            action_count=len(self._actions),
            success_distance=self.success_distance,
        )
        result = {
            "object_category": self.episode_spec.object_category,
            "actions": list(self._actions),
            **({"poses": list(self._poses)} if self.record_trajectory and not metrics["success"] else {}),
            **metrics,
        }
        return EpisodeSessionResult(
            result, None if metrics["success"] else self._staged_frame_directory, self._staged_frame_count,
        )


@dataclass(kw_only=True, repr=False, eq=False)
class EpisodeDaggerSession(_SimulatorSession):
    _original_rollout_actions: list[int] = field(init=False)
    _action_sources: list[str] = field(init=False)
    _budgeted_action_attempt_count: int = field(init=False)
    _sparse_recovery_actions_left: int = field(init=False)
    _previous_action_source: str | None = field(init=False)
    _last_policy_position: tuple[float, ...] | None = field(init=False)
    _recent_step_distances: tuple[float, ...] = field(init=False)
    _failure_reason: str | None = field(init=False)
    _force_close = True
    output_directory: Path
    original_rollout: dict[str, Any]
    record_trajectory: bool = field(init=False, default=True)

    def __post_init__(self) -> None:
        actions = self.original_rollout["result"]["actions"]
        # Reconstruct the failed rollout up to its endpoint, excluding its rejected End.
        self._original_rollout_actions = actions[:-1] if actions[-1] == 0 else actions

    def _start_sparse_recovery(self) -> None:
        self._sparse_recovery_actions_left = INTERVENTION_ACTIONS
        self._recent_step_distances = ()
        self._last_policy_position = None

    def _initialize_attempt(self) -> None:
        self._action_sources = []
        self._budgeted_action_attempt_count = 0
        self._previous_action_source = None
        self._failure_reason = None
        self._start_sparse_recovery()

    @property
    def _next_action_source(self) -> str:
        """Follow the saved rollout, alternate recovery and policy, then finish by shortest path."""
        if len(self._actions) < len(self._original_rollout_actions):
            return "original_rollout"
        if self._budgeted_action_attempt_count >= MAX_ACTIONS:
            return DAGGER_FINAL_SHORTEST_PATH
        if self._sparse_recovery_actions_left:
            return DAGGER_SPARSE_RECOVERY
        return "agent"

    def _capture_current_frame(self) -> bytes:
        if self._next_action_source == "original_rollout":
            frame = self.original_rollout["frames"][len(self._actions)]
            return read_frame(self.output_directory, frame)
        return super()._capture_current_frame()

    def _update_stall_detection(self, previous_observation: client.SimulatorTelemetry) -> None:
        before = tuple(previous_observation["position"])
        after = tuple(self.simulator_observation["position"])
        if len(before) != 3 or len(after) != 3 or not all(math.isfinite(v) for v in before + after):
            raise ValueError("agent window requires finite XYZ positions")
        if self._last_policy_position is not None and self._last_policy_position != before:
            raise ValueError("discontinuous agent window")
        self._last_policy_position = after
        distances = (*self._recent_step_distances, distance_xyz(before, after))[-STUCK_WINDOW:]
        self._recent_step_distances = distances
        if len(distances) == STUCK_WINDOW and sum(distances) <= STUCK_TRAVEL_M:
            self._start_sparse_recovery()

    def is_finished(self) -> bool:
        return bool(self._failure_reason or self._stopped)

    def accepts_action(self, action: int) -> bool:
        if action == 0 and self._next_action_source == "agent":
            return self.simulator_observation["goal_distance"] < self.success_distance
        return True

    def get_dagger_specs(self) -> DaggerSpecs | None:
        action_source = self._next_action_source
        if action_source == "original_rollout":
            action = self._original_rollout_actions[len(self._actions)]
        elif action_source == "agent":
            action = None
        else:
            # Start a fresh oracle on entry to sparse recovery or the final shortest path.
            oracle = self._simulator.get_oracle_action(
                success_distance=self.success_distance, reset_oracle=action_source != self._previous_action_source,
            )
            if oracle.get("failure"):
                self._failure_reason = oracle["failure"]
                return None
            action = oracle["action"]
            if action == 0 and not self.simulator_observation["goal_distance"] < self.success_distance:
                raise ValueError("DAgger oracle returned End outside the success threshold")

        self._previous_action_source = action_source
        # The final shortest path bypasses the model but still needs a frame for trajectory GD.
        self.get_current_frame()
        return DaggerSpecs(action, action_source == DAGGER_FINAL_SHORTEST_PATH)

    def apply_action(self, action: int) -> None:
        action_source = self._next_action_source
        if action_source in ("agent", DAGGER_SPARSE_RECOVERY):
            is_rejected_end = not self.accepts_action(action)
            self._budgeted_action_attempt_count += 1
            if is_rejected_end:
                # A rejected End spends one attempt and keeps the current pose and frame.
                self._start_sparse_recovery()
                return

        previous_observation = self.simulator_observation
        if action_source == "original_rollout":
            poses = self.original_rollout["result"]["poses"]
            check_pose(previous_observation, poses[len(self._actions)])
        self.simulator_observation = (
            {**previous_observation, "collided": False} if action == 0 else self._simulator.step(action)
        )
        if action_source == "original_rollout":
            check_pose(self.simulator_observation, poses[len(self._actions) + 1])

        self._actions.append(action)
        self._action_sources.append("agent" if action_source == "original_rollout" else action_source)
        self._current_frame = None
        if action != 0 and action_source == DAGGER_SPARSE_RECOVERY:
            self._sparse_recovery_actions_left -= 1
        elif action != 0 and action_source == "agent":
            self._update_stall_detection(previous_observation)

    def get_result(self) -> EpisodeSessionResult:
        if self._failure_reason:
            result = dict(status="skipped", failure_reason=self._failure_reason, actions=[], action_sources=[])
        else:
            result = dict(status="success", actions=list(self._actions), action_sources=list(self._action_sources))
        original_frames = self.original_rollout["frames"][:len(self._original_rollout_actions)]
        return EpisodeSessionResult(
            result, self._staged_frame_directory, self._staged_frame_count, tuple(original_frames),
        )


EpisodeSession = EpisodeRolloutSession | EpisodeDaggerSession
