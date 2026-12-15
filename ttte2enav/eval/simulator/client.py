# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import socket
from typing import TYPE_CHECKING, Any, BinaryIO, TypedDict, cast

import numpy as np

from ..config import FRAME_HEIGHT, FRAME_WIDTH, SIMULATOR_GEOMETRY, SIMULATOR_REQUEST_TIMEOUT_SECONDS


if TYPE_CHECKING:
    from .oracle import OracleResponse


class SimulatorTelemetry(TypedDict):
    """Metadata returned by simulator reset and movement commands."""

    position: list[float]  # XYZ in meters.
    rotation_xyzw: list[float]  # Quaternion coefficients in XYZW order.
    goal_distance: float
    path_length: float
    collisions: int
    collided: bool


class SimulatorError(RuntimeError):
    """A recoverable simulator subprocess or transport failure."""


class SimulatorClient:
    """One isolated session and RGB buffer in the shared renderer."""

    def __init__(
        self,
        work_dir: Path,
        scene_glb: Path,
        dataset_config: Path | None,
        *,
        simulator_socket: str,
        renderer_ready: Callable[[], None],
    ) -> None:
        if not simulator_socket:
            # A dedicated renderer GPU prevents RGB corruption.
            raise SimulatorError("evaluation requires a shared renderer on a dedicated GPU")
        self._stream: BinaryIO | None = None
        self._socket: socket.socket | None = None
        image_path = work_dir / "rgb.bin"
        with image_path.open("wb") as handle:
            handle.truncate(FRAME_WIDTH * FRAME_HEIGHT * 3)
        self._image = np.memmap(image_path, dtype=np.uint8, mode="r+",
                               shape=(FRAME_HEIGHT, FRAME_WIDTH, 3))
        try:
            self._socket = socket.socket(socket.AF_UNIX)
            self._socket.settimeout(SIMULATOR_REQUEST_TIMEOUT_SECONDS)
            renderer_ready()
            self._socket.connect(simulator_socket)
            self._stream = self._socket.makefile("rwb")
            config = {
                **SIMULATOR_GEOMETRY,
                "image_path": str(image_path), "scene_glb": str(scene_glb), "gpu_device_id": 0,
                **({"dataset_config": str(dataset_config)} if dataset_config is not None else {}),
            }
            ready = self._request({"args": config})
            if not ready.get("ready"):
                raise SimulatorError(f"pool simulator did not become ready: {ready}")
        except BaseException as error:
            self.close(force=True)
            if isinstance(error, SimulatorError):
                raise
            raise SimulatorError(f"shared simulator startup failed: {error}") from error

    def _receive(self) -> dict[str, Any]:
        try:
            raw = self._stream.readline()
        except (OSError, TimeoutError, socket.timeout) as error:
            raise SimulatorError(
                f"simulator response timed out or failed: {error}"
            ) from error
        if not raw:
            raise SimulatorError("shared simulator closed its connection without a response")
        try:
            value = json.loads(raw)
            if "error" in value:
                raise SimulatorError(value["error"])
            return value
        except json.JSONDecodeError as error:
            raise SimulatorError(
                f"simulator returned invalid JSON: {raw[-512:]!r}"
            ) from error

    def _request(self, value: dict[str, Any]) -> dict[str, Any]:
        try:
            self._stream.write(
                json.dumps(value, separators=(",", ":")).encode("utf-8") + b"\n"
            )
            self._stream.flush()
        except (BrokenPipeError, ConnectionError, OSError) as error:
            raise SimulatorError(f"simulator request failed: {error}") from error
        return self._receive()

    def reset(
        self, position: list[float], rotation_xyzw: list[float], goal_positions: list[list[float]],
    ) -> SimulatorTelemetry:
        return cast(SimulatorTelemetry, self._request({
            "command": "reset", "position": position, "rotation_xyzw": rotation_xyzw, "goal_positions": goal_positions,
        }))

    def step(self, action: int) -> SimulatorTelemetry:
        return cast(SimulatorTelemetry, self._request({"command": "step", "action": action}))

    def get_oracle_action(self, *, success_distance: float, reset_oracle: bool) -> OracleResponse:
        return cast("OracleResponse", self._request({
            "command": "oracle_action", "success_distance": success_distance, "reset_oracle": reset_oracle,
        }))

    def rgb(self) -> np.ndarray:
        return np.asarray(self._image).copy()

    def close(self, *, force: bool = False) -> None:
        try:
            if not force and self._stream is not None:
                try:
                    self._request({"command": "close"})
                except SimulatorError:
                    pass
        finally:
            try:
                if self._stream is not None:
                    self._stream.close()
            except (BrokenPipeError, OSError):
                pass
            if self._socket is not None:
                self._socket.close()
            self._stream = None
            self._socket = None


SimulatorFactory = Callable[[Path, Path, Path | None], SimulatorClient]
