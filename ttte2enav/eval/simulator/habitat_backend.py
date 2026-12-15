# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Generator, Mapping, NamedTuple, Optional, Sequence, Tuple, Union, cast

import numpy as np

if TYPE_CHECKING:
    import habitat_sim

    from ttte2enav.eval.simulator.client import SimulatorTelemetry
    from ttte2enav.eval.simulator.oracle import OracleExpert, OracleResponse, OracleState


ACTION_NAMES = {
    1: "move_forward",
    2: "turn_left",
    3: "turn_right",
    4: "look_up",
    5: "look_down",
}


def position_changed(before: Union[np.ndarray, Sequence[float]], after: Union[np.ndarray, Sequence[float]]) -> bool:
    """Return whether the agent translated between simulator observations."""
    return not np.array_equal(
        np.asarray(before, dtype=np.float64),
        np.asarray(after, dtype=np.float64),
    )


def same_island_goal_positions(
    pathfinder: 'habitat_sim.PathFinder', position: Union[np.ndarray, Sequence[float]], goals: np.ndarray,
) -> np.ndarray:
    """Discard goals that cannot share a navigable component with the agent."""
    # Habitat-Web pinned Habitat-Sim PathFinder.cpp
    # IslandSystem::islandRadius stores one radius per connected component and
    # returns that same value for every polygon in it.
    start_radius = float(pathfinder.island_radius(position))
    radii = np.asarray(
        [pathfinder.island_radius(goal) for goal in goals], dtype=np.float64
    )
    return goals[radii == start_radius]


def query_goal_distance(
    pathfinder: 'habitat_sim.PathFinder', query: 'habitat_sim.MultiGoalShortestPath',
    position: Union[np.ndarray, Sequence[float]],
) -> float:
    """Find the distance to the nearest reachable goal."""
    query.requested_start = np.asarray(position, dtype=np.float32)
    if not pathfinder.find_path(query):
        return float("inf")
    return float(query.geodesic_distance)


def require_agent_runtime_navmesh(
    simulator: "habitat_sim.Simulator",
    *,
    agent_height: float,
    agent_radius: float,
    context: str,
) -> "habitat_sim.PathFinder":
    """Return the active pathfinder after validating its agent dimensions."""
    pathfinder = simulator.pathfinder
    if not pathfinder.is_loaded:
        raise RuntimeError(f"{context}: Habitat did not initialize a navmesh")
    settings = pathfinder.nav_mesh_settings
    actual_height = float(settings.agent_height)
    actual_radius = float(settings.agent_radius)
    # Habitat-Sim PathFinder.h defines agent radius as walkable-area
    # erosion and agent height as clearance. PIRLNav commit 8235b0e fixes its
    # HM3D ObjectNav agent at height=0.88 m and radius=0.18 m; the active
    # pathfinder must retain the task-configured values after initialization.
    if not (
        math.isclose(actual_height, float(agent_height), abs_tol=1e-5)
        and math.isclose(actual_radius, float(agent_radius), abs_tol=1e-5)
    ):
        raise RuntimeError(
            f"{context}: active navmesh uses height={actual_height} and "
            f"radius={actual_radius}, expected height={float(agent_height)} "
            f"and radius={float(agent_radius)}"
        )
    return pathfinder


def init_hm3d_sim(args: SimpleNamespace) -> 'habitat_sim.Simulator':
    """Create an RGB-only Habitat simulator with PIRLNav's ObjectNav geometry.

    PIRLNav 8235b0e, configs/tasks/objectnav_hm3d.yaml specifies the body
    dimensions, RGB camera geometry, movement increments, and sliding disabled.
    Its pinned Habitat-Lab 0f454f6, habitat/config/default.py sets
    SIMULATOR.HABITAT_SIM_V0.ENABLE_PHYSICS to False.
    """
    import habitat_sim

    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = str(args.scene_glb)
    backend.scene_dataset_config_file = str(args.dataset_config)
    backend.enable_physics = False
    backend.gpu_device_id = args.gpu_device_id
    backend.requires_textures = True
    backend.allow_sliding = False

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    rgb.resolution = [args.height, args.width]
    rgb.position = [0.0, args.camera_height, 0.0]
    rgb.hfov = args.hfov

    agent = habitat_sim.agent.AgentConfiguration()
    agent.height = args.agent_height
    agent.radius = args.agent_radius
    agent.sensor_specifications = [rgb]
    agent.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec("move_forward", habitat_sim.agent.ActuationSpec(amount=args.forward_step)),
        "turn_left": habitat_sim.agent.ActionSpec("turn_left", habitat_sim.agent.ActuationSpec(amount=args.turn_angle)),
        "turn_right": habitat_sim.agent.ActionSpec("turn_right", habitat_sim.agent.ActuationSpec(amount=args.turn_angle)),
        "look_up": habitat_sim.agent.ActionSpec("look_up", habitat_sim.agent.ActuationSpec(amount=args.turn_angle)),
        "look_down": habitat_sim.agent.ActionSpec("look_down", habitat_sim.agent.ActuationSpec(amount=args.turn_angle)),
    }
    simulator = habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent]))
    require_agent_runtime_navmesh(
        simulator,
        agent_height=args.agent_height,
        agent_radius=args.agent_radius,
        context=f"HM3D rollout scene {Path(args.scene_glb).stem}",
    )
    return simulator


def init_mp3d_sim(args: SimpleNamespace) -> 'habitat_sim.Simulator':
    """Create an RGB-only Habitat simulator with Habitat-Web's ObjectNav geometry.

    Habitat-Web bdb883e, configs/tasks/objectnav_mp3d_il_thda.yaml
    specifies the body dimensions, RGB camera geometry, movement increments,
    and sliding disabled. Its habitat/config/default.py sets
    SIMULATOR.HABITAT_SIM_V0.ENABLE_PHYSICS to False.
    """
    import habitat_sim

    rgb = habitat_sim.SensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = [args.height, args.width]
    rgb.position = [0.0, args.camera_height, 0.0]
    rgb.parameters["hfov"] = str(args.hfov)

    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = args.scene_glb
    backend.gpu_device_id = args.gpu_device_id
    backend.enable_physics = False
    backend.allow_sliding = False

    agent = habitat_sim.AgentConfiguration()
    agent.height = args.agent_height
    agent.radius = args.agent_radius
    agent.sensor_specifications = [rgb]
    agent.action_space = {
        "move_forward": habitat_sim.ActionSpec("move_forward", habitat_sim.ActuationSpec(amount=args.forward_step)),
        "turn_left": habitat_sim.ActionSpec("turn_left", habitat_sim.ActuationSpec(amount=args.turn_angle)),
        "turn_right": habitat_sim.ActionSpec("turn_right", habitat_sim.ActuationSpec(amount=args.turn_angle)),
        "look_up": habitat_sim.ActionSpec("look_up", habitat_sim.ActuationSpec(amount=args.turn_angle)),
        "look_down": habitat_sim.ActionSpec("look_down", habitat_sim.ActuationSpec(amount=args.turn_angle)),
    }
    simulator = habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent]))
    settings = habitat_sim.NavMeshSettings()
    settings.set_defaults()
    settings.agent_height = args.agent_height
    settings.agent_radius = args.agent_radius
    # Habitat-Web bdb883e habitat_simulator.py::_initialize_THDA_scene
    # recomputes navmeshes with the configured 0.88 m / 0.18 m agent settings.
    if not simulator.recompute_navmesh(simulator.pathfinder, settings, True):
        simulator.close()
        raise RuntimeError("failed to build the Habitat-Web MP3D agent navmesh")
    return simulator


def init_sim(args: SimpleNamespace) -> 'habitat_sim.Simulator':
    dataset = os.environ["ROLLOUT_DATASET"]
    if dataset == "mp3d":
        return init_mp3d_sim(args)
    if dataset in ("hm3d-v1", "hm3d-v2"):
        return init_hm3d_sim(args)
    raise ValueError("Unknown rollout dataset: %s" % dataset)


class GoalDistanceCache(NamedTuple):
    position: Optional[np.ndarray]
    distance: Optional[float]


class _HabitatSession:
    """Own one Habitat episode, its RGB buffer, and its running measurements."""

    def __init__(self, args: SimpleNamespace) -> None:
        self._image = np.memmap(args.image_path, dtype=np.uint8, mode="r+", shape=(args.height, args.width, 3))
        self._simulator = init_sim(args)
        self._path_length = 0.0
        self._collisions = 0
        self._goal_distance_query: Optional["habitat_sim.MultiGoalShortestPath"] = None
        self._distance_cache = GoalDistanceCache(None, None)
        self._oracle_expert: Optional["OracleExpert"] = None
        self._oracle_state: Optional["OracleState"] = None

    def _write_frame_and_get_telemetry(
        self, observations: Dict[str, Any], collided: bool = False,
    ) -> "SimulatorTelemetry":
        from habitat_sim.utils.common import quat_to_coeffs

        self._image[:] = np.asarray(observations["rgb"])[..., :3].astype(np.uint8, copy=False)
        state = self._simulator.get_agent(0).get_state()
        position = np.asarray(state.position, dtype=np.float64)
        # Reuse the distance while position is unchanged. MP3D path queries are expensive.
        cache = self._distance_cache
        if cache.position is None or position_changed(cache.position, position):
            query = self._goal_distance_query
            distance = float("inf") if query is None else query_goal_distance(self._simulator.pathfinder, query, position)
            cache = self._distance_cache = GoalDistanceCache(position.copy(), distance)
        return {
            "position": position.astype(float, copy=False).tolist(),
            "rotation_xyzw": quat_to_coeffs(state.rotation).astype(float).tolist(),
            "goal_distance": cast(float, cache.distance),
            "path_length": self._path_length,
            "collisions": self._collisions,
            "collided": bool(collided),
        }

    def reset(
        self, position: Sequence[float], rotation_xyzw: Sequence[float],
        goal_positions: Sequence[Sequence[float]],
    ) -> "SimulatorTelemetry":
        import habitat_sim
        from habitat_sim.utils.common import quat_from_coeffs

        self._oracle_expert = self._oracle_state = None
        goals = np.asarray(goal_positions, dtype=np.float32)
        if goals.ndim != 2 or goals.shape[1] != 3 or not len(goals):
            raise ValueError("reset requires non-empty XYZ goal_positions")
        state = habitat_sim.AgentState()
        state.position = np.asarray(position, dtype=np.float32)
        state.rotation = quat_from_coeffs(rotation_xyzw)
        self._simulator.get_agent(0).set_state(state, reset_sensors=True)
        reachable_goals = same_island_goal_positions(self._simulator.pathfinder, state.position, goals)
        self._goal_distance_query = None
        if len(reachable_goals):
            # Habitat-Web habitat_simulator.py::geodesic_distance reuses a query for the episode.
            self._goal_distance_query = habitat_sim.MultiGoalShortestPath()
            self._goal_distance_query.requested_ends = reachable_goals
        self._path_length = 0.0
        self._collisions = 0
        self._distance_cache = GoalDistanceCache(None, None)
        return self._write_frame_and_get_telemetry(self._simulator.get_sensor_observations())

    def step(self, action: int) -> "SimulatorTelemetry":
        action_name = ACTION_NAMES.get(action)
        if action_name is None:
            raise ValueError("invalid ObjectNav movement action %d" % action)
        before = np.asarray(self._simulator.get_agent(0).get_state().position, dtype=np.float64)
        observations = self._simulator.step(action_name)
        after = np.asarray(self._simulator.get_agent(0).get_state().position, dtype=np.float64)
        self._path_length += float(np.linalg.norm(after - before))
        collided = bool(observations.get("collided", False))
        self._collisions += int(collided)
        return self._write_frame_and_get_telemetry(observations, collided)

    def get_oracle_action(self, success_distance: float, reset_oracle: bool) -> "OracleResponse":
        from ttte2enav.eval.simulator.oracle import OracleExpert

        if self._oracle_expert is None or reset_oracle:
            self._oracle_expert = OracleExpert(self._simulator, self._goal_distance_query, success_distance)
            self._oracle_state = self._oracle_expert.initial_state()
        elif self._oracle_expert.radius != success_distance:
            raise ValueError("oracle success distance changed within an episode")
        # The expert and its state are initialized together.
        oracle_state = cast("OracleState", self._oracle_state)
        response, self._oracle_state = self._oracle_expert.next_action(oracle_state)
        return response

    def close(self) -> None:
        self._simulator.close()


def simulator_session(args: SimpleNamespace) -> Generator[Mapping[str, Any], Dict[str, Any], None]:
    session = _HabitatSession(args)
    try:
        response: Mapping[str, Any] = {"ready": True}
        while True:
            request = yield response
            command = request["command"]
            if command == "close":
                yield {"closed": True}
                break
            if command == "reset":
                response = session.reset(request["position"], request["rotation_xyzw"], request["goal_positions"])
            elif command == "step":
                response = session.step(int(request["action"]))
            elif command == "oracle_action":
                response = session.get_oracle_action(float(request["success_distance"]), request.get("reset_oracle", False))
            else:
                raise ValueError("unknown command %r" % command)
    finally:
        session.close()
