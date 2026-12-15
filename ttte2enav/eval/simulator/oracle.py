# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import TYPE_CHECKING, Dict, List, NamedTuple, Optional, Tuple, cast

if TYPE_CHECKING:
    import habitat_sim
    import numpy as np

    from typing import TypedDict

    class OracleResponse(TypedDict, total=False):
        """A prescribed action or a failure reported by the oracle."""

        action: int
        failure: str


def leveling_actions(pitch_radians: float) -> List[int]:
    # Use the actual sensor pitch because look actions can hit the native pitch limits.
    pitch = (pitch_radians + math.pi) % (2 * math.pi) - math.pi
    turns = int(round(pitch / math.radians(30.0)))
    if abs(pitch - math.radians(30.0) * turns) > 1e-3:
        raise RuntimeError('sensor pitch is not on the native 30-degree grid')
    return [5 if turns > 0 else 4] * abs(turns)


class OracleState(NamedTuple):
    leveling: Tuple[int, ...]
    level_index: int
    follower: Optional["habitat_sim.GreedyGeodesicFollower"]
    target: Optional["np.ndarray"]
    visits: Dict[Tuple[float, ...], int]


class OracleStep(NamedTuple):
    response: "OracleResponse"
    oracle_state: OracleState


class OracleExpert:
    def __init__(
        self,
        simulator: 'habitat_sim.Simulator',
        query: Optional['habitat_sim.MultiGoalShortestPath'],
        success_distance: float,
    ) -> None:
        if not math.isfinite(success_distance) or success_distance <= 0:
            raise ValueError('invalid oracle success distance')
        self.simulator, self.query, self.radius = simulator, query, success_distance

    def _camera_pitch(self) -> float:
        rotation = self.simulator.get_agent(0)._sensors['rgb'].node.rotation
        return 2. * math.atan2(float(rotation.vector[0]), float(rotation.scalar))

    @staticmethod
    def _pose_action_key(state: 'habitat_sim.AgentState', action: int) -> Tuple[float, ...]:
        """Make a dictionary key for counting repeated pose-action pairs.

        Input is the robot state before movement and the proposed action ID.
        Return a tuple of XYZ rounded to centimeters, normalized quaternion
        components rounded to three decimals, and the action ID. Equivalent
        rotations q and -q use the same sign.
        """
        from habitat_sim.utils.common import quat_to_coeffs

        coefficients = list(map(float, quat_to_coeffs(state.rotation)))
        norm = math.sqrt(sum(value * value for value in coefficients))
        coefficients = [value / norm for value in coefficients]
        pivot = next(value for value in reversed(coefficients) if abs(value) > 1e-3)
        sign = 1. if pivot > 0 else -1.
        position = tuple(round(float(value), 2) for value in state.position)
        rotation_xyzw = tuple(round(sign * value, 3) for value in coefficients)
        return position + rotation_xyzw + (action,)

    def _detect_pose_action_loop(
        self, state: 'habitat_sim.AgentState', action: int, oracle_state: OracleState,
    ) -> Tuple[bool, OracleState]:
        """Detect an oracle that may be stuck instead of making progress.

        A blocked move can leave the robot in place, and a cycle of moves can
        return it to an earlier pose. Repeating the same action from that pose
        suggests the follower is stuck. Count each (rounded position, rounded
        rotation, action ID) within the intervention. Flag a loop on the 41st
        occurrence, including visits separated by other actions.
        """
        key = self._pose_action_key(state, action)
        visits = oracle_state.visits.get(key, 0) + 1
        oracle_state = oracle_state._replace(visits={**oracle_state.visits, key: visits})
        return visits > 40, oracle_state

    def initial_state(self) -> OracleState:
        return OracleState(tuple(leveling_actions(self._camera_pitch())), 0, None, None, {})

    def next_action(self, oracle_state: OracleState) -> OracleStep:
        import habitat_sim

        if oracle_state.level_index < len(oracle_state.leveling):
            index = oracle_state.level_index
            return OracleStep(
                {"action": oracle_state.leveling[index]}, oracle_state._replace(level_index=index + 1),
            )
        rotation = self.simulator.get_agent(0)._sensors['rgb'].node.rotation
        if abs(float(rotation.scalar)) < 1. - 1e-5:
            return OracleStep({"failure": 'camera_leveling_failed'}, oracle_state)
        state = self.simulator.get_agent(0).get_state()
        if self.query is None:
            return OracleStep({"failure": 'unreachable_goal'}, oracle_state)
        self.query.requested_start = state.position
        if not self.simulator.pathfinder.find_path(self.query):
            return OracleStep({"failure": 'unreachable_goal'}, oracle_state)
        distance = float(self.query.geodesic_distance)
        if not math.isfinite(distance):
            return OracleStep({"failure": 'unreachable_goal'}, oracle_state)
        if distance < self.radius:
            return OracleStep({"action": 0}, oracle_state)
        follower = oracle_state.follower
        if follower is None:
            # Use the path endpoint as the target. Copy it before another query overwrites the buffer.
            target = self.query.points[-1].copy()
            follower = habitat_sim.GreedyGeodesicFollower(
                pathfinder=self.simulator.pathfinder,
                agent=self.simulator.get_agent(0),
                goal_radius=self.radius,
                stop_key=0,
                forward_key=1,
                left_key=2,
                right_key=3,
            )
            oracle_state = oracle_state._replace(follower=follower, target=target)
        else:
            # A follower and its target are stored together.
            target = cast("np.ndarray", oracle_state.target)
        try:
            action = int(follower.next_action_along(target))
        except habitat_sim.errors.GreedyFollowerError:
            return OracleStep({"failure": 'planner_failure'}, oracle_state)
        if action == 0:
            return OracleStep({"failure": 'oracle_stop_outside_success_threshold'}, oracle_state)
        if action not in (1, 2, 3):
            raise ValueError('oracle returned an invalid native action')
        is_loop, oracle_state = self._detect_pose_action_loop(state, action, oracle_state)
        if is_loop:
            return OracleStep({"failure": 'oracle_pose_action_loop'}, oracle_state)
        return OracleStep({"action": action}, oracle_state)
