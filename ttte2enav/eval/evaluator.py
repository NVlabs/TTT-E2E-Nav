# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
import gc
from pathlib import Path

import torch

from .config import EvalConfig
from .episode.session import EpisodeDaggerSession, EpisodeRolloutSession, EpisodeSession, get_loss_mask
from .episode.stream import (
    EpisodeStreamingLoader, EpisodeStreamState, EvalStatesManager, batch_pending_streams, load_pending_worker_streams,
)
from .episode.recording import iter_recorded_turns
from .policy.worker import BatchedPolicyState, PolicyRawInput, WorkerPolicy
from .simulator.client import SimulatorError, SimulatorFactory
from .util import capture_step_error, report_episode_failure


def prepare_next_episode(
    policy: WorkerPolicy,
    loader: EpisodeStreamingLoader,
    stream_state: EpisodeStreamState,
    *,
    state_manager: EvalStatesManager,
    eval_config: EvalConfig,
    open_simulator: SimulatorFactory,
    batched_policy_state: BatchedPolicyState,
    finished_session: EpisodeSession | None = None,
) -> tuple[BatchedPolicyState, EpisodeStreamState, EpisodeSession | None]:
    """Return the policy state, stream state, and next session after saving any finished result."""
    if finished_session is not None:
        try:
            stream_state = state_manager.save_rollout_or_dagger(
                stream_state,
                finished_session.get_result(),
                is_dagger=isinstance(finished_session, EpisodeDaggerSession),
            )
        finally:
            finished_session.close()

    stream_id = stream_state.stream_id
    rollout, dagger = stream_state.rollout, stream_state.dagger_trajectory
    is_rollout_finished = rollout is not None
    is_rollout_successful = is_rollout_finished and bool(rollout["result"]["success"])
    is_dagger_finished = dagger is not None
    is_dagger_successful = is_dagger_finished and dagger["status"] == "success"

    index = stream_state.next_episode_index
    episode_count = loader.episode_count(stream_state)

    def ttt_enabled_for_episode(episode_index: int) -> bool:
        return eval_config.trajectory_gd_lr > 0 and episode_index + 1 < episode_count

    episode_needs_ttt = is_rollout_finished and not is_rollout_successful and ttt_enabled_for_episode(index)
    if episode_needs_ttt and not is_dagger_finished:
        # Continue the failed episode at the same index until DAgger finishes.
        return batched_policy_state, stream_state, EpisodeDaggerSession(
            open_simulator=open_simulator,
            success_distance=eval_config.success_distance,
            episode_spec=loader.episode_at(stream_state),
            output_directory=state_manager.episode_output_directory(stream_id, index),
            original_rollout=rollout,
        )

    episode_ready_to_advance = is_rollout_finished or is_dagger_finished
    if episode_ready_to_advance:
        if is_dagger_successful:
            index_in_batch = stream_state.batch_index()
            directory = state_manager.episode_output_directory(stream_id, index)
            updated_weights = policy.update_fast_weights_on_trajectory(
                loader.episode_at(stream_state).object_category,
                iter_recorded_turns(directory, dagger["frames"], dagger["actions"]),
                batched_policy_state.fast_weights_for_stream(index_in_batch),
                loss_mask=get_loss_mask(dagger),
                trajectory_gd_lr=eval_config.trajectory_gd_lr,
            )
            batched_policy_state.update_fast_weights_for_stream(index_in_batch, updated_weights)
        stream_state = state_manager.snapshot_and_advance_index(
            stream_state,
            keep_fast_weights=index + 1 < episode_count,
            updated_policy_state=batched_policy_state if is_dagger_successful else None,
        )
        index = stream_state.next_episode_index

    if index == episode_count:
        return batched_policy_state, stream_state, None

    return batched_policy_state, stream_state, EpisodeRolloutSession(
        open_simulator=open_simulator,
        success_distance=eval_config.success_distance,
        episode_spec=loader.episode_at(stream_state),
        record_trajectory=ttt_enabled_for_episode(index),
    )


@contextmanager
def open_episode_stream_batch(
    policy: WorkerPolicy,
    loader: EpisodeStreamingLoader,
    stream_states_by_stream_id: dict[str, EpisodeStreamState],
    *,
    eval_config: EvalConfig,
    open_simulator: SimulatorFactory,
    state_manager: EvalStatesManager,
) -> Generator[
    tuple[BatchedPolicyState | None, dict[str, EpisodeSession], dict[str, EpisodeStreamState], list[str]],
    None,
    None,
]:
    sessions_by_stream_id: dict[str, EpisodeSession] = {}
    try:
        batched_policy_state = policy.initialize_batched_policy_state(
            len(stream_states_by_stream_id),
            (
                (state.batch_index(), state_manager.load_fast_weights(state))
                for state in stream_states_by_stream_id.values()
            ),
        )
        torch.cuda.synchronize(policy.device)
    except Exception as error:
        failures = [report_episode_failure(stream_id, error) for stream_id in stream_states_by_stream_id]
        yield None, sessions_by_stream_id, {}, failures
        return

    failures: list[str] = []
    active_stream_states_by_stream_id: dict[str, EpisodeStreamState] = {}
    try:
        for stream_id, stream_state in stream_states_by_stream_id.items():
            try:
                stream_state = state_manager.restore_current_episode(stream_state)
                batched_policy_state, stream_state, session = prepare_next_episode(
                    policy,
                    loader,
                    stream_state,
                    state_manager=state_manager,
                    eval_config=eval_config,
                    open_simulator=open_simulator,
                    batched_policy_state=batched_policy_state,
                )
                if session is None:
                    continue
                torch.cuda.synchronize(policy.device)
                session.start()
                sessions_by_stream_id[stream_id] = session
                active_stream_states_by_stream_id[stream_id] = stream_state
            except Exception as error:
                failures.append(report_episode_failure(stream_id, error))

        yield batched_policy_state, sessions_by_stream_id, active_stream_states_by_stream_id, failures
    finally:
        for session in sessions_by_stream_id.values():
            session.close(force=True)


def eval_one_episode_stream_batch(
    policy: WorkerPolicy,
    loader: EpisodeStreamingLoader,
    stream_states_by_stream_id: dict[str, EpisodeStreamState],
    *,
    eval_config: EvalConfig,
    open_simulator: SimulatorFactory,
    state_manager: EvalStatesManager,
) -> list[str]:
    """Evaluate a batch of independent episode streams on one model worker."""
    with open_episode_stream_batch(
        policy, loader, stream_states_by_stream_id,
        eval_config=eval_config, open_simulator=open_simulator, state_manager=state_manager,
    ) as (batched_policy_state, sessions_by_stream_id, stream_states_by_stream_id, failures):
        if batched_policy_state is None:
            return failures

        def drop_stream_with_error(stream_id: str, error: Exception) -> None:
            session = sessions_by_stream_id.pop(stream_id)
            del stream_states_by_stream_id[stream_id]
            with capture_step_error() as close_errors:
                session.close(force=True)
            failure = close_errors[0] if close_errors else error
            failures.append(report_episode_failure(stream_id, failure))

        def handle_stream_step_error(
            batched_policy_state: BatchedPolicyState, stream_id: str, error: Exception,
        ) -> BatchedPolicyState:
            batched_policy_state = batched_policy_state.reset_stream(stream_states_by_stream_id[stream_id].batch_index())
            if isinstance(error, SimulatorError):
                try:
                    sessions_by_stream_id[stream_id].restart_after_simulator_error(error)
                except Exception as retry_error:
                    error = retry_error
                else:
                    return batched_policy_state
            drop_stream_with_error(stream_id, error)
            return batched_policy_state

        while sessions_by_stream_id:
            # Collect policy inputs and final shortest-path oracle actions.
            batched_policy_input: list[PolicyRawInput] = []
            actions_by_stream_id: dict[str, int] = {}
            for stream_id, session in tuple(sessions_by_stream_id.items()):
                with capture_step_error() as errors:
                    forced_action_id = None
                    # DAgger can prescribe the next action. A normal rollout lets the model choose.
                    if isinstance(session, EpisodeDaggerSession):
                        dagger_specs = session.get_dagger_specs()
                        if dagger_specs is None:
                            # The oracle failed. Save the skipped DAgger result at the end of this pass.
                            continue
                        if dagger_specs.is_final_shortest_path:
                            # The oracle controls the rest of the episode, so no model forward pass is needed.
                            # Send its action straight to the simulator.
                            assert dagger_specs.prescribed_action is not None
                            actions_by_stream_id[stream_id] = dagger_specs.prescribed_action
                            continue
                        # Feed prescribed prefix and recovery actions into model history.
                        forced_action_id = dagger_specs.prescribed_action
                    jpeg = session.get_current_frame()
                    batched_policy_input.append(PolicyRawInput(
                        stream_id, session.episode_spec.object_category, jpeg,
                        stream_states_by_stream_id[stream_id].batch_index(), forced_action_id,
                    ))
                if errors:
                    batched_policy_state = handle_stream_step_error(
                        batched_policy_state, stream_id, errors.pop(),
                    )

            # The model runs on a subset, but a batch failure cannot identify a bad stream.
            with capture_step_error() as model_errors:
                if batched_policy_input:
                    batched_policy_state, predictions_by_stream_id = policy.predict_batched_actions(
                        batched_policy_state, batched_policy_input,
                    )
                    accepted_stream_ids = set()
                    for stream_id in predictions_by_stream_id:
                        action_id = predictions_by_stream_id[stream_id].action_id
                        actions_by_stream_id[stream_id] = action_id
                        session = sessions_by_stream_id[stream_id]
                        # Keep a premature DAgger End out of model history.
                        if not isinstance(session, EpisodeDaggerSession) or session.accepts_action(action_id):
                            accepted_stream_ids.add(stream_id)
                    batched_policy_state = policy.apply_batched_turn_acceptance(
                        batched_policy_state, predictions_by_stream_id, accepted_stream_ids,
                    )
                    del predictions_by_stream_id
                    batched_policy_input.clear()
                torch.cuda.synchronize(policy.device)
            if model_errors:
                model_error = model_errors.pop()
                for stream_id in tuple(sessions_by_stream_id):
                    drop_stream_with_error(stream_id, model_error)
                break

            # Step every ready simulator before opening any successor episode.
            for stream_id, session in tuple(sessions_by_stream_id.items()):
                if stream_id in actions_by_stream_id:
                    with capture_step_error() as errors:
                        session.apply_action(actions_by_stream_id[stream_id])
                    if errors:
                        batched_policy_state = handle_stream_step_error(
                            batched_policy_state, stream_id, errors.pop(),
                        )

            # Save finished episodes and open their successors.
            for stream_id, session in tuple(sessions_by_stream_id.items()):
                try:
                    if not session.is_finished():
                        continue
                    # The finished session's cache is no longer needed, even if saving fails.
                    batched_policy_state = batched_policy_state.reset_stream(stream_states_by_stream_id[stream_id].batch_index())
                    batched_policy_state, stream_states_by_stream_id[stream_id], next_session = prepare_next_episode(
                        policy,
                        loader,
                        stream_states_by_stream_id[stream_id],
                        state_manager=state_manager,
                        eval_config=eval_config,
                        open_simulator=open_simulator,
                        batched_policy_state=batched_policy_state,
                        finished_session=session,
                    )
                    if next_session is None:
                        print(f"Episode stream {stream_id} complete", flush=True)
                    else:
                        torch.cuda.synchronize(policy.device)
                        next_session.start()
                except Exception as error:
                    # Release the dropped stream's KV cache before the batch ends.
                    batched_policy_state = batched_policy_state.reset_stream(stream_states_by_stream_id[stream_id].batch_index())
                    drop_stream_with_error(stream_id, error)
                    continue
                if next_session is None:
                    del sessions_by_stream_id[stream_id], stream_states_by_stream_id[stream_id]
                else:
                    sessions_by_stream_id[stream_id] = next_session

    return failures


@dataclass(frozen=True)
class Evaluator:
    """Run episode stream batches with a worker's eval config and simulator factory."""

    eval_config: EvalConfig
    open_simulator: SimulatorFactory

    def eval_episode_streams_by_batch(
        self,
        directory: str | Path,
        rank: int,
        *,
        worker_gpu_count: int,
        episode_stream_batch_size: int,
    ) -> None:
        """Evaluate the episode streams assigned to one model worker."""
        state_manager = EvalStatesManager(directory)
        pending_stream_states, loader = load_pending_worker_streams(
            self.eval_config, state_manager, rank=rank, worker_gpu_count=worker_gpu_count,
        )

        if pending_stream_states:
            policy = WorkerPolicy(self.eval_config)
            failed_stream_count = 0
            for stream_states_by_stream_id in batch_pending_streams(pending_stream_states, episode_stream_batch_size):
                failed_stream_count += len(eval_one_episode_stream_batch(
                    policy,
                    loader,
                    stream_states_by_stream_id,
                    eval_config=self.eval_config,
                    open_simulator=self.open_simulator,
                    state_manager=state_manager,
                ))
                gc.collect()
                torch.cuda.empty_cache()

            if failed_stream_count:
                raise RuntimeError(f"GPU {rank}: {failed_stream_count} episode streams failed")

        print(f"GPU {rank}: assigned episode streams complete", flush=True)
