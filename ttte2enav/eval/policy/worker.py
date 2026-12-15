# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

import torch
from transformers import AutoProcessor

from ttte2enav.data.episode_encoding import allowed_tokens_by_action_prefix, get_action_token_sequences
from ttte2enav.model.attention import _LayerKVCache, ModelKVCache
from ttte2enav.model import trajectory_gd
from ttte2enav.model.model import TTTE2ENavForConditionalGeneration
from ttte2enav.eval.config import (
    ATTENTION_IMPLEMENTATION, EvalConfig, ttt_checkpoint_config,
)

from . import util
from .turn_encoding import TurnEncoder


@dataclass
class TokenizedTurnInput:
    """New tokens and their turn-local positions for one model forward."""

    index_in_batch: int
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    visual_features: torch.Tensor | None = None


@dataclass(frozen=True)
class PolicyRawInput:
    episode_stream_id: str
    object_category: str
    jpeg: bytes
    index_in_batch: int
    forced_action_id: int | None = None


@dataclass(frozen=True)
class PolicyActionPrediction:
    action_id: int
    index_in_batch: int


@dataclass(frozen=True)
class BatchedPolicyState:
    """Live fast weights and KV caches for one worker's episode stream batch."""

    batched_fast_weights: dict[str, torch.Tensor]  # parameter name → tensor with a leading stream dimension
    batched_kv_cache: list[ModelKVCache]
    # Track accepted turns even when the KV window retains zero turns.
    batched_has_accepted_turn: list[bool]

    def fast_weights_for_stream(self, index_in_batch: int) -> dict[str, torch.Tensor]:
        """Return views into the stream's slice of the shared fast weights."""
        return {name: weights[index_in_batch] for name, weights in self.batched_fast_weights.items()}

    def update_fast_weights_for_stream(
        self, index_in_batch: int, updated_weights: dict[str, torch.Tensor],
    ) -> None:
        """Copy the new weights into the existing GPU row in place."""
        for name, weights in self.batched_fast_weights.items():
            weights[index_in_batch].copy_(updated_weights[name])

    def reset_stream(self, index: int) -> BatchedPolicyState:
        """Drop the finished episode's KV history while keeping its fast weights."""
        caches = self.batched_kv_cache.copy()
        batched_has_accepted_turn = self.batched_has_accepted_turn.copy()
        caches[index] = ModelKVCache([])
        batched_has_accepted_turn[index] = False
        return replace(self, batched_kv_cache=caches, batched_has_accepted_turn=batched_has_accepted_turn)


class WorkerPolicy:
    """Batched navigation policy with fast weights supplied between episodes."""

    def __init__(
        self, eval_config: EvalConfig,
    ) -> None:
        processor = AutoProcessor.from_pretrained(eval_config.model_path, use_fast=False)
        tokenizer = processor.tokenizer
        self.model = TTTE2ENavForConditionalGeneration.from_pretrained(
            eval_config.model_path,
            config=ttt_checkpoint_config(eval_config),
            torch_dtype=torch.bfloat16,
            attn_implementation=ATTENTION_IMPLEMENTATION,
            device_map={"": torch.device("cuda:0")},
        )
        # Apply the eval suffix after loading the checkpoint's trained architecture.
        if eval_config.ttt_suffix_layers is not None:
            self.model.config.ttt_suffix_layers = eval_config.ttt_suffix_layers
        self.model.eval()
        self.device = self.model.device
        self.action_token_sequences = get_action_token_sequences(tokenizer)
        tokens = self.action_token_sequences
        if (tuple(map(len, tokens)) != (1, 1, 1, 1, 2, 2)
                or tokens[4][0] != tokens[5][0] or len({action[0] for action in tokens}) != 5):
            raise ValueError("Expected End, Move, Left, Right as single tokens and Look Up/Down with a shared prefix")
        self.turn_encoder = TurnEncoder(tokenizer, processor.image_processor, self.model, self.action_token_sequences)
        self.allowed_tokens_by_prefix = allowed_tokens_by_action_prefix(self.action_token_sequences)

    @torch.no_grad()
    def _encode_batched_turn_starts(
        self, batched_policy_input: list[PolicyRawInput], batched_policy_state: BatchedPolicyState,
    ) -> tuple[list[TokenizedTurnInput], dict[int, tuple[torch.Tensor, torch.Tensor]]]:
        """Encode the frame batch and identify the streams that need a prompt sink."""
        pixel_values, grids = zip(*(self.turn_encoder.preprocess_frame(policy_input.jpeg) for policy_input in batched_policy_input))
        # Fixed-size rollout frames contribute the same number of patches in stream order.
        pixel_batch = torch.stack(pixel_values).flatten(0, 1)  # (batch_size * patches_per_frame, patch_dim)
        image_grids = torch.stack(grids)  # (batch_size, 3), with (1, H, W) per frame
        pixels = pixel_batch.to(device=self.device, dtype=self.model.dtype)
        features = self.model.encode_frame_batch(pixels, image_grids.to(self.device))
        frame_features = features.reshape(len(batched_policy_input), -1, features.shape[-1])
        turns = []
        prompts_by_stream_index = {}
        for policy_input, grid, frame in zip(batched_policy_input, grids, frame_features, strict=True):
            index = policy_input.index_in_batch
            action_id = policy_input.forced_action_id
            action_prefix = () if action_id is None else self.action_token_sequences[action_id][:-1]
            prompt, input_ids, positions = self.turn_encoder.encode_turn_start(
                policy_input.object_category,
                grid,
                is_first_turn=not batched_policy_state.batched_has_accepted_turn[index],
                action_prefix=action_prefix,
            )
            if prompt is not None:
                prompts_by_stream_index[index] = prompt
            turns.append(TokenizedTurnInput(index, input_ids, positions - positions[0, 0, 0], frame.unsqueeze(0)))
        return turns, prompts_by_stream_index

    def _tokenize_turn_continuation(
        self, batched_policy_state: BatchedPolicyState, index_in_batch: int, token_ids: torch.Tensor,
    ) -> TokenizedTurnInput:
        cache = batched_policy_state.batched_kv_cache[index_in_batch]
        next_position = cache.layers[0].window_kv[-1].width
        ids, positions = self.turn_encoder.encode_turn_continuation(token_ids, next_position)
        return TokenizedTurnInput(index_in_batch, ids, positions)

    def initialize_batched_policy_state(
        self,
        batch_size: int,
        indexed_saved_weights: Iterable[tuple[int, dict[str, torch.Tensor] | None]],
    ) -> BatchedPolicyState:
        """Initialize the batch and restore one stream's weights at a time."""
        parameter_by_name = dict(self.model.named_parameters())
        batched_fast_weights = {}
        for name in self.model.fast_parameter_names():
            weight = parameter_by_name[name].detach()
            batched_fast_weights[name] = weight.expand(batch_size, *weight.shape).clone()
        batched_policy_state = BatchedPolicyState(
            batched_fast_weights=batched_fast_weights,
            batched_kv_cache=[ModelKVCache([]) for _ in range(batch_size)],
            batched_has_accepted_turn=[False] * batch_size,
        )
        for index_in_batch, weights in indexed_saved_weights:
            if weights is not None:
                batched_policy_state.update_fast_weights_for_stream(index_in_batch, weights)
            del weights
        return batched_policy_state

    @torch.no_grad()
    def initialize_batched_prompt_caches(
        self,
        batched_policy_state: BatchedPolicyState,
        prompts_by_stream_index: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> BatchedPolicyState:
        """Fill empty stream caches using each stream's prompt and current fast weights."""
        caches = batched_policy_state.batched_kv_cache.copy()
        batched_has_accepted_turn = batched_policy_state.batched_has_accepted_turn.copy()
        for index, (input_ids, position_ids) in prompts_by_stream_index.items():
            if not caches[index].layers:
                fast_weights = batched_policy_state.fast_weights_for_stream(index)
                caches[index] = self.model.model.initialize_episode_cache(input_ids, position_ids, fast_weights)
                batched_has_accepted_turn[index] = False
        return replace(batched_policy_state, batched_kv_cache=caches, batched_has_accepted_turn=batched_has_accepted_turn)

    def predict_batched_actions(
        self, batched_policy_state: BatchedPolicyState, batched_policy_input: list[PolicyRawInput],
    ) -> tuple[BatchedPolicyState, dict[str, PolicyActionPrediction]]:
        """Predict one action per stream and cache its full turn before acceptance."""
        turns, prompts = self._encode_batched_turn_starts(batched_policy_input, batched_policy_state)
        batched_policy_state = self.initialize_batched_prompt_caches(batched_policy_state, prompts)

        pending = [(policy_input, ()) for policy_input in batched_policy_input]
        predictions_by_stream_id = {}
        extend_current_turn = False
        while pending:
            batched_policy_state, logits_by_input = util.forward_turns(
                self.model, batched_policy_state, turns,
                compute_next_token_logits=True, extend_current_turn=extend_current_turn,
            )
            next_pending = []
            turns = []
            for (policy_input, known_tokens), logits in zip(pending, logits_by_input, strict=True):
                action_id = policy_input.forced_action_id
                if action_id is None:
                    assert logits is not None
                    token = util._greedy_decode(logits, self.allowed_tokens_by_prefix[known_tokens])
                    action_tokens = (*known_tokens, token)
                    if action_tokens in self.allowed_tokens_by_prefix:  # Forward just Look to predict Up or Down.
                        next_pending.append((policy_input, action_tokens))
                        turns.append(self._tokenize_turn_continuation(
                            batched_policy_state, policy_input.index_in_batch, torch.tensor([[token]]),
                        ))
                        continue
                    action_id = self.action_token_sequences.index(action_tokens)
                predictions_by_stream_id[policy_input.episode_stream_id] = PolicyActionPrediction(
                    action_id, policy_input.index_in_batch,
                )
            pending = next_pending
            extend_current_turn = True

        ordered_predictions = {
            policy_input.episode_stream_id: predictions_by_stream_id[policy_input.episode_stream_id]
            for policy_input in batched_policy_input
        }
        completed_turns = []
        for prediction in ordered_predictions.values():
            action_id = prediction.action_id
            # Any earlier action tokens were sent during prediction, including a forced Look prefix.
            last_action_token_index = len(self.action_token_sequences[action_id]) - 1
            suffix = self.turn_encoder.action_suffixes[action_id][:, last_action_token_index:]
            completed_turns.append(self._tokenize_turn_continuation(
                batched_policy_state, prediction.index_in_batch, suffix,
            ))
        batched_policy_state, _ = util.forward_turns(
            self.model, batched_policy_state, completed_turns,
            compute_next_token_logits=False, extend_current_turn=True,
        )

        return batched_policy_state, ordered_predictions

    def apply_batched_turn_acceptance(
        self,
        batched_policy_state: BatchedPolicyState,
        predictions_by_stream_id: dict[str, PolicyActionPrediction],
        accepted_stream_ids: set[str],
    ) -> BatchedPolicyState:
        """Drop rejected turns and trim the history of streams whose turn was accepted."""
        caches = batched_policy_state.batched_kv_cache.copy()
        accepted = batched_policy_state.batched_has_accepted_turn.copy()
        window_size = self.model.config.sliding_window_size
        for stream_id, prediction in predictions_by_stream_id.items():
            index = prediction.index_in_batch
            is_accepted = stream_id in accepted_stream_ids
            layers = []
            for layer in caches[index].layers:
                window = layer.window_kv
                retained_turns = window[max(0, len(window) - window_size):] if is_accepted else window[:-1]
                layers.append(_LayerKVCache(layer.sink_kv, retained_turns))
            caches[index] = ModelKVCache(layers)
            accepted[index] = accepted[index] or is_accepted
        return replace(batched_policy_state, batched_kv_cache=caches, batched_has_accepted_turn=accepted)

    def update_fast_weights_on_trajectory(
        self,
        category: str,
        trajectory_turns: Iterable[tuple[bytes, int]],
        initial_fast_weights: dict[str, torch.Tensor] | None,
        *,
        trajectory_gd_lr: float = 1.0,
        loss_mask: list[bool],
    ) -> dict[str, torch.Tensor]:
        """Update fast weights over successive trajectory mini-batches."""
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        trajectory_state = None
        iterator = iter(trajectory_turns)
        try:
            for mini_batch in self.turn_encoder.iter_trajectory_mini_batches(iterator, category, loss_mask):
                if mini_batch.prompt is not None:
                    trajectory_state = trajectory_gd.initialize_trajectory_ttt_state(
                        self.model, *mini_batch.prompt, fast_weights=initial_fast_weights,
                    )
                trajectory_state = trajectory_gd.process_trajectory_ttt_mini_batch(
                    self.model, trajectory_state, mini_batch,
                    trajectory_gd_lr=trajectory_gd_lr,
                )
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            return {name: weight.detach() for name, weight in trajectory_state.fast_weights.items()}
        finally:
            close = getattr(iterator, 'close', None)
            if close is not None:
                close()
