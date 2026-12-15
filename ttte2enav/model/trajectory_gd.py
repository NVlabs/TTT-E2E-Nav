# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional, Sequence

import torch

from . import attention
from .attention import _LayerKVCache, ModelKVCache


if TYPE_CHECKING:
    from .model import TTTE2ENavForConditionalGeneration as NavigationModel


@dataclass
class TrajectoryMiniBatch:
    input_ids: list[torch.Tensor]
    position_ids: list[torch.Tensor]
    labels: list[torch.Tensor]
    supervised_turn_indices: Sequence[int]
    pixel_values: torch.Tensor | None = None
    image_grids: torch.Tensor | None = None
    prompt: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass
class TrajectoryPrefixOutput:
    prefix_hidden_states: torch.Tensor
    turn_position_ids: list[torch.Tensor]
    turn_position_widths: tuple[int, ...]
    action_labels: list[torch.Tensor]


@dataclass
class _TrajectoryTTTState:
    fast_weights: Dict[str, torch.Tensor]
    cache: ModelKVCache


@torch.no_grad()
def _apply_clipped_gradient_step(
    fast_weights: Dict[str, torch.Tensor],
    gradients: Sequence[torch.Tensor],
    learning_rate: float,
    max_grad_norm: float,
) -> Dict[str, torch.Tensor]:
    clip = None
    if max_grad_norm > 0:
        total_norm = torch.sqrt(
            sum(gradient.float().square().sum() for gradient in gradients)
        )
        clip = torch.clamp(
            torch.as_tensor(
                max_grad_norm,
                device=total_norm.device,
                dtype=total_norm.dtype,
            )
            / (total_norm + 1e-6),
            max=1.0,
        )
    return {
        name: weight - learning_rate * (1.0 if clip is None else clip.to(gradient.dtype)) * gradient
        for (name, weight), gradient in zip(fast_weights.items(), gradients, strict=True)
    }


def initialize_trajectory_ttt_state(
    model: NavigationModel, sink_input_ids: torch.Tensor, sink_position_ids: torch.Tensor,
    *, fast_weights: Optional[Dict[str, torch.Tensor]] = None,
) -> _TrajectoryTTTState:
    """Create independent episode state without storing it on the model."""
    fast_weights = (model.initial_fast_weights() if fast_weights is None
                    else {
                        name: value.detach().to(device=model.device, copy=True)
                        for name, value in fast_weights.items()
                    })
    if sink_input_ids.shape[0] != 1 or sink_input_ids.shape[1] == 0:
        raise ValueError("trajectory GD requires one non-empty prompt")
    with torch.no_grad():
        cache = model.model.initialize_episode_cache(sink_input_ids, sink_position_ids, fast_weights)
    return _TrajectoryTTTState(fast_weights, cache)


def update_suffix_layers_fast_weights(
    model: NavigationModel,
    fast_weights: Dict[str, torch.Tensor],
    prefix_output: TrajectoryPrefixOutput,
    *,
    suffix_caches: list[_LayerKVCache],
    supervised_turn_indices: Sequence[int],
    learning_rate: float,
) -> tuple[
    Dict[str, torch.Tensor],
    list[_LayerKVCache],
]:
    """Advance suffix KV for every turn, even when no gradient step is taken."""
    if not prefix_output.action_labels:
        raise ValueError("trajectory mini-batch cannot be empty")
    if len(suffix_caches) != model.config.ttt_suffix_layers:
        raise ValueError("trajectory mini-batch requires one KV cache per suffix layer")

    update_weights = learning_rate != 0 and bool(supervised_turn_indices)
    # Even without an update, these turns provide context for later mini-batches.
    with torch.set_grad_enabled(update_weights):
        differentiable = {
            name: value.detach().requires_grad_(update_weights)
            for name, value in fast_weights.items()
        }
        hidden_states, suffix_caches, _ = model.model.forward_block_layers(
            hidden_states=prefix_output.prefix_hidden_states,
            local_positions=prefix_output.turn_position_ids,
            turn_position_widths=prefix_output.turn_position_widths,
            layer_kv_caches=suffix_caches,
            sink_width=suffix_caches[0].sink_kv.width,
            fast_weights=differentiable,
            attention_mask_cache={},
            layer_start=model.model.first_suffix_layer,
            detach_new_kv=True,
        )
        updated = differentiable
        if update_weights:
            token_counts = [labels.shape[1] for labels in prefix_output.action_labels]
            hidden_by_turn = hidden_states.split(token_counts, dim=1)
            action_loss = model.calculate_action_loss(
                [hidden_by_turn[i] for i in supervised_turn_indices],
                [prefix_output.action_labels[i] for i in supervised_turn_indices],
                supervised_turn_indices,
            )
            mini_batch_loss = action_loss.loss_sum / action_loss.token_count
            del action_loss
            gradients = torch.autograd.grad(
                mini_batch_loss, tuple(differentiable.values()),
                create_graph=False, retain_graph=False, allow_unused=True,
            )
            gradients = tuple(
                torch.zeros_like(weight) if gradient is None else gradient
                for weight, gradient in zip(differentiable.values(), gradients, strict=True)
            )
            updated = _apply_clipped_gradient_step(
                differentiable, gradients, learning_rate, model.config.ttt_inner_max_grad_norm,
            )

    return updated, suffix_caches


def process_trajectory_ttt_mini_batch(
    model: NavigationModel,
    state: _TrajectoryTTTState,
    mini_batch: TrajectoryMiniBatch,
    *, trajectory_gd_lr: float,
) -> _TrajectoryTTTState:
    """Run the prefix on a recorded mini-batch, then advance suffix KV and adapt the fast weights."""
    input_ids, position_ids, labels = mini_batch.input_ids, mini_batch.position_ids, mini_batch.labels
    count = len(input_ids)
    if not 1 <= count <= model.config.ttt_mini_batch_size or len(position_ids) != count or len(labels) != count:
        raise ValueError("trajectory mini-batch requires 1..ttt_mini_batch_size aligned turns")
    first_suffix = model.model.first_suffix_layer
    prefix_caches = state.cache.layers[:first_suffix]
    suffix_caches = state.cache.layers[first_suffix:]
    local = [attention._span_local_positions(pos, 0, ids.shape[1])
             for ids, pos in zip(input_ids, position_ids)]
    positions = [pos for pos, _ in local]
    widths = tuple(width for _, width in local)
    with torch.no_grad():
        features = [None] * count
        if mini_batch.pixel_values is not None:
            image_grid_thw = mini_batch.image_grids
            if image_grid_thw is None or len(image_grid_thw) != count:
                raise ValueError("trajectory update requires one image grid per turn")
            visual = model.encode_episode_frames(mini_batch.pixel_values, image_grid_thw)
            merge = int(model.config.vision_config.spatial_merge_size) ** 2
            counts = [int(grid.prod()) // merge for grid in image_grid_thw]
            features = visual.split(counts)
        hidden = torch.cat([
            model.model.embed_tokens_with_images(ids, feature)
            for ids, feature in zip(input_ids, features)
        ], dim=1)
        hidden, prefix_caches, _ = model.model.forward_block_layers(
            hidden_states=hidden,
            local_positions=positions,
            turn_position_widths=widths,
            layer_kv_caches=prefix_caches,
            sink_width=state.cache.sink_width,
            fast_weights=state.fast_weights,
            attention_mask_cache={},
            layer_start=0,
            detach_new_kv=True,
        )

    prefix_output = TrajectoryPrefixOutput(hidden, positions, widths, labels)
    weights, suffix_caches = update_suffix_layers_fast_weights(
        model, state.fast_weights, prefix_output,
        suffix_caches=suffix_caches,
        supervised_turn_indices=mini_batch.supervised_turn_indices,
        learning_rate=trajectory_gd_lr,
    )
    return _TrajectoryTTTState(weights, ModelKVCache([*prefix_caches, *suffix_caches]))
