# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Dict, Iterator, Optional, TypeVar, cast

import torch

from ttte2enav.data.episode_encoding import EncodedBCEpisode

from . import attention, bc_gradients_util, trajectory_gd
from .attention import _FusedMaskCache, ModelKVCache


if TYPE_CHECKING:
    from .model import TTTE2ENavForConditionalGeneration as NavigationModel
    from ttte2enav.data.multi_episode import BCEpisodeSequence


@dataclass
class _BCSequenceResult:
    loss: torch.Tensor
    gradients: Optional[Dict[str, torch.Tensor]] = None


@dataclass(frozen=True)
class _BCTurn:
    index: int
    token_slice: slice
    local_position_ids: torch.Tensor
    position_width: int  # RoPE positions can span fewer positions than there are tokens.
    visual_features: torch.Tensor | None
    visual_span: slice


@dataclass
class _TrajectoryPrefixTurn:
    prefix_hidden: torch.Tensor
    local_position_ids: torch.Tensor
    width: int
    labels: torch.Tensor


_Turn = TypeVar("_Turn", _BCTurn, _TrajectoryPrefixTurn)


def _iter_turn_groups(turns: list[_Turn], size: int) -> Iterator[list[_Turn]]:
    for start in range(0, len(turns), size):
        yield turns[start:start + size]


@dataclass
class _BCParameterGroups:
    language_parameters: dict[str, torch.Tensor]
    vision_parameters: dict[str, torch.Tensor]


@dataclass(frozen=True)
class _BCEpisodeContext:
    """Episode turns borrow detached visual features. The encoder and prompt graphs live until backward."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    turns: list[_BCTurn]
    visual_outputs: torch.Tensor | None
    prompt_cache: ModelKVCache
    parameter_groups: _BCParameterGroups


@dataclass(frozen=True)
class _TrajectoryTTTInputs:
    """Detached trajectory turns and prompt for adapting the next episode's fast weights."""

    turns: list[_TrajectoryPrefixTurn]
    prompt_cache: ModelKVCache


@dataclass(frozen=True)
class _BCEpisodeLoss:
    """Detached loss sum and supervised token count for one episode."""

    loss_sum: torch.Tensor
    supervised_tokens: int


def _prepare_episode_turns(
    model: NavigationModel, episode: EncodedBCEpisode, *, compute_gradients: bool,
) -> tuple[int, list[_BCTurn], torch.Tensor | None]:
    """Build contiguous turns after the prompt, pairing each span with its encoder features."""
    input_ids = episode["input_ids"]
    token_count = input_ids.shape[1]
    sink_end = int(episode["ttt_sink_end"])
    bounds = torch.as_tensor(episode["turn_token_spans"], dtype=torch.long).reshape(-1, 2).tolist()
    if not 0 < sink_end < token_count or not bounds:
        raise ValueError("invalid BC sink or turn boundaries")

    pixels, grids = episode.get("pixel_values"), episode.get("image_grid_thw")
    visual_outputs = None
    if pixels is not None:
        if grids is None or grids.shape[0] != len(bounds):
            raise ValueError("BC requires one image grid per episode turn")
        image_mask = input_ids.eq(model.config.image_token_id)
        with torch.set_grad_enabled(compute_gradients):
            visual_outputs = model.encode_episode_frames(pixels, grids)

    turns = []
    visual_offset = 0
    expected_start = sink_end
    for index, (start, end) in enumerate(bounds):
        if start != expected_start or not start < end <= token_count:
            raise ValueError("BC turn boundaries must be contiguous and in range")
        expected_start = end
        local_positions, position_width = attention._span_local_positions(episode["position_ids"], start, end)
        token_slice = slice(start, end)
        visual_count = int(image_mask[:, token_slice].sum()) if visual_outputs is not None else 0
        visual_span = slice(visual_offset, visual_offset + visual_count)
        features = None
        if visual_outputs is not None:
            features = visual_outputs[visual_span].detach().requires_grad_(compute_gradients)
        turns.append(_BCTurn(index, token_slice, local_positions, position_width, features, visual_span))
        visual_offset += visual_count
    if expected_start != token_count:
        raise ValueError("multi-episode turns must cover the complete episode")
    if visual_outputs is not None and visual_offset != visual_outputs.shape[0]:
        raise ValueError("BC image features and image tokens do not match")
    return sink_end, turns, visual_outputs


def _group_bc_parameters(
    model: NavigationModel,
    fast_weights: Dict[str, torch.Tensor],
) -> _BCParameterGroups:
    """Build the ordered autograd inputs once for this episode's fast weights."""
    language_parameters = {}
    vision_parameters = {}
    # Registration order is embeddings, decoder layers, then output parameters.
    # Keep both names of tied weights so both uses contribute gradients.
    for name, parameter in model.named_parameters(remove_duplicate=False):
        # named_parameters() yields the registered weight. For an adapted weight,
        # the outer gradient needs the episode's tensor from fast_weights[name].
        if parameter.requires_grad and name not in fast_weights:
            if name.startswith("visual."):
                vision_parameters[name] = parameter
            else:
                language_parameters[name] = parameter
    language_parameters.update(fast_weights)
    return _BCParameterGroups(language_parameters, vision_parameters)


def _prepare_episode_context(
    model: NavigationModel,
    *,
    episode: EncodedBCEpisode,
    fast_weights: dict[str, torch.Tensor],
) -> _BCEpisodeContext:
    """Validate one episode and prepare read-only context for its outer phases.

    Args:
        episode: One staged, all-action BC episode and its token/image metadata.
        fast_weights: Current episode's fixed fast tensors, keyed by model name.

    Returns:
        Episode context with optional retained vision and sink graphs.
    """
    input_ids, labels = episode["input_ids"], episode["labels"]
    if input_ids.shape[0] != 1 or labels.shape != input_ids.shape:
        raise ValueError("BC expects one episode with matching input and label shapes")
    parameter_groups = (
        _group_bc_parameters(model, fast_weights) if model.training else _BCParameterGroups({}, {})
    )
    sink_end, turns, visual_outputs = _prepare_episode_turns(
        model,
        episode, compute_gradients=bool(parameter_groups.vision_parameters),
    )
    # Keep the sink graph separate from block graphs, just like vision.
    prompt_cache = model.model.initialize_episode_cache(
        input_ids[:, :sink_end], episode["position_ids"][:, :, :sink_end], fast_weights,
    )
    return _BCEpisodeContext(
        input_ids=input_ids, labels=labels, turns=turns, visual_outputs=visual_outputs,
        prompt_cache=prompt_cache, parameter_groups=parameter_groups,
    )


def _forward_bc_block(
    model: NavigationModel,
    *,
    episode_context: _BCEpisodeContext,
    history: ModelKVCache,
    fast_weights: dict[str, torch.Tensor],
    attention_mask_cache: _FusedMaskCache,
    block_turns: list[_BCTurn],
) -> tuple[ModelKVCache, torch.Tensor, torch.Tensor, _FusedMaskCache]:
    """Run the prefix then suffix with fixed fast weights. Return the updated KV history,
    final hidden states for BC, prefix features for trajectory GD, and the updated mask cache."""
    hidden_states = torch.cat([
        model.model.embed_tokens_with_images(episode_context.input_ids[:, turn.token_slice], turn.visual_features)
        for turn in block_turns
    ], dim=1)
    next_attention_mask_cache = attention_mask_cache.copy()
    # Keep the new KV attached until this block's backward has finished.
    hidden_states, layer_kv_caches, prefix_hidden_states = model.model.forward_block_layers(
        hidden_states=hidden_states,
        local_positions=[turn.local_position_ids for turn in block_turns],
        turn_position_widths=tuple(turn.position_width for turn in block_turns),
        layer_kv_caches=history.layers,
        sink_width=history.sink_width,
        fast_weights=fast_weights,
        attention_mask_cache=next_attention_mask_cache,
        layer_start=0,
        detach_new_kv=False,
    )
    assert prefix_hidden_states is not None
    return ModelKVCache(layer_kv_caches), hidden_states, prefix_hidden_states, next_attention_mask_cache


def _process_episode(
    model: NavigationModel,
    *,
    episode: EncodedBCEpisode,
    fast_weights: dict[str, torch.Tensor],
    sequence_parameter_gradient_sums: dict[str, torch.Tensor] | None,
    has_next_episode: bool,
) -> tuple[dict[str, torch.Tensor] | None, _BCEpisodeLoss, _TrajectoryTTTInputs | None]:
    """Return the updated sequence gradient sums, episode loss statistics, and inputs for adaptation.

    Training accumulates into the existing gradient buffers. Validation returns None for the sums.
    """
    episode_context = _prepare_episode_context(model, episode=episode, fast_weights=fast_weights)
    backward = (
        bc_gradients_util._BCBlockBackward(episode_context, fast_weights, sequence_parameter_gradient_sums)
        if sequence_parameter_gradient_sums is not None else None
    )
    # Blocks use detached prompt leaves. Episode gradients use the original prompt graph.
    history = episode_context.prompt_cache.detach_prompt(requires_grad=backward is not None)
    labels = episode_context.labels
    loss_sum = torch.zeros((), device=labels.device, dtype=torch.float32)
    supervised_tokens = 0
    trajectory_turns = []
    attention_mask_cache = {}
    for block_turns in _iter_turn_groups(episode_context.turns, model.config.bc_block_size):
        turn_labels = [labels[:, turn.token_slice] for turn in block_turns]
        token_counts = [targets.shape[1] for targets in turn_labels]
        history, hidden_states, prefix_hidden_states, attention_mask_cache = _forward_bc_block(
            model,
            episode_context=episode_context, history=history,
            fast_weights=fast_weights, attention_mask_cache=attention_mask_cache,
            block_turns=block_turns,
        )
        if has_next_episode:
            prefix_by_turn = prefix_hidden_states.detach().split(token_counts, dim=1)
            trajectory_turns.extend(
                _TrajectoryPrefixTurn(prefix, turn.local_position_ids, turn.position_width, targets)
                for prefix, turn, targets in zip(prefix_by_turn, block_turns, turn_labels)
            )
        action_loss = model.calculate_action_loss(
            hidden_states.split(token_counts, dim=1),
            turn_labels, [turn.index for turn in block_turns],
        )

        # Metrics own detached values. Only the block loss needs its graph for backward.
        action_loss_sum = action_loss.loss_sum
        loss_sum.add_(action_loss_sum.detach())
        supervised_tokens += action_loss.token_count
        del action_loss, hidden_states, prefix_hidden_states

        if backward is not None:
            backward.accumulate_block_gradients(action_loss_sum, block_turns, history)
            history = history.detach_window()
        del action_loss_sum

    episode_loss = _BCEpisodeLoss(loss_sum, supervised_tokens)
    # Release block-local prompt leaves before differentiating the original prompt and vision graphs.
    del history, attention_mask_cache
    if backward is not None:
        backward.accumulate_episode_gradients_()

    trajectory_inputs = None
    if has_next_episode:
        trajectory_inputs = _TrajectoryTTTInputs(trajectory_turns, episode_context.prompt_cache.detach_prompt())
    return sequence_parameter_gradient_sums, episode_loss, trajectory_inputs


def _adapt_fast_weights_on_episode_demo(
    model: NavigationModel,
    *,
    trajectory_inputs: _TrajectoryTTTInputs,
    fast_weights: dict[str, torch.Tensor],
    inner_lr: float,
) -> dict[str, torch.Tensor]:
    """Adapt fast weights on detached prefix outputs, starting with fresh suffix history.
    Process every mini-batch, including the final partial mini-batch."""
    first_suffix = model.model.first_suffix_layer
    suffix_layer_kv_caches = trajectory_inputs.prompt_cache.layers[first_suffix:]
    # Each mini-batch needs gradients only for the fast weights.
    with bc_gradients_util._freeze_local_parameters(model):
        for mini_batch_turns in _iter_turn_groups(trajectory_inputs.turns, model.config.ttt_mini_batch_size):
            prefix_output = trajectory_gd.TrajectoryPrefixOutput(
                torch.cat([turn.prefix_hidden for turn in mini_batch_turns], dim=1),
                [turn.local_position_ids for turn in mini_batch_turns],
                tuple(turn.width for turn in mini_batch_turns),
                [turn.labels for turn in mini_batch_turns],
            )
            fast_weights, suffix_layer_kv_caches = trajectory_gd.update_suffix_layers_fast_weights(
                model,
                fast_weights=fast_weights,
                prefix_output=prefix_output,
                suffix_caches=suffix_layer_kv_caches,
                supervised_turn_indices=range(len(mini_batch_turns)),
                learning_rate=inner_lr,
            )
    return fast_weights


def process_sequence(
    model: NavigationModel,
    *,
    ttt_episodes: BCEpisodeSequence,
    labels: torch.Tensor,
    ttt_inner_lr_override: float | None = None,
) -> _BCSequenceResult:
    """Compute BC loss with fixed weights for each episode, then adapt for its successor.
    Normalize the sequence loss and outer gradients by supervised token count."""
    episodes = ttt_episodes.episodes
    if not episodes:
        raise ValueError("multi-episode input must contain at least one episode")
    inner_lr = model.config.ttt_inner_lr if ttt_inner_lr_override is None else float(ttt_inner_lr_override)
    if not math.isfinite(inner_lr) or inner_lr < 0:
        raise ValueError("ttt_inner_lr_override must be finite and non-negative")
    device = model.model.embed_tokens.weight.device
    fast_weights = model.initial_fast_weights()
    sequence_parameter_gradient_sums = {} if model.training else None
    episode_losses: list[_BCEpisodeLoss] = []
    for episode_index, cpu_episode in enumerate(episodes):
        # Python reads the prompt and turn boundaries, so leave them on the host.
        episode = cast(EncodedBCEpisode, {
            key: value.to(device, non_blocking=True)
            if torch.is_tensor(value) and key not in ("ttt_sink_end", "turn_token_spans")
            else value
            for key, value in cpu_episode.items()
        })
        # Detach the adapted weights so outer gradients stop at the start of each episode.
        fast_weights = {name: value.detach().requires_grad_(True) for name, value in fast_weights.items()}
        sequence_parameter_gradient_sums, episode_loss, trajectory_inputs = _process_episode(
            model,
            episode=episode, fast_weights=fast_weights,
            sequence_parameter_gradient_sums=sequence_parameter_gradient_sums,
            has_next_episode=episode_index + 1 < len(episodes),
        )
        del episode
        episode_losses.append(episode_loss)
        # Use the detached trajectory inputs to adapt the next episode’s starting weights.
        if trajectory_inputs is not None:
            fast_weights = _adapt_fast_weights_on_episode_demo(
                model,
                trajectory_inputs=trajectory_inputs, fast_weights=fast_weights, inner_lr=inner_lr,
            )
            del trajectory_inputs
    # Normalize the one owned accumulator by outer supervised tokens only.
    total_outer_tokens = sum(episode_loss.supervised_tokens for episode_loss in episode_losses)
    if int(labels[:, 1:].ne(-100).sum()) != total_outer_tokens:
        raise ValueError("sequence labels do not match episode outer token counts")
    if sequence_parameter_gradient_sums is not None:
        for gradient_sum in sequence_parameter_gradient_sums.values():
            gradient_sum.div_(total_outer_tokens)
    episode_loss_sums = torch.stack([episode_loss.loss_sum for episode_loss in episode_losses])
    return _BCSequenceResult(
        loss=episode_loss_sums.sum() / total_outer_tokens,
        gradients=sequence_parameter_gradient_sums,
    )
