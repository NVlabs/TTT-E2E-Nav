# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modified by NVIDIA. Modifications are licensed under the Apache License, Version 2.0.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Sequence

import torch
import torch.nn.functional as F
from torch.func import functional_call

from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLCausalLMOutputWithPast,
    Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLModel, Qwen2_5_VLPreTrainedModel,
    Qwen2_5_VisionTransformerPretrainedModel, Qwen2MLP, Qwen2RMSNorm,
)

from . import attention, bc_gradients_util, sequence_modeling
from .attention import (
    Attention, BatchedRolloutKVCache, _CacheEntry, _FusedAttentionLayout, _FusedMaskCache,
    _LayerKVCache, ModelKVCache,
)
from .config import TTTE2ENavConfig


if TYPE_CHECKING:
    from .sequence_modeling import _BCSequenceResult
    from ttte2enav.data.multi_episode import BCEpisodeSequence


@dataclass
class ActionTokenLoss:
    loss_sum: torch.Tensor
    token_count: int


def _project_with_fast_weights(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # BC supplies one matrix. Rollout supplies one matrix per active stream, even at batch size one.
    if weight.ndim == 2:
        return F.linear(hidden_states, weight)
    return torch.bmm(hidden_states, weight.transpose(1, 2))


def forward_mlp_with_fast_weights(
    mlp: Qwen2MLP,
    hidden_states: torch.Tensor,
    weights: dict[str, torch.Tensor],
    prefix: str,
) -> torch.Tensor:
    gate = _project_with_fast_weights(hidden_states, weights[f"{prefix}.gate_proj.weight"])
    up = _project_with_fast_weights(hidden_states, weights[f"{prefix}.up_proj.weight"])
    return _project_with_fast_weights(mlp.act_fn(gate) * up, weights[f"{prefix}.down_proj.weight"])


class TTTE2ENavDecoderLayer(torch.nn.Module):
    """Persistent Qwen layer with fast weights supplied by each TTT forward."""

    def __init__(self, config: TTTE2ENavConfig, layer_idx: int, *, with_parallel_mlp: bool = False) -> None:
        # Transformers 4.51.0 Qwen2_5_VLDecoderLayer.__init__: preserve module and RNG order.
        super().__init__()
        self.self_attn = Attention(config, layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ttt_mlp: Qwen2MLP | None = None
        if with_parallel_mlp:
            self.ttt_input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.ttt_mlp = Qwen2MLP(config)
            self.ttt_output_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.ttt_gate = torch.nn.Parameter(torch.tensor(config.ttt_parallel_gate_init))
            self._ttt_gate_init = config.ttt_parallel_gate_init
            self.ttt_input_layernorm._ttt_init_ones = True
            self.ttt_output_layernorm._ttt_init_ones = True

    def _apply_residual_and_mlp(
        self, residual: torch.Tensor, projected_attention: torch.Tensor, fast_weights: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        residual = residual + projected_attention
        mlp_input = self.post_attention_layernorm(residual)
        fast_prefix = f"model.layers.{self.self_attn.layer_idx}.mlp"
        if self.self_attn.config.ttt_fast_weight_mode == "base_mlp" and fast_prefix + ".gate_proj.weight" in fast_weights:
            base_output = forward_mlp_with_fast_weights(self.mlp, mlp_input, fast_weights, fast_prefix)
        else:
            base_output = self.mlp(mlp_input)
        hidden_states = residual + base_output
        if self.ttt_mlp is None:
            return hidden_states
        ttt_input = self.ttt_input_layernorm(hidden_states)
        prefix = f"model.layers.{self.self_attn.layer_idx}.ttt_mlp"
        if prefix + ".gate_proj.weight" in fast_weights:
            output = forward_mlp_with_fast_weights(self.ttt_mlp, ttt_input, fast_weights, prefix)
        else:
            output = self.ttt_mlp(ttt_input)
        return hidden_states + torch.tanh(self.ttt_gate) * self.ttt_output_layernorm(output)

    def prefill_prompt(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, width: int, causal_mask: torch.Tensor,
        *, fast_weights: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, _CacheEntry]:
        projected, sink = self.self_attn.prefill_prompt(
            self.input_layernorm(hidden_states), positions, width, causal_mask,
        )
        return self._apply_residual_and_mlp(hidden_states, projected, fast_weights), sink

    def forward_block(
        self, hidden_states: torch.Tensor, cache: _LayerKVCache, layout: _FusedAttentionLayout,
        local_positions: list[torch.Tensor], turn_position_widths: tuple[int, ...],
        *, fast_weights: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, list[_CacheEntry]]:
        projected, entries = self.self_attn.forward_block(
            self.input_layernorm(hidden_states), cache, layout, local_positions, turn_position_widths,
        )
        return self._apply_residual_and_mlp(hidden_states, projected, fast_weights), entries


class TTTE2ENavModel(Qwen2_5_VLModel):
    """Qwen language backbone built with persistent TTT decoder layers."""

    config_class = TTTE2ENavConfig

    _no_split_modules = [
        "TTTE2ENavDecoderLayer",
        "Qwen2_5_VLVisionBlock",
    ]

    def __init__(self, config: TTTE2ENavConfig) -> None:
        # Transformers 4.51.0 Qwen2_5_VLModel.__init__: same construction and post_init order.
        Qwen2_5_VLPreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = torch.nn.ModuleList(TTTE2ENavDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self._attn_implementation = config._attn_implementation
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    @property
    def first_suffix_layer(self) -> int:
        return len(self.layers) - self.config.ttt_suffix_layers

    def embed_tokens_with_images(
        self, input_ids: torch.Tensor, visual_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Insert precomputed visual tokens at each stream's image placeholders."""
        embeddings = self.embed_tokens(input_ids)
        image_mask = input_ids.eq(self.config.image_token_id)
        if visual_features is None or visual_features.numel() == 0:
            if image_mask.any():
                raise ValueError("image tokens require visual features")
            return embeddings

        # A single episode supplies [visual tokens, hidden size]; rollout includes a batch dimension.
        if visual_features.ndim == 2 and input_ids.shape[0] == 1:
            visual_features = visual_features.unsqueeze(0)
        if (
            visual_features.ndim != 3
            or visual_features.shape[0] != input_ids.shape[0]
            or visual_features.shape[-1] != embeddings.shape[-1]
            or not image_mask.sum(dim=1).eq(visual_features.shape[1]).all()
        ):
            raise ValueError("visual features must match each stream's image tokens")
        return embeddings.masked_scatter(
            image_mask.unsqueeze(-1), visual_features.to(embeddings),
        )

    def initialize_episode_cache(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor, fast_weights: Dict[str, torch.Tensor],
    ) -> ModelKVCache:
        """Encode the prompt once and retain its unrotated keys and values at every layer."""
        token_count = input_ids.shape[1]
        positions, width = attention._span_local_positions(position_ids, 0, token_count)
        hidden_states = self.embed_tokens_with_images(input_ids)
        causal_mask = torch.ones(token_count, token_count, device=input_ids.device, dtype=torch.bool).triu(1)
        layer_caches = []
        for layer in self.layers:
            hidden_states, sink = layer.prefill_prompt(
                hidden_states, positions, width, causal_mask,
                fast_weights=fast_weights,
            )
            layer_caches.append(_LayerKVCache(sink, []))
        return ModelKVCache(layer_caches)

    def forward_block_layers(
        self,
        hidden_states: torch.Tensor,
        local_positions: list[torch.Tensor],
        turn_position_widths: tuple[int, ...],
        layer_kv_caches: list[_LayerKVCache],
        sink_width: int,
        fast_weights: Dict[str, torch.Tensor],
        attention_mask_cache: _FusedMaskCache,
        layer_start: int,
        *,
        detach_new_kv: bool,
    ) -> tuple[torch.Tensor, list[_LayerKVCache], torch.Tensor | None]:
        """Run a block of turns through a range of decoder layers.

        Return the layer output, updated KV caches in layer order, and the raw prefix output for a full pass.

        Output is normalized only when this range reaches the final decoder layer.
        """
        if not layer_kv_caches or not 0 <= layer_start <= len(self.layers) - len(layer_kv_caches):
            raise ValueError("invalid fused decoder layer range")
        layout = attention.prepare_block_attention_layout(
            local_positions,
            turn_position_widths,
            layer_kv_caches[0],
            sink_width,
            self.config.sliding_window_size,
            attention_mask_cache,
        )
        updated_layer_caches = []
        first_suffix = self.first_suffix_layer
        prefix_hidden_states = None
        for layer_index, layer_cache in enumerate(layer_kv_caches, start=layer_start):
            if layer_start == 0 and layer_index == first_suffix:
                prefix_hidden_states = hidden_states
            hidden_states, new_turn_kv = self.layers[layer_index].forward_block(
                hidden_states,
                layer_cache,
                layout,
                local_positions,
                turn_position_widths,
                fast_weights=fast_weights,
            )
            updated_layer_caches.append(layer_cache.append_and_trim_kv_window(
                new_turn_kv, self.config.sliding_window_size, detach_new_kv=detach_new_kv,
            ))
        if layer_start + len(layer_kv_caches) == len(self.layers):
            hidden_states = self.norm(hidden_states)
        return hidden_states, updated_layer_caches, prefix_hidden_states

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: BatchedRolloutKVCache,
        turn_widths: list[int],
        fast_weights: Dict[str, torch.Tensor],
        *,
        normalize_output: bool = True,
        extend_current_turn: bool = False,
        visual_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, BatchedRolloutKVCache]:
        """Run cached rollout attention and return decoder hidden states and updated KV."""
        hidden_states = self.embed_tokens_with_images(input_ids, visual_features)
        mask_dtype = hidden_states.dtype
        device_type = hidden_states.device.type
        if mask_dtype != torch.float64 and torch.is_autocast_enabled(device_type):
            mask_dtype = torch.get_autocast_dtype(device_type)
        layout = kv_cache.prepare_rollout_attention_layout(
            positions, turn_widths, dtype=mask_dtype, extend_current_turn=extend_current_turn,
        )
        updated_cache = kv_cache.copy()
        for layer_index, layer in enumerate(self.layers):
            projected, new_key, new_value = layer.self_attn.forward_rollout_turn(
                layer.input_layernorm(hidden_states), kv_cache, layout,
            )
            updated_cache.update_layer(layer_index, new_key, new_value, layout)
            hidden_states = layer._apply_residual_and_mlp(hidden_states, projected, fast_weights)
        if normalize_output:
            hidden_states = self.norm(hidden_states)
        return hidden_states, updated_cache


class TTTE2ENavForConditionalGeneration(Qwen2_5_VLForConditionalGeneration):
    """TTTE2ENav vision encoder, decoder backbone, and action-token head."""

    config_class = TTTE2ENavConfig
    _no_split_modules = TTTE2ENavModel._no_split_modules

    def __init__(self, config: TTTE2ENavConfig) -> None:
        # Transformers 4.51.0 Qwen2_5_VLForConditionalGeneration.__init__: initialize vision, language, then head.
        Qwen2_5_VLPreTrainedModel.__init__(self, config)
        self.visual = Qwen2_5_VisionTransformerPretrainedModel._from_config(config.vision_config)
        self.model = TTTE2ENavModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.rope_deltas = None
        self.post_init()
        # Initialize gated suffixes after the base model to preserve seeded BC initialization.
        if config.ttt_fast_weight_mode == "parallel_mlp":
            for layer_index in range(self.model.first_suffix_layer, config.num_hidden_layers):
                original_layer = self.model.layers[layer_index]
                ttt_layer = TTTE2ENavDecoderLayer(config, layer_index, with_parallel_mlp=True)
                ttt_layer.apply(self._init_weights)
                incompatible = ttt_layer.load_state_dict(original_layer.state_dict(), strict=False)
                if incompatible.unexpected_keys:
                    raise RuntimeError(f"unexpected base decoder keys: {incompatible.unexpected_keys}")
                self.model.layers[layer_index] = ttt_layer

    def _init_weights(self, module: torch.nn.Module) -> None:
        # Transformers v4.51.0 modeling_utils.py::_initialize_missing_keys
        # invokes this hook after checkpoint-missing meta parameters are materialized.
        super()._init_weights(module)
        if getattr(module, "_ttt_init_ones", False):
            module.weight.data.fill_(1.0)
        if hasattr(module, "_ttt_gate_init"):
            module.ttt_gate.data.fill_(module._ttt_gate_init)

    def fast_parameter_names(self) -> tuple[str, ...]:
        names = []
        branch = "mlp" if self.config.ttt_fast_weight_mode == "base_mlp" else "ttt_mlp"
        for layer_index in range(self.model.first_suffix_layer, self.config.num_hidden_layers):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                names.append(f"model.layers.{layer_index}.{branch}.{projection}.weight")
        return tuple(names)

    def initial_fast_weights(self) -> Dict[str, torch.Tensor]:
        parameter_by_name = dict(self.named_parameters())
        return {
            name: parameter_by_name[name].detach().clone().requires_grad_(True)
            for name in self.fast_parameter_names()
        }

    def encode_frame_batch(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        """Run one batch of frames through the vision encoder."""
        return self.visual(pixel_values.to(self.visual.dtype), grid_thw=image_grid_thw)

    def encode_episode_frames(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Encode one episode, using at most bc_vision_block_size images per vision forward when set."""
        vision_block_size = self.config.bc_vision_block_size
        if vision_block_size == 0 or image_grid_thw.shape[0] <= vision_block_size:
            return self.encode_frame_batch(pixel_values, image_grid_thw)

        pixel_counts = image_grid_thw.prod(dim=-1).tolist()
        pixel_offset = 0
        outputs = []
        for image_start in range(0, image_grid_thw.shape[0], vision_block_size):
            image_end = min(image_start + vision_block_size, image_grid_thw.shape[0])
            block_pixel_count = sum(int(count) for count in pixel_counts[image_start:image_end])
            pixel_end = pixel_offset + block_pixel_count
            outputs.append(
                self.encode_frame_batch(
                    pixel_values[pixel_offset:pixel_end], image_grid_thw[image_start:image_end],
                )
            )
            pixel_offset = pixel_end
        if pixel_offset != pixel_values.shape[0]:
            raise ValueError("pixel values and image-grid geometry do not match")
        return torch.cat(outputs, dim=0)

    def calculate_action_loss(
        self,
        hidden_by_turn: Sequence[torch.Tensor],
        labels_by_turn: Sequence[torch.Tensor],
        turn_indices: Sequence[int],
    ) -> ActionTokenLoss:
        """Compute next-token cross-entropy on the supervised tokens of each turn."""
        target_labels = [labels[:, 1:] for labels in labels_by_turn]
        supervised_masks = [labels.ne(-100) for labels in target_labels]
        token_counts = [int(mask.sum()) for mask in supervised_masks]
        for turn_index, count in zip(turn_indices, token_counts, strict=True):
            if count == 0:
                raise ValueError(f"episode turn {turn_index} has no action labels")
        supervised_states = torch.cat(
            [hidden[:, :-1][supervised] for hidden, supervised in zip(hidden_by_turn, supervised_masks)]
        )
        targets = torch.cat(
            [labels[supervised] for labels, supervised in zip(target_labels, supervised_masks)]
        ).to(supervised_states.device)
        logits = self.lm_head(supervised_states).float()
        token_losses = F.cross_entropy(logits, targets, reduction="none")
        # Keep the per-turn mean and weighting order used by BC and trajectory GD.
        loss_sum = torch.stack([
            losses.mean() * count for losses, count in zip(token_losses.split(token_counts), token_counts)
        ]).sum()
        return ActionTokenLoss(loss_sum, sum(token_counts))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: BatchedRolloutKVCache,
        turn_widths: list[int],
        fast_weights: Dict[str, torch.Tensor],
        *,
        compute_next_token_logits: bool,
        extend_current_turn: bool = False,
        visual_features: torch.Tensor | None = None,
    ) -> tuple[BatchedRolloutKVCache, torch.Tensor | None]:
        """Forward the new rollout tokens, returning updated KV and optional next-token logits."""
        hidden_states, updated_cache = self.model(
            input_ids, positions, kv_cache, turn_widths, fast_weights,
            normalize_output=compute_next_token_logits,
            extend_current_turn=extend_current_turn,
            visual_features=visual_features,
        )
        logits = self.lm_head(hidden_states[:, -1]).float() if compute_next_token_logits else None
        return updated_cache, logits


class TTTE2ENavForBC(TTTE2ENavForConditionalGeneration):
    """Use the shared model to compute first-order BC gradients for Trainer."""

    # BCTrainer owns token normalization across the optimizer batch.
    accepts_loss_kwargs = False

    def _forward_with_local_parameters(
        self,
        ttt_episodes: BCEpisodeSequence,
        labels: torch.Tensor,
        ttt_inner_lr_override: float | None,
    ) -> Qwen2_5_VLCausalLMOutputWithPast:
        """Run one sequence on local parameter views and attach its gradients for Trainer/DDP."""
        # Keep every name of a tied weight so each use can contribute its own gradient.
        named_parameters = self.named_parameters(remove_duplicate=False)
        # Each sequence starts its inner loop from a clone of the selected model weights.
        # Training computes this sequence's outer-loop gradients on detached parameter views.
        # The trainer weights each sequence by its supervised token count when averaging the batch.
        # Validation skips outer-loop gradients.
        if self.training:
            trainable_parameters = {name: p for name, p in named_parameters if p.requires_grad}
            if not trainable_parameters:
                raise ValueError("TTT training requires at least one trainable parameter")
            local_parameters = {
                name: p.detach().requires_grad_(True) for name, p in trainable_parameters.items()
            }
        else:
            local_parameters = {name: p.detach() for name, p in named_parameters}

        with torch.set_grad_enabled(self.training):
            result = functional_call(
                self,
                local_parameters,
                args=(),
                kwargs=dict(
                    ttt_episodes=ttt_episodes,
                    labels=labels,
                    ttt_inner_lr_override=ttt_inner_lr_override,
                    _using_local_parameters=True,
                ),
                tie_weights=False,  # Use the separate local tensor supplied for each tied name.
                strict=False,  # Keep original buffers and any frozen parameters omitted above.
            )

        loss = (
            bc_gradients_util._attach_first_order_gradients(result, trainable_parameters)
            if self.training else result.loss.detach()
        )
        return Qwen2_5_VLCausalLMOutputWithPast(loss=loss)

    def forward(
        self,
        *,
        ttt_episodes: BCEpisodeSequence,
        labels: torch.Tensor,
        ttt_inner_lr_override: float | None = None,
        _using_local_parameters: bool = False,
    ) -> Qwen2_5_VLCausalLMOutputWithPast | _BCSequenceResult:
        """Return the BC loss for an ordered sequence with between-episode adaptation.

        Args:
            ttt_episodes: Host-side episodes in training or validation order. Each carries
                its model inputs and action-token labels for the BC loss and adaptation.
            labels: Sequence-wide labels used to check the total supervised token count.
                A label of -100 marks an ignored token.
            ttt_inner_lr_override: Learning rate for fast-weight updates between episodes.
                Defaults to config.ttt_inner_lr.
            _using_local_parameters: Internal flag set by functional_call when it re-enters
                forward with temporary parameters installed. Run the episode loop directly.

        Returns:
            The mean loss per supervised token.
            Training attaches first-order gradients to the loss for backward().
            Validation returns a detached loss while still adapting between episodes.
        """
        if _using_local_parameters:
            return sequence_modeling.process_sequence(
                self,
                ttt_episodes=ttt_episodes, labels=labels, ttt_inner_lr_override=ttt_inner_lr_override,
            )

        return self._forward_with_local_parameters(
            ttt_episodes, labels, ttt_inner_lr_override,
        )


__all__ = ["TTTE2ENavModel", "TTTE2ENavForConditionalGeneration", "TTTE2ENavForBC"]
