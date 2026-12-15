# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modified by NVIDIA. Modifications are licensed under the Apache License, Version 2.0.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterable, Optional, Sequence

import torch
import torch.nn.functional as F
from torch._dynamo.exc import CacheLimitExceeded
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLAttention, repeat_kv, rotate_half,
)


if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask

_FusedMaskKey = tuple[str, int | None, int, tuple[int, ...], tuple[int, ...], int]
_FusedMaskCache = dict[_FusedMaskKey, "torch.Tensor | BlockMask"]


try:
    # PyTorch 2.5 release and FlexAttention guide: FlexAttention lowers
    # BlockMask sparsity to a fused autograd-capable kernel; cache BlockMasks
    # because construction is relatively expensive.
    # https://pytorch.org/blog/pytorch2-5/ and https://pytorch.org/blog/flexattention/
    from torch.nn.attention.flex_attention import create_block_mask

    from transformers.integrations.flex_attention import compile_friendly_flex_attention
except ImportError:
    create_block_mask = None
    compile_friendly_flex_attention = None


@dataclass
class _CacheEntry:
    key: torch.Tensor
    value: torch.Tensor
    local_position_ids: torch.Tensor
    width: int

    def detached(self) -> "_CacheEntry":
        return _CacheEntry(
            self.key.detach(),
            self.value.detach(),
            self.local_position_ids,
            self.width,
        )


@dataclass
class _LayerKVCache:
    sink_kv: Optional[_CacheEntry]
    window_kv: list[_CacheEntry]

    def append_and_trim_kv_window(
        self, new_turn_kv: list[_CacheEntry], window_size: int, *, detach_new_kv: bool,
    ) -> _LayerKVCache:
        """Return this layer's sink and newest turns, ordered from oldest to newest."""
        if detach_new_kv:
            new_turn_kv = [turn.detached() for turn in new_turn_kv]
        window_kv = self.window_kv + new_turn_kv
        first_retained = max(0, len(window_kv) - window_size)
        return _LayerKVCache(self.sink_kv, window_kv[first_retained:])


@dataclass(frozen=True)
class ModelKVCache:
    """Prompt and retained turn KV for all decoder layers of one episode."""

    layers: list[_LayerKVCache]

    @property
    def sink_width(self) -> int:
        return self.layers[0].sink_kv.width

    def prompt_key_values(self) -> tuple[torch.Tensor, ...]:
        return tuple(tensor for layer in self.layers for tensor in (layer.sink_kv.key, layer.sink_kv.value))

    def detach_prompt(self, *, requires_grad: bool = False) -> ModelKVCache:
        """Share prompt storage while giving the next computation independent autograd leaves."""
        layers = []
        for layer in self.layers:
            sink = layer.sink_kv.detached()
            sink.key.requires_grad_(requires_grad)
            sink.value.requires_grad_(requires_grad)
            layers.append(_LayerKVCache(sink, layer.window_kv))
        return ModelKVCache(layers)

    def detach_window(self) -> ModelKVCache:
        """Truncate turn gradients while preserving the prompt graph."""
        return ModelKVCache([
            _LayerKVCache(layer.sink_kv, [turn.detached() for turn in layer.window_kv])
            for layer in self.layers
        ])


@dataclass
class _FusedAttentionLayout:
    query_positions: torch.Tensor
    key_positions: torch.Tensor
    attention_mask: torch.Tensor | BlockMask
    turn_token_counts: tuple[int, ...]


_FLEX_MASK_COMPILE_ENABLED = True


def _create_fused_block_mask(
    mask_mod: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    query_length: int,
    key_length: int,
    device: torch.device,
) -> BlockMask:
    global _FLEX_MASK_COMPILE_ENABLED

    if _FLEX_MASK_COMPILE_ENABLED:
        # Transformers v4.51 generation prefill raises Dynamo's cache
        # limit to 64 because FlexAttention mask creation compiles multiple
        # shape-specialized graphs: transformers/generation/utils.py::_prefill_chunking.
        torch._dynamo.config.cache_size_limit = max(
            torch._dynamo.config.cache_size_limit, 64
        )
        try:
            return create_block_mask(
                mask_mod,
                B=None,
                H=None,
                Q_LEN=query_length,
                KV_LEN=key_length,
                device=str(device),
                _compile=True,
            )
        except CacheLimitExceeded:
            _FLEX_MASK_COMPILE_ENABLED = False
    return create_block_mask(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=query_length,
        KV_LEN=key_length,
        device=str(device),
        _compile=False,
    )


def _span_local_positions(position_ids: torch.Tensor, start: int, end: int) -> tuple[torch.Tensor, int]:
    span = position_ids[:, :, start:end]
    base = span[0, 0, 0]
    local = span - base
    width = int(local.max().item()) + 1
    return local, width


def _consecutive_previous_positions(entries: Iterable[_CacheEntry], history_start: int) -> list[torch.Tensor]:
    cursor = history_start
    positions = []
    for entry in entries:
        positions.append(entry.local_position_ids + cursor)
        cursor += entry.width
    return positions


def _fused_block_attention_mask(
    sink_tokens: int,
    history_token_counts: tuple[int, ...],
    turn_token_counts: tuple[int, ...],
    window: int,
    device: torch.device,
    attention_mask_cache: _FusedMaskCache,
) -> torch.Tensor | BlockMask:
    """Build the packed live-current/detached-history routing mask once per layout signature."""
    signature = (
        device.type,
        device.index,
        sink_tokens,
        history_token_counts,
        turn_token_counts,
        window,
    )
    cached = attention_mask_cache.get(signature)
    if cached is not None:
        return cached

    turn_count = len(turn_token_counts)
    history_count = len(history_token_counts)
    query_turns = torch.repeat_interleave(
        torch.arange(turn_count, device=device, dtype=torch.int32),
        torch.tensor(turn_token_counts, device=device),
    )
    query_local = torch.cat(
        [torch.arange(count, device=device, dtype=torch.int32) for count in turn_token_counts]
    )

    key_types = []
    key_owners = []
    key_logical_entries = []
    key_local = []

    def append_part(kind: int, owner: int, logical_entry: int, token_count: int) -> None:
        key_types.append(torch.full((token_count,), kind, device=device, dtype=torch.int32))
        key_owners.append(torch.full((token_count,), owner, device=device, dtype=torch.int32))
        key_logical_entries.append(
            torch.full((token_count,), logical_entry, device=device, dtype=torch.int32)
        )
        key_local.append(torch.arange(token_count, device=device, dtype=torch.int32))

    for turn_index in range(turn_count):
        append_part(0, turn_index, -1, sink_tokens)
    for history_index, token_count in enumerate(history_token_counts):
        append_part(1, -1, history_index, token_count)
    for turn_index, token_count in enumerate(turn_token_counts):
        append_part(3, turn_index, history_count + turn_index, token_count)

    key_types = torch.cat(key_types)
    key_owners = torch.cat(key_owners)
    key_logical_entries = torch.cat(key_logical_entries)
    key_local = torch.cat(key_local)

    def mask_mod(
        batch_index: torch.Tensor | None,
        head_index: torch.Tensor | None,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
    ) -> torch.Tensor:
        del batch_index, head_index
        query_valid = query_index < query_turns.numel()
        key_valid = key_index < key_types.numel()
        safe_query_index = torch.clamp(query_index, max=query_turns.numel() - 1)
        safe_key_index = torch.clamp(key_index, max=key_types.numel() - 1)
        query_turn = query_turns[safe_query_index]
        retained_start = torch.clamp(history_count + query_turn - window, min=0)
        sink_visible = (key_types[safe_key_index] == 0) & (
            key_owners[safe_key_index] == query_turn
        )
        history_visible = (
            (key_types[safe_key_index] == 1)
            & (key_logical_entries[safe_key_index] >= retained_start)
        )
        live_visible = (
            (key_types[safe_key_index] == 3)
            & (key_logical_entries[safe_key_index] >= retained_start)
            & (
                (key_owners[safe_key_index] < query_turn)
                | (
                    (key_owners[safe_key_index] == query_turn)
                    & (key_local[safe_key_index] <= query_local[safe_query_index])
                )
            )
        )
        return query_valid & key_valid & (
            sink_visible | history_visible | live_visible
        )

    query_length = int(query_turns.numel())
    key_length = int(key_types.numel())
    if device.type == "cpu":
        query_indices = torch.arange(query_length, device=device)[:, None]
        key_indices = torch.arange(key_length, device=device)[None, :]
        attention_mask = mask_mod(None, None, query_indices, key_indices)
    elif device.type == "cuda":
        if create_block_mask is None or compile_friendly_flex_attention is None:
            raise RuntimeError(
                "CUDA fused block attention requires PyTorch FlexAttention"
            )
        attention_mask = _create_fused_block_mask(
            mask_mod, query_length, key_length, device
        )
    else:
        raise RuntimeError(
            f"fused block attention supports CPU and CUDA, got {device.type}"
        )
    attention_mask_cache[signature] = attention_mask
    return attention_mask


def prepare_block_attention_layout(
    local_positions: list[torch.Tensor],
    turn_position_widths: tuple[int, ...],
    cache: _LayerKVCache,
    sink_width: int,
    window: int,
    attention_mask_cache: _FusedMaskCache,
) -> _FusedAttentionLayout:
    """Return query and packed key RoPE positions, turn token counts, and the block mask.

    Each query sees its prompt sink, the retained history, and its causal prefix
    within the current turn. CPU returns a boolean [query_tokens, key_tokens]
    mask with True for visible keys. CUDA returns the equivalent FlexAttention BlockMask.
    """
    if cache.sink_kv is None:
        raise RuntimeError("block attention requires a prompt sink")
    history = cache.window_kv
    history_widths = tuple(entry.width for entry in history)
    history_token_counts = tuple(entry.key.shape[2] for entry in history)
    turn_token_counts = tuple(position.shape[2] for position in local_positions)
    positions_by_turn = []
    cursor = sink_width + sum(history_widths)
    for positions, width in zip(local_positions, turn_position_widths):
        positions_by_turn.append(positions + cursor)
        cursor += width

    logical_widths = history_widths + turn_position_widths
    shifted_sink_positions = []
    history_count = len(history)
    for turn_index in range(len(turn_position_widths)):
        retained_start = max(0, history_count + turn_index - window)
        evicted_width = sum(logical_widths[:retained_start])
        shifted_sink_positions.append(cache.sink_kv.local_position_ids + evicted_width)

    query_positions = torch.cat(positions_by_turn, dim=2)
    history_positions = _consecutive_previous_positions(history, sink_width)
    attention_mask = _fused_block_attention_mask(
        cache.sink_kv.key.shape[2],
        history_token_counts,
        turn_token_counts,
        window,
        local_positions[0].device,
        attention_mask_cache,
    )
    return _FusedAttentionLayout(
        query_positions=query_positions,
        key_positions=torch.cat([*shifted_sink_positions, *history_positions, query_positions], dim=2),
        attention_mask=attention_mask,
        turn_token_counts=turn_token_counts,
    )


@dataclass(frozen=True)
class RolloutAttentionLayout:
    """Positions, padding and mask shared by all decoder layers in one rollout forward."""

    query_positions: torch.Tensor
    key_positions: torch.Tensor
    key_padding: list[int]
    attention_mask: torch.Tensor
    turn_positions: list[torch.Tensor]
    turn_widths: list[int]
    extend_current_turn: bool


class BatchedRolloutKVCache:
    """KV for one rollout forward batch, indexed by layer then by batch index."""

    def __init__(self, layers: list[tuple[_LayerKVCache, ...]]) -> None:
        self._layers = layers

    @classmethod
    def from_stream_caches(cls, stream_caches: list[ModelKVCache]) -> BatchedRolloutKVCache:
        return cls(list(zip(*(cache.layers for cache in stream_caches), strict=True)))

    def copy(self) -> BatchedRolloutKVCache:
        """Copy the layer table so layer updates leave the input cache intact."""
        return BatchedRolloutKVCache(self._layers.copy())

    def to_stream_caches(self) -> list[ModelKVCache]:
        return [ModelKVCache(list(layers)) for layers in zip(*self._layers, strict=True)]

    def prepare_rollout_attention_layout(
        self,
        query_positions: torch.Tensor,
        query_widths: list[int],
        *,
        dtype: torch.dtype,
        extend_current_turn: bool,
    ) -> RolloutAttentionLayout:
        """Return the shared rollout positions, per-stream padding, and additive causal mask.

        The mask has shape [batch_size, 1, query_tokens, padded_key_tokens].
        Visible keys have zero bias. Future new tokens and padded keys have the
        minimum finite value of the mask dtype. The layout also carries each
        updated turn's local positions and width for saving its unpadded KV.
        """
        key_positions_by_stream = []
        turn_positions_by_stream = []
        turn_widths = []
        # Each layer stores the same turns at the same positions.
        for stream_index, (layer_cache, query_width) in enumerate(zip(self._layers[0], query_widths, strict=True)):
            sink = layer_cache.sink_kv
            window = layer_cache.window_kv
            stream_query_positions = query_positions[:, stream_index:stream_index + 1]
            history_positions = _consecutive_previous_positions(window, sink.width)
            key_positions_by_stream.append(torch.cat(
                [sink.local_position_ids, *history_positions, stream_query_positions], dim=2,
            ))

            turn_start = sink.width + sum(entry.width for entry in window)
            turn_positions = stream_query_positions - turn_start
            turn_width = int(query_width)
            if extend_current_turn:
                current_turn = window[-1]
                turn_positions = torch.cat(
                    [current_turn.local_position_ids, turn_positions + current_turn.width], dim=2,
                )
                turn_width += current_turn.width
            turn_positions_by_stream.append(turn_positions)
            turn_widths.append(turn_width)

        key_lengths = [positions.shape[2] for positions in key_positions_by_stream]
        max_key_length = max(key_lengths)
        key_padding = [max_key_length - length for length in key_lengths]
        key_positions = torch.cat([
            F.pad(positions, (0, padding))
            for positions, padding in zip(key_positions_by_stream, key_padding, strict=True)
        ], dim=1)

        # Query token i sees the entire cached history and new tokens through i.
        device = query_positions.device
        query_length = query_positions.shape[2]
        past_lengths = torch.tensor(key_lengths, device=device) - query_length
        last_visible_key = past_lengths[:, None, None] + torch.arange(query_length, device=device)[None, :, None]
        key_indices = torch.arange(max_key_length, device=device)
        masked_keys = key_indices > last_visible_key
        attention_mask = torch.zeros(masked_keys.shape, device=device, dtype=dtype)
        attention_mask.masked_fill_(masked_keys, torch.finfo(dtype).min)
        return RolloutAttentionLayout(
            query_positions=query_positions,
            key_positions=key_positions,
            key_padding=key_padding,
            attention_mask=attention_mask.unsqueeze(1),
            turn_positions=turn_positions_by_stream,
            turn_widths=turn_widths,
            extend_current_turn=extend_current_turn,
        )

    def pack_layer(
        self, layer_index: int, new_key: torch.Tensor, new_value: torch.Tensor, key_padding: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Combine cached and new KV and pad each batch entry to the same key length."""
        keys = []
        values = []
        for index, (cache, padding) in enumerate(zip(self._layers[layer_index], key_padding, strict=True)):
            history = [cache.sink_kv, *cache.window_kv]
            batch_slice = slice(index, index + 1)
            key = torch.cat([entry.key for entry in history] + [new_key[batch_slice]], dim=2)
            value = torch.cat([entry.value for entry in history] + [new_value[batch_slice]], dim=2)
            keys.append(F.pad(key, (0, 0, 0, padding)))
            values.append(F.pad(value, (0, 0, 0, padding)))
        return torch.cat(keys, dim=0), torch.cat(values, dim=0)

    def update_layer(
        self, layer_index: int, new_key: torch.Tensor, new_value: torch.Tensor, layout: RolloutAttentionLayout,
    ) -> None:
        """Save the unpadded turn KV. The policy trims the window after action acceptance."""
        updated = []
        for index, (cache, positions, width) in enumerate(zip(
            self._layers[layer_index], layout.turn_positions, layout.turn_widths, strict=True,
        )):
            window = cache.window_kv
            batch_slice = slice(index, index + 1)
            key = new_key[batch_slice]
            value = new_value[batch_slice]
            if layout.extend_current_turn:
                current_turn = window[-1]
                key = torch.cat([current_turn.key, key], dim=2)
                value = torch.cat([current_turn.value, value], dim=2)
                window = window[:-1]
            updated.append(_LayerKVCache(cache.sink_kv, [*window, _CacheEntry(key, value, positions, width)]))
        self._layers[layer_index] = tuple(updated)


class Attention(Qwen2_5_VLAttention):
    """Qwen attention with explicit prompt, trajectory, and rollout KV operations."""

    def _apply_rotary_embedding(self, states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        cos, sin = self.rotary_emb(states, position_ids)
        # Select temporal, height, and width rotations for their assigned head channels.
        sections = self.config.rope_scaling["mrope_section"] * 2
        cos = torch.cat(
            [m[i % 3] for i, m in enumerate(cos.split(sections, dim=-1))], dim=-1
        ).unsqueeze(1)
        sin = torch.cat(
            [m[i % 3] for i, m in enumerate(sin.split(sections, dim=-1))], dim=-1
        ).unsqueeze(1)
        return (states * cos) + (rotate_half(states) * sin)

    def _project_qkv(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, query_length, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(
            batch_size, query_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        raw_key = self.k_proj(hidden_states).view(
            batch_size, query_length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        raw_value = self.v_proj(hidden_states).view(
            batch_size, query_length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        return query, raw_key, raw_value

    def _scaled_dot_product_attention(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor,
    ) -> torch.Tensor:
        groups = self.num_key_value_groups
        return F.scaled_dot_product_attention(
            query, repeat_kv(key, groups), repeat_kv(value, groups), attn_mask=mask,
            dropout_p=0.0,
        )

    def _project_output(self, attention_output: torch.Tensor) -> torch.Tensor:
        batch_size, _, token_count, _ = attention_output.shape
        merged_heads = attention_output.transpose(1, 2).reshape(batch_size, token_count, -1)
        return self.o_proj(merged_heads)

    def prefill_prompt(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, width: int, causal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, _CacheEntry]:
        """Attend within the prompt and save its unrotated KV for later turns."""
        query, raw_key, raw_value = self._project_qkv(hidden_states)
        sink = _CacheEntry(raw_key, raw_value, positions, width)
        # Separate the attention and saved-KV gradient paths. contiguous() can alias the saved tensors.
        key = raw_key.clone(memory_format=torch.contiguous_format)
        value = raw_value.clone(memory_format=torch.contiguous_format)
        query = self._apply_rotary_embedding(query, positions)
        key = self._apply_rotary_embedding(key, positions)
        mask = torch.zeros_like(causal_mask, dtype=query.dtype).masked_fill(causal_mask, torch.finfo(query.dtype).min)
        attention_output = self._scaled_dot_product_attention(query, key, value, mask[None, None])
        return self._project_output(attention_output), sink

    def forward_block(
        self, hidden_states: torch.Tensor, cache: _LayerKVCache, layout: _FusedAttentionLayout,
        local_positions: list[torch.Tensor], turn_position_widths: tuple[int, ...],
    ) -> tuple[torch.Tensor, list[_CacheEntry]]:
        """Attend over the prompt and sliding history, then return raw KV for each turn in the block."""
        query, raw_key, raw_value = self._project_qkv(hidden_states)
        turn_keys = raw_key.split(layout.turn_token_counts, dim=2)
        turn_values = raw_value.split(layout.turn_token_counts, dim=2)

        sink_copies = [cache.sink_kv.key] * len(layout.turn_token_counts)
        sink_values = [cache.sink_kv.value] * len(layout.turn_token_counts)
        history_keys = [entry.key for entry in cache.window_kv]
        history_values = [entry.value for entry in cache.window_kv]
        key_parts = sink_copies + history_keys + list(turn_keys)
        value_parts = sink_values + history_values + list(turn_values)
        query = self._apply_rotary_embedding(query, layout.query_positions)
        key = self._apply_rotary_embedding(torch.cat(key_parts, dim=2), layout.key_positions)
        value = torch.cat(value_parts, dim=2)

        if query.device.type == "cuda":
            attention_output = compile_friendly_flex_attention(
                query,
                key,
                value,
                block_mask=layout.attention_mask,
                enable_gqa=True,
            )
        else:
            attention_output = self._scaled_dot_product_attention(query, key, value, layout.attention_mask[None, None])

        new_turn_kv = [
            _CacheEntry(key, value, positions, width)
            for key, value, positions, width in zip(
                turn_keys, turn_values, local_positions, turn_position_widths
            )
        ]
        return self._project_output(attention_output), new_turn_kv

    def forward_rollout_turn(
        self,
        hidden_states: torch.Tensor,
        kv_cache: BatchedRolloutKVCache,
        layout: RolloutAttentionLayout,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Attend to the active batch and return the new unrotated keys and values."""
        query, new_key, new_value = self._project_qkv(hidden_states)
        key, value = kv_cache.pack_layer(self.layer_idx, new_key, new_value, layout.key_padding)
        query = self._apply_rotary_embedding(query, layout.query_positions)
        key = self._apply_rotary_embedding(key, layout.key_positions)
        attention_output = self._scaled_dot_product_attention(query, key, value, layout.attention_mask)
        return self._project_output(attention_output), new_key, new_value
