# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING, Dict, Sequence

import torch

from ttte2enav.model.attention import BatchedRolloutKVCache

if TYPE_CHECKING:
    from .worker import BatchedPolicyState, TokenizedTurnInput
    from ttte2enav.model.model import TTTE2ENavForConditionalGeneration as NavigationModel


def _greedy_decode(logits: torch.Tensor, allowed_tokens: tuple[int, ...]) -> int:
    choices = torch.as_tensor(allowed_tokens, device=logits.device)
    return int(choices[logits[choices].argmax()].item())


def _select_fast_weight_rows(
    weights: Dict[str, torch.Tensor],
    episode_stream_indices_in_batch: Sequence[int],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    indices = list(map(int, episode_stream_indices_in_batch))
    if not indices:
        raise ValueError("TTT rollout batch episode stream selection cannot be empty")
    if indices == list(range(indices[0], indices[0] + len(indices))):
        return {
            name: value[indices[0] : indices[-1] + 1]
            for name, value in weights.items()
        }
    index = torch.as_tensor(indices, dtype=torch.long, device=device)
    return {
        name: value.index_select(0, index) for name, value in weights.items()
    }


@torch.no_grad()
def forward_turns(
    model: NavigationModel, state: BatchedPolicyState, turns: Sequence[TokenizedTurnInput],
    *, compute_next_token_logits: bool, extend_current_turn: bool = False,
) -> tuple[BatchedPolicyState, list[torch.Tensor | None]]:
    """Batch the supplied query tokens by length and return updated stream caches."""
    groups_by_query_count: dict[int, list[int]] = defaultdict(list)
    for index, turn in enumerate(turns):
        groups_by_query_count[turn.input_ids.shape[1]].append(index)

    caches = state.batched_kv_cache.copy()
    logits_by_input: list[torch.Tensor | None] = [None] * len(turns)
    for input_indices in groups_by_query_count.values():
        batch = [turns[i] for i in input_indices]
        stream_indices = [turn.index_in_batch for turn in batch]
        ids = torch.cat([turn.input_ids for turn in batch])
        positions = torch.cat([turn.position_ids for turn in batch], dim=1)
        query_widths = positions.amax(dim=(0, 2)).add(1).tolist()
        stream_caches = [caches[i] for i in stream_indices]

        for row, cache in enumerate(stream_caches):
            window = cache.layers[0].window_kv
            cached_turn_width = window[-1].width if extend_current_turn else 0
            positions[:, row] += cache.sink_width + sum(entry.width for entry in window) - cached_turn_width
            query_widths[row] -= cached_turn_width

        visuals = [turn.visual_features for turn in batch if turn.visual_features is not None]
        updated_caches, logits = model(
            ids,
            positions,
            BatchedRolloutKVCache.from_stream_caches(stream_caches),
            query_widths,
            _select_fast_weight_rows(state.batched_fast_weights, stream_indices, ids.device),
            visual_features=torch.cat(visuals) if visuals else None,
            compute_next_token_logits=compute_next_token_logits,
            extend_current_turn=extend_current_turn,
        )

        for batch_index, (input_index, stream_index, stream_cache) in enumerate(zip(
            input_indices, stream_indices, updated_caches.to_stream_caches(), strict=True,
        )):
            caches[stream_index] = stream_cache
            logits_by_input[input_index] = logits[batch_index] if logits is not None else None

    return replace(state, batched_kv_cache=caches), logits_by_input
