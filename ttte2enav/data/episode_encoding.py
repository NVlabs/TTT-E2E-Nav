# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from functools import cache
from types import MappingProxyType
from collections.abc import Iterable
from typing import Dict, List, Mapping, Sequence, Tuple, TypedDict, cast

from typing_extensions import NotRequired

import torch
from PIL import Image
from transformers import PreTrainedTokenizer

from .qwen_25_util import IGNORE_INDEX, get_rope_index_25, preprocess_qwen_2_visual


# PIRLNav commit 8235b0e, configs/tasks/objectnav_hm3d.yaml defines
# the native six-action space used by training and rollout.
OBJECTNAV_ACTION_TEXT: Mapping[int, str] = {
    0: "End",
    1: "Move",
    2: "Left",
    3: "Right",
    4: "Look Up",
    5: "Look Down",
}


# PIRLNav commit 8235b0e, configs/tasks/objectnav_hm3d.yaml supplies
# the native 0.25 m move and 30-degree turn/look action semantics.
OBJECTNAV_PROMPT_TEMPLATE = (
    "You are a robot performing object navigation. Use the observation history and current observation to "
    "navigate to a {object_category}. For each observation, output exactly one action from: "
    "Move, Left, Right, Look Up, Look Down, or End. Move advances 0.25m; Left and Right turn 30°; "
    "Look Up and Look Down tilt the camera 30°. Use End only after reaching the goal. "
    "Output only the action.\n<image>"
)


def get_action_token_sequences(tokenizer) -> tuple[tuple[int, ...], ...]:
    """Return token sequences for the six ObjectNav actions."""
    result = []
    unknown = getattr(tokenizer, "unk_token_id", None)
    for action_text in OBJECTNAV_ACTION_TEXT.values():
        encoded = tuple(
            int(token_id)
            for token_id in tokenizer.encode(action_text, add_special_tokens=False)
        )
        if not encoded or (unknown is not None and unknown in encoded):
            raise ValueError(f"invalid ObjectNav action tokens for {action_text!r}: {encoded}")
        result.append(encoded)
    if len(set(result)) != len(OBJECTNAV_ACTION_TEXT):
        raise ValueError(f"ObjectNav action token sequences must be distinct: {result}")
    return tuple(result)


@cache
def allowed_tokens_by_action_prefix(
    token_sequences: tuple[tuple[int, ...], ...],
) -> Mapping[tuple[int, ...], tuple[int, ...]]:
    """Map each unfinished action prefix to sorted next tokens, once per vocabulary."""
    next_tokens: dict[tuple[int, ...], set[int]] = {}
    for sequence in token_sequences:
        for position, token in enumerate(sequence):
            next_tokens.setdefault(sequence[:position], set()).add(token)
    return MappingProxyType({prefix: tuple(sorted(tokens)) for prefix, tokens in next_tokens.items()})


def build_objectnav_messages(
    object_category: str, actions: Sequence[int]
) -> List[Dict[str, str]]:
    """Build the observation and target action messages for one BC segment."""
    if not isinstance(object_category, str) or not object_category.strip():
        raise ValueError("object_category must be a non-empty string")
    messages: List[Dict[str, str]] = []
    for index, action in enumerate(actions):
        prompt = (
            OBJECTNAV_PROMPT_TEMPLATE.format(object_category=object_category.strip())
            if index == 0 else "<image>"
        )
        messages.append({"role": "user", "content": prompt})
        messages.append({"role": "assistant", "content": OBJECTNAV_ACTION_TEXT[int(action)]})
    return messages


def mask_non_action_labels(
    labels: torch.Tensor, valid_token_sequences: Sequence[Sequence[int]]
) -> torch.Tensor:
    """Mask every label except tokens within complete assistant actions."""
    keep = torch.zeros_like(labels, dtype=torch.bool)
    for row_index, row in enumerate(labels):
        for sequence in valid_token_sequences:
            sequence_tensor = torch.as_tensor(sequence, dtype=row.dtype, device=row.device)
            width = int(sequence_tensor.numel())
            if width > row.numel():
                continue
            starts = row.unfold(0, width, 1).eq(sequence_tensor).all(dim=-1).nonzero(as_tuple=False).flatten()
            for start in starts.tolist():
                keep[row_index, start : start + width] = True
    return torch.where(keep, labels, torch.full_like(labels, IGNORE_INDEX))


class EncodedBCEpisode(TypedDict):
    input_ids: torch.Tensor
    labels: torch.Tensor
    position_ids: torch.Tensor
    ttt_sink_end: int | torch.Tensor
    turn_token_spans: torch.Tensor
    pixel_values: NotRequired[torch.Tensor]
    image_grid_thw: NotRequired[torch.Tensor]


class EpisodeEncoder:
    def __init__(self, tokenizer: PreTrainedTokenizer, image_processor):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.action_token_sequences = get_action_token_sequences(tokenizer)

    def _process_image(self, image: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        # Transformers v4.51.0 Qwen2-VL image_processing_qwen2_vl.py
        # defines pixel_values and image_grid_thw used by this adapter:
        # https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py
        processor = copy.deepcopy(self.image_processor)
        processed = processor.preprocess(image, return_tensors="pt")
        tensor = processed["pixel_values"]
        if isinstance(tensor, list):
            tensor = tensor[0]
        return tensor, processed["image_grid_thw"][0]

    def encode(self, segment: dict, images: Iterable[Image.Image]) -> EncodedBCEpisode:
        record, start, end = segment["record"], segment["start"], segment["end"]
        actions = record["actions"][start:end]
        image_tensors, image_grids = zip(*(self._process_image(image) for image in images))
        messages = build_objectnav_messages(record["object_category"], actions)
        image_token_lengths = [int(grid.prod() // self.image_processor.merge_size**2) for grid in image_grids]
        encoded = preprocess_qwen_2_visual(
            [messages],
            self.tokenizer,
            grid_thw_image=image_token_lengths,
            grid_thw_video=[],
            return_message_bounds=True,
        )
        message_bounds = encoded.pop("message_bounds", None)
        encoded["labels"] = mask_non_action_labels(encoded["labels"], self.action_token_sequences)
        supervised = encoded["labels"][0][encoded["labels"][0].ne(IGNORE_INDEX)]
        expected = torch.tensor(
            [token for action in actions for token in self.action_token_sequences[action]], dtype=torch.long
        )
        if not torch.equal(supervised.cpu(), expected):
            raise ValueError(
                f"action-text supervision mismatch for {record['episode_id']}[{start}:{end}]: "
                f"expected {len(expected)} tokens, got {len(supervised)}"
            )
        sequence_length = int(encoded["input_ids"].shape[1])
        if sequence_length > int(self.tokenizer.model_max_length):
            raise ValueError(
                f"BC segment {record['episode_id']}[{start}:{end}] has {sequence_length} tokens, "
                f"exceeding model_max_length={self.tokenizer.model_max_length}; reduce --bc_data_max_segment_turns"
            )
        position_ids, _ = get_rope_index_25(
            self.image_processor.merge_size,
            encoded["input_ids"],
            image_grid_thw=torch.stack(image_grids),
            video_grid_thw=None,
        )
        encoded["position_ids"] = position_ids
        encoded["pixel_values"] = torch.cat(image_tensors, dim=0)
        encoded["image_grid_thw"] = torch.stack(image_grids)
        try:
            vision_start_id = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        except AttributeError as exc:
            raise ValueError("BC episode encoding requires tokenizer.convert_tokens_to_ids") from exc
        vision_starts = encoded["input_ids"][0].eq(int(vision_start_id)).nonzero(as_tuple=False).flatten()
        if len(vision_starts) != len(actions):
            raise ValueError(
                "expected one vision start per action, "
                f"got {len(vision_starts)} for {len(actions)} actions"
            )
        bounds = message_bounds[0]
        expected_bound_count = 1 + 2 * len(actions)
        if len(bounds) != expected_bound_count:
            raise ValueError("unexpected BC chat-message boundary count")
        sink_end = int(vision_starts[0])
        turn_token_spans = []
        for turn_index in range(len(actions)):
            user_role, user_start, _ = bounds[1 + 2 * turn_index]
            assistant_role, _, assistant_end = bounds[2 + 2 * turn_index]
            if user_role != "user" or assistant_role != "assistant":
                raise ValueError("BC messages must alternate user and assistant")
            if turn_index == 0:
                turn_start = sink_end
            else:
                turn_start = int(user_start)
            turn_token_spans.append((turn_start, int(assistant_end)))
        if turn_token_spans[-1][1] != sequence_length:
            raise ValueError("final episode turn must end at the sequence boundary")
        supervised_positions = encoded["labels"][0].ne(IGNORE_INDEX).nonzero(as_tuple=False).flatten()
        for position in supervised_positions.tolist():
            containing = sum(turn_start <= position < turn_end for turn_start, turn_end in turn_token_spans)
            if containing != 1:
                raise ValueError(f"supervised action token {position} does not belong to exactly one turn")
        encoded["ttt_sink_end"] = torch.tensor(sink_end, dtype=torch.long)
        encoded["turn_token_spans"] = torch.tensor(turn_token_spans, dtype=torch.long)
        return cast(EncodedBCEpisode, encoded)
