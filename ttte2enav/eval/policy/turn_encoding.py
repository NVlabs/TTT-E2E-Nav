# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from PIL import Image

from ttte2enav.data.episode_encoding import OBJECTNAV_ACTION_TEXT, OBJECTNAV_PROMPT_TEMPLATE, mask_non_action_labels
from ttte2enav.model.trajectory_gd import TrajectoryMiniBatch
from ttte2enav.data.qwen_25_util import preprocess_qwen_2_visual

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
    from transformers.image_processing_utils import BaseImageProcessor
    from ttte2enav.model.model import TTTE2ENavForConditionalGeneration


@dataclass
class TurnEncoder:
    tokenizer: PreTrainedTokenizerBase
    image_processor: BaseImageProcessor
    model: TTTE2ENavForConditionalGeneration
    action_token_sequences: tuple[tuple[int, ...], ...]
    action_suffixes: tuple[torch.Tensor, ...] = field(init=False)
    _action_suffix_labels: tuple[torch.Tensor, ...] = field(init=False)

    def __post_init__(self) -> None:
        # Tokenize the full assistant ending exactly as in Qwen conversation preprocessing.
        self.action_suffixes = tuple(
            torch.tensor([self.tokenizer.encode(OBJECTNAV_ACTION_TEXT[i] + "<|im_end|>\n", add_special_tokens=False)])
            for i in range(len(self.action_token_sequences))
        )
        self._action_suffix_labels = tuple(
            mask_non_action_labels(suffix, [action_tokens])
            for suffix, action_tokens in zip(self.action_suffixes, self.action_token_sequences, strict=True)
        )

    def _position_ids(self, input_ids: torch.Tensor, image_grid: torch.Tensor) -> torch.Tensor:
        positions, _ = self.model.get_rope_index(
            input_ids=input_ids, image_grid_thw=image_grid, attention_mask=torch.ones_like(input_ids),
        )
        return positions

    def _append_action_tokens(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor, action_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        suffix_ids, suffix_positions = self.encode_turn_continuation(action_tokens, position_ids[0, 0, -1] + 1)
        return torch.cat([input_ids, suffix_ids], dim=1), torch.cat([position_ids, suffix_positions], dim=2)

    def _action_labels(self, observation_token_count: int, action_id: int) -> torch.Tensor:
        """Supervise the known action only within the assistant suffix."""
        return torch.nn.functional.pad(
            self._action_suffix_labels[action_id], (observation_token_count, 0), value=-100,
        ).to(self.model.device)

    def preprocess_frame(self, jpeg: bytes) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(io.BytesIO(jpeg)) as image:
            processed_image = self.image_processor.preprocess(image.convert("RGB"), return_tensors="pt")
        pixel_values = processed_image["pixel_values"]
        return (
            pixel_values[0] if isinstance(pixel_values, list) else pixel_values,
            processed_image["image_grid_thw"][0],
        )

    def encode_turn_start(
        self,
        object_category: str,
        image_grid: torch.Tensor,
        *,
        is_first_turn: bool,
        action_prefix: Sequence[int] = (),
    ) -> tuple[tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor, torch.Tensor]:
        """Encode an observation and any known action prefix, returning the sink on the first turn."""
        prompt = "<image>"
        if is_first_turn:
            object_category = str(object_category).strip()
            assert object_category, "object_category must be non-empty"
            prompt = OBJECTNAV_PROMPT_TEMPLATE.format(object_category=object_category)

        image_token_count = int(image_grid.prod() // self.image_processor.merge_size**2)
        tokenized_turn = preprocess_qwen_2_visual(
            [[{"role": "user", "content": prompt}]],
            self.tokenizer,
            grid_thw_image=[image_token_count],
            return_message_bounds=True,
            add_generation_prompt=True,
        )
        input_ids = tokenized_turn["input_ids"].to(self.model.device)
        image_grid_batch = image_grid.unsqueeze(0).to(self.model.device)
        position_ids = self._position_ids(input_ids, image_grid_batch)
        if is_first_turn:
            vision_start_id = int(self.tokenizer.convert_tokens_to_ids("<|vision_start|>"))
            turn_start = int(input_ids[0].eq(vision_start_id).nonzero(as_tuple=False)[0])
        else:
            _, turn_start, _ = tokenized_turn["message_bounds"][0][1]

        episode_prompt = (input_ids[:, :turn_start], position_ids[:, :, :turn_start]) if is_first_turn else None
        input_ids = input_ids[:, turn_start:]
        position_ids = position_ids[:, :, turn_start:]
        if action_prefix:
            input_ids, position_ids = self._append_action_tokens(
                input_ids, position_ids, input_ids.new_tensor([action_prefix]),
            )
        return episode_prompt, input_ids, position_ids

    def encode_turn_continuation(
        self, token_ids: torch.Tensor, start_position: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Assign positions to new text tokens starting at the supplied position."""
        token_ids = token_ids.to(self.model.device)
        # Transformers v4.51.0 Qwen2.5-VL get_rope_index gives post-image text consecutive positions on all axes.
        positions = torch.arange(token_ids.shape[1], device=token_ids.device, dtype=torch.long) + start_position
        return token_ids, positions.view(1, 1, -1).expand(3, 1, -1)

    def iter_trajectory_mini_batches(
        self, trajectory_turns: Iterator[tuple[bytes, int]], category: str, loss_mask: list[bool],
    ) -> Iterator[TrajectoryMiniBatch]:
        """Yield tokenized trajectory mini-batches through the last supervised action."""
        mini_batch_size = self.model.config.ttt_mini_batch_size
        last_supervised_turn_index = next((i for i in reversed(range(len(loss_mask))) if loss_mask[i]), None)
        # Keep every mini-batch for an all-false mask. Otherwise stop after the last mini-batch with supervision.
        mini_batch_start_limit = len(loss_mask) if last_supervised_turn_index is None else last_supervised_turn_index + 1

        for start in range(0, mini_batch_start_limit, mini_batch_size):
            mini_batch_loss_mask = loss_mask[start:start + mini_batch_size]
            ids, positions, labels, pixels, grids = [], [], [], [], []
            prompt = None
            for turn_index, supervised in enumerate(mini_batch_loss_mask, start=start):
                try:
                    jpeg, action = next(trajectory_turns)
                except StopIteration as error:
                    raise ValueError("trajectory ended before its declared length") from error
                pixel, grid = self.preprocess_frame(jpeg)
                is_first = turn_index == 0
                episode_prompt, observation_ids, observation_positions = self.encode_turn_start(
                    category, grid, is_first_turn=is_first,
                )
                if is_first:
                    prompt = episode_prompt
                turn_ids, turn_positions = self._append_action_tokens(
                    observation_ids, observation_positions, self.action_suffixes[action],
                )
                target = self._action_labels(observation_ids.shape[1], action)
                if not bool(target[:, 1:].ne(-100).any()):
                    raise ValueError("trajectory action has no supervised tokens")
                ids.append(turn_ids)
                positions.append(turn_positions)
                labels.append(target if supervised else torch.full_like(target, -100))
                pixels.append(pixel)
                grids.append(grid)
            yield TrajectoryMiniBatch(
                input_ids=ids,
                position_ids=positions,
                labels=labels,
                supervised_turn_indices=[i for i, supervised in enumerate(mini_batch_loss_mask) if supervised],
                pixel_values=torch.cat(pixels).to(device=self.model.device, dtype=self.model.dtype),
                image_grids=torch.stack(grids).to(self.model.device),
                prompt=prompt,
            )
