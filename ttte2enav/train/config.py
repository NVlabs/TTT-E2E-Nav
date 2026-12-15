# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass, field
from typing import Literal, Optional, TypedDict

import transformers


@dataclass
class ModelArguments:
    base_model: str = field(metadata={"help": "Hugging Face model ID for the starting weights, tokenizer, and image processor."})
    max_position_embeddings: Optional[int] = field(
        default=None,
        metadata={"help": "Optional Qwen2.5-VL model position-limit override."},
    )
    tune_mm_llm: bool = field(default=False)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)

    sliding_window_size: int = field(
        default=8,
        metadata={
            "help": "Maximum number of previous turns the current turn can attend to when predicting action. "
            "Zero keeps only the prompt and current turn.",
        },
    )
    bc_block_size: int = field(
        default=48,
        metadata={
            "help": "Number of consecutive turns processed together by the decoder during BC. "
            "Gradients through turn history stop between blocks. "
            "Larger blocks can improve parallelism and increase memory use.",
        },
    )
    bc_vision_block_size: int = field(
        default=32,
        metadata={
            "help": "Maximum turn images per BC vision block. Tune this to improve training efficiency. "
            "Larger blocks can improve parallelism and increase memory use. "
            "Zero encodes all images in the episode together.",
        },
    )
    ttt_fast_weight_mode: Literal["base_mlp", "parallel_mlp"] = field(
        default="base_mlp",
        metadata={
            "help": "Selects which MLP weights adapt. base_mlp uses the original decoder MLP. "
            "parallel_mlp uses an added MLP branch."
        },
    )
    ttt_parallel_gate_init: float = field(
        default=0.0,
        metadata={
            "help": "Initial value of the learned gate for the parallel MLP. "
            "Zero makes the branch contribute nothing at initialization."
        },
    )
    ttt_suffix_layers: int = field(
        default=9,
        metadata={"help": "Number of final decoder layers whose MLP weights adapt."},
    )
    ttt_inner_lr: float = field(
        default=1.0,
        metadata={"help": "Target learning rate for fast-weight updates between episodes during BC."},
    )
    ttt_inner_lr_init: Optional[float] = field(
        default=None,
        metadata={"help": "Initial TTT inner learning rate; defaults to --ttt_inner_lr."},
    )
    ttt_inner_lr_warmup_steps: int = field(
        default=0,
        metadata={"help": "Linear TTT inner-LR warmup length in outer optimizer steps."},
    )
    ttt_inner_max_grad_norm: float = field(
        default=1.0,
        metadata={"help": "Global L2 norm limit for fast-weight gradients. Zero disables clipping."},
    )
    ttt_mini_batch_size: int = field(
        default=8,
        metadata={"help": "Number of demonstration turns per trajectory GD update."},
    )

    def __post_init__(self) -> None:
        if self.max_position_embeddings is not None and self.max_position_embeddings <= 0:
            raise ValueError("--max_position_embeddings must be positive")


class BCDatasetSource(TypedDict):
    name: str
    root: str


@dataclass
class DataArguments:
    bc_datasets: list[BCDatasetSource]
    bc_data_split_manifest: str = field(metadata={"help": "Saved validation episodes and their ordered groups."})
    bc_data_episodes_per_sequence: int = field(
        default=4, metadata={"help": "Maximum same-scene segments per multi-episode sequence."},
    )
    bc_data_max_segment_turns: int = field(
        default=500,
        metadata={"help": "Maximum observation-action turns per demonstration segment."},
    )
    # Qwen2.5-VL merges a 2 × 2 grid of 14 × 14 patches into one visual token.
    # https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py
    max_pixels: int = field(
        default=28 * 28 * 576,
        metadata={"help": "Maximum pixels per resized frame. The default caps each frame at 576 visual tokens."},
    )
    min_pixels: int = field(
        default=28 * 28 * 16,
        metadata={"help": "Minimum pixels per resized frame. The default requires at least 16 visual tokens per frame."},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    stop_after_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Stop and checkpoint at this global optimizer step without changing the max_steps LR schedule."},
    )
    model_max_length: int = field(
        default=512,
        metadata={"help": "Maximum token count per BC demonstration segment. Longer segments raise an error."},
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None
    vision_checkpoint_offload_cpu: bool = field(
        default=False,
        metadata={"help": "Offload tensors saved by Qwen vision checkpointing to pinned CPU memory."},
    )
    bc_sort_buffer_size: int = field(
        default=0,
        metadata={
            "help": "Number of sequences to sort together before forming global batches. "
            "Larger buffers group sequences more tightly by length. "
            "Smaller buffers allow more length variation within a batch. Zero skips length sorting."
        },
    )

    def __post_init__(self):
        if self.stop_after_steps is not None:
            if (
                isinstance(self.stop_after_steps, bool)
                or not isinstance(self.stop_after_steps, int)
                or self.stop_after_steps <= 0
            ):
                raise ValueError("stop_after_steps must be a positive integer or None")
            if self.save_only_model:
                raise ValueError("stop_after_steps requires save_only_model=False for a resumable checkpoint")
        super().__post_init__()


def validate_ttt_training_arguments(model_args, data_args) -> None:
    """Validate cross-dataclass TTT options before loading model or data."""
    if data_args.bc_data_episodes_per_sequence < 1 or data_args.bc_data_max_segment_turns < 1:
        raise ValueError("episodes per sequence and turns per segment must be positive")
    if model_args.ttt_mini_batch_size < 1:
        raise ValueError("--ttt_mini_batch_size must be a positive integer")
    if model_args.bc_block_size < 1:
        raise ValueError("--bc_block_size must be a positive integer")
    if model_args.bc_vision_block_size < 0:
        raise ValueError("--bc_vision_block_size must be a non-negative integer")


def validate_training_setup(model_args: ModelArguments, data_args: DataArguments, training_args: TrainingArguments) -> None:
    validate_ttt_training_arguments(model_args, data_args)
    if training_args.do_eval and not training_args.do_train:
        raise ValueError("Standalone validation is unsupported. Enable do_train for BC training.")
    if training_args.per_device_train_batch_size != 1:
        raise ValueError("TTT-E2E Nav requires --per_device_train_batch_size 1")
    if training_args.fsdp:
        raise ValueError("TTT-E2E Nav does not support FSDP")
    deepspeed_config = training_args.deepspeed
    if isinstance(deepspeed_config, str):
        with open(deepspeed_config, encoding="utf-8") as handle:
            deepspeed_config = json.load(handle)
    if (
        isinstance(deepspeed_config, dict)
        and deepspeed_config.get("zero_optimization", {}).get("stage", 0) == 3
    ):
        raise ValueError("TTT-E2E Nav supports ZeRO-2 but not ZeRO-3")

    if training_args.dataloader_drop_last:
        raise ValueError("multi-episode epochs require --dataloader_drop_last false")
    if training_args.dataloader_persistent_workers:
        raise ValueError("multi-episode training requires --dataloader_persistent_workers false")
    if training_args.per_device_eval_batch_size != 1:
        raise ValueError("BC validation requires --per_device_eval_batch_size 1")
    if training_args.vision_checkpoint_offload_cpu and not training_args.gradient_checkpointing:
        raise ValueError("vision checkpoint CPU offload requires gradient_checkpointing=true")
