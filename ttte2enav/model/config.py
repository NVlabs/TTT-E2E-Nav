# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import Literal

from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig


class TTTE2ENavConfig(Qwen2_5_VLConfig):
    """Qwen2.5-VL configuration with first-order TTT settings."""

    model_type = "qwen2_5_vl_ttt_e2e_nav"

    def __init__(
        self,
        ttt_fast_weight_mode: Literal["base_mlp", "parallel_mlp"] = "base_mlp",
        ttt_parallel_gate_init: float = 0.0,
        ttt_suffix_layers: int = 9,
        ttt_inner_lr: float = 1.0,
        ttt_inner_lr_init: float | None = None,
        ttt_inner_lr_warmup_steps: int = 0,
        ttt_inner_max_grad_norm: float = 1.0,
        sliding_window_size: int = 8,
        ttt_mini_batch_size: int = 1,
        bc_block_size: int = 64,
        bc_vision_block_size: int = 0,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        if self.attention_dropout != 0:
            raise ValueError("TTT-E2E Nav requires attention_dropout=0")
        if ttt_fast_weight_mode not in {"base_mlp", "parallel_mlp"}:
            raise ValueError("ttt_fast_weight_mode must be 'base_mlp' or 'parallel_mlp'")
        if not math.isfinite(float(ttt_parallel_gate_init)):
            raise ValueError("ttt_parallel_gate_init must be finite")
        if not 0 < int(ttt_suffix_layers) < self.num_hidden_layers:
            raise ValueError(
                "ttt_suffix_layers must be between 1 and num_hidden_layers - 1"
            )
        target_inner_lr = float(ttt_inner_lr)
        initial_inner_lr = target_inner_lr if ttt_inner_lr_init is None else float(ttt_inner_lr_init)
        if not math.isfinite(target_inner_lr):
            raise ValueError("ttt_inner_lr must be finite")
        if not math.isfinite(initial_inner_lr):
            raise ValueError("ttt_inner_lr_init must be finite")
        if not 0 <= initial_inner_lr <= target_inner_lr:
            raise ValueError("ttt_inner_lr values must satisfy 0 <= init <= target")
        try:
            warmup_steps = int(ttt_inner_lr_warmup_steps)
            valid_warmup_steps = (
                warmup_steps >= 0 and float(ttt_inner_lr_warmup_steps) == warmup_steps
            )
        except (TypeError, ValueError, OverflowError):
            valid_warmup_steps = False
        if not valid_warmup_steps:
            raise ValueError("ttt_inner_lr_warmup_steps must be a non-negative integer")
        if not 0 <= float(ttt_inner_max_grad_norm):
            raise ValueError("ttt_inner_max_grad_norm must be non-negative")
        if int(sliding_window_size) < 0:
            raise ValueError("sliding_window_size must be non-negative")
        if int(ttt_mini_batch_size) < 1 or float(ttt_mini_batch_size) != int(ttt_mini_batch_size):
            raise ValueError("ttt_mini_batch_size must be a positive integer")
        if (
            int(bc_block_size) < 1
            or float(bc_block_size) != int(bc_block_size)
        ):
            raise ValueError("bc_block_size must be a positive integer")
        if (
            int(bc_vision_block_size) < 0
            or float(bc_vision_block_size) != int(bc_vision_block_size)
        ):
            raise ValueError("bc_vision_block_size must be a non-negative integer")
        self.ttt_fast_weight_mode = ttt_fast_weight_mode
        self.ttt_parallel_gate_init = float(ttt_parallel_gate_init)
        self.ttt_suffix_layers = int(ttt_suffix_layers)
        self.ttt_inner_lr = target_inner_lr
        self.ttt_inner_lr_init = initial_inner_lr
        self.ttt_inner_lr_warmup_steps = warmup_steps
        self.ttt_inner_max_grad_norm = float(ttt_inner_max_grad_norm)
        self.sliding_window_size = int(sliding_window_size)
        self.ttt_mini_batch_size = int(ttt_mini_batch_size)
        self.bc_block_size = int(bc_block_size)
        self.bc_vision_block_size = int(bc_vision_block_size)


__all__ = ["TTTE2ENavConfig"]
