# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import time
from pathlib import Path
from typing import Callable

import torch
from transformers import TrainerCallback


def latest_complete_checkpoint(output_dir: str) -> Path | None:
    """Return the newest checkpoint whose Trainer save reached its final marker."""
    # Transformers v4.51.0 Trainer._save_checkpoint writes
    # trainer_state.json after model, optimizer/scheduler, scaler, and RNG state;
    # requiring it rejects a directory interrupted during those earlier writes:
    # https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/trainer.py
    complete = []
    for path in Path(output_dir).glob("checkpoint-*"):
        try:
            step = int(path.name.removeprefix("checkpoint-"))
        except ValueError:
            continue
        if path.is_dir() and (path / "trainer_state.json").is_file():
            complete.append((step, path))
    return max(complete, default=(None, None), key=lambda item: item[0])[1]


def checkpoint_reached_stop_step(checkpoint: Path | None, stop_step: int | None) -> bool:
    if checkpoint is None or stop_step is None:
        return False
    saved_state = json.loads((checkpoint / "trainer_state.json").read_text())
    return saved_state["global_step"] >= stop_step


class StopAfterStepsCallback(TrainerCallback):
    """Stop after a completed optimizer update and use Trainer's normal save path."""

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= args.stop_after_steps:
            control.should_save = True
            control.should_training_stop = True
        return control


class PreTimeoutCheckpointCallback(TrainerCallback):
    """Request one normal distributed Trainer save before the allocation ends."""

    def __init__(
        self,
        deadline_epoch: float,
        margin_seconds: float,
        now: Callable[[], float] = time.time,
    ):
        if margin_seconds <= 0:
            raise ValueError("pre-timeout checkpoint margin must be positive")
        self.deadline_epoch = deadline_epoch
        self.margin_seconds = margin_seconds
        self._now = now
        self._save_requested = False

    def _coordinated_due(self, args) -> bool:
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        is_rank_zero = not distributed or torch.distributed.get_rank() == 0
        due = is_rank_zero and self._now() >= self.deadline_epoch - self.margin_seconds
        if not distributed:
            return due

        backend = torch.distributed.get_backend()
        device = args.device if backend == "nccl" else torch.device("cpu")
        flag = torch.tensor(due, dtype=torch.uint8, device=device)
        # Every rank enters this callback after the same optimizer step. Rank 0
        # owns the wall-clock decision; broadcasting it keeps the save path
        # collective even if node clocks or callback arrival times differ.
        torch.distributed.broadcast(flag, src=0)
        return bool(flag.item())

    def on_step_end(self, args, state, control, **kwargs):
        if self._save_requested:
            return control
        if self._coordinated_due(args):
            self._save_requested = True
            control.should_save = True
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                logging.warning(
                    "requesting pre-timeout checkpoint at optimizer step %s with %.1f minutes remaining",
                    state.global_step,
                    max(0.0, (self.deadline_epoch - self._now()) / 60),
                )
        return control
