# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import asdict
from itertools import islice
from typing import TYPE_CHECKING

import numpy as np
import torch
from transformers import Trainer, TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from ttte2enav.data.multi_episode import MultiEpisodeSequenceSampler
from ttte2enav.train.checkpoint import StopAfterStepsCallback
from ttte2enav.train.util import create_optimizer as create_bc_optimizer
from ttte2enav.train.util import supervised_causal_token_count, ttt_inner_lr_for_step

if TYPE_CHECKING:
    from .config import DataArguments


class LogBCDataArgumentsCallback(TrainerCallback):
    def __init__(self, data_args: DataArguments) -> None:
        self._data_arguments = asdict(data_args)

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs) -> None:
        if state.is_world_process_zero:
            import wandb

            # Trainer 4.51.0 runs its integration callbacks before user callbacks.
            # https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/trainer.py#L630-L634
            wandb.config.update(self._data_arguments, allow_val_change=True)


class BCTrainer(Trainer):
    """Train and evaluate ordered BC episode sequences with the Hugging Face trainer."""

    create_optimizer = create_bc_optimizer

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Use the full optimizer-step token count to weight losses across microbatches.
        self.model_accepts_loss_kwargs = True
        if getattr(self.args, "stop_after_steps", None) is not None:
            self.add_callback(StopAfterStepsCallback())

    def _get_train_sampler(self):
        return MultiEpisodeSequenceSampler(
            self.train_dataset,
            global_batch_size=self.args.world_size * self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps,
            buffer_size=self.args.bc_sort_buffer_size,
        )

    def _load_rng_state(self, checkpoint):
        # Allow Trainer's NumPy RNG state to load with weights-only deserialization.
        # https://docs.pytorch.org/docs/stable/notes/serialization.html
        numpy_rng_globals = [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.uint32)),
        ]
        with torch.serialization.safe_globals(numpy_rng_globals):
            return super()._load_rng_state(checkpoint)

    def _global_token_normalized_loss(self, loss, labels, num_items_in_batch):
        """Convert a local token mean into this rank's global-mean contribution."""
        if num_items_in_batch is None:
            return loss
        local_tokens = supervised_causal_token_count(labels).to(loss.device)
        if not bool(local_tokens):
            raise ValueError("batch has no supervised causal targets")
        global_tokens = torch.as_tensor(num_items_in_batch, device=loss.device)
        if not bool(global_tokens.gt(0).all()):
            raise ValueError("optimizer step has no supervised causal targets")
        # DDP/DeepSpeed average gradients across ranks, so compensate by the
        # process count after dividing by the global token denominator.
        return loss * local_tokens * self.accelerator.num_processes / global_tokens

    def _ttt_inner_lr_override(self, model) -> float:
        while hasattr(model, "module"):
            model = model.module
        return ttt_inner_lr_for_step(model.config, self.state.global_step)

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        """Count all supervised causal targets in one accumulated optimizer step."""
        batches = list(islice(epoch_iterator, num_batches))
        if not batches:
            return batches, None
        tokens = sum(supervised_causal_token_count(batch["labels"]) for batch in batches).to(device)
        if self.accelerator.num_processes > 1:
            tokens = self.accelerator.gather(tokens).sum()
        return batches, tokens

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        outputs = model(**inputs, ttt_inner_lr_override=self._ttt_inner_lr_override(model))
        loss = self._global_token_normalized_loss(outputs.loss, labels, num_items_in_batch)
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.enable_grad(), self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        tokens = supervised_causal_token_count(inputs["labels"])
        stats = torch.stack((loss.detach().double() * tokens, tokens)).unsqueeze(0)
        # Gather whole sequences before summing so Accelerate trims distributed padding.
        self._validation_loss_totals += self.gather_function(stats).sum(dim=0).cpu()
        # evaluation_loop reports this token-weighted mean; skip Trainer's per-sequence loss gather.
        return None, None, None

    def evaluation_loop(
        self,
        dataloader,
        description,
        prediction_loss_only=None,
        ignore_keys=None,
        metric_key_prefix="eval",
    ):
        self._validation_loss_totals = torch.zeros(2, dtype=torch.float64)
        output = super().evaluation_loop(
            dataloader, description, prediction_loss_only, ignore_keys, metric_key_prefix,
        )
        loss_sum, tokens = self._validation_loss_totals.tolist()
        if tokens:
            output.metrics[f"{metric_key_prefix}_loss"] = loss_sum / tokens
        return output
