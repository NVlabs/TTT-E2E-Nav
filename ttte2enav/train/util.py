# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import MethodType
from typing import Any

import torch
from transformers import Trainer
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer_pt_utils import get_parameter_names

import ttte2enav
from ttte2enav.data.qwen_25_util import IGNORE_INDEX


def supervised_causal_token_count(labels: torch.Tensor) -> torch.Tensor:
    """Count shifted causal targets that contribute to language-model loss."""
    if labels.ndim != 2:
        raise ValueError(f"labels must have shape (batch, sequence), got {tuple(labels.shape)}")
    return labels[:, 1:].ne(IGNORE_INDEX).sum()


def ttt_inner_lr_for_step(config, global_step: int) -> float:
    """Resolve the trajectory GD learning rate from the outer optimizer step."""
    target = float(config.ttt_inner_lr)
    warmup_steps = int(getattr(config, "ttt_inner_lr_warmup_steps", 0))
    if warmup_steps == 0:
        return target
    initial = float(getattr(config, "ttt_inner_lr_init", target))
    return initial + (target - initial) * min(int(global_step) / warmup_steps, 1.0)


def validate_project_imports(project_root: Path) -> None:
    """Reject training with project modules from another source tree."""
    expected_root = Path(os.environ.get("TTTE2ENAV_REPO_ROOT", project_root)).resolve()
    if project_root != expected_root:
        raise RuntimeError(f"Trainer loaded from {project_root}; expected {expected_root}")
    actual = Path(ttte2enav.__file__).resolve()
    expected = expected_root / "ttte2enav/__init__.py"
    if actual != expected:
        raise RuntimeError(f"ttte2enav loaded from {actual}; expected {expected}")


def configure_wandb_resume(training_args) -> str | None:
    """Resume the W&B run whose display name matches ``run_name``."""
    report_to = training_args.report_to
    wandb_enabled = report_to == "wandb" or (
        isinstance(report_to, (list, tuple, set)) and "wandb" in report_to
    )
    if not wandb_enabled or not training_args.run_name or training_args.process_index != 0:
        return None

    import wandb

    entity = os.environ.get("WANDB_ENTITY")
    project = os.environ.get("WANDB_PROJECT", "huggingface")
    project_path = f"{entity}/{project}" if entity else project
    try:
        # Look up the run ID by the display name used in the training config.
        runs = list(wandb.Api().runs(project_path, filters={"display_name": training_args.run_name}))
    except Exception as error:
        logging.warning("could not look up W&B run %r: %s", training_args.run_name, error)
        return None

    if not runs:
        logging.info("no existing W&B run named %r; creating a new run", training_args.run_name)
        return None

    run_id = runs[-1].id
    # Reuse the existing run ID when training restarts.
    os.environ["WANDB_RUN_ID"] = run_id
    os.environ["WANDB_RESUME"] = "allow"
    logging.warning("resuming W&B run %r with id %s", training_args.run_name, run_id)
    return run_id


def install_vision_checkpoint_offload(
    model: Any,
    *,
    pin_memory: bool = True,
    max_images_per_chunk: int | None = 64,
) -> None:
    """Run independent image groups and offload saved vision tensors to CPU."""
    vision = model.visual
    if getattr(vision, "_long_context_cpu_offload", False):
        return
    if hasattr(vision, "gradient_checkpointing") and not vision.gradient_checkpointing:
        raise ValueError("vision checkpoint CPU offload requires active vision gradient checkpointing")
    if max_images_per_chunk is not None and max_images_per_chunk <= 0:
        raise ValueError("max_images_per_chunk must be positive")
    original_forward = vision.forward
    vision._long_context_cpu_offload = True
    vision._long_context_cpu_offload_original_forward = original_forward

    def offloaded_forward(vision_self, hidden_states, grid_thw):
        if vision_self.training and torch.is_grad_enabled():
            # Offload saved vision activations to reduce GPU memory use during BC.
            if max_images_per_chunk is None or grid_thw.shape[0] <= max_images_per_chunk:
                with torch.autograd.graph.save_on_cpu(pin_memory=pin_memory, device_type="cuda"):
                    return vision_self._long_context_cpu_offload_original_forward(hidden_states, grid_thw)
            outputs = []
            pixel_start = 0
            for grid_chunk in grid_thw.split(max_images_per_chunk):
                pixel_count = int(grid_chunk.prod(dim=1).sum().item())
                pixel_end = pixel_start + pixel_count
                with torch.autograd.graph.save_on_cpu(pin_memory=pin_memory, device_type="cuda"):
                    outputs.append(
                        vision_self._long_context_cpu_offload_original_forward(
                            hidden_states[pixel_start:pixel_end], grid_chunk
                        )
                    )
                pixel_start = pixel_end
            if pixel_start != hidden_states.shape[0]:
                raise ValueError("vision grid sizes do not match pixel inputs")
            return torch.cat(outputs, dim=0)
        return vision_self._long_context_cpu_offload_original_forward(hidden_states, grid_thw)

    vision.forward = MethodType(offloaded_forward, vision)


def create_optimizer(self):

    opt_model = self.model

    if self.optimizer is None:
        assert (
            self.args.mm_projector_lr
            or self.args.vision_tower_lr in (None, 0, self.args.learning_rate)
        ), "A separate vision_tower_lr requires a nonzero mm_projector_lr."
        decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
        decay_parameters = [name for name in decay_parameters if "bias" not in name]
        if self.args.mm_projector_lr is not None and self.args.mm_projector_lr != 0:
            projector_parameters = [name for name, _ in opt_model.named_parameters() if "merger" in name]
            if self.args.vision_tower_lr is not None and self.args.vision_tower_lr != 0:
                vision_tower_parameters = [name for name, _ in opt_model.named_parameters() if "visual" in name]
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n not in projector_parameters
                                and n not in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n not in projector_parameters
                                and n in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.vision_tower_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n not in projector_parameters
                                and n not in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n not in projector_parameters
                                and n in vision_tower_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.vision_tower_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                ]
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                ]
        else:
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p for n, p in opt_model.named_parameters() if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

    return self.optimizer
