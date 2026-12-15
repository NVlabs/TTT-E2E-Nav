# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from submitit.helpers import Checkpointable, TorchDistributedEnvironment
from omegaconf import OmegaConf

from ttte2enav.runtime import REPO_ROOT, run_in_enroot, slurm_resources, submitit_executor

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from ttte2enav.model.config import TTTE2ENavConfig
    from ttte2enav.model.model import TTTE2ENavForBC
    from .checkpoint import PreTimeoutCheckpointCallback
    from .config import ModelArguments, TrainingArguments


def load_training_config(model_args: ModelArguments, cache_dir: str | None) -> TTTE2ENavConfig:
    from ttte2enav.model.config import TTTE2ENavConfig

    raw, _ = TTTE2ENavConfig.get_config_dict(model_args.base_model, cache_dir=cache_dir)
    if raw.get("model_type") not in {"qwen2_5_vl", TTTE2ENavConfig.model_type}:
        raise ValueError("Multi-episode BC training requires a Qwen2.5-VL checkpoint")
    if model_args.max_position_embeddings is not None:
        raw["max_position_embeddings"] = model_args.max_position_embeddings
    # Apply explicit BC settings to the loaded checkpoint configuration.
    config, unused = TTTE2ENavConfig.from_dict(
        raw, return_unused_kwargs=True,
        sliding_window_size=model_args.sliding_window_size,
        bc_block_size=model_args.bc_block_size,
        bc_vision_block_size=model_args.bc_vision_block_size,
        ttt_fast_weight_mode=model_args.ttt_fast_weight_mode,
        ttt_parallel_gate_init=model_args.ttt_parallel_gate_init,
        ttt_suffix_layers=model_args.ttt_suffix_layers,
        ttt_inner_lr=model_args.ttt_inner_lr,
        ttt_inner_lr_init=model_args.ttt_inner_lr_init,
        ttt_inner_lr_warmup_steps=model_args.ttt_inner_lr_warmup_steps,
        ttt_inner_max_grad_norm=model_args.ttt_inner_max_grad_norm,
        ttt_mini_batch_size=model_args.ttt_mini_batch_size,
    )
    if unused:
        raise ValueError(f"Unsupported TTT configuration overrides: {sorted(unused)}")
    return config


def load_training_model(
    model_args: ModelArguments, training_args: TrainingArguments,
) -> TTTE2ENavForBC:
    import torch

    from ttte2enav.model.model import TTTE2ENavForBC

    model = TTTE2ENavForBC.from_pretrained(
        model_args.base_model,
        config=load_training_config(model_args, training_args.cache_dir),
        cache_dir=training_args.cache_dir,
        attn_implementation="flash_attention_2",
        torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
    )
    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()
    model.visual.requires_grad_(model_args.tune_mm_vision)
    model.visual.merger.requires_grad_(model_args.tune_mm_mlp)
    model.model.requires_grad_(model_args.tune_mm_llm)
    if not model_args.tune_mm_llm:
        model.lm_head.requires_grad_(False)
    return model


def train(arguments: dict, *, timeout_callback: PreTimeoutCheckpointCallback | None = None) -> None:
    import transformers

    from ttte2enav.data.multi_episode import build_bc_data_module
    from .checkpoint import checkpoint_reached_stop_step, latest_complete_checkpoint
    from .config import DataArguments, ModelArguments, TrainingArguments, validate_training_setup
    from .trainer import BCTrainer, LogBCDataArgumentsCallback
    from .util import (
        configure_wandb_resume,
        install_vision_checkpoint_offload,
        validate_project_imports,
    )

    validate_project_imports(REPO_ROOT)
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_dict(arguments)
    # Trainer seeds in its constructor, but this entrypoint constructs the model
    # first. Seed here so checkpoint-missing modules such as parallel TTT MLPs
    # are initialized reproducibly across launches.
    if training_args.full_determinism:
        transformers.enable_full_determinism(training_args.seed)
    else:
        transformers.set_seed(training_args.seed)
    training_args.remove_unused_columns = False
    training_args.label_names = ["labels"]
    data_args.data_seed = training_args.data_seed
    validate_training_setup(model_args, data_args, training_args)
    if int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0"))) == 0:
        print(f"Training source: {REPO_ROOT}; transformers: {transformers.__file__}", flush=True)

    configure_wandb_resume(training_args)

    resume_checkpoint = latest_complete_checkpoint(training_args.output_dir)
    if checkpoint_reached_stop_step(resume_checkpoint, training_args.stop_after_steps):
        logging.info("Checkpoint %s already reached stop_after_steps=%s", resume_checkpoint, training_args.stop_after_steps)
        return

    model = load_training_model(model_args, training_args)
    image_processor = transformers.AutoImageProcessor.from_pretrained(model_args.base_model)
    image_processor.min_pixels = data_args.min_pixels
    image_processor.max_pixels = data_args.max_pixels
    image_processor.size.update(shortest_edge=data_args.min_pixels, longest_edge=data_args.max_pixels)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.base_model,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    data_module = build_bc_data_module(tokenizer=tokenizer, image_processor=image_processor, data_args=data_args)
    # Transformers 4.51.0 Trainer saves processing_class with every model checkpoint.
    # https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/trainer.py#L3671
    processor = transformers.Qwen2_5_VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
    )
    callbacks: list[transformers.TrainerCallback] = [timeout_callback] if timeout_callback is not None else []
    if "wandb" in training_args.report_to:
        callbacks.append(LogBCDataArgumentsCallback(data_args))

    trainer = BCTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        callbacks=callbacks,
        **data_module,
    )
    if training_args.vision_checkpoint_offload_cpu:
        # Trainer normally enables this inside train(), after these opt-in hooks
        # are installed. CPU offload must see the requested checkpointing state
        # now; Trainer's later idempotent enable call keeps the same kwargs.
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=training_args.gradient_checkpointing_kwargs
        )
        install_vision_checkpoint_offload(model)
    if resume_checkpoint is not None:
        logging.info("Resuming training from %s", resume_checkpoint)
    trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
    trainer.save_state()
    trainer.save_model(training_args.output_dir)


@dataclass
class TrainerJob(Checkpointable):
    """One Slurm rank. Submitit replays these arguments on timeout."""
    # Submitit 1.5.4 helpers.Checkpointable supplies checkpoint() for requeue.
    training_arguments: dict
    timeout_min: int
    save_before_timeout_min: float

    def __call__(self) -> None:
        rank = TorchDistributedEnvironment().export(set_cuda_visible_devices=False, overwrite=True)
        job_id = os.environ["SLURM_JOB_ID"]
        os.environ["TRITON_CACHE_DIR"] = f"/tmp/triton_{job_id}"
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/torchinductor_{job_id}"
        from .checkpoint import PreTimeoutCheckpointCallback

        callback = None
        if self.save_before_timeout_min:
            callback = PreTimeoutCheckpointCallback(
                time.time() + self.timeout_min * 60, self.save_before_timeout_min * 60,
            )
        print(f"Training rank {rank.rank}/{rank.world_size} in job {job_id}", flush=True)
        train(self.training_arguments, timeout_callback=callback)


def launch(cfg: DictConfig) -> dict:
    deploy = cfg.deploy
    local = cfg.launcher == "local"
    if local and cfg.nodes != 1:
        raise ValueError("Local BC training requires one node")
    if cfg.nodes < 1 or deploy.gpus_per_node < 1:
        raise ValueError("Training requires positive node and GPU counts")
    requeue = deploy.requeue
    margin = requeue.save_before_timeout_min * 60
    valid_margin = margin == 0 or 0 <= requeue.signal_delay_s < margin < deploy.timeout_min * 60
    if not local and (requeue.max_num_timeout < 0 or margin < 0 or not valid_margin):
        raise ValueError("Invalid training timeout or pre-timeout checkpoint margin")

    training = OmegaConf.to_container(cfg.training, resolve=True, throw_on_missing=True)
    output = REPO_ROOT / training["output_dir"]
    log_dir = (REPO_ROOT / deploy.log_root / training["run_name"]).resolve()
    resources = slurm_resources(deploy, name=cfg.slurm_name, nodes=cfg.nodes, tasks_per_node=deploy.gpus_per_node)
    resources["slurm_signal_delay_s"] = requeue.signal_delay_s
    if cfg.dry_run:
        return {"training": training, "resources": resources, "log_dir": str(log_dir)}

    wandb_dir = REPO_ROOT / deploy.checkpoint_root / "wandb"
    wandb_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(
        DS_SKIP_CUDA_CHECK="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        WANDB_ENTITY=cfg.wandb.entity, WANDB_PROJECT=cfg.wandb.project, WANDB_DIR=str(wandb_dir),
    )
    read_only = [source["root"] for source in training["bc_datasets"]]
    read_write = (output.parent, wandb_dir)
    if local:
        output.parent.mkdir(parents=True, exist_ok=True)
        # PyTorch 2.5.1 torchrun starts one worker per GPU and sets its rank environment.
        # https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/run.py
        command = [
            "torchrun", "--standalone", "--nnodes=1", f"--nproc-per-node={deploy.gpus_per_node}",
            "--module", "ttte2enav.train.main", json.dumps(training),
        ]
        run_in_enroot(deploy, command, environment=environment, read_only=read_only, read_write=read_write)
        return {"output_dir": str(output)}

    executor = submitit_executor(
        log_dir, deploy, parameters=resources, environment={**environment, **requeue.environment},
        read_only=read_only, read_write=read_write, extra_mounts=requeue.mounts,
        max_num_timeout=requeue.max_num_timeout,
    )
    submitted = executor.submit(TrainerJob(training, deploy.timeout_min, requeue.save_before_timeout_min))
    return {"job_id": submitted.job_id, "log_dir": str(log_dir)}


if __name__ == "__main__":
    train(json.loads(sys.argv[1]))
