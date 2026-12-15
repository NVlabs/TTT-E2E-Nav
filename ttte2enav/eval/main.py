# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

from ttte2enav.runtime import run_in_enroot, slurm_resources, submitit_executor
from ttte2enav.eval.config import (
    EvalLayout, load_eval_config, resolve_eval_config, resolve_eval_layout, save_eval_config,
)
from ttte2enav.eval.episode.util import load_streams_from_inventory
from ttte2enav.eval.launcher.single_node import run_one_node_eval
from ttte2enav.eval.util import aggregate_result, nodes_with_unfinished_streams

if TYPE_CHECKING:
    from omegaconf import DictConfig


FRAME_STAGING_ROOT = "/run/ttte2enav-node-local"


def rollout(cfg: DictConfig) -> dict[str, Any]:
    """Pick the nodes to run and give each the same evaluation configuration."""
    eval_config = resolve_eval_config(cfg)
    layout = resolve_eval_layout(cfg)
    local = cfg.launcher == "local"
    directory = Path(cfg.run_dir).resolve()
    pending_nodes = nodes_with_unfinished_streams(directory, eval_config, layout)
    if cfg.node_indices is not None:
        pending_nodes = [node for node in pending_nodes if node in cfg.node_indices]

    if local and len(pending_nodes) > 1:
        raise ValueError("Local rollout requires at most one node with unfinished streams")

    save_eval_config(directory, eval_config, dry_run=cfg.dry_run)
    if cfg.dry_run:
        return {
            "nodes": pending_nodes,
            "gpus_per_node": layout.gpus_per_node,
            "total_gpu_count": layout.total_gpu_count,
            "worker_gpu_count": layout.worker_gpu_count,
            "episode_stream_batch_size": layout.episode_stream_batch_size,
            "cpus_per_gpu": layout.cpus_per_gpu,
        }
    if not pending_nodes:
        return {"jobs": []}

    deploy = cfg.deploy
    if not deploy.egl_dir:
        raise ValueError("Set deploy.egl_dir to the prepared NVIDIA EGL bundle")
    dataset = eval_config.dataset
    read_only = (eval_config.inventory_path, dataset.scene_root, dataset.annotation_root)
    checkpoint = Path(eval_config.model_path)
    if checkpoint.is_dir():
        read_only = (checkpoint, *read_only)
    if local:
        result = run_in_enroot(
            deploy, ["python", "-m", "ttte2enav.eval.main", str(directory), str(pending_nodes[0])],
            input_text=json.dumps(asdict(layout)), capture_result=True,
            read_only=read_only, read_write=(directory,), egl_dir=deploy.egl_dir,
        )
        return json.loads(result)

    executor = submitit_executor(
        directory / "logs" / "%j", deploy,
        parameters=slurm_resources(deploy, name=dataset.name, nodes=1, tasks_per_node=1),
        read_only=read_only,
        read_write=(directory,), extra_mounts=(f"/tmp:{FRAME_STAGING_ROOT}:rw",),
        egl_dir=deploy.egl_dir, srun_args=("--gpu-bind=none",),
    )
    jobs = []
    for node in pending_nodes:
        job = executor.submit(run_one_node_eval, run_dir=directory, node_index=node,
                              layout=layout, frame_staging_root=FRAME_STAGING_ROOT)
        jobs.append({"node": node, "job_id": job.job_id})
    return {"jobs": jobs}


def aggregate(directory: Path) -> dict:
    config = load_eval_config(directory)
    streams = load_streams_from_inventory(config.inventory_path, config.first_n_streams)
    return aggregate_result(directory, streams)


if __name__ == "__main__":
    run_dir, node_index = sys.argv[1:]
    layout = EvalLayout(**json.load(sys.stdin))
    print(json.dumps(run_one_node_eval(run_dir, int(node_index), layout)))
