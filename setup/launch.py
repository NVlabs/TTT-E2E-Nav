# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import subprocess

import hydra
from omegaconf import DictConfig, OmegaConf
import submitit

from setup.datasets.workflow import prepare_datasets
from ttte2enav.runtime import CONFIG_ROOT, REPO_ROOT, container_image, run_in_enroot, submitit_executor

CONTAINER_SETUP = REPO_ROOT / "setup/container"


def launch(cfg: DictConfig) -> None:
    if cfg.launcher not in ("local", "slurm"):
        raise ValueError("launcher must be local or slurm")
    if cfg.operation not in ("image", "datasets"):
        raise ValueError("operation must be image or datasets")
    local = cfg.launcher == "local"
    deploy = OmegaConf.merge(cfg.deploy, {"image": cfg.image})
    if cfg.operation == "image":
        command = ["bash", str(CONTAINER_SETUP / "build_enroot.sh"), str(container_image(deploy.image))]
        if local:
            subprocess.run(command, check=True)
            return
        executor = submitit.AutoExecutor(folder=REPO_ROOT / deploy.log_root / "setup-image", cluster="slurm")
        executor.update_parameters(
            name="setup-image", nodes=1, tasks_per_node=1, cpus_per_task=cfg.image_build.cpus,
            timeout_min=cfg.image_build.timeout_min, slurm_mem=str(cfg.image_build.memory),
            slurm_partition=OmegaConf.select(deploy, "build_partition"), slurm_account=deploy.account,
            slurm_setup=[f"export TTTE2ENAV_BUILD_JOBS={cfg.image_build.cpus}"],
        )
        job = executor.submit(subprocess.run, command, check=True)
    else:
        dataset_root = (REPO_ROOT / cfg.dataset_root).resolve()
        dataset_root.mkdir(parents=True, exist_ok=True)
        egl_dir = (REPO_ROOT / cfg.egl_dir).resolve(strict=True) if cfg.egl_dir else None
        if local:
            run_in_enroot(
                deploy, ["python", "-m", "setup.datasets.workflow", str(dataset_root)],
                read_write=(dataset_root,), egl_dir=egl_dir,
            )
            return
        executor = submitit_executor(
            REPO_ROOT / deploy.log_root / "setup-datasets", deploy,
            parameters=dict(
                name="setup-datasets", nodes=1, tasks_per_node=1, gpus_per_node=1,
                cpus_per_task=deploy.cpus_per_gpu, timeout_min=deploy.timeout_min,
                slurm_partition=deploy.partition, slurm_account=deploy.account, slurm_mem=str(deploy.memory),
            ),
            read_write=(dataset_root,), egl_dir=egl_dir,
        )
        job = executor.submit(prepare_datasets, dataset_root)
    print(job.job_id, flush=True)


@hydra.main(version_base="1.3", config_path=str(CONFIG_ROOT), config_name="setup")
def main(cfg: DictConfig) -> None:
    launch(cfg)


if __name__ == "__main__":
    main()
