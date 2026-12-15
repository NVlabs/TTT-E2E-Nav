# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterable, Mapping
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs"
ENTRYPOINT = REPO_ROOT / "setup/container/ttte2enav"
EGL_MOUNT = "/run/nvidia-egl"


def _mount(path: str | Path, mode: str) -> tuple[Path, Path, str]:
    target = Path(os.path.abspath(REPO_ROOT / path))
    return target.resolve(), target, mode


def container_image(path: str | None) -> Path:
    if not path or not path.endswith(".sqsh"):
        raise ValueError("Set the image to an Enroot .sqsh path")
    return (REPO_ROOT / path).resolve()


def _container_mounts(
    deploy: DictConfig, read_only: Iterable[str | Path], read_write: Iterable[str | Path],
    egl_dir: str | Path | None,
) -> list[tuple[Path, Path, str]]:
    all_mounts = [
        _mount(REPO_ROOT, "rw"),
        *(_mount(path, "ro") for path in read_only),
        *(_mount(path, "rw") for path in read_write),
    ]
    if deploy.hf_home:
        (REPO_ROOT / deploy.hf_home).mkdir(parents=True, exist_ok=True)
        all_mounts.append(_mount(deploy.hf_home, "rw"))
    if egl_dir is not None:
        bundle = Path(egl_dir).resolve(strict=True)
        if not (bundle / "10_nvidia.json").is_file():
            raise ValueError(f"Missing NVIDIA EGL vendor file in {bundle}")
        all_mounts.append((bundle, Path(EGL_MOUNT), "ro"))
    return list(dict.fromkeys(all_mounts))


def pyxis_arguments(
    deploy: DictConfig, *,
    read_only: Iterable[str | Path] = (),
    read_write: Iterable[str | Path] = (),
    extra_mounts: Iterable[str] = (),
    egl_dir: str | Path | None = None,
) -> list[str]:
    mounts = [f"{source}:{target}:{mode}" for source, target, mode in
              _container_mounts(deploy, read_only, read_write, egl_dir)]
    return [
        "--no-container-mount-home",
        f"--container-image={container_image(deploy.image)}",
        f"--container-workdir={REPO_ROOT}",
        "--container-mounts=" + ",".join(dict.fromkeys([*mounts, *extra_mounts])),
    ]


def container_environment_variables(
    deploy: DictConfig, *, egl: bool = False,
) -> dict[str, str]:
    environment = {"TTTE2ENAV_REPO_ROOT": str(REPO_ROOT)}
    if deploy.hf_home:
        environment["HF_HOME"] = os.path.abspath(REPO_ROOT / deploy.hf_home)
    if egl:
        environment["TTTE2ENAV_EGL_RUNTIME"] = EGL_MOUNT
        environment["NVIDIA_DRIVER_CAPABILITIES"] = "compute,utility,graphics"
    return environment


def run_in_enroot(
    deploy: DictConfig,
    command: list[str],
    *,
    read_only: Iterable[str | Path] = (),
    read_write: Iterable[str | Path] = (),
    egl_dir: str | Path | None = None,
    environment: Mapping[str, str] | None = None,
    input_text: str | None = None,
    capture_result: bool = False,
) -> str:
    image = container_image(deploy.image)
    worker_environment = {**(environment or {}), **container_environment_variables(deploy, egl=egl_dir is not None)}
    worker_environment.setdefault("NVIDIA_VISIBLE_DEVICES", os.environ.get("NVIDIA_VISIBLE_DEVICES", "all"))
    worker_environment.setdefault("NVIDIA_DRIVER_CAPABILITIES", "compute,utility")
    # Match Pyxis --no-container-mount-home during local launches.
    host_environment = {
        **os.environ, **worker_environment, "ENROOT_MOUNT_HOME": "no", "ENROOT_LOGIN_SHELL": "no",
    }
    # Enroot start documentation: --rc overrides the image command script
    # and mount arguments are colon-separated fstab fields.
    # https://github.com/NVIDIA/enroot/blob/v3.5.0/doc/cmd/start.md
    args = ["enroot", "start", "--rc", str(ENTRYPOINT), "--env", "HOME=/tmp"]
    for source, target, mode in _container_mounts(deploy, read_only, read_write, egl_dir):
        kind = "dir" if source.is_dir() else "file"
        args.extend(["--mount", f"{source}:{target}:none:x-create={kind},bind,{mode}"])
    # Pass variable names so credentials stay out of the process arguments.
    keys = (*worker_environment, "HF_TOKEN", "WANDB_API_KEY", "HM3D_USERNAME", "HM3D_PASSWORD", "CUDA_VISIBLE_DEVICES")
    for key in keys:
        if key in host_environment:
            args.extend(["--env", key])
    # Extract once for this launch so Enroot can start without FUSE or a persistent rootfs.
    with tempfile.TemporaryDirectory(prefix="ttte2enav-enroot-") as scratch:
        root = Path(scratch)
        env = {
            **host_environment,
            "ENROOT_CONFIG_PATH": str(root / "config"),
            "ENROOT_DATA_PATH": str(root / "data"),
            "ENROOT_CACHE_PATH": str(root / "cache"),
            "ENROOT_RUNTIME_PATH": str(root / "run"),
        }
        (root / "config").mkdir()
        container = "ttte2enav"
        subprocess.run(["enroot", "create", "--name", container, str(image)], env=env, check=True)
        result = subprocess.run(
            [*args, container, "model", *command],
            env=env, text=True, input=input_text,
            stdout=subprocess.PIPE if capture_result else None, check=True,
        )
    return result.stdout or ""


def slurm_resources(deploy: DictConfig, *, name: str, nodes: int, tasks_per_node: int) -> dict:
    return dict(
        name=name, nodes=nodes, tasks_per_node=tasks_per_node, gpus_per_node=deploy.gpus_per_node,
        cpus_per_task=deploy.cpus_per_gpu * (deploy.gpus_per_node // tasks_per_node),
        timeout_min=deploy.timeout_min, slurm_account=deploy.account,
        slurm_partition=deploy.partition, slurm_mem=str(deploy.memory),
    )


def submitit_executor(
    log_dir: Path,
    deploy: DictConfig,
    *,
    parameters: dict,
    environment: Mapping[str, str] | None = None,
    read_only: Iterable[str | Path] = (),
    read_write: Iterable[str | Path] = (),
    extra_mounts: Iterable[str] = (),
    egl_dir: str | Path | None = None,
    max_num_timeout: int = 3,  # Submitit 1.5.4 SlurmExecutor default.
    srun_args: tuple[str, ...] = (),
):
    import submitit

    # Submitit workers load their callable from the log directory.
    log_root = log_dir.parent if log_dir.name == "%j" else log_dir
    log_root.mkdir(parents=True, exist_ok=True)
    run_args = pyxis_arguments(
        deploy, read_only=read_only, read_write=(*read_write, log_root),
        extra_mounts=extra_mounts, egl_dir=egl_dir,
    )
    worker_env = {**(environment or {}), **container_environment_variables(deploy, egl=egl_dir is not None)}
    exports = [
        f"export {key}={shlex.quote(str(value))}"
        for key, value in worker_env.items()
    ]
    executor = submitit.AutoExecutor(
        folder=log_dir,
        cluster="slurm",
        slurm_python=shlex.join([str(ENTRYPOINT), "model", "/opt/envs/model/bin/python"]),
        slurm_max_num_timeout=max_num_timeout,
    )
    executor.update_parameters(
        **parameters, slurm_setup=["cd " + shlex.quote(str(REPO_ROOT)), *exports],
        slurm_srun_args=[*srun_args, *run_args],
    )
    return executor
