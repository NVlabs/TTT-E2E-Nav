# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run evaluation on one node with one renderer and one model worker per remaining GPU."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from functools import partial
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from types import FrameType

from ttte2enav.eval.config import EvalLayout, load_eval_config


class WorkerProcessLifetime:
    """Coordinate CUDA startup and worker exit on one node.

    Workers initialize CUDA one at a time and wait for all peers before connecting
    to the renderer. After the renderer stops, workers exit one at a time.
    """

    def __init__(self, directory: Path, rank: int, count: int) -> None:
        self.directory, self.rank, self.count = directory, rank, count
        for name in ("cuda-ready", "cuda-done"):
            (directory / name).mkdir(exist_ok=True)
        self.lock_fd = os.open(directory / "cuda-lifecycle.lock", os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(self.lock_fd, fcntl.LOCK_EX)
        self.started = False

    def mark_ready(self) -> None:
        if not self.started:
            (self.directory / "cuda-ready" / str(self.rank)).touch()
            fcntl.flock(self.lock_fd, fcntl.LOCK_UN)
            self.started = True

    def ready(self, timeout: float = 1800) -> None:
        self.mark_ready()
        deadline = time.monotonic() + timeout
        while len(list((self.directory / "cuda-ready").iterdir())) < self.count:
            if (self.directory / "cuda-release").exists():
                raise RuntimeError("node renderer stopped during model initialization")
            if time.monotonic() >= deadline:
                raise RuntimeError("model initialization barrier timed out")
            time.sleep(.1)
        if (self.directory / "cuda-release").exists():
            raise RuntimeError("node renderer stopped during model initialization")

    def finish(self, exit_code: int) -> None:
        if exit_code:
            (self.directory / f"failed-{self.rank}").touch()
        # Empty or failed ranks may never have requested a simulator.
        self.mark_ready()
        (self.directory / "cuda-done" / str(self.rank)).touch()
        while not (self.directory / "cuda-release").exists():
            time.sleep(.2)
        # Keep the raw descriptor open until process exit, including CUDA finalizers.
        fcntl.flock(self.lock_fd, fcntl.LOCK_EX)


def model_worker_main(argv: list[str] | None = None) -> int:
    """Bind one model worker before importing CUDA code and manage its exit barrier."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--lifetime-dir", type=Path, required=True)
    parser.add_argument("--worker-gpus-per-node", type=int, required=True)
    parser.add_argument("--worker-gpu-count", type=int, required=True)
    parser.add_argument("--episode-stream-batch-size", type=int, required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    worker_args = parser.parse_args(argv)
    os.sched_setaffinity(0, worker_args.cpus)

    lifecycle = WorkerProcessLifetime(worker_args.lifetime_dir, worker_args.rank, worker_args.worker_gpus_per_node)
    # Keep the worker's CUDA context alive until the EGL renderer exits.
    exit_code = 0
    try:
        from ttte2enav.eval.evaluator import Evaluator
        from ttte2enav.eval.simulator.client import SimulatorClient

        eval_config = load_eval_config(worker_args.run_dir)
        open_simulator = partial(SimulatorClient, simulator_socket=worker_args.socket, renderer_ready=lifecycle.ready)
        evaluator = Evaluator(eval_config, open_simulator)
        evaluator.eval_episode_streams_by_batch(
            worker_args.run_dir, worker_args.rank,
            worker_gpu_count=worker_args.worker_gpu_count,
            episode_stream_batch_size=worker_args.episode_stream_batch_size,
        )
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        lifecycle.finish(exit_code)
    return exit_code


def worker_environment(
    simulator: str, cpus_per_gpu: int, frame_staging_root: str | Path | None,
) -> dict[str, str]:
    return {
        **os.environ,
        # Disable expandable segments by default for compatibility with concurrent EGL rendering.
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False"),
        "DS_SKIP_CUDA_CHECK": "1",
        "CUDA_MODULE_LOADING": "EAGER",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "MAGNUM_LOG": "quiet",
        "HABITAT_SIM_LOG": "quiet",
        f"{simulator}_USE_EGL": "1",
        "OMP_NUM_THREADS": str(cpus_per_gpu),
        "MKL_NUM_THREADS": str(cpus_per_gpu),
        **({"MULTI_EPISODE_FRAME_STAGING_ROOT": str(frame_staging_root)} if frame_staging_root else {}),
    }


def start_process(
    command: list[str], *, env: dict[str, str], log: Path, bind_cpus: Callable[[], None] | None = None,
) -> subprocess.Popen[bytes]:
    with log.open("ab") as output:
        return subprocess.Popen(
            command, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True, preexec_fn=bind_cpus,
        )


def terminate_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    # SchedMD slurm-24-05-5-1/doc/man/man1/srun.1, Signals:
    # srun forwards SIGTERM to its tasks; signal only this worker's session.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


@contextmanager
def renderer_session(
    simulator: str,
    socket_path: Path,
    lifetime_dir: Path,
    *,
    env: dict[str, str],
    bind_cpus: Callable[[], None],
    is_stopping: Callable[[], bool],
) -> Generator[subprocess.Popen[bytes], None, None]:
    simulator_dir = Path(__file__).resolve().parents[1] / "simulator"
    renderer = None
    try:
        renderer = start_process(
            [os.environ[f"{simulator}_PYTHON"], "-u", str(simulator_dir / "socket_server.py"),
             "--worker-path", str(simulator_dir / "habitat_backend.py"), "--socket-path", str(socket_path)],
            env=env,
            log=lifetime_dir / "renderer.log",
            bind_cpus=bind_cpus,
        )
        deadline = time.monotonic() + 60
        while not socket_path.exists():
            if renderer.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("renderer failed to open its socket")
            if is_stopping():
                raise RuntimeError("rollout interrupted during renderer startup")
            time.sleep(0.1)
        yield renderer
    finally:
        if renderer is not None:
            terminate_process(renderer)
        # Workers can release their CUDA contexts only after the renderer exits.
        (lifetime_dir / "cuda-release").touch()


def wait_for_workers_to_finish_evaluation(
    renderer: subprocess.Popen[bytes],
    worker_processes: dict[int, subprocess.Popen[bytes]],
    lifetime_dir: Path,
    *,
    poll_seconds: float,
    is_stopping: Callable[[], bool],
) -> None:
    while not is_stopping():
        if renderer.poll() is not None:
            raise RuntimeError("renderer exited before evaluation finished")
        failed = next(lifetime_dir.glob("failed-*"), None)
        if failed is not None:
            rank = failed.name.removeprefix("failed-")
            raise RuntimeError(f"model GPU rank {rank} failed; see {lifetime_dir}")
        for rank, process in worker_processes.items():
            if process.poll() is not None:
                raise RuntimeError(f"model GPU rank {rank} exited with a live renderer; see {lifetime_dir}")
        if len(list((lifetime_dir / "cuda-done").glob("*"))) == len(worker_processes):
            return
        time.sleep(poll_seconds)
    raise RuntimeError("rollout interrupted")


def wait_for_workers_to_exit(
    worker_processes: dict[int, subprocess.Popen[bytes]],
    lifetime_dir: Path,
    *,
    poll_seconds: float,
    is_stopping: Callable[[], bool],
) -> None:
    while not is_stopping():
        all_exited = True
        for rank, process in worker_processes.items():
            status = process.poll()
            if status is None:
                all_exited = False
            elif status:
                raise RuntimeError(f"model GPU rank {rank} failed during shutdown; see {lifetime_dir}")
        if all_exited:
            return
        time.sleep(poll_seconds)
    raise RuntimeError("rollout interrupted")


def run_one_node_eval(
    run_dir: str | Path,
    node_index: int,
    layout: EvalLayout,
    *,
    frame_staging_root: str | Path | None = None,
    poll_seconds: float = 1.0,
) -> dict[str, int | str]:
    """Run one renderer and one independent evaluator on each remaining GPU."""
    run_dir = Path(run_dir).resolve()
    worker_gpus_per_node = layout.worker_gpus_per_node
    ranks = range(node_index * worker_gpus_per_node, (node_index + 1) * worker_gpus_per_node)
    gpus_per_node = layout.gpus_per_node
    cpus_per_gpu = layout.cpus_per_gpu

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_ids = visible.split(",")[:gpus_per_node] if visible is not None else list(map(str, range(gpus_per_node)))
    cpu_ids = sorted(os.sched_getaffinity(0))
    if len(set(gpu_ids)) != gpus_per_node or not all(gpu_ids) or len(cpu_ids) < layout.cpus_per_node:
        raise ValueError("node requires one visible GPU and disjoint CPUs per process")

    eval_config = load_eval_config(run_dir)
    simulator = {"mp3d": "HABITAT_WEB", "hm3d-v1": "PIRLNAV", "hm3d-v2": "PIRLNAV"}[eval_config.dataset.name]
    env = worker_environment(simulator, cpus_per_gpu, frame_staging_root)
    logs = run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    lifetime_dir = Path(tempfile.mkdtemp(prefix=f"node-{node_index}-", dir=logs))
    worker_processes: dict[int, subprocess.Popen[bytes]] = {}
    stopping = False

    def interrupt(signum: int, frame: FrameType | None) -> None:
        nonlocal stopping
        stopping = True

    def is_stopping() -> bool:
        return stopping

    with tempfile.TemporaryDirectory(prefix="ttte2enav-node-sim-") as temp_dir:
        socket_path = Path(temp_dir) / "pool.sock"

        def process_env(gpu: str, name: str) -> dict[str, str]:
            return {**env, "CUDA_VISIBLE_DEVICES": gpu, f"{simulator}_MPLCONFIGDIR": f"{temp_dir}/mpl-{name}"}

        handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            # Open the socket before starting workers. Rendering waits for their CUDA readiness.
            with renderer_session(
                simulator,
                socket_path,
                lifetime_dir,
                env={**process_env(gpu_ids[0], "renderer"), "ROLLOUT_DATASET": eval_config.dataset.name},
                bind_cpus=lambda: os.sched_setaffinity(0, cpu_ids[:cpus_per_gpu]),
                is_stopping=is_stopping,
            ) as renderer:

                for local_gpu_index, rank in enumerate(ranks, start=1):
                    cpus = cpu_ids[local_gpu_index * cpus_per_gpu:(local_gpu_index + 1) * cpus_per_gpu]
                    worker_processes[rank] = start_process(
                        [sys.executable, "-m", "ttte2enav.eval.launcher.single_node", "--run-dir", str(run_dir),
                         "--rank", str(rank), "--lifetime-dir", str(lifetime_dir),
                         "--worker-gpus-per-node", str(worker_gpus_per_node),
                         "--worker-gpu-count", str(layout.worker_gpu_count),
                         "--episode-stream-batch-size", str(layout.episode_stream_batch_size),
                         "--socket", str(socket_path), "--cpus", *map(str, cpus)],
                        env=process_env(gpu_ids[local_gpu_index], str(rank)),
                        log=lifetime_dir / f"gpu-{rank}.log",
                    )

                wait_for_workers_to_finish_evaluation(
                    renderer, worker_processes, lifetime_dir,
                    poll_seconds=poll_seconds, is_stopping=is_stopping,
                )

            wait_for_workers_to_exit(
                worker_processes, lifetime_dir, poll_seconds=poll_seconds, is_stopping=is_stopping,
            )

        except BaseException:
            # Do not force worker exit if stopping the renderer failed.
            if (lifetime_dir / "cuda-release").exists():
                for process in worker_processes.values():
                    terminate_process(process)
            raise

        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)

    return {"node": node_index, "worker_gpus_per_node": worker_gpus_per_node, "logs": str(lifetime_dir)}


if __name__ == "__main__":
    sys.exit(model_worker_main())
