# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import hydra
from omegaconf import DictConfig

from .runtime import CONFIG_ROOT


def run(cfg: DictConfig) -> dict:
    if cfg.operation == "aggregate_result":
        if cfg.dry_run:
            raise ValueError("dry_run is supported only for rollout or training")
        from .eval.main import aggregate
        return aggregate(Path(cfg.run_dir))

    if cfg.launcher not in ("slurm", "local"):
        raise ValueError("launcher must be slurm or local")
    if cfg.operation == "train":
        from .train.main import launch
    elif cfg.operation == "rollout":
        from .eval.main import rollout as launch
    else:
        raise ValueError("operation must be train, rollout or aggregate_result")
    return launch(cfg)


@hydra.main(version_base="1.3", config_path=str(CONFIG_ROOT), config_name="config")
def main(cfg: DictConfig) -> None:
    print(json.dumps(run(cfg), indent=2))


if __name__ == "__main__":
    main()
