# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare benchmark assets and BC datasets on one machine."""

import argparse
from pathlib import Path
import subprocess

from setup.datasets.config import BC_DATASETS
from setup.datasets.download_data import download_data
from setup.datasets.process_data import assemble_demo_dataset, plan_demo_shards, prepare_benchmarks, read_inventory
from ttte2enav.runtime import ENTRYPOINT

SIMULATOR_ENVIRONMENTS = {"pirlnav": "hm3d-simulator", "habitat-web": "mp3d-simulator"}


def prepare_datasets(dataset_root: Path) -> None:
    downloads = dataset_root / "downloads"
    download_data(downloads)
    prepare_benchmarks(downloads, dataset_root)
    for corpus, settings in BC_DATASETS.items():
        dataset = dataset_root / settings["dataset"]
        if (dataset / "bc_dataset/train.jsonl").is_file():
            continue
        if not (dataset / "bc_preparation/inventory.json").is_file():
            plan_demo_shards(corpus, dataset)
        for index, _ in enumerate(read_inventory(dataset)):
            if (dataset / "bc_preparation" / f"{index:05d}").is_dir():
                continue
            subprocess.run(
                [str(ENTRYPOINT), SIMULATOR_ENVIRONMENTS[corpus],
                 "python", "-m", "setup.datasets.process_data", str(dataset_root),
                 "replay_demo_shard", corpus, str(index)],
                check=True,
            )
        assemble_demo_dataset(dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    args = parser.parse_args()
    prepare_datasets(args.dataset_root)


if __name__ == "__main__":
    main()
