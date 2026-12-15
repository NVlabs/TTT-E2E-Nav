# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import os
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

from setup.datasets.config import (
    ANNOTATION_ARCHIVES,
    ANNOTATION_BASE_URL,
    DEMONSTRATION_RELEASES,
    HM3D_DOWNLOADER_SHA256,
    HM3D_DOWNLOADER_URL,
    HM3D_SCENE_GROUPS,
    MP3D_SCENES_SHA256,
    MP3D_SCENES_SIZE,
    MP3D_SCENES_URL,
    YCB_RELEASE,
)


def unpack_zip(archive: Path, archive_root: str, destination: Path) -> None:
    with TemporaryDirectory(dir=destination.parent) as directory:
        staging = Path(directory)
        with ZipFile(archive) as source:
            source.extractall(staging)
        (staging / archive_root).rename(destination)


def download_mp3d(destination: Path) -> None:
    archive = destination.parent / "mp3d_habitat.zip"
    if not archive.is_file():
        partial = archive.with_suffix(".zip.partial")
        # Keep incomplete transfers resumable and publish only a verified archive.
        if not partial.is_file() or partial.stat().st_size != MP3D_SCENES_SIZE:
            subprocess.run([
                "curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                "--output", str(partial), MP3D_SCENES_URL,
            ], check=True)
        digest = hashlib.sha256()
        with partial.open("rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != MP3D_SCENES_SHA256:
            raise ValueError(f"MP3D archive checksum mismatch: {partial}")
        partial.rename(archive)
    unpack_zip(archive, "mp3d", destination)


def download_annotations(dataset_name: str, destination: Path) -> None:
    if destination.is_dir():
        return
    archive_path = ANNOTATION_ARCHIVES[dataset_name]
    filename = Path(archive_path).name
    with TemporaryDirectory(dir=destination.parent) as directory:
        archive = Path(directory) / (filename + ".zip")
        urlretrieve(ANNOTATION_BASE_URL + archive_path + ".zip", archive)
        unpack_zip(archive, filename, destination)


def download_hm3d(tool: Path, source: Path, scene_groups: tuple[str, ...]) -> None:
    username = os.environ.get("HM3D_USERNAME")
    password = os.environ.get("HM3D_PASSWORD")
    if not username or not password:
        raise ValueError("set HM3D_USERNAME and HM3D_PASSWORD for the Matterport HM3D download")
    arguments = ["--uids", *scene_groups, "--data-path", str(source), "--no-replace"]
    # Supply credentials to the upstream Python entry point without putting them in our shell command.
    saved_argv = sys.argv
    try:
        sys.argv = [str(tool), *arguments, "--username", username, "--password", password]
        runpy.run_path(str(tool), run_name="__main__")
    except subprocess.CalledProcessError as error:
        # The upstream curl command contains the Matterport credentials.
        raise RuntimeError(f"HM3D download failed with exit code {error.returncode}") from None
    finally:
        sys.argv = saved_argv
    if not (source / "scene_datasets/hm3d").is_dir():
        raise RuntimeError(f"HM3D downloader did not produce scenes in {source}")
    (source / "scenes").symlink_to("scene_datasets/hm3d", target_is_directory=True)


def download_hf_release(repo: str, revision: str, destination: Path, subdirectory: str = "") -> None:
    if destination.is_dir():
        return
    with TemporaryDirectory(dir=destination.parent) as directory:
        checkout = Path(directory) / "release"
        # huggingface_hub 0.33.4 download guide: snapshot_download is the CLI's backend.
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=repo, repo_type="dataset", revision=revision, local_dir=checkout,
            allow_patterns=subdirectory + "/train/**" if subdirectory else None,
        )
        (checkout / subdirectory).rename(destination)


def download_data(downloads: Path) -> None:
    downloads.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=downloads) as directory:
        tool = Path(directory) / "datasets_download.py"
        for dataset_name in ANNOTATION_ARCHIVES:
            source = downloads / dataset_name
            source.mkdir(exist_ok=True)
            scenes = source / "scenes"
            if not scenes.is_dir():
                if dataset_name == "mp3d":
                    download_mp3d(scenes)
                else:
                    if not tool.exists():
                        urlretrieve(HM3D_DOWNLOADER_URL, tool)
                        if hashlib.sha256(tool.read_bytes()).hexdigest() != HM3D_DOWNLOADER_SHA256:
                            raise ValueError("HM3D downloader checksum mismatch")
                    download_hm3d(tool, source, HM3D_SCENE_GROUPS[dataset_name])
            download_annotations(dataset_name, source / "annotations")
            if dataset_name in DEMONSTRATION_RELEASES:
                repo, revision, subdirectory = DEMONSTRATION_RELEASES[dataset_name]
                download_hf_release(repo, revision, source / "demonstrations", subdirectory)
            if dataset_name == "mp3d":
                download_hf_release(*YCB_RELEASE, source / "object_assets")
