# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterable, Iterator
import io
import os
from pathlib import Path
import shutil
import tempfile
from typing import TYPE_CHECKING, Any
import zipfile

from ..config import JPEG_CHROMA_SUBSAMPLING
from ..util import atomic_json, iter_frame_bytes, sync_directory


if TYPE_CHECKING:
    import numpy as np


def encode_jpeg(rgb: np.ndarray, *, quality: int) -> bytes:
    from PIL import Image

    jpeg_buffer = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(
        jpeg_buffer, "JPEG", quality=int(quality), subsampling=JPEG_CHROMA_SUBSAMPLING, optimize=False,
    )
    return jpeg_buffer.getvalue()


def frame_references(count: int) -> list[dict[str, str]]:
    return [{"path": f"frames/{index:05d}.jpg"} for index in range(count)]


def start_recording() -> Path:
    directory = Path(tempfile.mkdtemp(prefix="ttte2enav-frames-", dir=os.environ.get("MULTI_EPISODE_FRAME_STAGING_ROOT")))
    (directory / "frames").mkdir()
    return directory


def record_frame(directory: Path, frame_index: int, payload: bytes) -> None:
    (directory / f"frames/{frame_index:05d}.jpg").write_bytes(payload)


def discard_recording(directory: Path | None) -> None:
    if directory is not None:
        try:
            shutil.rmtree(directory)
        except FileNotFoundError:
            pass


def iter_recorded_turns(
    directory: Path, frames: Iterable[dict[str, str]], actions: Iterable[int],
) -> Iterator[tuple[bytes, int]]:
    """Yield the pre-action JPEG and action ID for each recorded turn."""
    yield from zip(iter_frame_bytes(directory, frames), actions, strict=True)


def publish_recording(
    stream_directory: Path,
    target: Path,
    manifest_name: str,
    payload: dict[str, Any],
    *,
    staged_frame_directory: Path,
    frames: list[dict[str, str]],
) -> None:
    durable = Path(tempfile.mkdtemp(prefix="_attempt-", dir=stream_directory))
    try:
        if frames:
            archive_path = durable / "frames.zip"
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
                for frame in frames:
                    archive.write(staged_frame_directory / frame["path"], frame["path"])
            with archive_path.open("rb") as stream:
                os.fsync(stream.fileno())
        atomic_json(durable / manifest_name, payload)
        os.replace(durable, target)
        sync_directory(target.parent)
    finally:
        if durable.exists():
            shutil.rmtree(durable)
