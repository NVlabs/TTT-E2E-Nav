# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# PIRLNav 8235b0e configs/tasks/objectnav_hm3d.yaml and Habitat-Web
# bdb883e configs/tasks/objectnav_mp3d_il_thda.yaml use this RGB camera,
# agent geometry, and discrete movement and look increments.
CAMERA = {"width": 640, "height": 480, "hfov_deg": 79.0, "height_m": 0.88}
AGENT = {"height_m": 0.88, "radius_m": 0.18, "allow_sliding": False}
ENABLE_PHYSICS = False
ACTION_AMOUNTS = {
    "MOVE_FORWARD": ("move_forward", 0.25),
    "TURN_LEFT": ("turn_left", 30.0),
    "TURN_RIGHT": ("turn_right", 30.0),
    "LOOK_UP": ("look_up", 30.0),
    "LOOK_DOWN": ("look_down", 30.0),
}
ACTION_IDS = {
    "STOP": 0,
    "MOVE_FORWARD": 1,
    "TURN_LEFT": 2,
    "TURN_RIGHT": 3,
    "LOOK_UP": 4,
    "LOOK_DOWN": 5,
}

JPEG_OPTIONS = {"quality": 90, "subsampling": 2, "optimize": False}
SHARD_ACTION_TARGET = 50_000

# Released data layout and known PIRLNav-HD totals.
BC_DATASETS = {
    "pirlnav": {
        "dataset": "hm3d-v1",
        "scene_suffix": ".basis.glb",
        "scene_subdirectory": "train",
        "scene_dataset_config": "hm3d_annotated_train_basis.scene_dataset_config.json",
        "expected_totals": (76_394, 12_080_249),
    },
    "habitat-web": {
        "dataset": "mp3d",
        "scene_suffix": ".glb",
        "scene_subdirectory": "",
        "scene_dataset_config": None,
        "expected_totals": None,
    },
}

# Success criteria from the pinned PIRLNav and Habitat-Web replay protocols.
SUCCESS_DISTANCE_M = 0.1
PIRLNAV_SUCCESS_TOLERANCE_M = 1e-6
THDA_SUCCESS_DISTANCE_M = 1.0

# Habitat-Web pose tolerances.
MAX_REPLAY_ROTATION_ERROR = 1e-4
# Allow longer forward displacements on stairs. If a non-movement action
# displaces the robot by more than 1 cm, use action replay without pose alignment.
MAX_RECORDED_STEP_DISPLACEMENT_M = 1.001
MAX_RECORDED_STATIONARY_DISPLACEMENT_M = 0.01


# Habitat-Sim v0.2.4 pins the HM3D scene bundles and downloader.
HM3D_DOWNLOADER_URL = (
    "https://raw.githubusercontent.com/facebookresearch/habitat-sim/"
    "f179b584bcd713c5a2a998132211e2cae881d6d1/src_python/habitat_sim/utils/datasets_download.py"
)
HM3D_DOWNLOADER_SHA256 = "f89a1553fca5c644c97e0319427ef699c6f4ae296fe2380ee7f0dcd6dc4de143"
HM3D_SCENE_GROUPS = {
    "hm3d-v1": ("hm3d_train_v0.1", "hm3d_val_v0.1"),
    "hm3d-v2": ("hm3d_val_v0.2",),
}

# Habitat-Sim DATASETS.md specifies the Habitat-ready MP3D archive.
MP3D_SCENES_URL = "https://kaldir.vc.in.tum.de/matterport/v1/tasks/mp3d_habitat.zip"
MP3D_SCENES_SIZE = 16_085_306_031
MP3D_SCENES_SHA256 = "470948ee78ff4d6dc4c4870395d1e790a0f15c72065d1f62cdd229b2bcbe0d36"

# Habitat-Lab DATASETS.md lists the released ObjectNav annotation bundles.
ANNOTATION_ARCHIVES = {
    "hm3d-v1": "hm3d/v1/objectnav_hm3d_v1",
    "hm3d-v2": "hm3d/v2/objectnav_hm3d_v2",
    "mp3d": "m3d/v1/objectnav_mp3d_v1",
}
ANNOTATION_BASE_URL = "https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/"

# PIRLNav and Habitat-Web release pinned demonstration and object snapshots.
DEMONSTRATION_RELEASES = {
    "hm3d-v1": ("axel81/pirlnav", "e49da3b7300b476e8da5ebf64cb178f6072061c2", "objectnav_hm3d_hd"),
    "mp3d": (
        "axel81/habitat-web",
        "f771b0be815a2639984ef57c404f0a490f02f837",
        "objectnav/objectnav_mp3d_thda_70k",
    ),
}
YCB_RELEASE = ("ai-habitat/ycb", "29be64fdd95b4881f244152ad653058e0a48c28f")
