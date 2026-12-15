# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare ObjectNav benchmarks and render the released BC demonstrations."""

import argparse
import gzip
import io
import json
import math
import os
import shutil
import tarfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterable, Iterator, List, NamedTuple, Optional, TextIO, Tuple, TYPE_CHECKING

from setup.datasets.config import (
    ACTION_AMOUNTS,
    ACTION_IDS,
    AGENT,
    ANNOTATION_ARCHIVES,
    BC_DATASETS,
    CAMERA,
    DEMONSTRATION_RELEASES,
    ENABLE_PHYSICS,
    JPEG_OPTIONS,
    MAX_RECORDED_STATIONARY_DISPLACEMENT_M,
    MAX_RECORDED_STEP_DISPLACEMENT_M,
    MAX_REPLAY_ROTATION_ERROR,
    PIRLNAV_SUCCESS_TOLERANCE_M,
    SHARD_ACTION_TARGET,
    SUCCESS_DISTANCE_M,
    THDA_SUCCESS_DISTANCE_M,
)


if TYPE_CHECKING:
    import numpy as np


def _require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"missing or empty dataset asset: {path}")


def _check_scenes(dataset_name: str, scene_root: Path, content: Path, split: str) -> None:
    """Check that every annotation shard has the simulator files for its scene."""
    shards = sorted(content.glob("*.json.gz"))
    if not shards:
        raise FileNotFoundError(f"no episode shards in {content}")

    if dataset_name != "mp3d":
        _require_file(scene_root / split / f"hm3d_annotated_{split}_basis.scene_dataset_config.json")

    for shard in shards:
        scene_id = shard.name[:-len(".json.gz")]
        if dataset_name == "mp3d":
            scene = scene_root / scene_id
            suffixes = (".glb", ".navmesh")
        else:
            matches = sorted((scene_root / split).glob(f"*-{scene_id}"))
            if len(matches) != 1:
                raise FileNotFoundError(f"expected one HM3D scene for {scene_id} in {scene_root / split}")
            scene = matches[0]
            suffixes = (".basis.glb", ".basis.navmesh", ".semantic.glb", ".semantic.txt")
        for suffix in suffixes:
            _require_file(scene / f"{scene_id}{suffix}")


def check_asset_sources(dataset_name: str, sources: Dict[str, Path]) -> None:
    _check_scenes(dataset_name, sources["scenes"], sources["annotations"] / "val" / "content", "val")
    if "demonstrations" in sources:
        _check_scenes(dataset_name, sources["scenes"], sources["demonstrations"] / "train" / "content", "train")
    if "object_assets" in sources and not any((sources["object_assets"] / "configs").glob("*.object_config.json")):
        raise FileNotFoundError(f"no YCB object configs in {sources['object_assets'] / 'configs'}")


def prepare_assets(
    dataset_name: str,
    output_root: Path,
    *,
    scenes: Path,
    annotations: Path,
    demonstrations: Optional[Path] = None,
    object_assets: Optional[Path] = None,
) -> Path:
    """Copy extracted sources and publish the new dataset directory in one rename."""
    if dataset_name not in ANNOTATION_ARCHIVES:
        raise ValueError(f"unknown dataset: {dataset_name}")
    if dataset_name == "hm3d-v2" and demonstrations is not None:
        raise ValueError("BC demonstrations are available for HM3D-v1 and MP3D")
    if (object_assets is not None) != (dataset_name == "mp3d" and demonstrations is not None):
        raise ValueError("MP3D BC preparation requires both Habitat-Web demonstrations and YCB assets")

    destination = output_root.resolve() / dataset_name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)

    sources = {"scenes": scenes, "annotations": annotations}
    if demonstrations is not None:
        sources["demonstrations"] = demonstrations
    if object_assets is not None:
        sources["object_assets"] = object_assets
    check_asset_sources(dataset_name, sources)

    # Put staging on the same filesystem and keep all source files open read-only.
    for source in sources.values():
        source_root = source.resolve()
        if source_root == destination or source_root in destination.parents:
            raise ValueError(f"choose a destination outside the source tree: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{dataset_name}-", dir=destination.parent) as temporary:
        staging = Path(temporary) / dataset_name
        for name, source in sources.items():
            shutil.copytree(source, staging / name, ignore=shutil.ignore_patterns(".git", ".cache"))
        staging.rename(destination)
    return destination


def prepare_benchmarks(downloads: Path, output_root: Path) -> None:
    for dataset_name in ANNOTATION_ARCHIVES:
        sources = downloads / dataset_name
        destination = output_root / dataset_name
        inputs = {"scenes": sources / "scenes", "annotations": sources / "annotations"}
        if dataset_name in DEMONSTRATION_RELEASES:
            inputs["demonstrations"] = sources / "demonstrations"
        if dataset_name == "mp3d":
            inputs["object_assets"] = sources / "object_assets"
        if destination.is_dir():
            check_asset_sources(dataset_name, {name: destination / name for name in inputs})
        else:
            prepare_assets(dataset_name, output_root, **inputs)
        print(destination)


# The inventory identifies contiguous episodes in their released order.
class ShardTask(NamedTuple):
    scene_id: str
    first_episode_index: int
    episode_ids: List[str]
    action_count: int


def load_demonstrations(dataset_root: Path, scene_id: str) -> Dict[str, Any]:
    source = dataset_root / "demonstrations" / "train" / "content" / (scene_id + ".json.gz")
    with gzip.open(str(source), "rt", encoding="utf-8") as handle:
        return json.load(handle)


# Both upstream replay commands start at reference_replay[1].
def episode_actions(episode: Dict[str, Any]) -> List[str]:
    actions = [item["action"] for item in episode["reference_replay"]]
    if len(actions) < 2 or actions[0] != "STOP" or actions[-1] != "STOP" or actions.count("STOP") != 2:
        raise ValueError("demonstration must contain only a leading and a terminal STOP")
    if any(action not in ACTION_IDS for action in actions):
        raise ValueError("demonstration contains an unknown action")
    return actions[1:]


def episode_groups(action_counts: Iterable[int], max_actions: int) -> Iterator[Tuple[slice, int]]:
    if max_actions <= 0:
        raise ValueError("max_actions must be positive")
    start = end = action_count = 0
    for end, episode_action_count in enumerate(action_counts, start=1):
        if end - 1 > start and action_count + episode_action_count > max_actions:
            yield slice(start, end - 1), action_count
            start, action_count = end - 1, 0
        action_count += episode_action_count
    if end > start:
        yield slice(start, end), action_count


def scene_episode_ids(corpus: str, scene_id: str, episodes: List[Dict[str, Any]]) -> List[str]:
    suffix = BC_DATASETS[corpus]["scene_suffix"]
    official_ids = [str(episode["episode_id"]) for episode in episodes]
    counts = Counter(official_ids)
    episode_ids = []
    for index, (episode, official_id) in enumerate(zip(episodes, official_ids)):
        scene_path = Path(episode["scene_id"])
        if corpus == "habitat-web" and scene_path.parts[:1] != ("mp3d",):
            raise ValueError(f"non-MP3D scene in the Habitat-Web release: {scene_path}")
        if scene_path.name != scene_id + suffix:
            raise ValueError(f"episode scene {scene_path} does not match source {scene_id}")
        episode_id = f"{scene_id}__{official_id}"
        if corpus == "habitat-web" and counts[official_id] > 1:
            episode_id += f"__source-index-{index:06d}"
        episode_ids.append(episode_id)
    return episode_ids


def plan_demo_shards(corpus: str, dataset_root: Path, max_actions: int = SHARD_ACTION_TARGET) -> Dict[str, int]:
    preparation = dataset_root / "bc_preparation"
    dataset = dataset_root / "bc_dataset"
    if any(path.is_dir() and any(path.iterdir()) for path in (preparation, dataset)):
        raise FileExistsError("use a fresh dataset directory, or resume with replay_demo_shard or assemble_demo_dataset")
    content = dataset_root / "demonstrations" / "train" / "content"
    # Use resolved scene paths to order Habitat-Web demonstrations.
    sources = sorted(content.glob("*.json.gz"), key=Path.resolve if corpus == "habitat-web" else None)
    tasks = []
    for source in sources:
        scene_id = source.name[:-len(".json.gz")]
        episodes = load_demonstrations(dataset_root, scene_id)["episodes"]
        episode_ids = scene_episode_ids(corpus, scene_id, episodes)
        for group, action_count in episode_groups((len(episode_actions(episode)) for episode in episodes), max_actions):
            tasks.append(ShardTask(scene_id, group.start, episode_ids[group], action_count))
    all_ids = [episode_id for task in tasks for episode_id in task.episode_ids]
    if not all_ids or len(set(all_ids)) != len(all_ids):
        raise ValueError("inventory is empty or contains duplicate episode IDs")
    totals = len(all_ids), sum(task.action_count for task in tasks)
    expected = BC_DATASETS[corpus]["expected_totals"]
    if expected is not None and totals != expected:
        raise ValueError(f"expected {expected} episodes and actions, got {totals}")

    with TemporaryDirectory(dir=str(dataset_root)) as directory:
        temporary = Path(directory) / "inventory.json"
        temporary.write_text(json.dumps([task._asdict() for task in tasks]))
        preparation.mkdir(exist_ok=True)
        os.replace(temporary, preparation / "inventory.json")
    return {"episode_count": totals[0], "action_count": totals[1], "task_count": len(tasks)}


def read_inventory(dataset_root: Path) -> List[ShardTask]:
    return [
        ShardTask(**entry)
        for entry in json.loads((dataset_root / "bc_preparation" / "inventory.json").read_text())
    ]


def open_simulator(corpus: str, dataset_root: Path, scene_id: str, episode: Dict[str, Any]):
    import habitat_sim

    settings = BC_DATASETS[corpus]
    scene_root = dataset_root / "scenes" / settings["scene_subdirectory"]
    scene_dir = Path(episode["scene_id"]).parent.name if corpus == "pirlnav" else scene_id
    glb = scene_root / scene_dir / (scene_id + settings["scene_suffix"])
    if not glb.is_file():
        raise FileNotFoundError(glb)
    if corpus == "habitat-web" and not glb.with_suffix(".navmesh").is_file():
        raise FileNotFoundError(glb.with_suffix(".navmesh"))

    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = str(glb)
    backend.gpu_device_id = 0
    backend.enable_physics = ENABLE_PHYSICS
    backend.allow_sliding = AGENT["allow_sliding"]
    # The pinned Habitat-Sim builds expose different camera and action APIs.
    if corpus == "pirlnav":
        backend.scene_dataset_config_file = str(scene_root / settings["scene_dataset_config"])
        backend.requires_textures = True
        rgb = habitat_sim.CameraSensorSpec()
        rgb.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        rgb.hfov = CAMERA["hfov_deg"]
        action_api = habitat_sim.agent
    else:
        rgb = habitat_sim.SensorSpec()
        rgb.parameters["hfov"] = str(CAMERA["hfov_deg"])
        action_api = habitat_sim
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = [CAMERA["height"], CAMERA["width"]]
    rgb.position = [0.0, CAMERA["height_m"], 0.0]

    agent = habitat_sim.agent.AgentConfiguration()
    agent.height = AGENT["height_m"]
    agent.radius = AGENT["radius_m"]
    agent.sensor_specifications = [rgb]
    agent.action_space = {
        name: action_api.ActionSpec(name, action_api.ActuationSpec(amount=amount))
        for name, amount in ACTION_AMOUNTS.values()
    }
    simulator = habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent]))
    if corpus == "pirlnav":
        pathfinder = simulator.pathfinder
        settings = pathfinder.nav_mesh_settings if pathfinder.is_loaded else None
        if settings is None or not (
            math.isclose(settings.agent_height, AGENT["height_m"], abs_tol=1e-5)
            and math.isclose(settings.agent_radius, AGENT["radius_m"], abs_tol=1e-5)
        ):
            simulator.close()
            raise RuntimeError(f"{glb}: expected a navmesh using the configured agent dimensions")
    return simulator


def set_start(simulator: Any, episode: Dict[str, Any]) -> None:
    import habitat_sim
    import numpy as np
    from habitat_sim.utils.common import quat_from_coeffs

    state = habitat_sim.AgentState()
    state.position = np.asarray(episode["start_position"], dtype=np.float32)
    state.rotation = quat_from_coeffs(episode["start_rotation"])
    simulator.get_agent(0).set_state(state, reset_sensors=True)


def configure_habitat_web_objects(simulator: Any, episode: Dict[str, Any], object_asset_root: Path) -> None:
    import habitat_sim
    import magnum as mn
    from habitat_sim.physics import MotionType
    from habitat_sim.utils.common import quat_from_coeffs, quat_to_magnum

    for object_id in list(simulator.get_existing_object_ids()):
        simulator.remove_object(object_id)
    settings = habitat_sim.NavMeshSettings()
    settings.set_defaults()
    settings.agent_radius = AGENT["radius_m"]
    settings.agent_height = AGENT["height_m"]
    # Habitat-Web bdb883e habitat_simulator.py::_initialize_THDA_scene
    # recomputes before replacing an episode's objects and again after placing them.
    if not simulator.recompute_navmesh(simulator.pathfinder, settings, True):
        raise RuntimeError("failed to recompute the episode navmesh")
    objects = (episode.get("scene_state") or {}).get("objects", [])
    manager = simulator.get_object_template_manager()
    for item in objects:
        template = str(item["object_template"])
        if not template.startswith("data/assets/objects/"):
            raise ValueError(f"unexpected Habitat-Web object template: {template}")
        # Habitat YCB 29be64f provides the object templates under configs/.
        local_template = object_asset_root / "configs" / (Path(template).name + ".object_config.json")
        if not local_template.is_file():
            raise FileNotFoundError(local_template)
        template_ids = manager.load_object_configs(str(local_template))
        if not template_ids:
            raise FileNotFoundError("object template not found: %s" % local_template)
        attributes = manager.get_template_by_ID(template_ids[0])
        attributes.scale = mn.Vector3(float(item.get("scale") or 5.0))
        manager.register_template(attributes)
        sim_object_id = simulator.add_object_by_handle(attributes.handle)
        simulator.set_object_semantic_id(int(item["object_id"]), sim_object_id)
        simulator.set_translation(item["position"], sim_object_id)
        simulator.set_rotation(quat_to_magnum(quat_from_coeffs(item["rotation"])), sim_object_id)
        simulator.set_object_motion_type(MotionType.STATIC, sim_object_id)
    if objects and not simulator.recompute_navmesh(simulator.pathfinder, settings, True):
        raise RuntimeError("failed to recompute the navmesh with episode objects")


def episode_succeeded(corpus: str, simulator: Any, scene_id: str, dataset: Dict[str, Any],
                      episode: Dict[str, Any], position: Any) -> bool:
    import habitat_sim
    import numpy as np

    if corpus == "habitat-web" and episode.get("is_thda", False):
        # Habitat-Web collector c10e0c3, TaskValidator.js checks
        # Euclidean distance to the inserted object's center for THDA.
        return any(
            np.linalg.norm(np.asarray(position, dtype=float) - np.asarray(goal["position"], dtype=float))
            < THDA_SUCCESS_DISTANCE_M
            for goal in episode.get("goals", [])
        )

    suffix = BC_DATASETS[corpus]["scene_suffix"]
    goals = dataset["goals_by_category"][f"{scene_id}{suffix}_{episode['object_category']}"]
    endpoints = [
        np.asarray(view["agent_state"]["position"], dtype=np.float32)
        for goal in goals for view in goal.get("view_points", [])
    ]
    pathfinder = simulator.pathfinder
    start = np.asarray(position, dtype=np.float32)
    if corpus == "pirlnav":
        # The older PIRLNav runtime exposes island_radius in place of get_island.
        island_at = pathfinder.get_island if hasattr(pathfinder, "get_island") else pathfinder.island_radius
        island = island_at(start)
        endpoints = [point for point in endpoints if island_at(point) == island]
    if not endpoints:
        return False
    query = habitat_sim.MultiGoalShortestPath()
    query.requested_start = start
    query.requested_ends = np.asarray(endpoints, dtype=np.float32)
    if not pathfinder.find_path(query):
        return False
    distance = float(query.geodesic_distance)
    if corpus == "pirlnav":
        return distance <= SUCCESS_DISTANCE_M + PIRLNAV_SUCCESS_TOLERANCE_M
    return distance < SUCCESS_DISTANCE_M


def habitat_web_aligns_positions(episode: Dict[str, Any], actions: List[str]) -> bool:
    import numpy as np

    previous = np.asarray(episode["start_position"], dtype=float)
    align_positions = True
    for action, item in zip(actions, episode["reference_replay"][1:]):
        reference = item.get("agent_state")
        if not reference:
            continue
        position = np.asarray(reference["position"], dtype=float)
        displacement = np.linalg.norm(position - previous)
        if action == "MOVE_FORWARD" and displacement > MAX_RECORDED_STEP_DISPLACEMENT_M:
            raise ValueError(f"released MOVE_FORWARD contains an abrupt {displacement:.6f} m pose change")
        if action != "MOVE_FORWARD" and displacement > MAX_RECORDED_STATIONARY_DISPLACEMENT_M:
            align_positions = False
        previous = position
    return align_positions


def encode_jpeg(rgb: "np.ndarray") -> bytes:
    import numpy as np
    from PIL import Image

    rgb = np.asarray(rgb)[..., :3].astype(np.uint8)
    if rgb.shape != (CAMERA["height"], CAMERA["width"], 3):
        raise ValueError(f"unexpected RGB frame shape: {rgb.shape}")
    output = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(output, "JPEG", **JPEG_OPTIONS)
    return output.getvalue()


def replay_episode(corpus: str, simulator: Any, dataset_root: Path, episode: Dict[str, Any],
                   actions: List[str]) -> Tuple[List[bytes], "np.ndarray"]:
    import numpy as np

    is_habitat_web = corpus == "habitat-web"
    align_positions = is_habitat_web and habitat_web_aligns_positions(episode, actions)
    set_start(simulator, episode)
    if is_habitat_web:
        configure_habitat_web_objects(simulator, episode, dataset_root / "object_assets")

    agent = simulator.get_agent(0)
    frames = []
    for turn_index, action in enumerate(actions):
        if align_positions:
            position_before = np.asarray(agent.get_state().position, dtype=float)
        # Each frame supervises the action that follows it, including STOP.
        frames.append(encode_jpeg(simulator.get_sensor_observations()["rgb"]))
        if action != "STOP":
            simulator.step(ACTION_AMOUNTS[action][0])
        if not is_habitat_web:
            continue
        reference = episode["reference_replay"][turn_index + 1].get("agent_state")
        if not reference:
            continue

        state = agent.get_state()
        rotation = state.rotation
        if hasattr(rotation, "vector"):
            rotation_xyzw = np.asarray([*rotation.vector, rotation.scalar], dtype=float)
        else:
            rotation_xyzw = np.asarray([*rotation.imag, rotation.real], dtype=float)
        expected = np.asarray(reference["rotation"], dtype=float)
        rotation_error = min(np.linalg.norm(rotation_xyzw - expected), np.linalg.norm(rotation_xyzw + expected))
        if rotation_error > MAX_REPLAY_ROTATION_ERROR:
            raise ValueError("Habitat-Web replay rotation drift exceeds the release tolerance")
        if align_positions:
            reference_position = np.asarray(reference["position"], dtype=float)
            if np.linalg.norm(reference_position - position_before) > MAX_RECORDED_STEP_DISPLACEMENT_M:
                raise ValueError("Habitat-Web replay contains an abrupt pose change")
            # Correct translation before the next frame while preserving camera pitch.
            state.position = reference_position.astype(np.float32)
            agent.set_state(state, reset_sensors=False)
    return frames, agent.get_state().position


def write_frames(archive: tarfile.TarFile, frames: List[bytes]) -> List[Tuple[int, int]]:
    locations = []
    for payload in frames:
        member = tarfile.TarInfo(f"{archive.offset}.jpg")
        member.size = len(payload)
        locations.append((archive.offset + tarfile.BLOCKSIZE, member.size))
        archive.addfile(member, io.BytesIO(payload))
    return locations


def replay_demo_shard(corpus: str, dataset_root: Path, task_index: int) -> None:
    if (dataset_root / "bc_dataset" / "train.jsonl").exists():
        raise FileExistsError("the training manifest already exists")
    tasks = read_inventory(dataset_root)
    if not 0 <= task_index < len(tasks):
        raise IndexError(f"inventory task index out of range: {task_index}")
    task = tasks[task_index]
    preparation = dataset_root / "bc_preparation"
    completed = preparation / f"{task_index:05d}"
    if completed.is_dir():
        return

    dataset = load_demonstrations(dataset_root, task.scene_id)
    first = task.first_episode_index
    ids = scene_episode_ids(corpus, task.scene_id, dataset["episodes"])
    episodes = dataset["episodes"][first:first + len(task.episode_ids)]
    actions_by_episode = [episode_actions(episode) for episode in episodes]
    if ids[first:first + len(episodes)] != task.episode_ids or sum(map(len, actions_by_episode)) != task.action_count:
        raise ValueError(f"source episodes changed for task {task_index}")

    # Publish the JPEGs and their records together so a retry skips only a complete shard.
    with TemporaryDirectory(dir=str(preparation)) as directory:
        output = Path(directory) / "shard"
        output.mkdir()
        successes = 0
        simulator = open_simulator(corpus, dataset_root, task.scene_id, episodes[0])
        try:
            with (output / "frames.tar").open("wb") as image_file, (output / "records.jsonl").open("w") as records:
                with tarfile.open(fileobj=image_file, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                    for episode, episode_id, actions in zip(episodes, task.episode_ids, actions_by_episode):
                        frames, position = replay_episode(corpus, simulator, dataset_root, episode, actions)
                        category = str(episode["object_category"])
                        if len(frames) != len(actions) or not category.strip():
                            raise ValueError(f"{episode_id}: missing category or frame/action count mismatch")
                        record = {
                            "episode_id": episode_id,
                            "scene_id": task.scene_id,
                            "object_category": category,
                            "actions": [ACTION_IDS[action] for action in actions],
                            "shard": f"shards/{task_index:05d}.tar",
                            "frames": write_frames(archive, frames),
                        }
                        records.write(json.dumps(record, separators=(",", ":")) + "\n")
                        successes += episode_succeeded(corpus, simulator, task.scene_id, dataset, episode, position)
                for handle in (image_file, records):
                    handle.flush()
                    os.fsync(handle.fileno())
        finally:
            simulator.close()
        with (output / "successes").open("w") as count:
            count.write(str(successes))
            count.flush()
            os.fsync(count.fileno())
        output.rename(completed)


def write_shard_records(manifest: TextIO, completed: Path, task: ShardTask) -> None:
    archive_size = (completed / "frames.tar").stat().st_size
    header_offset = 0
    episode_ids = []
    actions = 0
    with (completed / "records.jsonl").open() as records:
        for line in records:
            record = json.loads(line)
            episode_ids.append(record["episode_id"])
            actions += len(record["actions"])
            if record["scene_id"] != task.scene_id or len(record["frames"]) != len(record["actions"]):
                raise ValueError(f"invalid episode record for {record['episode_id']}")
            for offset, size in record["frames"]:
                if offset != header_offset + tarfile.BLOCKSIZE or size <= 0 or offset + size > archive_size:
                    raise ValueError(f"invalid frame location for {record['episode_id']}")
                header_offset = offset + (size + tarfile.BLOCKSIZE - 1) // tarfile.BLOCKSIZE * tarfile.BLOCKSIZE
            manifest.write(line)
    end = header_offset + 2 * tarfile.BLOCKSIZE
    expected_size = (end + tarfile.RECORDSIZE - 1) // tarfile.RECORDSIZE * tarfile.RECORDSIZE
    if episode_ids != task.episode_ids or actions != task.action_count or archive_size != expected_size:
        raise ValueError(f"incomplete shard for {task.scene_id}, starting at episode {task.first_episode_index}")


def assemble_demo_dataset(dataset_root: Path) -> None:
    preparation = dataset_root / "bc_preparation"
    dataset = dataset_root / "bc_dataset"
    manifest = dataset / "train.jsonl"
    if manifest.is_file():
        if (preparation / "inventory.json").is_file():
            shutil.rmtree(preparation)
        return

    tasks = read_inventory(dataset_root)
    (dataset / "shards").mkdir(parents=True, exist_ok=True)
    successes = episodes = 0
    with TemporaryDirectory(dir=str(dataset)) as directory:
        temporary = Path(directory)
        with (temporary / "train.jsonl").open("w") as output:
            for task_index, task in enumerate(tasks):
                tag = f"{task_index:05d}"
                completed = preparation / tag
                if not completed.is_dir():
                    raise FileNotFoundError(f"shard {task_index} is missing; run replay_demo_shard {task_index}")
                write_shard_records(output, completed, task)
                successes += int((completed / "successes").read_text())
                episodes += len(task.episode_ids)
                # Publish a link to the validated archive without copying any JPEG bytes.
                link = temporary / (tag + ".tar")
                os.link(completed / "frames.tar", link)
                os.replace(link, dataset / "shards" / link.name)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary / manifest.name, manifest)
    shutil.rmtree(preparation)
    print(f"Demonstration success rate: {successes / episodes:.2%} ({successes}/{episodes})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Parent of the prepared benchmark datasets.")
    commands = parser.add_subparsers(dest="command")
    replay = commands.add_parser("replay_demo_shard")
    replay.add_argument("corpus", choices=BC_DATASETS)
    replay.add_argument("task_index", type=int)
    args = parser.parse_args()
    if args.command is None:
        parser.error("choose a preparation command")

    dataset = (args.dataset_root / BC_DATASETS[args.corpus]["dataset"]).resolve(strict=True)
    replay_demo_shard(args.corpus, dataset, args.task_index)


if __name__ == "__main__":
    main()
