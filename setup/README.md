# Setup

Run setup from the repository root. The two setup scripts build the Enroot image
and prepare the ObjectNav benchmarks and BC demonstrations.

## Prerequisites

- Install Python 3.10 or newer, uv, and Enroot on Linux. Slurm runs also require
  Pyxis on the cluster. [uv installation](https://docs.astral.sh/uv/getting-started/installation/) · [Enroot installation](https://github.com/NVIDIA/enroot/blob/main/doc/installation.md) · [Pyxis](https://github.com/NVIDIA/pyxis)
- GPU workloads require a host NVIDIA driver compatible with CUDA 12.4 and NVIDIA
  Container Toolkit. Image compatibility has been verified on compute
  capability 8.0 (A100) and 9.0 (H100).
- For dataset rendering and evaluation, prepare an EGL directory matching the
  driver version reported by `nvidia-smi`. Include `10_nvidia.json`,
  `libEGL_nvidia.so.0` and its versioned target, `libnvidia-eglcore.so.<version>`,
  and `libnvidia-glsi.so.<version>`. [NVIDIA Linux drivers](https://www.nvidia.com/en-us/drivers/unix/)
- Request HM3D access with a Matterport account and create an API token. Export
  its ID as `HM3D_USERNAME` and its secret as `HM3D_PASSWORD` before preparing
  datasets. [HM3D access instructions](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#habitat-matterport-3d-research-dataset-hm3d)

## Configure and run

Edit [`configs/deploy/site.yaml`](../configs/deploy/site.yaml). Set `image`,
`egl_dir`, and the data and output paths. Relative paths resolve from the
repository root. For Slurm, set `account`, the GPU `partition`, and the CPU
`build_partition`. Use shared storage for the checkout, image, and data.

```bash
bash scripts/setup/prepare_image.sh
bash scripts/setup/prepare_datasets.sh
```

Dataset preparation uses one GPU to render demonstrations. To run setup on
Slurm, use the same commands with `launcher=slurm deploy=site`. Each prints a
job ID. Wait for the image build before submitting dataset preparation. Job
logs go to `<log_root>/setup-image/` and `<log_root>/setup-datasets/`.

The image build uses the checked-in dependency locks. Jobs mount the checkout
at runtime. Local launches unpack the image into temporary storage. Set
`TMPDIR` to a filesystem with room for the unpacked image if needed. Inside the
model container, run `bash setup/container/verify.sh cpu` to check imports or
`bash setup/container/verify.sh gpu` to check CUDA and EGL as well. For a Docker
build, use the CUDA base from [`build_enroot.sh`](container/build_enroot.sh) and
run [`install.sh`](container/install.sh) with `setup/container/` as its build context.

## Datasets

| Benchmark | Evaluation annotations | BC demonstrations |
| --- | --- | --- |
| HM3D-v1 | [ObjectNav v1](https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v1/objectnav_hm3d_v1.zip) | [PIRLNav-HD](https://huggingface.co/datasets/axel81/pirlnav/tree/e49da3b7300b476e8da5ebf64cb178f6072061c2/objectnav_hm3d_hd) |
| HM3D-v2 | [ObjectNav v2](https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2.zip) | — |
| MP3D | [ObjectNav v1](https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/m3d/v1/objectnav_mp3d_v1.zip) | [Habitat-Web](https://huggingface.co/datasets/axel81/habitat-web/tree/f771b0be815a2639984ef57c404f0a490f02f837/objectnav/objectnav_mp3d_thda_70k), [YCB objects](https://huggingface.co/datasets/ai-habitat/ycb/tree/29be64fdd95b4881f244152ad653058e0a48c28f) |

1. **Download and unpack.** `downloads/` caches upstream inputs. HM3D uses
   links to the versioned scene files. MP3D retains the archive for reuse.
2. **Prepare benchmark assets.** The benchmark folders expose `scenes/` and
   `annotations/` for evaluation. The training datasets also include recorded
   trajectories under `demonstrations/train/`.
3. **Render and assemble.** The simulator renders a JPEG for each recorded
   action. BC reads `bc_dataset/train.jsonl`, which records each demonstration's
   episode ID, scene, category, actions, and JPEG locations in the tar shards.
   The script reports demonstration success rates after assembly.

```text
<dataset_root>/
├── downloads/
│   ├── hm3d-v1/
│   │   ├── scenes -> scene_datasets/hm3d
│   │   ├── scene_datasets/hm3d -> versioned_data/hm3d-0.1/hm3d
│   │   ├── versioned_data/hm3d-0.1/hm3d/{train,val}/
│   │   ├── annotations/
│   │   └── demonstrations/train/
│   ├── hm3d-v2/
│   │   ├── scenes -> scene_datasets/hm3d
│   │   ├── scene_datasets/hm3d -> versioned_data/hm3d-0.2/hm3d
│   │   ├── versioned_data/hm3d-0.2/hm3d/val/
│   │   └── annotations/
│   └── mp3d/
│       ├── mp3d_habitat.zip
│       ├── scenes/
│       ├── annotations/
│       ├── demonstrations/train/
│       └── object_assets/
├── hm3d-v1/
│   ├── scenes/{train,val}/
│   ├── annotations/
│   ├── demonstrations/train/
│   └── bc_dataset/
│       ├── train.jsonl
│       └── shards/*.tar
├── hm3d-v2/
│   ├── scenes/val/
│   └── annotations/
└── mp3d/
    ├── scenes/
    ├── annotations/
    ├── demonstrations/train/
    ├── object_assets/
    └── bc_dataset/
        ├── train.jsonl
        └── shards/*.tar
```

During rendering, `bc_preparation/` holds the work list and completed shards.
Rerun dataset preparation after an interruption to reuse finished shards.
Assembly removes the temporary directory.
