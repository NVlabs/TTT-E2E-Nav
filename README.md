# End-to-End Test-Time Training for Object Navigation

[**Paper**](https://arxiv.org/abs/2612.27496) · [**Setup**](#setup) · [**Training**](#training) · [**Evaluation**](#evaluation) · [**Citation**](#citation)

## Introduction

TTT-E2E Nav studies Object Navigation from the perspective of continual learning at test time.

At test time, the policy receives a stream of tasks in each scene and learns from sparse DAgger corrections upon failure. 
To improve effectively from sparse corrective signals, we formulate an End-to-End Test-Time Training (TTT-E2E) framework for object navigation, 
which optimizes the initialization of the policy for learning at test time by meta-learning over simulated task streams at training time.

This repository includes behavior cloning training and streaming rollout evaluation of TTT-E2E Nav on HM3D-v1, HM3D-v2, and MP3D.

## Repository structure

| Folder | Contents |
| --- | --- |
| [assets/](assets/) | BC validation split and episode stream inventories for evaluation. |
| [configs/](configs/) | Hydra configuration, including the deployment profile and [experiment recipes](configs/experiment/) for training and each evaluation benchmark. |
| [scripts/](scripts/) | Entry points for setup, training, and evaluation. Training and evaluation scripts select their Hydra recipes. |
| [setup/](setup/) | Container image build and dataset preparation. |
| [ttte2enav/](ttte2enav/) | Model, data loading, training, and rollout evaluation. |

## Setup

Run commands from the repository root. Install the prerequisites in the
[setup guide](setup/README.md) and fill in
[`configs/deploy/site.yaml`](configs/deploy/site.yaml).

```bash
bash scripts/setup/prepare_image.sh
bash scripts/setup/prepare_datasets.sh
```

Setup runs locally by default. To submit either command to Slurm with Submitit,
append `launcher=slurm deploy=site`. Wait for the image build to finish before
preparing datasets.

## Training

See the [training guide](ttte2enav/train/README.md) for BC data and TTT configurations.

### Slurm

```bash
uv run --locked bash scripts/train/train_ttt.sh launcher=slurm deploy=site
```

The recipe uses eight nodes with eight GPUs each. Training stops at step 1,800
(about three epochs) on a 2,500-step learning-rate schedule (about four epochs).

### Local

On one node with eight GPUs, use eight gradient accumulation steps per optimizer
update to keep the global batch size at 64 sequences.

```bash
uv run --locked bash scripts/train/train_ttt.sh \
  launcher=local deploy=site nodes=1 deploy.gpus_per_node=8 \
  training.gradient_accumulation_steps=8
```

### Checkpointing

Training saves checkpoints under `<checkpoint_root>/<run_name>/`. Each includes
Hugging Face weights, the tokenizer, and the image processor.

To resume from the latest complete checkpoint, rerun the same command with the
same training topology.

### Logging

Slurm logs are written to `<log_root>/<run_name>/`.

To enable Weights & Biases, export `WANDB_API_KEY` and set `wandb.entity`,
`wandb.project`, and `'training.report_to=[wandb]'`.


## Evaluation

Set `CKPT` to a local checkpoint directory or a Hugging Face model ID. Set
`RUN` to the output directory.
For example, run and score MP3D as follows.

```bash
CKPT=/path/to/checkpoint
RUN=./runs/mp3d

uv run --locked bash scripts/eval/eval_mp3d_224_streams_of_192_episodes.sh \
  launcher=slurm deploy=site checkpoint="$CKPT" run_dir="$RUN"

# After the rollout jobs finish
uv run --locked bash scripts/eval/eval_mp3d_224_streams_of_192_episodes.sh \
  operation=aggregate_result run_dir="$RUN"
```

Find the other benchmark commands, local evaluation, and resume instructions
in the [evaluation guide](ttte2enav/eval/README.md).

## License

This project is licensed under the [Apache License, Version 2.0](LICENSE).
Third-party code and components are described in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contributing

This project is currently not accepting contributions.

## Citation

```bibtex
@misc{li2026endtoendtesttimetrainingobject,
  title         = {End-to-End Test-Time Training for Object Navigation},
  author        = {Xinhao Li and Hanrong Ye and Yukang Chen and Pavlo Molchanov and Jan Kautz and Sifei Liu},
  year          = {2026},
  eprint        = {2612.27496},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.27496}
}
```
