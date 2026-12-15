# ObjectNav evaluation

Evaluation runs episodes in a fixed order within each stream. Each stream stays
in one validation scene and carries its own fast weights from episode to episode.
The checked-in inventories specify the scenes and episode order.

| Benchmark | Launch script | Inventory | Streams | Episodes per stream |
| --- | --- | --- | ---: | ---: |
| HM3D-v1 | [`eval_hm3d_v1_448_streams_of_119_episodes.sh`](../../scripts/eval/eval_hm3d_v1_448_streams_of_119_episodes.sh) | [HM3D-v1](../../assets/eval_episode_streams/hm3d_v1_val/EPISODE_STREAMS_448.json) | 448 | 99–119 |
| HM3D-v2 | [`eval_hm3d_v2_448_streams_of_28_episodes.sh`](../../scripts/eval/eval_hm3d_v2_448_streams_of_28_episodes.sh) | [HM3D-v2](../../assets/eval_episode_streams/hm3d_v2_val/EPISODE_STREAMS_448.json) | 448 | 22–28 |
| MP3D | [`eval_mp3d_224_streams_of_192_episodes.sh`](../../scripts/eval/eval_mp3d_224_streams_of_192_episodes.sh) | [MP3D](../../assets/eval_episode_streams/mp3d_val/EPISODE_STREAMS_224.json) | 224 | 192 |

We evaluate more streams on HM3D-v1 and HM3D-v2 because they have more validation scenes than MP3D. Evaluating multiple episode orders per scene reduces sensitivity to any single ordering.

## Run a benchmark

Follow the [setup guide](../../setup/README.md) for scene assets, episode
annotations, and EGL. Set `CKPT` to a local checkpoint directory or a Hugging Face
model ID such as `organization/model`. The checkpoint must include model weights,
tokenizer files, and `preprocessor_config.json`.

For a Hub ID, download the checkpoint into the Hugging Face cache at
`deploy.hf_home` before launching. On Slurm, put that cache on shared storage
accessible to the workers, which load the files offline.

Use any script in the table with the [Slurm command in the root README](../../README.md#evaluation).
Slurm submits one job per node. Each node reserves one GPU for rendering
and uses the remaining GPUs for policy workers.

For a local check on two GPUs, run the first stream in a fresh output directory.

```bash
uv run --locked bash scripts/eval/eval_mp3d_224_streams_of_192_episodes.sh \
  launcher=local deploy=site nodes=1 deploy.gpus_per_node=2 deploy.cpus_per_gpu=4 \
  checkpoint="$CKPT" run_dir=./runs/mp3d_smoke episode_stream.first_n_streams=1
```

Omit `episode_stream.first_n_streams` to evaluate the full inventory.

## Evaluation protocol

SR and SPL are computed from the original policy rollout (before receiving any DAgger corrections) for each episode.

Rollout uses the same robot configs as the BC demonstrations. See the
[eval configuration](config.py) for rollout limits, success thresholds, and robot
and camera settings.

A failed rollout triggers sparse DAgger, which supplies supervision for updating the fast weights before the next episode.

To evaluate with frozen checkpoint weights, simply set `trajectory_gd.lr=0`.

## Evaluation configurations

Pass these configuration overrides to the launch script. See [eval defaults](../../configs/eval.yaml)
for their default values.

| Setting | Controls |
| --- | --- |
| `trajectory_gd.lr` | Learning rate for fast-weight updates on DAgger trajectories. |
| `trajectory_gd.suffix_layers` | Number of final decoder layers eligible for adaptation. With a parallel-MLP checkpoint, this cannot exceed the number of trained TTT layers. |
| `episode_stream.batch_size` | Maximum number of streams processed concurrently by each policy GPU. |

The checkpoint supplies `ttt_mini_batch_size` (turns per trajectory GD mini-batch),
`sliding_window_size` (previous turns visible to attention), and
`ttt_inner_max_grad_norm` (gradient clipping limit for fast-weight updates).

## Resume and collect results

After the previous jobs stop, rerun the rollout command with the same output
directory. The evaluator restores each stream's saved progress and fast weights.
On resume, you can change the number of nodes, GPUs per node, and per-worker
batch limit (`episode_stream.batch_size`). The checkpoint, dataset, episode
inventory and stream selection, and adaptation settings must match
`eval_config.json`.
To launch a subset of the configured Slurm nodes, pass their zero-based indices,
for example `'node_indices=[0]'`.

After the rollouts finish, run the same benchmark script with
`operation=aggregate_result run_dir="$RUN"` to write `METRICS.json`.

## Results directory

```text
<run_dir>/
├── eval_config.json
├── METRICS.json
├── logs/
└── episode_streams/
    └── <stream_id>/
        ├── state.json
        ├── fast-weights-episode-<index>.safetensors
        └── episodes/
            └── 0000/
                ├── rollout.json
                └── dagger/
                    └── trajectory_after_dagger.json
```

- `eval_config.json` records the evaluation settings used to check a resumed launch.
- `METRICS.json` appears after aggregation. It contains SR, SPL, and episode
  counts overall and by episode position. Position `1` corresponds to folder `0000`.
- `logs/` holds launcher and worker logs.
- `state.json` records the next episode index and, when available, the filename
  of the stream’s fast-weight snapshot. Resume uses that reference to restore
  the adapted weights.
- `rollout.json` stores the original policy rollout, including actions, poses,
  success, and SPL. Episode folders use zero-based indices within the stream.
- `dagger/trajectory_after_dagger.json` appears for episodes that went through
  DAgger. It records the status (`success` or `skipped`) and, on success, the
  trajectory used to update fast weights.

Temporary `frames.zip` archives hold images for the fast-weight update. The
evaluator removes them after saving progress for that episode.
