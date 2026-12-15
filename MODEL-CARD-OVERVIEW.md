# Model Overview

## Description

TTT-E2E Nav is a vision-language navigation policy for Object Navigation (ObjectNav) in indoor 3D scenes. Given a target object category and a stream of first-person RGB observations, the policy outputs one discrete movement action per step until it decides it has reached the target.

The model is designed for continual learning at test time. It runs a stream of navigation episodes in one scene. After a failed episode, it receives a sparse DAgger correction trajectory and updates a small set of fast weights (MLP weights in the final decoder layers) by gradient descent before the next episode. End-to-End Test-Time Training (TTT-E2E) meta-learns the model's initialization during behavior-cloning training, so these test-time updates improve later episodes in the same scene.

This card describes the TTT-E2E Nav architecture and the released training recipe generally.

### License/Terms of Use

GOVERNING TERMS: The source code is released under the [Apache License, Version 2.0](LICENSE). Third-party code is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This release contains code only; no model weights are released. Users who train a model with this code obtain the base model ([Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)) and the HM3D, MP3D, PIRLNav, and Habitat-Web datasets from their providers under those providers' terms.

## Deployment Geography

Global, subject to the governing release terms.

## Use Case

TTT-E2E Nav is intended for research on embodied navigation and test-time learning, including:

- Object-goal navigation in simulated indoor scenes (Habitat, HM3D, MP3D).
- Studying how a policy improves within a scene from sparse corrective supervision.
- Comparing test-time adaptation against a frozen policy (`trajectory_gd.lr=0`).

It is not intended for controlling physical robots without further validation.

## Release Date

GitHub 12/14/2026 via [TTT-E2E-Nav](https://github.com/NVlabs/TTT-E2E-Nav) (code only; no model weights).

## Model Architecture

**Architecture Type:** Transformer

**Network Architecture:** Vision-language model with a vision encoder, a vision-language projector, and a decoder-only language model. Attention sees a sliding window of the 8 most recent turns. Fast weights are parallel MLP branches added to the final 9 decoder layers. They are updated between episodes by trajectory gradient descent and carried within a stream.

**This model was developed based on:** [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). The vision encoder, projector, and language model are all fine-tuned.

## Input

**Input Type(s):** Text and images.

**Input Format(s):**

- **Text:** The target object category as a string, inserted into a fixed instruction prompt.
- **Image:** RGB camera frames (640 × 480 in the simulator, 79° horizontal field of view, camera height 0.88 m), JPEG-encoded and resized by the Qwen2.5-VL image processor.

**Input Parameters:** One-dimensional text-token sequence and two-dimensional images (one frame per step).

**Other Properties Related to Input:** Each frame is resized to between 3,136 and 117,600 pixels, which sets its visual-token count. Only the current frame and the previous 8 turns are visible to attention. During test-time training, the policy also consumes DAgger correction trajectories (frames and expert actions) recorded after a failed episode.

## Output

**Output Type(s):** Text (one discrete action per step).

**Output Format(s):** One of six action strings: `Move` (advance 0.25 m), `Left` / `Right` (turn 30°), `Look Up` / `Look Down` (tilt camera 30°), `End` (declare the goal reached).

**Output Parameters:** One-dimensional (a short token sequence per step).

**Other Properties Related to Output:** An episode ends on `End` or after 500 actions. Rollouts and DAgger results are saved as JSON. Adapted fast weights are saved per stream as `.safetensors` files.

## Software Integration

**Runtime Engine(s):** PyTorch with Hugging Face Transformers, FlashAttention 2, and DeepSpeed ZeRO-2 for training. Habitat-Sim renders the scenes for evaluation and data preparation. Jobs run inside an Enroot container, launched locally or on Slurm with Submitit.

**Supported Hardware Microarchitecture Compatibility:**

- NVIDIA Ampere (A100)
- NVIDIA Hopper (H100)

**Preferred/Supported Operating System(s):** Linux

**Reference training configuration:** 8 nodes × 8 GPUs, global batch size 64 sequences, BF16. Training stops at step 1,800 of a 2,500-step cosine learning-rate schedule.

**Reference evaluation configuration:** One renderer GPU per node; the remaining GPUs run policy workers.

The integration of foundation and fine-tuned models into AI systems requires additional testing using use-case-specific data to ensure safe and effective deployment. Following the V-model methodology, iterative testing and validation at both unit and system levels are essential to mitigate risks, meet technical and functional requirements, and ensure compliance with safety and ethical standards before deployment.

## Model Version(s)

- **TTT-E2E Nav (`train_ttt` recipe):** Qwen2.5-VL-3B-Instruct fine-tuned by behavior cloning with parallel-MLP fast weights in the final 9 decoder layers.

The checkpoint, test-time learning rate (`trajectory_gd.lr`), number of adapted layers, and episode-stream inventory together define an evaluated configuration. Results with test-time updates disabled should be reported as a separate configuration.

# Training and Evaluation Datasets

## Training Dataset

Behavior cloning uses human ObjectNav demonstrations re-rendered in Habitat-Sim:

- **PIRLNav-HD** (HM3D-v1 training scenes).
- **Habitat-Web** (MP3D training scenes), with YCB object assets.

Demonstrations are split into segments of up to 500 turns and grouped into sequences of up to four segments from the same scene. Held-out validation sequences are listed in `assets/bc_data_split/val.json`.

**Data Modality**

- Image
- Text

**Data Collection Method by dataset**

- Human: demonstrations recorded by human teleoperators in simulation (upstream PIRLNav and Habitat-Web releases).
- Synthetic: RGB frames re-rendered from the recorded trajectories in Habitat-Sim.

**Labeling Method by dataset**

- Human: actions are the demonstrators' recorded actions.

**Properties:** First-person RGB frames of photorealistic indoor 3D scans, paired with a target object category and a discrete action per step. Scene scans come from real buildings and show their room layouts and household objects. This project adds no personal data.

## Evaluation Datasets

**Benchmarks:** ObjectNav validation splits of HM3D-v1, HM3D-v2, and MP3D, run as fixed episode streams within each scene.

| Benchmark | Streams | Episodes per stream | Success distance |
|---|---:|---:|---:|
| HM3D-v1 | 448 | 99–119 | 0.1 m |
| HM3D-v2 | 448 | 22–28 | 0.2 m |
| MP3D | 224 | 192 | 0.1 m |

**Data Collection Method by dataset**

- Hybrid: Human, Synthetic. Scenes are 3D scans of real buildings. Episodes come from the upstream Habitat ObjectNav releases. Stream orderings are generated and checked in under `assets/eval_episode_streams/`.

**Labeling Method by dataset**

- Automated: success and path length are computed by the simulator.

**Properties:** Photorealistic indoor scenes. No scene appears in both training and evaluation splits.

**Metrics:** Success rate (SR) and Success weighted by Path Length (SPL). Both are computed from the policy's own rollout for each episode, before any DAgger correction for that episode. Metrics are reported overall and by episode position within a stream.

## Evaluation Results

<!-- TODO: fill in from METRICS.json for a checkpoint trained with the `train_ttt` recipe, with and without test-time updates. -->

| Benchmark | Configuration | SR | SPL |
|---|---|---:|---:|
| HM3D-v1 | Test-time updates (`trajectory_gd.lr=1.0`) | TBD | TBD |
| HM3D-v1 | Frozen (`trajectory_gd.lr=0`) | TBD | TBD |
| HM3D-v2 | Test-time updates | TBD | TBD |
| HM3D-v2 | Frozen | TBD | TBD |
| MP3D | Test-time updates | TBD | TBD |
| MP3D | Frozen | TBD | TBD |

## Key Considerations

- **Test-time supervision comes from a simulator oracle.** After a failed episode, corrections are produced by a shortest-path expert that uses the simulator's map and goal location. This supervision is not available to a real robot without a comparable source of corrections.
- **Simulation only.** The policy was trained and evaluated in Habitat-Sim with a fixed camera and agent geometry and a discrete action space. Behavior on physical robots, other cameras, or continuous control is untested.
- **Gains depend on staying in one scene.** Adaptation is carried within a scene's episode stream. Results depend on stream length and ordering, so fixed inventories are used for comparison.
- **Failure modes.** The policy can stop early, call `End` away from the goal, get stuck, or loop. A test-time update can also lower performance on later episodes.

Applications should be evaluated on their intended environments and tasks with appropriate safety controls.
