# Third-Party Notices

TTT-E2E-Nav is licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)),
except for the third-party portions listed below, which remain under their original
licenses. Upstream copyright and license notices are kept in the affected files.

## Source code included in this repository

### Hugging Face Transformers (Qwen2.5-VL)

- Upstream: https://github.com/huggingface/transformers (v4.51.0,
  `src/transformers/models/qwen2_5_vl/`)
- Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
- License: Apache License, Version 2.0. The full text is in [LICENSE](LICENSE).
- Files: `ttte2enav/model/__init__.py`, `ttte2enav/model/attention.py` and
  `ttte2enav/model/model.py` are modified from the upstream Qwen2.5-VL files.
  Parts of `ttte2enav/data/qwen_25_util.py` follow the Transformers multimodal
  RoPE index code. NVIDIA modifications are licensed under the Apache License,
  Version 2.0.

### InternNav

- Upstream: https://github.com/InternRobotics/InternNav
  (`internnav/dataset/internvla_n1_lerobot_dataset.py`, `internnav/dataset/rope2d.py`)
- License: MIT License (full text below).
- Files: chat preprocessing and multimodal RoPE in
  `ttte2enav/data/qwen_25_util.py` are adapted from InternNav. NVIDIA
  modifications are licensed under the Apache License, Version 2.0.

```text
MIT License

Copyright (c) 2025 Intern Robotics

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Not distributed in this repository

The following are downloaded or built by the setup scripts and are not included
in this repository. They are governed by their own licenses and terms of use,
which users must review and accept separately:

- Simulators and baselines fetched at image-build time: Habitat-Sim and
  Habitat-Lab (https://github.com/facebookresearch), PIRLNav
  (https://github.com/Ram81/pirlnav), Habitat-Web
  (https://github.com/Ram81/habitat-imitation-baselines), and the Habitat-Sim
  fork used by Habitat-Web (https://github.com/Ram81/habitat-sim).
- Python dependencies pinned in `uv.lock`, `setup/container/model/`, and
  `setup/container/locks/`, including PyTorch, Transformers, DeepSpeed, and
  FlashAttention.
- Scene and episode datasets: HM3D, MP3D, and the PIRLNav and Habitat-Web
  demonstration datasets. Access to HM3D and MP3D requires accepting their
  respective terms of use.
- Model weights (for example Qwen2.5-VL) loaded from Hugging Face.

`assets/` contains only scene names, episode indices, and episode identifiers
that reference these datasets; it contains no scene meshes, images, or
demonstration data. `setup/datasets/config.py` reproduces camera and agent
parameter values from the PIRLNav and Habitat-Web task configurations.
