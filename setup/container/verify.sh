#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

mode="${1:-cpu}"
case "${mode}" in
  cpu)
    /opt/envs/model/bin/python -I - <<'PY_IMAGE'
import importlib.util
import transformers
assert importlib.util.find_spec('ttte2enav') is None, 'Bundled project package: ttte2enav'
assert transformers.__version__ == "4.51.0"
print("Dependency-only image verified; mounted source is required.")
PY_IMAGE
    ./setup/container/ttte2enav model python -c 'import sys, torch, flash_attn; assert sys.version_info[:2] == (3, 10); assert torch.__version__ == "2.5.1+cu124"; print("model", sys.version.split()[0], torch.__version__, flash_attn.__version__)'
    source "$(dirname -- "${BASH_SOURCE[0]}")/simulators.sh"
    verify_simulators
    ./setup/container/ttte2enav model python \
      -m ttte2enav.launch --help >/dev/null
    echo 'Representative workflow entry points passed.'
    ;;
  gpu)
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    ./setup/container/ttte2enav model python - <<'PY'
import torch
import subprocess
from flash_attn import flash_attn_func
import flash_attn_2_cuda

assert torch.cuda.is_available()
capability = torch.cuda.get_device_capability()
assert capability in {(8, 0), (9, 0)}, capability
arches = set(torch.cuda.get_arch_list())
assert {"sm_80", "sm_90"}.issubset(arches), arches
fatbins = subprocess.check_output(
    ["/opt/envs/model-system/bin/cuobjdump", "--list-elf", flash_attn_2_cuda.__file__],
    text=True,
)
assert "sm_80" in fatbins and "sm_90" in fatbins, fatbins
q = torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
result = flash_attn_func(q, q, q)
torch.cuda.synchronize()
assert result.shape == q.shape
print("model GPU ready", torch.cuda.get_device_name(), capability, sorted(arches))
print("FlashAttention cubins ready", "sm_80", "sm_90")
PY
    for environment in hm3d-simulator mp3d-simulator; do
      ./setup/container/ttte2enav "$environment" python - <<'PY'
import ctypes
import habitat_sim

egl = ctypes.CDLL("libEGL.so.1")
egl.eglGetProcAddress.restype = ctypes.c_void_p
address = egl.eglGetProcAddress(b"eglQueryDevicesEXT")
assert address
query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int))(address)
count = ctypes.c_int()
assert query(0, None, ctypes.byref(count)) and count.value > 0
print("EGL ready", habitat_sim.__version__, count.value)
PY
    done
    ;;
  *)
    echo "usage: $0 {cpu|gpu}" >&2
    exit 2
    ;;
esac
