#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

context="${1:-/build-context}"
micromamba_version=2.3.3
micromamba_sha256=e7274528ceb9c20d048a428d6c22d7e02e268f8ffb762c4c365422347c8b8ba2
export DEBIAN_FRONTEND=noninteractive
export MAMBA_ROOT_PREFIX=/opt/micromamba
export PIP_CACHE_DIR=/opt/package-cache/pip
export UV_CACHE_DIR=/opt/package-cache/uv
export XDG_CACHE_HOME=/opt/package-cache/xdg
apt-get update
apt-get install -y --no-install-recommends \
  bzip2 ca-certificates curl file git git-lfs libegl1 libgl1 libglvnd0 \
  libopengl0 rsync tar util-linux
rm -rf /var/lib/apt/lists/*

work="$(mktemp -d)"
trap 'rm -rf -- "${work}"' EXIT
curl -fsSL "https://micro.mamba.pm/api/micromamba/linux-64/${micromamba_version}" \
  -o "${work}/micromamba.tar.bz2"
printf '%s  %s\n' "${micromamba_sha256}" "${work}/micromamba.tar.bz2" | sha256sum -c -
tar -xjf "${work}/micromamba.tar.bz2" -C "${work}" bin/micromamba
install -m 0755 "${work}/bin/micromamba" /usr/local/bin/micromamba

mkdir -p /opt/envs /opt/vendor /opt/ttte2enav-image \
  "${PIP_CACHE_DIR}" "${UV_CACHE_DIR}" "${XDG_CACHE_HOME}"

micromamba create -y -p /opt/envs/model-system \
  --file "${context}/locks/model-linux-64.lock"
micromamba create -y -p /opt/envs/pirlnav \
  --file "${context}/locks/pirlnav-linux-64.lock"
micromamba create -y -p /opt/envs/habitat-web \
  --file "${context}/locks/habitat-web-linux-64.lock"

(
  cd "${context}/model"
  UV_PROJECT_ENVIRONMENT=/opt/envs/model \
    /opt/envs/model-system/bin/uv sync --locked --no-install-project --group gpu \
      --python /opt/envs/model-system/bin/python
)

TTTE2ENAV_BUILD_JOBS="${TTTE2ENAV_BUILD_JOBS:-8}" \
  bash "${context}/install-pirlnav.sh"
TTTE2ENAV_BUILD_JOBS="${TTTE2ENAV_BUILD_JOBS:-8}" \
  bash "${context}/install-habitat-web.sh"

{
  printf 'repository_commit=%s\n' "${TTTE2ENAV_GIT_COMMIT:-unknown}"
  printf 'base_image=%s\n' "${TTTE2ENAV_BASE_IMAGE:?set the base image reference}"
  sha256sum "${context}"/locks/* "${context}"/model/{pyproject.toml,uv.lock}
} > /opt/ttte2enav-image/manifest.txt

/opt/envs/model/bin/python -c \
  'import torch; assert torch.__version__ == "2.5.1+cu124"; assert torch.version.cuda == "12.4"'
install -m 0755 "${context}/ttte2enav" /usr/local/bin/ttte2enav
source "${context}/simulators.sh"
verify_simulators
/opt/envs/model/bin/python -I - <<'PY_IMAGE'
import importlib.util
import transformers

assert transformers.__version__ == "4.51.0"
assert importlib.util.find_spec("ttte2enav") is None
PY_IMAGE
micromamba clean --all --yes
rm -rf /opt/micromamba/pkgs /opt/package-cache
