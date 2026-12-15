#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


set -euo pipefail
output="$(realpath -m "$1")"
[[ ! -e "$output" ]] || { echo "Refusing to overwrite $output" >&2; exit 2; }
setup_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_root="$(mktemp -d "${TMPDIR:-/tmp}/ttte2enav-image.XXXXXX")"
name=ttte2enav-build
# Enroot 3.5 interprets @sha256 as registry-user syntax.
base="docker://nvcr.io#nvidia/cuda:12.4.1-devel-ubuntu22.04"

# Enroot 3.5 config and 10-home.sh: remapped root can mount host HOME at /root.
export ENROOT_MOUNT_HOME=no
export ENROOT_LOGIN_SHELL=no
# Enroot reads per-user hooks, mounts and registry credentials from this directory.
export ENROOT_CONFIG_PATH="$build_root/config"
export ENROOT_TEMP_PATH="$build_root/tmp"
export ENROOT_CACHE_PATH="$build_root/cache"
export ENROOT_DATA_PATH="$build_root/data"
export ENROOT_RUNTIME_PATH="$build_root/runtime"
mkdir -p "$(dirname "$output")" "$ENROOT_CONFIG_PATH" "$ENROOT_TEMP_PATH" \
  "$ENROOT_CACHE_PATH" "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH"
cleanup() {
  enroot remove -f "$name" >/dev/null 2>&1 || true
  rm -rf -- "$build_root"
}
trap cleanup EXIT

enroot import --output "$build_root/base.sqsh" "$base"
enroot create --name "$name" "$build_root/base.sqsh"
driver="$ENROOT_DATA_PATH/$name/build-driver/install.sh"
install -D -m 0755 "$setup_dir/install.sh" "$driver"
enroot start --root --rw --mount "$setup_dir:/build-context:none:x-create=dir,bind,ro" \
  --env HOME=/root \
  --env TTTE2ENAV_GIT_COMMIT="$(git -C "$setup_dir" rev-parse HEAD)" \
  --env TTTE2ENAV_BASE_IMAGE="$base" \
  --env TTTE2ENAV_BUILD_JOBS="${TTTE2ENAV_BUILD_JOBS:-8}" \
  "$name" /bin/bash /build-driver/install.sh /build-context
rm -- "$driver"
rmdir -- "$(dirname "$driver")"
enroot export --output "$output" "$name"
sha256sum "$output" | tee "$output.sha256"
