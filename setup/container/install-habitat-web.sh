#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/simulators.sh"

readonly prefix=/opt/envs/habitat-web
readonly source_root=/opt/vendor/habitat-web
readonly habitat_web_url=https://github.com/Ram81/habitat-imitation-baselines.git
readonly habitat_sim_url=https://github.com/Ram81/habitat-sim.git

python="${prefix}/bin/python"
web="${source_root}/habitat-web"
sim="${source_root}/habitat-sim"


[[ -x "${python}" && -f "${prefix}/conda-meta/history" ]] || {
  echo "Missing locked Habitat-Web prefix: ${prefix}" >&2
  exit 2
}
[[ ! -e "${source_root}" ]] || { echo "Refusing to overwrite ${source_root}" >&2; exit 2; }
mkdir -p "${source_root}"

# Habitat-Web bdb883e README specifies this baseline and Habitat-Sim
# fork; both checkouts are fixed to their validated immutable revisions.
git clone "${habitat_web_url}" "${web}"
git -C "${web}" checkout --detach "${habitat_web_commit}"
git clone --recursive "${habitat_sim_url}" "${sim}"
git -C "${sim}" checkout --detach "${habitat_web_sim_commit}"
git -C "${sim}" submodule sync --recursive
git -C "${sim}" submodule update --init --recursive

"${python}" -m pip install 'pip<22' 'setuptools<60' wheel
"${python}" -m pip install -r "${sim}/requirements.txt"
build_habitat_sim "$prefix" "$sim" --bullet
"${python}" -c \
  'import pathlib,site,sys; pathlib.Path(site.getsitepackages()[0], "habitat_web_sim.pth").write_text(str(pathlib.Path(sys.argv[1]).resolve()) + "\n")' \
  "${sim}"
(
  cd "${web}"
  # The locked Conda prefix already contains every runtime dependency; avoid
  # resolving contemporary packages for this Python 3.6 source release.
  PATH="${prefix}/bin:${PATH}" "${python}" -m pip install --no-deps -e .
)
