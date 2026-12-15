#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/simulators.sh"

readonly prefix=/opt/envs/pirlnav
readonly source_root=/opt/vendor/pirlnav
readonly constraints=$(dirname -- "${BASH_SOURCE[0]}")/locks/pirlnav-pip-constraints.txt
readonly pirlnav_url=https://github.com/Ram81/pirlnav.git
readonly habitat_sim_url=https://github.com/facebookresearch/habitat-sim.git
readonly habitat_lab_url=https://github.com/facebookresearch/habitat-lab.git

python="${prefix}/bin/python"
pip=("${python}" -m pip)
sim="${source_root}/habitat-sim"
lab="${source_root}/habitat-lab"


[[ -x "${python}" && -f "${prefix}/conda-meta/history" ]] || {
  echo "Missing locked PIRLNav prefix: ${prefix}" >&2
  exit 2
}
[[ -f "${constraints}" ]] || { echo "Missing constraints: ${constraints}" >&2; exit 2; }
[[ -f "${prefix}/include/crypt.h" ]] || { echo "Missing ${prefix}/include/crypt.h" >&2; exit 2; }
[[ ! -e "${source_root}" ]] || { echo "Refusing to overwrite ${source_root}" >&2; exit 2; }

git clone "${pirlnav_url}" "${source_root}"
git -C "${source_root}" checkout --detach "${pirlnav_commit}"
# PIRLNav commit 8235b0e pins these gitlinks; HTTPS overrides avoid
# requiring build-time GitHub SSH credentials.
git -C "${source_root}" submodule sync --recursive
git -C "${source_root}" config submodule.habitat-sim.url "${habitat_sim_url}"
git -C "${source_root}" config submodule.habitat-lab.url "${habitat_lab_url}"
git -C "${source_root}" submodule update --init --recursive

# PIRLNav commit 8235b0e README specifies this CUDA 11.3 PyTorch stack
# and source installation order for the replay policy environment.
"${pip[@]}" install -c "${constraints}" 'pip<24' 'setuptools<60' wheel
"${pip[@]}" install -c "${constraints}" -r "${sim}/requirements.txt"
"${pip[@]}" install -c "${constraints}" \
  torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 \
  --extra-index-url https://download.pytorch.org/whl/cu113
# Habitat-Lab 0f454f6 has unbounded OpenCV/LMDB requirements; these
# exact releases reproduce the validated Python 3.7 prefix.
"${pip[@]}" install -c "${constraints}" \
  lmdb==1.4.1 msgpack==1.0.5 networkx==2.6.3 opencv-python==4.14.0.94
"${pip[@]}" install -r "${lab}/requirements.txt"
# Install simplejson before WebDataset. Its wheel works on Python 3.7,
# although the package metadata excludes that version.
"${pip[@]}" install -c "${constraints}" \
  --ignore-requires-python simplejson==4.1.1
while IFS= read -r -d '' requirements_file; do
  [[ ! -s "${requirements_file}" ]] || \
    "${pip[@]}" install -c "${constraints}" -r "${requirements_file}"
done < <(find "${lab}/habitat_baselines" -name requirements.txt -print0 | sort -z)

PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
  build_habitat_sim "$prefix" "$sim" --no-bullet

"${python}" -c \
  'import pathlib,site,sys; pathlib.Path(site.getsitepackages()[0], "pirlnav_habitat_sim.pth").write_text(str(pathlib.Path(sys.argv[1]).resolve()) + "\n")' \
  "${sim}/src_python"
(
  cd "${lab}"
  PATH="${prefix}/bin:${PATH}" "${python}" setup.py develop --all
)
"${pip[@]}" install -c "${constraints}" -e "${source_root}"
