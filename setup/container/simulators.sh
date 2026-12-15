#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


readonly pirlnav_commit=8235b0e3b589818441f6783fecd5c4fa8ad53f1b
readonly pirlnav_sim_commit=011191f65f37587f5a5452a93d840b5684593a00
readonly pirlnav_lab_commit=0f454f62e41050bc90ca468c62db35d7484923ff
readonly habitat_web_commit=bdb883e8d3f6894e49f32934469cd08c52ce56a7
readonly habitat_web_sim_commit=c10e0c3589b219c59fe12bc1e1e9739aefd71a43

build_habitat_sim() (
  local environment_prefix="$1" simulator_source="$2" bullet_flag="$3"
  local build_jobs="${TTTE2ENAV_BUILD_JOBS:-8}"
  cd "$simulator_source"
  export CC="$environment_prefix/bin/x86_64-conda-linux-gnu-cc"
  export CXX="$environment_prefix/bin/x86_64-conda-linux-gnu-c++"
  export CMAKE_PREFIX_PATH="$environment_prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
  export C_INCLUDE_PATH="$environment_prefix/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
  export CPLUS_INCLUDE_PATH="$environment_prefix/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
  export LD_LIBRARY_PATH="$environment_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export CMAKE_BUILD_PARALLEL_LEVEL="$build_jobs"
  PATH="$environment_prefix/bin:$PATH" bash build.sh --headless "$bullet_flag" --parallel "$build_jobs"
)

verify_revision() {
  local directory="$1" expected="$2" actual
  actual="$(git -C "$directory" rev-parse HEAD)"
  [[ "$actual" == "$expected" ]] || {
    echo "$directory revision mismatch: $actual != $expected" >&2
    return 2
  }
}

verify_simulators() {
  verify_revision /opt/vendor/pirlnav "$pirlnav_commit"
  verify_revision /opt/vendor/pirlnav/habitat-sim "$pirlnav_sim_commit"
  verify_revision /opt/vendor/pirlnav/habitat-lab "$pirlnav_lab_commit"
  verify_revision /opt/vendor/habitat-web/habitat-web "$habitat_web_commit"
  verify_revision /opt/vendor/habitat-web/habitat-sim "$habitat_web_sim_commit"
  /opt/envs/pirlnav/bin/python -c \
    'import sys, habitat, habitat_sim, pirlnav; assert sys.version_info[:2] == (3, 7); assert habitat.__version__ == habitat_sim.__version__ == "0.2.2"'
  /opt/envs/habitat-web/bin/python -c \
    'import sys, habitat_sim, PIL; assert sys.version_info[:2] == (3, 6); assert habitat_sim.__version__ == "0.1.6"'
}
