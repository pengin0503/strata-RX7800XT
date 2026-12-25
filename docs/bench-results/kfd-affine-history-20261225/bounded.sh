#!/bin/bash
# Same bounded repacking on both sides of the long A/B. BASE is an unmodified
# binary snapshot folder containing the archived 69a0389b1 HSACOs.
set -euo pipefail
dir=${1:?output directory}
base=${2:?baseline snapshot}
mkdir -p "$dir"
git archive 69a0389b1 engine/src/kfd_native | tar -x -C "$dir"
patch -d "$dir" -p1 < "$(dirname "$0")/bounded.patch"
cp "$base"/*.hsaco "$dir/"
g++ -O3 -DNDEBUG -std=c++23 -Iengine/src/glimmer -Iengine/src/glimmer/hip -Iengine/src -Iengine/include -Iengine/src/kfd_native \
  "$dir/engine/src/kfd_native/strata_glimmer_kfd.cpp" -o "$dir/runner"
