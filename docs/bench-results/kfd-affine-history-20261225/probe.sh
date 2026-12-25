#!/bin/bash
# Build a full-logit teacher-forcing probe from the sources in the current checkout.
set -euo pipefail
dir=${1:?output directory}
mkdir -p "$dir"
cp build-kfd-native-hsaco/hsaco/*.hsaco "$dir/"
cp engine/src/kfd_native/strata_glimmer_kfd.cpp "$dir/runner.cpp"
cp engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip "$dir/df2.hip"
sed 's/64 \* lm_tiles_4/64 * ((V + 63) \/ 64)/;s/16 \* V, stderr);/16 * V, stderr); return 0;/' \
    docs/bench-results/kfd-split-attention-20261224/logits.patch | patch -d "$dir" -p0
sed -i 's/bool disable_head_screen = false;/bool disable_head_screen = true;/' "$dir/runner.cpp"
inc=(-Iengine/src/glimmer -Iengine/src/glimmer/hip -Iengine/src -Iengine/include -Iengine/src/kfd_native)
g++ -O3 -DNDEBUG -std=c++23 "${inc[@]}" "$dir/runner.cpp" -o "$dir/runner"
amdclang++ -x hip --cuda-device-only --no-gpu-bundle-output --offload-arch=gfx1101 \
    -mno-wavefrontsize64 -mcode-object-version=5 -fno-gpu-rdc -O3 -std=c++20 \
    -DSTRATA_ENABLE_HIP=1 -DSTRATA_WMMA_GFX11=1 -DSTRATA_NATIVE_KFD_ONLY=1 \
    -D__HIP_PLATFORM_AMD__=1 "${inc[@]}" -o "$dir/glimmer_dflash2_gfx1101.gfx1101.hsaco" "$dir/df2.hip"
