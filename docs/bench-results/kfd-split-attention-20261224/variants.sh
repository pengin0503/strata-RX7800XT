#!/bin/bash
# From repo root. Build isolated tree16 replay binaries alongside the current build.
set -euo pipefail
dest=${1:?Specify a fresh output directory}
e=docs/bench-results/kfd-split-attention-20261224
mkdir "$dest"
for variant in ref final; do
    for mode in run probe; do
        dir="$dest/$variant-$mode"
        src="$dir/engine/src"
        mkdir -p "$src"/{kfd_native,glimmer/hip}
        cp engine/src/glimmer/hip/{glimmer_verify_w2_gfx1101.hpp,glimmer_dflash2_gfx1101.hip} "$src/glimmer/hip/"
        cp engine/src/kfd_native/{strata_glimmer_kfd.cpp,kfd_df2_speculative.hpp} "$src/kfd_native/"
        if [[ $variant == ref ]]; then patch -d "$dir" -p1 < "$e/ref.patch"; fi
        cp "$src/kfd_native/strata_glimmer_kfd.cpp" "$dir/runner.cpp"
        cp "$src/glimmer/hip/glimmer_dflash2_gfx1101.hip" "$dir/df2.hip"
        if [[ $mode == probe ]]; then patch -d "$dir" -p0 < "$e/logits.patch"; fi
        cp build-kfd-native-hsaco/hsaco/*.hsaco "$dir/"
        inc=(-I"$src/kfd_native" -I"$src/glimmer" -I"$src/glimmer/hip" -Iengine/src/glimmer
             -Iengine/src/glimmer/hip -Iengine/src -Iengine/include -Iengine/src/kfd_native)
        g++ -O3 -DNDEBUG -std=c++23 "${inc[@]}" "$dir/runner.cpp" -o "$dir/runner"
        amdclang++ -x hip --cuda-device-only --no-gpu-bundle-output --offload-arch=gfx1101 \
            -mno-wavefrontsize64 -mcode-object-version=5 -fno-gpu-rdc -O3 -std=c++20 \
            -DSTRATA_ENABLE_HIP=1 -DSTRATA_WMMA_GFX11=1 -DSTRATA_NATIVE_KFD_ONLY=1 \
            -D__HIP_PLATFORM_AMD__=1 "${inc[@]}" -o "$dir/glimmer_dflash2_gfx1101.gfx1101.hsaco" "$dir/df2.hip"
    done
done
