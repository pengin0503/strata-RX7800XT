#!/usr/bin/env bash
# Host code only. No GPU compiler, ROCm runtime library, or install step.
set -euo pipefail
work=${1:?Usage: bash compile-hip.sh WORKDIR}
here=$(cd "$(dirname "$0")" && pwd)
sdk="$work/sdk/opt/rocm-7.1.0/include"
test -f "$sdk/hip/hip_runtime.h" && test -f "$sdk/hsa/hsa.h" || {
    echo 'Extract hip-dev and hsa-rocr-dev into WORKDIR/sdk first.' >&2
    exit 1
}

base=3ec95f657dec25409aea7805a0c7048e5a41f5b7
git show "$base:engine/src/core/native_dense.cpp" > "$work/base.cpp"
cmake -S engine -B "$work/cpu" -DSTRATA_BUILD_TESTS=ON -DSTRATA_GEOMETRY=q4_lite \
      -DSTRATA_ENABLE_KV_FP8=OFF -DSTRATA_NATIVE_EXPERTS=OFF -DCMAKE_BUILD_TYPE=Release

flags=(
    -std=c++20 -O2 -g0 -Wno-unused-result -D__HIP_PLATFORM_AMD__=1
    -DSTRATA_USE_HIP=1 -DSTRATA_HAVE_QWEN35=1 -DSTRATA_KV_FP8=0
    -DSTRATA_HIP_ARCHS='"gfx1101"' -DSTRATA_WMMA_GFX11=1 -DSTRATA_VERSION='"0.1.72"'
    -I"$work/cpu/strata_geometry" -Iengine/include/strata/hip_compat -Iengine/include -I.
    -isystem "$sdk" -include engine/include/strata/hip_compat/cuda_runtime.h
)
g++ "${flags[@]}" -c engine/src/core/weights.cpp -o "$work/weights.o"
g++ "${flags[@]}" -c engine/src/core/native_dense.cpp -o "$work/current.o"
g++ "${flags[@]}" -c "$work/base.cpp" -o "$work/base.o"
g++ "${flags[@]}" -c "$here/replay.cpp" -o "$work/replay.o"
for version in base current; do
    g++ "$work/replay.o" "$work/$version.o" "$work/weights.o" \
        -Wl,--gc-sections -Wl,--wrap=open,--wrap=close,--wrap=mmap,--wrap=munmap \
        -o "$work/run-$version"
done
