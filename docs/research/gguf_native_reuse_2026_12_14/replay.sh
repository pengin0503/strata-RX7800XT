#!/usr/bin/env bash
# Run from the repository root; this builds no device code and needs no ROCm runtime.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
hip_inc=${1:?Pass the HIP include directory, for example /opt/rocm/include}
test -f "$hip_inc/hip/hip_runtime.h"
base=f2459a12ae4355137b600bbd5c5cd802f7ef76ee
git cat-file -e "$base^{commit}"
r=$(mktemp -d "${TMPDIR:-/tmp}/gguf-replay.XXXXXXXX")
trap 'rm -rf -- "$r"' EXIT
for file in include/strata/artifact/gguf_reader.hpp include/strata/core/native_head.hpp \
            src/core/native_head.cpp src/core/native_dense.cpp; do
    mkdir -p "$r/baseline/$(dirname "$file")"
    git show "$base:engine/$file" > "$r/baseline/$file"
done
# Administrative options only: use the same q4_lite geometry include as the engine build.
cmake -S engine -B "$r/cpu" -DSTRATA_CHECKS_ONLY=HOST -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_KV_FP8=OFF
flags=(-std=c++20 -g0 -Wno-unused-result -D__HIP_PLATFORM_AMD__=1 -DSTRATA_USE_HIP=1
       -DSTRATA_HAVE_QWEN35=1 -DSTRATA_KV_FP8=0 -DSTRATA_HIP_ARCHS='"gfx1101"'
       -DSTRATA_WMMA_GFX11=1 -DSTRATA_VERSION='"0.1.72"'
       -I"$r/cpu/strata_geometry" -Iengine/include/strata/hip_compat -Iengine/include -I.
       -isystem "$hip_inc" -include engine/include/strata/hip_compat/cuda_runtime.h)
if [[ ${2:-} == --objects ]]; then
    for t in engine/src/core/{native_head,native_dense}.cpp engine/src/program/generate.cpp; do
        g++ "${flags[@]}" -O0 -c "$t" -o "$r/$(basename "$t").o"
    done
fi
flags+=(-O1 -ffunction-sections -fdata-sections -Wl,--gc-sections
        -Wl,--wrap=open,--wrap=close,--wrap=mmap,--wrap=munmap -Iengine/tests/core)
# The baseline TU lacks the OnDevice declaration. Supply only that header, not a behavior change.
g++ -include strata/core/on_device.hpp -I"$r/baseline/include" "${flags[@]}" "$src/probe.cpp" \
    "$r/baseline/src/core"/{native_head,native_dense}.cpp -o "$r/base"
g++ "${flags[@]}" -DGGUF_REUSE "$src/probe.cpp" engine/src/core/{native_head,native_dense}.cpp -o "$r/check"
"$r/base" "$r/dense" create
sleep 3  # header cache excludes the timestamp tick and the following two seconds
for bin in base check; do
    for mode in inline sidecar; do
        for cache in 1 0; do
            echo "$bin $mode cache=$cache"
            env -i STRATA_GGUF_HEADER_CACHE="$cache" "$r/$bin" "$r/dense" "$mode"
        done
    done
done
echo 'check sidecar host-resident output head'
env -i STRATA_HEAD_HOST=1 "$r/check" "$r/dense" sidecar
