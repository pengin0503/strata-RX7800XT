#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
# bash engine/src/kfd_native/nano_expert_build.sh /tmp/nano [amd|cuda|both]
# CLANG=clang-19 LLD=ld.lld-19 NVCC=/usr/local/cuda/bin/nvcc are optional.
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
out=${1:?output directory required}
target=${2:-both}
case "$target" in amd|cuda|both) ;; *) echo 'expected amd, cuda or both' >&2; exit 2 ;; esac
mkdir -p "$out"
if [[ $target != cuda ]]; then
    "${CLANG:-clang++}" -x c++ -std=c++20 -O3 -ffreestanding -fno-exceptions -fno-rtti \
        --target=amdgcn-amd-amdhsa -mcpu=gfx1101 -mcode-object-version=5 -nogpulib -fvisibility=default \
        -I"$dir/../../include" -c "$dir/nano_expert.cu" -o "$out/nano_expert.o"
    "${LLD:-ld.lld}" -shared --no-undefined "$out/nano_expert.o" -o "$out/nano_expert.hsaco"
fi
if [[ $target != amd ]]; then
    "${NVCC:-nvcc}" -std=c++20 -O3 -arch=sm_86 --cubin -I"$dir/../../include" \
        "$dir/nano_expert.cu" -o "$out/nano_expert.cubin"
fi
