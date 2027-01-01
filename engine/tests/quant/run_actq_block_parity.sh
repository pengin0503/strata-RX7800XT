#!/usr/bin/env bash
# Small production-TU check for the CPU activation rows, independent of a GPU build.
set -euo pipefail
root=$(cd "$(dirname "$0")"/../.. && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cxx=${CXX:-c++}
flags=(-std=c++20 -O2 -I"$root/include" -ffunction-sections -fdata-sections)
compile() { local name=$1; shift; "$cxx" "${flags[@]}" "$@" -c "$root/src/kernels/cpu/$name.cpp" -o "$tmp/$name.o"; }
linkrun() {
    local out=$1; shift
    "$cxx" "${flags[@]}" "$root/tests/quant/actq_block_parity.cpp" "$@" -Wl,--gc-sections -o "$tmp/$out"
    STRATA_Q2_BITPLANE=0 "$tmp/$out"
}
compile expert_layout
compile portable
linkrun portable "$tmp/portable.o" "$tmp/expert_layout.o"
# The canonical expert TU unconditionally emits these instructions. Do not
# equate compiler support with permission to execute it on an older host.
flags_cpu=$(grep -m1 '^flags' /proc/cpuinfo || :)
for feature in avx512f avx512bw avx512vl avx512dq avx512vnni avx512vbmi f16c fma; do
    [[ " $flags_cpu " == *" $feature "* || ("$feature" == avx512vnni && " $flags_cpu " == *" avx512_vnni "*) ]] ||
        { echo "native AVX-512 fixture skipped ($feature unavailable)"; exit 0; }
done
compile expert -march=native
compile q2_avx1 -msse4.2 -mavx -mno-avx2 -mno-fma -mno-f16c
compile q2_avx2 -mavx2 -mf16c -mfma
linkrun native -DSTRATA_ACTQ_NATIVE_FIXTURE "$tmp"/{expert,expert_layout,q2_avx1,q2_avx2}.o
STRATA_Q2_BITPLANE=0 STRATA_FORCE_AVX2=1 "$tmp/native"
