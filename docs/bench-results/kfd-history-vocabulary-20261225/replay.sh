#!/bin/bash
# Run from the repository root. All builds, probes and new results go to W.
set -euo pipefail
unset STRATA_DRIVE_TEMP GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION
export STRATA_HIP_SAFE_CAP_MIB=15872 STRATA_HC_Q8=0 STRATA_KV_FP8=0
e=$(dirname "$0")
W=$(mktemp -d)
echo "Replay directory $W"
T=/home/pengin0503/muse-glimmer-1.5/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf
D=/home/pengin0503/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
guard=50a05dcbc0bbadec4fb8acde223a2f5dc38ef81e
new=a3dc36e5ee442664d4084ce7aecb8e100cecc1b2
mask=engine/src/glimmer/hip/glimmer_rdna3_dpp_vopd_asm_gfx1101.hpp

build_snapshot() {
    local name=$1 ref=$2
    local src="$W/$name-src" build="$W/$name-build" snap="$W/$name"
    mkdir -p "$src" "$snap"
    git archive "$ref" engine | tar -x -C "$src"
    # Match the integrated build and chat template without changing the
    # original d354bb1b4 gate or importing draft or attention changes.
    if [[ "$name" == remote ]]; then
        git show "$new:$mask" > "$src/$mask"
        git diff 878e876b614cba521b03888ea2652a553c104084 "$guard" -- engine/src/kfd_native |
            git -C "$src" apply -
    fi
    cmake -G Ninja -S "$src/engine/src/kfd_native" -B "$build" \
        -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_OFFLINE_HSACO=ON
    ninja -C "$build" -j 5 strata-glimmer-kfd glimmer_hsaco_offline \
        test_kfd_wave_abcd_ports test_kfd_native_cxx23
    "$build/test_kfd_wave_abcd_ports"
    "$build/test_kfd_native_cxx23"
    cp "$build/strata-glimmer-kfd" "$snap/runner"
    cp "$build/hsaco/"*.hsaco "$snap/"
    bash "$e/probe.sh" "$src" "$snap" "$W/$name-probe"
}

unified() {
    local snap="$W/$1" report="$2"
    shift 2
    python3 tools/kfd_unified_bench.py --model "$T" --draft-model "$D" \
        --variant prefill64 --include-wrap --dflash2 tree --binary "$snap/runner" \
        --hsaco-dir "$snap" --output "$W/$report.json" "$@"
}

build_snapshot base d354bb1b408eb165a4d57249a5561425da82f156
build_snapshot remote 72cd6bfdf626e8a342b29065420d03b85d1e35d0
build_snapshot merged "$new"
bash "$e/probe.sh" "$W/merged-src" "$W/merged" "$W/root-probe" root
g++ -O2 -std=c++23 -I"$W/merged-src/engine/src/kfd_native" "$e/history_oracle.cpp" -o "$W/oracle"
"$W/oracle"
unified remote remote
unified merged merged --baseline-json "$W/remote.json"
timing=(python3 "$e/compare.py" "$W/remote" "$W/merged")
held=(notice quote patch map schedule stock)
"${timing[@]}" "$W/merged-held.json" "${held[@]}"
"${timing[@]}" "$W/merged-reverse.json" "${held[@]}" --reverse
"${timing[@]}" "$W/merged-practical.json" edit copy ja code logic math transcript waybill
unified merged merged-repeat --baseline-json "$W/remote.json"
unified remote remote-repeat --baseline-json "$W/remote.json"
python3 "$e/smoke.py" "$W/remote" "$W/merged" "$W/smoke.json"
python3 "$e/audit.py" "$W/base-probe" "$W/remote-probe" "$W/root-probe" "$W/merged-probe" \
    "$W/order-kl.json" quote transcript waybill c0 edit ja c2 r3 patch schedule stock
python3 "$e/verify_tiles.py" "$W/merged-src" "$W/merged" "$W/tiles.json"
python3 "$e/report.py" "$W"
