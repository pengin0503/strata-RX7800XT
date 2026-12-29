#!/usr/bin/env bash
# Run the complete tests/test_*.cpp sanitizer suite. Parallelize only the
# independent compiler invocations; tests still run in source order.
# Use the engine's C++20 standard for fixtures that include production headers.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

jobs=${1-2}
if [[ ! $jobs =~ ^[1-8]$ || $# -gt 2 ]]; then
    echo "Usage: $0 [compile-jobs: 1..8] [new-output-directory]" >&2
    exit 2
fi
shopt -s nullglob
sources=(tests/test_*.cpp)
if (( ${#sources[@]} == 0 )); then
    echo "No tests/test_*.cpp sources found" >&2
    exit 1
fi
if (( $# == 2 )); then
    mkdir -- "$2"
    out=$(cd -- "$2" && pwd)
else
    out=$(mktemp -d)
    trap 'rm -rf -- "$out"' EXIT
fi

# A fixture that exercises out-of-line code must link the implementation;
# no fallback to a standalone build when a required dependency is missing.
printf '%s\0' "${sources[@]}" | xargs -0 -n 1 -P "$jobs" bash -ec '
    src=$2
    bin="$1/$(basename -- "${src%.cpp}")"
    deps=()
    extra=()
    case "$src" in
        tests/test_spec_runtime_wiring_s11p28.cpp)
            deps=(engine/src/spec/controller.cpp engine/src/spec/draft_policy.cpp
                  engine/src/spec/draft_source.cpp engine/src/spec/suffix_drafter.cpp)
            extra=(-Iengine/src/kernels/cpu) ;;
        tests/test_direct_file_rw_s11p31.cpp)
            deps=(engine/src/platform/direct_file_rw_posix.cpp)
            extra=(-pthread) ;;
        tests/test_kv_disk_backing_parity_s11p31.cpp|tests/test_kv_disk_quality_s11p32.cpp|tests/test_kv_disk_verifier_abort_s11p31.cpp)
            deps=(engine/src/core/kv_disk_backing.cpp engine/src/platform/direct_file_rw_posix.cpp)
            extra=(-pthread) ;;
        tests/test_speed_quality_s11p36.cpp)
            deps=(engine/src/glimmer/glimmer_cpu_backend.cpp) ;;
        tests/test_speed_quality_s11p37.cpp|tests/test_speed_quality_s11p38.cpp)
            deps=(engine/src/glimmer/glimmer_cpu_backend.cpp) ;;
        tests/test_plamo3_rx7800xt.cpp)
            extra=(-Iengine/src/plamo3) ;;
    esac
    for dep in "${deps[@]}"; do
        if [[ ! -f $dep ]]; then
            echo "Missing required implementation for $src: $dep" >&2
            exit 1
        fi
    done
    printf "=== Compiling %s ===\n" "$src"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror \
        -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer \
        -I. -Iengine/include -Iengine/src -Iengine/src/mix -Iengine/src/core \
        -Iengine/src/kernels/hip -Iengine/src/glimmer/hip -Iengine/src/glimmer \
        -Iengine/src/prefill -Iengine/src/q4lite -Iengine/src/spec "${extra[@]}" \
        "$src" "${deps[@]}" -o "$bin"
' bash "$out"
for src in "${sources[@]}"; do
    printf '=== Running %s ===\n' "$src"
    "$out/$(basename -- "${src%.cpp}")"
done
