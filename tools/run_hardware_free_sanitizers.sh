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

linked_spec_test=tests/test_spec_runtime_wiring_s11p28.cpp
linked_spec_deps=(
    engine/src/spec/controller.cpp
    engine/src/spec/draft_policy.cpp
    engine/src/spec/draft_source.cpp
    engine/src/spec/suffix_drafter.cpp
)
run_linked_spec=0
if [[ -f $linked_spec_test ]]; then
    run_linked_spec=1
    for dep in "${linked_spec_deps[@]}"; do
        if [[ ! -f $dep ]]; then
            run_linked_spec=0
            break
        fi
    done
fi

standalone_sources=()
for src in "${sources[@]}"; do
    if (( run_linked_spec )) && [[ $src == "$linked_spec_test" ]]; then
        continue
    fi
    standalone_sources+=("$src")
done

printf '%s\0' "${standalone_sources[@]}" | xargs -0 -n 1 -P "$jobs" bash -ec '
    src=$2
    bin="$1/$(basename -- "${src%.cpp}")"
    printf "=== Compiling %s ===\n" "$src"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror \
        -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer \
        -I. -Iengine/include -Iengine/src/mix -Iengine/src/core \
        -Iengine/src/kernels/hip -Iengine/src/glimmer/hip -Iengine/src/glimmer \
        -Iengine/src/prefill -Iengine/src/q4lite -Iengine/src/spec "$src" -o "$bin"
' bash "$out"
for src in "${standalone_sources[@]}"; do
    printf '=== Running %s ===\n' "$src"
    "$out/$(basename -- "${src%.cpp}")"
done

if (( run_linked_spec )); then
    bin="$out/$(basename -- "${linked_spec_test%.cpp}")"
    printf '=== Compiling (linked) %s ===\n' "$linked_spec_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror \
        -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer \
        -I. -Iengine/include -Iengine/src -Iengine/src/mix -Iengine/src/core \
        -Iengine/src/kernels/hip -Iengine/src/glimmer/hip -Iengine/src/glimmer \
        -Iengine/src/prefill -Iengine/src/q4lite -Iengine/src/spec -Iengine/src/kernels/cpu \
        "$linked_spec_test" "${linked_spec_deps[@]}" -o "$bin"
    printf '=== Running (linked) %s ===\n' "$linked_spec_test"
    "$bin"
fi

