#!/usr/bin/env bash
# Run only against the synthetic files created by build-shape.py.
set -euo pipefail
cd "${1:?Usage: bash bench.sh WORKDIR}"
fixture=native_dense_swift_synthetic_shapes
# Header reuse is disabled for files modified within the last two seconds.
sleep 3
for version in base current; do
    for split in 0 1; do
        out="$version-$split"
        echo "=== $out ==="
        if ! env -i STRATA_GGUF_HEADER_CACHE=1 STRATA_HC_Q8=0 \
            "./run-$version" "$fixture" "$split" "$out.prices" 2>"$out.stderr" | tee "$out.log"; then
            cat "$out.stderr" >&2
            exit 1
        fi
        cmp base-0.prices "$out.prices"
    done
done
echo '8594c0af0878bc9cf6cd3ff546a4ffd70a1858374f74cc9140af0ff75aef54f6  base-0.prices' | sha256sum -c -
echo 'All four 820-entry price arrays match.'
