#!/usr/bin/env bash
# Run from the checkout root. REF is built with combine_tail disabled.
set -euo pipefail
: "${REF:?Set REF to the comparison binary}"
: "${STRATA_HIP_SAFE_CAP_MIB:?Set the measured board cap in MiB}"
unset STRATA_DRIVE_TEMP
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
echo "Writing results to $out"
assets="${STRATA_GLIMMER_MODEL_DIR:-$HOME/muse-glimmer-1.5}"
model="$assets/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf"
draft="$assets/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
hsaco=build-kfd-native-hsaco/hsaco
live=build-kfd-native/strata-glimmer-kfd

python3 - "$here" "$out" <<'PY'
from pathlib import Path
import json, runpy, sys
here, out = map(Path, sys.argv[1:])
(out / 'prompt').write_text(runpy.run_path('tools/kfd_unified_bench.py')['WRAP_PROMPT'])
with (out / 'inputs.jsonl').open('w') as f:
    f.write((here / 'practical.jsonl').read_text())
    for n in [33,63,64,65,94,127,128,129,191,255,256,257,320,365,511,512,513,575,639,877,1023,1535,1921,2047,2049,2086]:
        print(json.dumps(dict(id=f'p{n}',prompt=' idle'*(n-1),max_tokens=5,chat=False)),file=f)
PY
for ctx in 262144 32768; do
    report="$out/benchlive$ctx.json"
    common=(--hsaco-dir "$hsaco" --model "$model" --gpu2 cuda --ctx "$ctx" --dflash2 tree)
    python3 tools/kfd_unified_bench.py --binary "$live" "${common[@]}" --draft-model "$draft" \
        --include-wrap --card auto --max-vram-mib "$STRATA_HIP_SAFE_CAP_MIB" --output "$report"
    k=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["gpu2_plans"]["batch"].split()[1].split("/")[0]))' "$report")
    common+=(--ffn-split-nv "$k" --dflash2-model "$draft" --df2-shortlist 49152)
    for v in ref live; do
        binary=$live
        if [[ $v == ref ]]; then binary=$REF; fi
        "$binary" "${common[@]}" --batch-jsonl "$out/inputs.jsonl" \
            --batch-out "$out/tasks$v$ctx.answers" > "$out/tasks$v$ctx.out"
        "$binary" "${common[@]}" --prompt-file "$out/prompt" --max-tokens 33 --bench-verify16 \
            --dump-logits "$out/verify$v$ctx.f32" > "$out/verify$v$ctx.out"
    done
done
(cd "$out" && python3 "$here/compare.py" 262144 32768)
