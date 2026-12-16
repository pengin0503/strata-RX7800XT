#!/usr/bin/env bash
# From repository root, clean env, Linux display, MemorySwapMax=0.
# Run all arms serially. First-row dumps are diagnostic, not benchmark timings.
set -euo pipefail
source tools/swift_quality_t1.env
case ${SUITE:-early} in early|all) ;; *) echo 'Use SUITE=early or all' >&2; exit 2 ;; esac
if (( $(awk 'NR>1 {s+=$4} END {print s+0}' /proc/swaps) )); then
    echo 'Swap already in use' >&2
    exit 1
fi
s=$HOME/models/heretic-iq3xxs
d=$(mktemp -d /dev/shm/swift-window.XXXXXXXX)
echo "Results in $d"
python3 - "${SUITE:-early}" <<'PY' > "$d/in"
import json, sys
x = json.load(open('docs/bench-results/native-lora-replay-20261216.json'))['reconstructed_inputs']
keys = ['ja_03_business_email', 'trace2', 'reason_01_mod_exp']
if sys.argv[1] == 'all':
    keys.extend(k for k in x if k not in keys)
for key in keys:
    print('GEN 384 temperature=0', ','.join(map(str, x[key])))
print('QUIT')
PY
swap_counts() { grep '^pswp' /proc/vmstat; }
before=$(swap_counts)
echo "$before"
if (($# == 0)); then set -- p m m2 p2 mwide narrow; fi
for a in "$@"; do
    echo "Starting $a"
    case "$a" in
        p|p2) width=5; draft=1 ;;
        m|m2) width=3; draft=3 ;;
        mwide) width=5; draft=3 ;;
        narrow) width=3; draft=1 ;;
        *) echo "Unknown arm $a" >&2; exit 2 ;;
    esac
    args=(--spec "$width" --mtp-max-t "$draft")
    if ((draft > 1)); then
        args+=(--mtp "$s/mtp-heretic" --mtp-draft-vocab "$s/draft_vocab_ja_code_95k.bin")
    fi
    export STRATA_DUMP_FIRST_LOGITS="$d/$a"
    build-linux-gfx1101-q4lite/strata --pack "$s/pack-heretic-iq3xxs" --native "$s/heretic-iq3xxs-trunk40.gguf" \
      --ple-gguf "$HOME/models/qwen4-mix-s/Qwen4-35B-A3B-PLE-Q8_0.gguf" --ple-io direct \
      --expert-profile "$s/expert-profile-swift-heretic.bin" --expert-cache 6500 --expert-cache-per-layer \
      --resident-experts --kv int8 "${args[@]}" --suffix-draft 0 --pcie-frac 1 --lookup-max-t 0 \
      --adapt-every 0 --adapt-swaps 0 --prefill 16384 --max-context 32768 --greedy \
      --prompt-cache 0 --conversation-cache-mib 0 --conversation-cache-slots 0 --conversation-spill-mib 0 --serve \
      < "$d/in" > "$d/$a.out" 2> "$d/$a.err" || { tail "$d/$a.err"; exit 1; }
    [[ $(swap_counts) == "$before" ]] || { echo "Swap counters changed" >&2; exit 1; }
    python3 tools/swift_window_report.py "$d" "$a"
done
