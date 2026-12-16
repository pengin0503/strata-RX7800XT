#!/usr/bin/env bash
# From repository root, clean env, Linux display, MemorySwapMax=0.
# Run all arms serially. First-row dumps are diagnostic, not benchmark timings.
set -euo pipefail
source tools/swift_quality_t1.env
case ${SUITE:-early} in early|all|transfer|effort) ;; *) echo 'Use SUITE=early, all, transfer or effort' >&2; exit 2 ;; esac
if (( $(awk 'NR>1 {s+=$4} END {print s+0}' /proc/swaps) )); then
    echo 'Swap already in use' >&2
    exit 1
fi
s=$HOME/models/heretic-iq3xxs
d=$(mktemp -d /dev/shm/swift-window.XXXXXXXX)
echo "Results in $d"
side=build-linux-gfx1101-q4lite/native-lora
adapter=()
case ${TARGET:-base} in
    base) ;;
    fix) adapter=(--native-dense-gguf "$side/japanese-fix.gguf" --native-head-gguf "$side/japanese-fix.gguf") ;;
    stem) adapter=(--native-dense-gguf "$side/stem-rft-v4.gguf") ;;
    *) echo 'Use TARGET=base, fix or stem' >&2; exit 2 ;;
esac
echo "${TARGET:-base}" > "$d/target"
context=32768
if [[ ${SUITE:-early} == transfer ]]; then
    context=33792
    PYTHONPATH=terminal/tools python3 tools/swift_transfer.py > "$d/in"
    set -- p mwide
elif [[ ${SUITE:-early} == effort ]]; then
    PYTHONPATH=terminal/tools python3 tools/swift_effort_ab.py > "$d/in"
    PAIR_QKV=1
    set -- mwide
else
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
fi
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
    args=("${adapter[@]}" --spec "$width" --mtp-max-t "$draft")
    if ((draft > 1)); then
        args+=(--mtp "$s/mtp-heretic" --mtp-draft-vocab "$s/draft_vocab_ja_code_95k.bin")
    fi
    if [[ ${SUITE:-early} == transfer ]]; then
        export STRATA_MTP_DIRECT_ROWS=1 STRATA_MTP_ROUND_CHAIN=1 STRATA_MTP_CATCHUP_ALL=0
        export STRATA_MTP_FUSE_QKV=1
        a="${a:0:1}${TARGET:-base}"
        export STRATA_LOGITS_DUMP="$d/$a"
        unset STRATA_DUMP_FIRST_LOGITS
    elif [[ -n ${PAIR_QKV:-} ]]; then
        [[ $a == mwide && $PAIR_QKV =~ ^[01]$ ]] || exit 2
        export STRATA_MTP_DIRECT_ROWS=1 STRATA_MTP_ROUND_CHAIN=1 STRATA_MTP_CATCHUP_ALL=0
        export STRATA_MTP_FUSE_QKV=$PAIR_QKV
        echo "$PAIR_QKV" > "$d/pair"
        unset STRATA_DUMP_FIRST_LOGITS STRATA_LOGITS_DUMP
    else
        export STRATA_DUMP_FIRST_LOGITS="$d/$a"
    fi
    build-linux-gfx1101-q4lite/strata --pack "$s/pack-heretic-iq3xxs" --native "$s/heretic-iq3xxs-trunk40.gguf" \
      --ple-gguf "$HOME/models/qwen4-mix-s/Qwen4-35B-A3B-PLE-Q8_0.gguf" --ple-io direct \
      --expert-profile "$s/expert-profile-swift-heretic.bin" --expert-cache 6500 --expert-cache-per-layer \
      --resident-experts --kv int8 "${args[@]}" --suffix-draft 0 --pcie-frac 1 --lookup-max-t 0 \
      --adapt-every 0 --adapt-swaps 0 --prefill 16384 --max-context "$context" --greedy \
      --prompt-cache 0 --conversation-cache-mib 0 --conversation-cache-slots 0 --conversation-spill-mib 0 --serve \
      < "$d/in" > "$d/$a.out" 2> "$d/$a.err" || { tail "$d/$a.err"; exit 1; }
    [[ $(swap_counts) == "$before" ]] || { echo "Swap counters changed" >&2; exit 1; }
    if [[ ${SUITE:-early} == transfer ]]; then
        continue
    fi
    if [[ -f $d/pair ]]; then
        grep -F "strata mtp: fixed pair QKV mode=$PAIR_QKV " "$d/$a.err" ||
            { echo 'No completed paired QKV path' >&2; exit 1; }
    fi
    if [[ ${SUITE:-early} == effort ]]; then
        PYTHONPATH=terminal/tools python3 tools/swift_effort_ab.py "$d"
    else
        python3 tools/swift_window_report.py "$d" "$a"
    fi
done
if [[ ${SUITE:-early} == transfer ]]; then
    PYTHONPATH=terminal/tools python3 tools/swift_transfer.py "$d" "${TARGET:-base}"
fi
