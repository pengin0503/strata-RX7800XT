# Compact HC Up for native Swift MTP (gfx1101; experimental, default OFF)

Session 5's **dual mirror** kept both canonical projections plus two 170 MiB slabs.
The [board ledger](../RX7800XT_MEASURED_LEDGER.md) records GTT pressure and a
regression from 194.44/168.65 to 175.05/151.52 tok/s (Code/JA). This is **not**
a repeat of that layout. `STRATA_HC_MTP_COMPACT_Q8=1` keeps canonical BF16
**Down** and replaces only the 80 **Up** matrices with one verified 170 MiB
planar slab. No draft-network weights or output-head weights change.

| Target HC Down + Up payload | Persistent | Including optional prefill view |
|---|---:|---:|
| Stock BF16 | 640 MiB | 640 MiB |
| Session 5 exact dual mirror | 980 MiB | 980 MiB |
| MTP compact Up | 490 MiB | 494 MiB |

At one access per matrix the model removes 150 MiB of logical Up reads per
complete 40-layer verifier pass, **not per committed token**, and 150 MiB of
persistent payload vs stock (490 MiB vs the dual mirror). The scoped 4 MiB
prefill view costs a full 320 MiB of BF16 writes per complete chunk in
chunk-major mode, plus slab reads. Charge this to prefill. Neither the model
nor a successful load proves lower card use, less GTT traffic, or higher speed.

## Boundaries and fallback

- Linux HIP, gfx1101, Swift q4_lite, native one-shot MTP (implicit or
  `--draft mtp`), no batch, split, server, secondary GPU, DFlash2, oracle,
  alternate HC storage, persistent HC or wide lookup. No forced width cycle
  or speculative cost override. The admission check covers the **expanded**
  width: `--spec 3 --suffix-draft 3` can use 5 rows. It does not clamp widths.
- Before ordinary upload use the [T1 compact transaction](SWIFT_COMPACT_HC_UP_2026_12_16.md)
  to prove every Q8_0 scale/code against the pack's raw BF16. Failure keeps
  stock storage. The old T1 switch remains separate. Non-compact mirrors
  retain their canonical fallback; compact Up is never passed to legacy Q8.
- **T=2..4** may run BF16 Down + exact planar Up in a single persistent
  dispatch with `STRATA_GR_BF16_FUSED=1`. Admit only a queried, LDS-limited
  grid rounded to eight blocks (at most 72, six WGPs reserved). If unavailable,
  use split Down + exact Up, **not** a null BF16 pointer. Barrier timeout
  after launch is fatal, not a valid result. **T=1 and T=5..8** use the
  separate exact reader. Folded reads can use exact Up at T=1..3.
  A changed/unsupported reader after admission fails before recording.
- New HIP tests exercise canonical, mirror fallback and actual null-canonical
  packets at every width, with graph replay, injections, Q8_1 bytes, both
  vec4 modes and separate fused/split runs. In a q4_lite build configured
  with `STRATA_BUILD_TESTS=ON`, run
  `ctest --test-dir "$build" -R '^hc_mtp_compact_fused_' --output-on-failure`.
  All four must **run and pass** on the target. A skip is not a pass.

## Native one-shot A/B recipe (not a registered long-runner arm)

Pin the binary, trunk, raw16 pack, PLE, expert profile, native Q4_K/Q4_K
`mtp-heretic`, 95,324-ID vocabulary and prompts by hash. Start from the same
Session 5 environment (including prefill flags and power state) for A and B.
Use a fresh, swap-free system and collect actual card/GTT, per-layer expert
placement and unintended SSD traffic independently. Use the same profile
and cache budget on both sides; a different realized placement invalidates
the comparison. The following Bash function takes **one** matched case
per invocation. Set all path variables, `cache_budget` and `prefill` to
the matched values before calling it. Logs contain prompt and output IDs.

```bash
hc_pair() (
  set -euo pipefail
  local ids=$1 count=$2 cap=$3 mode i=0 d
  d=$(mktemp -d /dev/shm/hc-pair.XXXXXXXX)
  echo "results: $d"
  unset STRATA_SPEC_T_CYCLE STRATA_SPEC_COST STRATA_SPEC_TRACE
  export STRATA_HIP_SAFE_CAP_MIB=15360 STRATA_HIP_GRAPH=1 STRATA_GR_RDNA=1
  export STRATA_GR_BF16_FUSED=1 STRATA_RDNA_GR_DOWN_RW=2 STRATA_HC_PERSIST=0
  export STRATA_HC_Q8=0 STRATA_HC_REQ8=0 STRATA_HC_EXACT_FP16=0 STRATA_KV_FP8=0
  export STRATA_HC_EXACT_Q8=0 STRATA_HC_EXACT_Q8_FUSED=0 STRATA_HC_DOWN_EXACT_LOAD=0
  export STRATA_HC_EXACT_Q8_COMPACT=0 STRATA_PF_HC_UPMIX_Q8=0
  export STRATA_RDNA_GR_UP_PAIR=0 STRATA_RDNA_GR_DOWN_PAIR=0
  export STRATA_RDNA_GR_STREAM=0 STRATA_RDNA_GR_FINE_UP=0
  export STRATA_RDNA_GR_FOLD_ONCE=0 STRATA_RDNA_GR_FOLD_MULTI=0
  export STRATA_DECODE_WALL_RECEIPT=1
  for mode in 0 1 1 0 0 1 1 0; do
    i=$((i+1))
    STRATA_HC_MTP_COMPACT_Q8=$mode "$binary" --pack "$pack" --native "$trunk" \
      --ple-gguf "$ple" --ple-io direct --expert-profile "$profile" \
      --expert-cache "$cache_budget" --expert-cache-per-layer --resident-experts \
      --kv int8 --mtp "$mtp" --mtp-draft-vocab "$vocab" --draft mtp \
      --spec 3 --suffix-draft 3 --lookup-max-t 0 --no-spec-split \
      --prefill "$prefill" --max-context "$cap" --tokens-file "$ids" \
      --greedy --max-new "$count" >"$d/$i.out" 2>"$d/$i.err"
    grep -E "^native decode wall: committed=$count rounds=[1-9][0-9]* wall_us=[1-9][0-9]* " "$d/$i.out"
    awk -v n="$count" '/^output  :/ { if (NF != n+2) exit 1; seen++; print }
                       END { if (seen != 1) exit 1 }' "$d/$i.out" >"$d/$i.ids"
    cmp "$d/1.ids" "$d/$i.ids"
    if (( mode )); then
      grep -Fx 'strata HC Up compact Q8: prepared 80 matrices, omitted 335544320 canonical bytes, resident 178257920 bytes, prefill view 4194304 bytes' "$d/$i.err"
      grep -Fx 'strata HC Up compact Q8: prefill BF16 restore' "$d/$i.err"
      grep -E '^strata HC MTP compact Q8: completed gfx1101 T=[2-5]$' "$d/$i.err"
    elif grep -Eq '^strata HC (Up compact|MTP compact) Q8:' "$d/$i.err"; then
      exit 1
    fi
  done
)
hc_pair "$code_ids" 256 32768
hc_pair "$ja_ids" 256 32768
hc_pair "$long_32768_ids" 2048 40964
hc_pair "$long_32768_ids" 8192 40964
```

The completion receipt proves a compact multi-row verifier replay. It
does **not** distinguish fused from split: the separate `recorded fused`
notice and dispatch variant 54 are capture evidence only. Confirm actual
kernel execution on a separate profiler run before attributing fusion.
Reject any fallback, GTT paging, shortened output, mismatched prompt IDs,
changed placement or different proposal/acceptance trajectory. Check the
same committed IDs, exact verifier logits including rejected rows, KLD,
Needle 3/3 and task quality separately. Record fresh prefill, TTFT, decode
wall, total wall and late 1K bins separately. No tail-speed inference from
whole-generation time. Long context may need a different paired budget;
if both sides cannot fit it safely, mark the case unmeasured. No automatic
promotion; this is not a physical performance or stability result.
