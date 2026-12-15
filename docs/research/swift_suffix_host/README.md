# Swift suffix lookup: host replay, not inference speed

Compare the current checkout with `97a0043d75398f511a0c43c2465d971b678e07d5`.
Only the suffix lookup and committed-history bookkeeping run; no weights, GPU,
real acceptance decisions, sampling or serving are involved.

From the repository root on Linux, choose an idle allowed CPU in place of 5.
Run with Bash, GCC and `taskset`:

```bash
set -euo pipefail
base=97a0043d75398f511a0c43c2465d971b678e07d5
b=$(mktemp -d)
mkdir -p "$b/old/strata/spec"
git show "$base:engine/include/strata/spec/suffix_drafter.hpp" > "$b/old/strata/spec/suffix_drafter.hpp"
git show "$base:engine/src/spec/suffix_drafter.cpp" > "$b/old/suffix_drafter.cpp"
c=(g++ -std=c++17 -O3 -march=native)
"${c[@]}" -I"$b/old" -Iengine/include -Dstrata=baseline -c "$b/old/suffix_drafter.cpp" -o "$b/ref.o"
"${c[@]}" -Iengine/include -I"$b" engine/src/spec/suffix_drafter.cpp \
   docs/research/swift_suffix_host/compare.cpp "$b/ref.o" -o "$b/compare"
env -i PATH="$PATH" "$b/compare" parity
taskset -c 5 "$b/compare"
```

The two implementations run in independent namespaces in the same process.
`parity` compares proposal lengths, IDs, match lengths, sources and committed
history on 865,920 calls. It exercises saturation, prompt continuation,
edits, rollback, pending drafts longer than the numeric window, resets,
consensus, numeric, periodic and shadow SAM modes. For memory/UB checks,
rebuild both objects with `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`
instead of `-O3 -march=native`. Do not time the instrumented executable.

The timing run reports ns/input ID for `set_prompt` and ns/output ID for
`propose(4)`, the host replay loop and individual committed appends.
Accept a prefix matching the fixture and commit one bonus ID, bounded by
the output length. Construction, reset, and one warm-up are excluded.
Each of 15 AB/BA alternating pairs averages 80 short or 10 long replays per
side. A and B medians are separate from the median and range of paired B/A.
Modes 0, 1, 2 are default, Auto-SAM and Shelf respectively. Optional
`numeric` adds digit-sparse and dense replays, including two correct pending
tokens before the suffix proposal. These runs do not enable numeric by default.

The `first` and `last` short samples use the checked-in 2,185-ID
`benchy-long.ids`. The long streams are synthetic: uniform random IDs, draws
with replacement from the fixture, its repeated copies, or a period of seven.
The tail runs start with 39,936 committed IDs and replay the last 1,024.
These are not real Swift JA/Code or reasoning outputs.

## Observations on the Dot cloud CPU

GCC 14.2, Xeon Platinum 8370C, CPU 5, optimized build vs the baseline above.
The 40,960 + 4,096 default index used 4,194,304 → 3,145,728 bytes per slot,
excluding token history. The stored 64-bit tag and newest four ends are
unchanged. The first probe no longer discards half the possible buckets.

| Default replay | Host ns/output ID A → B | Paired B/A median [range] |
|---|---:|---:|
| First 256 + 256 | 48.66 → 31.48 | 0.636 [0.308, 0.904] |
| Last 1,929 + 256 | 79.67 → 58.91 | 0.743 [0.550, 0.913] |
| Resampled 32K + 8K | 66.53 → 41.23 | 0.620 [0.406, 0.741] |
| Copy 32K + 8K | 25.58 → 18.98 | 0.723 [0.636, 2.475] |
| Resampled tail | 60.09 → 36.60 | 0.637 [0.431, 0.736] |
| Copy tail | 23.01 → 17.22 | 0.722 [0.637, 1.595] |

The alternate indexes are separate controls, not interchangeable baselines.
On the resampled tail Auto-SAM's paired median was 0.813; Shelf was 1.004
[0.706, 1.153], **not** a demonstrated gain. The replay is noisy and the
absolute savings are nanoseconds, compared to millisecond-scale inference
rounds. Use [the pinned binary comparison](../../SWIFT_LONG_AB.md) on the
target for short JA/Code and sustained 32K + 2K/8K, then check corpus KLD,
Needle 3/3, stability and spill independently. No RX 7800 XT result here.
