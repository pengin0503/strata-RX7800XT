# Bounded QSA score slab and pair-local RMS/RoPE on gfx1101

Baseline `c502110`. Two independent, off-by-default changes to the native
prompt path, for the unchanged theoretical-limit speed, context and quality
objectives. Neither saved bytes nor fewer barriers establish GPU speed.

## Score matrix: logical history is full, materialization is tiled

With 256 queries and 1,048,576 configured context cells, a shared FP32 score
slab reserved 256 × (262,144 + 2) floats, about **256 MiB** even for short
input. The planner and arena now share the same count. An opt-in reserves
64 full-width score rows (slab payload about **64 MiB**), then fits as many
queries as allowed by the live key pitch. A short 8K prompt under a 1M
configured window still dispatches 256 queries on a normal tile. At the
1M boundary, it dispatches about 64 per tile instead. The addressable KV
context, all live FP32 candidate scores, tie ordering and selected cell
counts are not reduced. The dead/tail column is always included.

| Configured context | Old slab payload | New slab payload |
|---:|---:|---:|
| 131,072 | 33,556,480 B | 8,389,120 B |
| 1,048,576 | 268,437,504 B | 67,109,376 B |

The score scratch is part of a max-over-layer-uses scratch region. The
model's total peak reduction may be smaller, including zero if another
operation dominates that region. Near the context limit more launches
are possible; preserve the fastest measured path rather than claiming
these are speed results. No new persistent score cache or SSD spill.
Both prompt walks use the same planning function. Alternative scorers,
two-pass/FP16 diagnostics and non-gfx1101 devices keep the old layout.

- Flag: `STRATA_PF_QSA_SCORE_COMPACT=1`. Ensure the other experimental scorer
  flags are **unset**, and configured context is at least 128K.
- HOST oracle: 53,731 valid capacity/stride cases, up to the 1M boundary.
- GPU fixture: `hip_qsa_score_slab_parity` uses actual score and top-k
  kernels on random/tied keys, early and long positions, checks every
  selected ID and the scratch guard; requires physical gfx1101.
- Use `--arm qsa-score-slab --max-context 131072 --expert-cache-slots N` in
  `tools/bench_swift_q4lite.py`, then compare at the 1M configured window.
  This holds actual placement and prompt chunks fixed, rejects a silent
  no-op, and reports exact IDs/logits. Use the long runner to independently
  attest actual input plus output length, not just the configured window.

## Pair-local RMS/RoPE: narrow adaptation from PR #39, H09

For a native text prompt with device-computed angles on gfx1101, each
rotation lane reloads its own partner after the RMS reduction and computes
the same pair locally. It is the only lane that writes either half. This
removes the shared 256-float intermediate and its barrier. Matching
in-place layout and separate input/output layout are both supported;
alternate in-place strides or overlapping address ranges, reference RoPE tables, vision and other
targets take the original code. This is a narrow repro of the idea in
PR #39 commit `ce3bcf8`, not a blanket merge; H07 and default GPU profiles
are not imported by this change.

Using Clang 19.1.7 with HIP 7.1 headers and gfx1101 Wave32, the generated
FP32-angle kernel changed static LDS **1,152 → 128 B**, barriers
**3 → 2**, VGPR **18 → 21**, SGPR **23 → 30**, with zero static scratch in
both. One partner load replaces the LDS exchange. Whether that load hits the
cache and wins elapsed time is unmeasured. The GPU parity fixture compares
all Q/K/indexer outputs against the unfused chain in both layout types (including native Swift's 16-head Q),
including positions at the 1M boundary, and fails if the variant never ran.

- `STRATA_PF_QSA_PAIR_RELOAD=1` and `STRATA_QSA_FUSE_NR=1`, or run the Swift
  harness with `--arm qsa-pair-reload`. Test both 8K and long prompts.
- Build `hip_qsa_nr_parity` and run `hip_qsa_nr_parity --pair-reload` on
  the target card for bit parity. No GPU fixture execution took place in
  the Dot cloud. Existing KLD/Needle, resource budgets, repeated A/B and
  stability checks still apply.
