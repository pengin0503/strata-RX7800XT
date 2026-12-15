# Native Swift T=1 HC Down: one normalization stage for two row groups

Base `fc902d6b50ee1da7f896dda8b787819f1fbd66c3`. The exact
ordinary-decode experiment merges two of the existing two-rows-per-wave
Down workgroups into one 512-thread workgroup. Its first eight waves
repeat the same FP32 staging and sum-of-squares reduction as before; the
partner eight waves share the staged slice in the same LDS buffer.
All 16 waves reach the barrier before any inactive tail leaves. Every
active wave still reads the same two BF16 weight rows with the same
lane assignment, FMA and wave reduction order. There is no workspace,
additional launch, layout/precision change or Up change.

| Native Swift Down geometry | 256-thread control | Paired 512-thread |
|---|---:|---:|
| CTAs with inject (260 rows) | 136 | 72 |
| CTAs without inject (256 rows) | 128 | 64 |
| Active waves across 8 slices, with inject | 1,040 | 1,040 |
| Active waves across 8 slices, without inject | 1,024 | 1,024 |
| Producer lanes per staged slice per CTA | 256 | 256 |

Each eliminated stage removes a 1,024-element FP32 normalization
weight read (4,096 B) and the matching residual input read; with
pending application it also eliminates the corresponding block-output
read and repeated FP32 work. Both grids eliminate 64 duplicated
stages per half. Thus each eligible HC half eliminates 262,144 B of
logical requests for `w_norm` (and the same separately for residual
`R` and, when present, `bo_prev`). For 80 layer halves, that is 20 MiB
of duplicate normalization-weight requests per token, plus the input
requests. No Down/Up matrix weight is compressed or dropped. This
is not measured DRAM traffic: these reused slices can hit cache in
the separate CTAs. The enlarged group also changes WGP scheduling
and has 112 instead of 48 masked tail wave slots with inject.

## Strong controls

The prior exact FP16 Up change retains the same weight bytes and does
not solve this repeated staging. Direct Q8-lattice HC decoding was
already rejected for its added instructions. A four-output-row wave
would also halve the number of active waves at the wrong time for a
bandwidth-bound kernel. In the strongest separate experiment it hit
VGPR49, versus VGPR35 for the original streaming RW2. The direct
unroll4 four-row variants used 90–93 VGPR, with no savings in
unique weight bytes. Neither is enabled. Instead pair workgroups and
retain the same active waves and weight streams. Keep both old
stock and stream modes as controls; the stock path is not assumed
fastest. The negative historical Windows GR_RDNA result is not a
physical test of this Linux one-row variant.

With gfx1101 Wave32, LLVM 19.1.7 and the offline ROCm SDK, both
control/candidate pairs use 4,128 B LDS, zero scratch and one
LDS staging barrier. The compiler reports occupancy 16 in all four,
not actual run-time occupancy. The 104 pre-existing device-kernel ELF
instruction sections are unchanged byte for byte.

| T=1 Down route | Threads | VGPR | Code (B) |
|---|---:|---:|---:|
| RW2 stock | 256 | 58 | 2,420 |
| RW2 paired stock | 512 | 58 | 2,424 |
| RW2 stream | 256 | 35 | 2,684 |
| RW2 paired stream | 512 | 35 | 2,696 |

The hardware-free test covers each output row on both grids, with and
without an injection tail, the exact RMS producer lanes and the
weight-request arithmetic. The production HIP fixture builds both
pairs and compares raw Down partials and the final lo/rs/inject/mixed,
R and Q8_1 state, in eager launches and a captured graph. It also
verifies that enabling the switch at T>1 produces no paired dispatch.
The fixture compiles offline; no GPU execution was available here.

## Activate and measure on the card

On a single-card native Swift build, enable `STRATA_GR_RDNA=1`,
keep HC projections in the standard BF16 path and set
`STRATA_RDNA_GR_DOWN_RW=2`. Compare only
`STRATA_RDNA_GR_DOWN_PAIR=0/1`, fixing `STRATA_RDNA_GR_STREAM` for
each pair. Test stock and stream separately; leave the chosen Up
implementation constant. The experiment requires gfx1101, Swift
2048/4/256 and actual one-row decode; default and other paths are
unchanged.

On a separate diagnostics run, require
`STRATA_DISPATCH_REPORT=/tmp/swift-hc-pair.json` to report
`cat=3 var=44 type=1 n_in=8192 n_out=256 ncols=1` for B and not A.
Use the actual no-draft native lane and fixed settings described in
[SWIFT_LONG_AB](../SWIFT_LONG_AB.md#rebaseline-plain-vs-speculative-decode-and-fresh-8k-prefill).
Requiring only a wider verifier capacity flag does not show that
the actual row count is one.

    cmake --build build-swift --target hc_fp16_parity
    ctest --test-dir build-swift -R '^hc_down_pair_parity_mode' --output-on-failure

Compare real Down kernel time, achieved occupancy, load/LDS
counters, matched uninstrumented JA/code and long-thinking
throughput, KLD/Needle and no spill. Also compare against the
unmodified fastest production path before considering promotion.
There is no measured tok/s, 24-hour, or quality-gain claim.
