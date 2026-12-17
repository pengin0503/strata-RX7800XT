# R39: remove duplicate verifier inputs

Base: [bc8c9f69](https://github.com/pengin0503/strata-RX7800XT/commit/bc8c9f69d8d77e09b1168922e50f9657932abc3a). Both base push workflows are green. Existing Swift pack settings, HIP/CUDA mixed routing and arithmetic are unchanged by default.

## RoPE position packet

`STRATA_SWIFT_VERIFY_POS_COMPACT=1` is an opt-in for native Swift IQ3_XXS on gfx1101 Linux with a whole-model local verifier, 16 Q + 2 KV + 4 indexer heads. Each row's position already exists in its four-word QSA step. One Wave32 block reads that step, broadcasts the first word to the 22 entries of the existing device-side RoPE position planes, and transfers the token ID when the original input stream owns it. A branched launch still stages tokens before the fork. Batch and serial staging preserve row-specific positions; inactive pitched rows are untouched and remain outside the consumer's active range. The split and nonmatching geometry fallbacks remain unchanged. The flag is fixed at verifier initialization so captured graphs cannot disagree with host staging.

Compared to an already-trimmed mapped input copy, this removes **22 duplicate host position writes and 88 logical mapped-input bytes per active row**, plus (88 × max_t) bytes of raw mapped position storage per eligible verifier (before alignment). Device-side position buffers and their writes remain. Without the existing multi-copy option, a solo nonbranched launch changes three transfer kernels to one; when multi-copy already fits in one launch, launch count does not change. These are work counts, not PCIe traffic counters or an inference speedup.

- HOST verifies all 527 row/pitch combinations with distinct row positions and poisoned inactive rows.
- Physical test target: `hip_swift_verify_packet` (24 captured replays, including token ownership both ways and changed mapped input between replays; exit 77 without gfx1101). A compile/link or skip is not GPU parity.
- For end-to-end A/B, use a fresh same-pack same-prompt same-seed process for each arm. Look for `strata verify: Swift compact input packet replayed` and disable other new R38 flags. Compare same outputs and TTFT/short decode/late decode before promoting a default. Compare against both the stock separate-copy baseline and an independently enabled input multi-copy baseline, not against a different verifier width or model.

## PLE windows

Prepare the exact PLE modulus table once per verify window rather than once per token, across serial, pipelined and per-slot batched verification. Contiguous histories and explicit per-token predecessors share the pass. Existing per-token prefetch order and opt-in coalesced prefetch remain as before. A T=16 window now checks the modulus-cache key once instead of 16 times; per-head hash arithmetic, requested rows, prefetch policy, and model data are not changed.

The native PLE regression covers 32 widths × 160 seeds × 2 predecessor layouts × 2 prefetch settings (20,480 cases) including boundary sentinel values. CPU results do not establish GPU parity or physical SSD timing.

Cloud CPU-only token-window preparation with a closed table (no actual
file reads), same keys and checksums, GCC 14 `-O3`, one pinned core, seven
alternating samples per arm: at T=16, median 629.6→419.4 ns with per-token
prefetch calls and 696.7→527.0 ns with coalescing. These are limited hash and
call-path timings, not disk/host-to-device or model throughput results.
