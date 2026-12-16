# Swift R18: independently remove actual work

One entry per changed mechanism. Arithmetic or byte counts are route
counts, not measured end-to-end throughput. Keep new GPU routes off by
default; preserve candidate sets, precision, output order, and reasoning
length. The target remains the existing RX 7800 XT architecture target.

## Prefill and long-context attention

| Work removed | Scope and controlled comparison |
|---|---|
| GDN output round-trip through shared memory | Apply the original RMS and sigmoid to each accumulator lane and write the same FP16 result directly. For eligible 8K tiling this removes **7.5 GiB of logical LDS movement**, not DRAM bytes; LDS allocation 32,896 → 24,704 B, one fewer barrier site. It changes the global load/store instruction mix, so speed could go either way. `gdn-direct-out`. |
| Guaranteed-zero upper P triangle | Don't transfer values that are provably +0 in the causal Gram operand. Keep T, its exceptional values, and the same dense WMMA arithmetic. 240 write +224 read bytes per tile, **217.5 MiB** of logical global movement at eligible 8K. No change in VRAM footprint. `gdn-causal-p`; both sides use the Gram-once path. |
| Repeated expert-pair prefix construction | H11P Prefill uses the grouping pass's exact pair prefix instead of rebuilding it in each compute CTA. Reuses existing count storage, no additional launch or memory, one dense CTA barrier removed. Require matched native batch sizes, ranges, and types. `h11p-pair-prefix`. |
| Two group upload launches become one | Combine mapped slot and source-index copy work in one grid, keeping both ordered arrays and every transferred byte. Eligible 8K across 40 layers: 80 → 40 copy launches. `moe-group-copy-pair`. |
| Staged QSA identity-page dereferences | Use the identity mapping owned by the staged INT8 path rather than reload the table in each lane; remapped, paged, rotated, and hybrid routes stay unchanged. At 32,767 rows the full-cap schedule bounds eliminated logical lane lookups at 5,208,227,360; NOT a DRAM-traffic estimate. `qsa-identity-rows`, native INT8, fixed expert placement, `--kv-resident 8192`. |
| Repeated scalar denominator fold in QSA Decode | In the full-width T1 v2 merge, one owner per Wave32 performs the same ordered FMA sequence and broadcasts. Up to 327,360 logical FMA lane-sites removed per fully populated token across 10 layers. Keep original numerator/value reductions, division, short-window fallback. `qsa-merge-owner`; the receipt proves launch geometry, not the dynamic number of active chunks. |

## Native Decode and MTP

| Work removed | Scope and controlled comparison |
|---|---|
| Read HC Down's exact compact source operands | Use a GGUF Q8_0 mirror only after all 80 matrices match the canonical BF16 image. Reconstruct the original BF16 before the same FP32 dot8 and retain exact inject weights. **320 → 170 MiB** logical row payload over eligible T1 Down matrices. Both sides keep the BF16 image plus the same 170 MiB mirror; extra startup validation/residency and increased VGPRs are real costs. `hc-input-down-q8`. |
| Skip an unconsumed MTP injection projection | Only K/V-only fallback Prefill, never the neural tail. Removes 32,768 logical BF16 weight FMAs per eligible row or 268,402,688 across 8,191 rows. No target state or draft-head change. Force the fallback on both sides (no E9 batched path) and match the actual completed conditioning rows. `mtp-kv-no-inject`, 8K–32K conditioning. |
| Combine native single-row MTP Q/K/V projections | Match raw Q8_0 and use the existing exact multi-projection reader. Three projection launches become one on each qualifying draft; this does **not** remove dot products. Retain the original dispatch on other layouts. `mtp-fuse-qkv`. |

## PLE, generation protocol, and measurement

- **Full Direct completions:** when a completion covers its entire job,
  do not run per-use offset bounds checks again. Partial and failed
  transfers keep their bounds checks and error/overwrite semantics. In the 4,096-token Q8 fixture the additional checks fell from 63,359 to 29 with no change to the full ordered Direct read trace.
- **Partial PLE prefetch:** retain the original hit indices and index
  only distinct missing keys. A four-slot overlap fixture needs 30 →
  10 exact key comparisons; no new reads, changed lease or payload.
- **Batch PLE row-key generation:** resolve the same modulus table once
  per contiguous segment rather than for each token. A 4,096-row
  fallback uses 4,096 → 1 cache-key comparisons, same 65,536 row keys.
- **Prompt prefix branching:** compare bounded views of the existing
  wire buffers with the native byte comparison. Avoid copying either
  operand for each chunk or search refinement (8,486,904 → 0 temporary slice bytes in a 1M-token branch fixture); preserve the exact i32
  boundary and original retry semantics.
- **Campaign prompt-echo verification:** reuse the canonical receipt's
  chunks for successive native echoes, so a repeated 131,072-ID prompt
  needs zero new integer parses on the canonical path. Noncanonical
  legacy echoes are still parsed and verified; duplicate/missing echoes
  are rejected.
- **Exact all-window quality receipts:** compute the same SHA-256 while
  validating the LOGS windows. Hash rejected rows too, check file
  mutation, and keep committed-row finite/KLD checks. Avoid rereading
  up to 15,892,480 committed payload bytes across an eight-token Swift
  A/B pair (2 × 8 × 248,320 × 4), not an engine decode speed claim.

## Physical acceptance

Use the content-locked native Swift assets, fixed matching
`--expert-cache-slots`, and `--decode-wall-receipt`. Run each arm
independently. Use 8K and 32K Prefill, short code/JA, sustained
generation, and appropriate context headroom. Verify exact output IDs,
all-window LOGS where enabled, KLD, acceptance, and independent long
context quality. Do not promote a route from logical work, compiler
results, CPU replays, or a GPU fixture that skipped.
