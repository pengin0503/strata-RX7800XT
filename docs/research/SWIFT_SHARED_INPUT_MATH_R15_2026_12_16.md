# Swift: reuse identical input arithmetic

The [original RX 7800 XT targets](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)
are unchanged. These three independent opt-ins remove repeated work without
changing the reference precision, context, output budget, or state order.
Counts below are source-geometry or replay evidence, not GPU throughput.

## FP16 H16 GDN Prefill: compute the Gram tiles once per shared key

Two Swift value heads share each key head. In the gfx1101 H16 chunked
path they used to compute the same K·K and Q·K tiles
independently, before doing their independent gate, beta and solve work.
The new path computes the two FP32 tiles once per key head and consumes
them separately for both value heads. The reduction order, per-value-head
operations, recurrence, outputs and history updates are not substituted.

Over 30 layers at an 8K Prefill (8,191 fresh rows occupy 8,192 tile rows),
the affected **preparation** goes from **7,864,320 to 3,932,160** live
WMMA operations, equivalent to **16,106,127,360 tile MACs removed**.
This is not half of all GDN work. Opt in with
`STRATA_PF_GDN_GRAM_ONCE=1`. BF16, incompatible head layouts and other
tiling/dispatch paths remain the original implementation.

## T2/T3 verification: share the low-rank HC fold across output groups

R14 applied the fold to ordinary T1 only. `STRATA_RDNA_GR_FOLD_MULTI=1`
does the same ordered fold for every row of an eligible two- or three-row
Swift target window. Each row's own normalized reduction and SiLU runs
once rather than once per output group. The matrix projection and per-row
values stay unchanged. The accounting requires all 40 layers and both
halves with the actual graph that completed, not an unused capture.

For an eligible T3 verification window, the code requests
**7,864,320 → 61,440 SiLU evaluations** and removes 31,211,520 FP32
pair additions and that many ordered FMAs. The tradeoff is 80 additional
small launches for one group, or 160 for a two-group split window,
with no new allocation for the fold. Use a measured comparison before
enabling the route by default.

## CPU PLE row IDs: reuse only identical keys within each chunk

With `STRATA_PF_PLE_KEY_REUSE=1`, the Prefill row-ID generator caches the
eight bigram and eight trigram residues in separate, bounded tables.
Reuse requires equality of the full 64-bit mixed key within the same
constants, never just a matching slot. That preserves offsets, EOS and
negative-token resets, byte order, and the original row IDs. It does not
change the table reader, DMA, weight bytes or GPU work.

Small chunks keep the old builder. For longer chunks, the cache is
abandoned at the first 512-row block with fewer than 35% hits across its
two families. The remaining rows use the old builder, seeded by the two
actual preceding IDs. There is no state or cache carried across chunks.

An 8,191-row replay repeating the first 192 IDs from the archived
`benchy-long.ids` reduced 131,056 residue reductions to **57,528**
(73,528 fewer). This is an illustrative repeat-heavy trace, not a new
Swift device benchmark. The unrepeated archived trace exited the cache
after its first 512 rows and was slightly slower on the cloud host;
diffuse synthetic IDs got no work elimination. Keep this mode off for
general use pending the matched workload test.

## Run the physical A/B pairs independently

Use the [pinned Swift setup](../SWIFT_Q4LITE_AB.md) and fixed matching
`--expert-cache-slots N`. A dry-run checks the input and plan but
does not establish that a GPU path ran.

- `--arm gdn-gram-once`: native T1 outputs after fresh 8K and 32K
  prompts. For each eligible chunk, the runner requires receipts for
  all 30 FP16 H16 GDN layers in both arms. Compare Prefill and TTFT.
- `--arm hc-fold-multi`: native T3 MTP with no suffix or wide lookup,
  common BF16 HC weights and untraced timing. Require a completed T3
  receipt and match the full verifier LOGS in the quality pair, including
  logits for rejected rows. Compare committed Decode wall time.
- `--arm ple-key-reuse`: include a repeat-heavy prompt and test ordinary
  inputs separately. The runner refuses to credit the cache if not even
  one full chunk on the tested prompt maintained reuse. Compare exact
  outputs/logits; track CPU key-generation cost separately from PLE I/O.

Suggested common flags: `--decode-wall-receipt`, and sufficient
`--max-context` headroom (for example 40960 for 32K). A device-linked
fixture or an offline replay cannot establish RX 7800 XT speed, language
quality, stability or spill behavior. Preserve the existing physical gates.
