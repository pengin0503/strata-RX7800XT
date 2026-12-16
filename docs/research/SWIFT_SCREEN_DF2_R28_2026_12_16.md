# Swift screened-head correction and DFlash2 selector reuse (R28)

## Correctness boundary

The Session 5 output IDs are historical observations, not proof of full-vocabulary equivalence. `STRATA_HEAD_SCREEN_2BIT=1` is still approximate: a two-bit first pass and bucket reduction can exclude the true Q6_K winner, and the nonfinite check covers only the rescored candidates. A kernel template for T=7 or 8 does not imply admission: the verifier only screens chunks of up to six rows. Do **not** enable screening to evaluate the DFlash2 optimization.

The old per-halfword subtract used to center four unsigned 6-bit codes let the lower byte borrow from a different weight. Example: 0x00000000 produced 0xdfdfe0e0 instead of 0xe0e0e0e0. Exhaustive comparison against scalar per-byte subtraction found 12,582,912 mismatching words out of 16,777,216 legal packed inputs before the correction and zero after it. **This is not a token error rate.** The corrected centering applies to all screened runs; it does not change the ordinary full head. Re-measure IDs and quality before relying on any previous screened run. The candidate reduction order remains specific to this head.

Stable, fixed-offset insertion keeps earlier tied candidates ahead of later ones. ROCm 10.2 gfx1101 compilation of the original and corrected T=1..8 screen first pass showed 48 → 0 bytes/thread of private storage with unchanged VGPR and LDS counts. This was private scratch, not recorded VGPR spills. No physical speed claim.

## Independent opt-ins (all default OFF)

Use separate processes, identical model/pack/placement, generation limits, prompt and graph settings, with `STRATA_AB_DECODE_PROBE=1` for route checks. Vary **one** switch at a time.

- `STRATA_HEAD_SCREEN_WAVE_RESCORE=1`: only within the explicitly selected screen on gfx1101. The same two FP32 accumulation chains now run in a single Wave32 per candidate instead of two. Cross-wave barrier 1 → 0, LDS 8 → 0 B, VGPR 22 → 33 relative to the corrected two-wave control. May lose latency hiding.
- `STRATA_HEAD_SCREEN_WAVE_PICK=1`: reduce each wave then combine eight winners. Barriers 9 → 1 and LDS 3,072 → 96 B per workgroup, VGPR 12 unchanged. Nonfinite OR and lowest-ID ties retained. For both switches hold the shortlist size (256 or 512) fixed. Require successful decode replay evidence `strata verify: head screen corrected=1 T=... K=... wave_rescore=... wave_pick=...`. No marker, `mode=unobserved`, mixed widths or full-logit resampling are not evidence of a clean comparison. The build message alone is not a replay receipt.
- `STRATA_DF2_SELECTOR_REUSE=1`: Linux gfx1101 Qwen4 2048-wide, selector input width 2048, one to seven drafts, no skipped stages. Use `=0` explicitly for the reference. The last fused conv/RMS already stores both FP32 normalized activations and their planar codes/scales with the same `quant_block` as the standalone quantizer. Both serial and forked selector projections consume rows 1..N, not the anchor, and the native head still uses independent Q8_1 bytes. Other cases keep the separate quantizer. Saves one launch and 10,496 logical bytes per proposed row (8,192 FP32 read + 2,048 codes + 256 scales), not measured DRAM traffic. Require `strata dflash2: selector reuse=0|1 width=2048 drafts=...` after successful draft completion. Compare draft IDs, probabilities and acceptance by depth, including rejected proposals; identical final text alone is insufficient.

Three unused DFlash2 device buffers were also removed: 192 KiB of requested allocation per Qwen4 drafter, not a measured change in physical residency. Direct block recording now reads the skip list once per block; graph replay already avoided those lookups.

## Verification

Host: `guarded_head_test` and `verify_replay_host_test` exercise exhaustive centering, stable insertion, candidate ties and guard reduction, route lifecycle and selector offsets. On a Linux gfx1101 build configure `-DSTRATA_PARITY_SCREEN_DF2=ON`, build `screen_df2_parity` and run `ctest -R '^screen_df2_parity_' --output-on-failure`. Both K values test synthetic graph replays at T=1..8 against the corrected screened control, plus bytewise selector input planes against the standalone quantizer. Exit 77 is a skip, not a pass. The fixture does not prove full-vocabulary parity or replace matched physical short/long generation, quality and throughput checks.
