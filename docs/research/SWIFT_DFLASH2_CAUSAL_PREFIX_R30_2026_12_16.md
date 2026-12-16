# R30: exact causal DFlash2 final-layer prefix

`STRATA_DF2_CAUSAL_PREFIX=1` is default OFF. It changes only the last layer in Linux gfx1101 Wave32 Qwen4 DFlash2 (width 2048, causal attention, graph enabled, one to six offered draft rows, no DF2 dump/profile/skipped stages). Reference `=0` always runs the full path. Keep all eight physical rows in every GEMM and all eight Q/K/V producer rows. Keep every context and block key in every existing tile even if a future V is masked: in the actual implementation 0 × NaN/Inf can still affect a live row.

- **Cap 4** (anchor + 3 offered): drop the final attention's unused second WMMA query tile; both waves still stage K/V and participate in all barriers. Live WMMA fragments, mask, operation order and full partial-buffer strides are unchanged. Last-layer attention merge workgroups 128 → 64 for 16 query heads. Compiled gfx1101 WMMA part LDS 26,144 → 18,208 B; VGPR 244 → 223, private and spill zero in both.
- **Cap 6** (anchor + 5 offered): both WMMA query tiles stay because the second has live rows. Last-layer attention merge workgroups 128 → 96. The generic FP32 attention also keeps the full part kernel and uses the same limited merge when admitted.
- Last-layer residual convolution/RMS, MLP convolution and SwiGLU producers write only live prefix rows, with no width changes in the downstream GEMMs. Final convolution/RMS starts at absolute row 1 and writes only the offered drafts (8 → 3 or 5 rows). It still reads the real preceding anchor's down projection for row 1. No stage or graph launch is deleted; these are logical work and compiled resource bounds, not physical speed results.
- Full debug rows intentionally require the control. DF2 dump, profiling, noncausal or eager execution keeps the original production path. Inspecting target logits with `STRATA_LOGITS_DUMP` does not disable the candidate.

On gfx1101, the compiled full-query WMMA, full attention merge and
zero-offset convolution/RMS instruction sequences matched the stock build
after normalizing branch labels. This is a code-generation check, not an
RX 7800 XT latency measurement. Both selector codebooks must use the same
supported format (BF16 or Q4_0); a malformed mixed pair is rejected before
weight upload.

For matched isolated runs use `STRATA_AB_DECODE_PROBE=1` and vary only `STRATA_DF2_CAUSAL_PREFIX=0|1`, with identical fixed cap, pinned assets, graph, placement, attention mode and other options. Require the after-completion aggregate `strata dflash2: causal prefix mode=... physical=8 active=... drafts=... layers=1 completed=... ineligible=0 digest=...`. The FNV-1a digest observes all completed offered IDs and raw FP32 probabilities, including proposals the target rejects. It must match along with emitted IDs, per-depth distributions and window counts. The digest is a runtime cross-check, not a replacement for exact verifier-window quality comparisons.

The HIP `screen_df2_parity` fixture compares retained part floats and final Q8 planes in 84 attention graph replays across causal and noncausal paths, tile boundaries, ring wrap and nonfinite/FP16-overflow suffix V. It also checks absolute terminal row offsets against the full convolution+RMS and poisons dead columns in unchanged eight-column Q4/Q8 GEMMs. Compiled/linked for gfx1101, not executed without a device (return 77).
