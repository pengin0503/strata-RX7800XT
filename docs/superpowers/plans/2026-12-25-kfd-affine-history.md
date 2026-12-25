# KFD affine projections and adaptive history

Follow [tracks 2 and 4](../../research/RX7800XT_NEXT_GEN_DETAILED_DESIGN_2026_12_25.md) on rx7800xt-opt from 69a0389b1 in that order. The owner selected shared projections before suffix grafting. Keep the same GGUFs, greedy verifier, chat stops, row widths and context. No prompt identifiers in dispatch.

- [x] Save and verify the native runner and offline binaries. Run the PF64 unified suite including wrap, then profile Verify16 and DFlash-2 separately. Use a matched, uninstrumented control for adoption.
- [x] Test packed Q4_K and Q5_K byte extraction against scalar decoding for every bit plane. Share a 16-row, four-wave REPACK16 kernel across target and draft projections in glimmer_dflash2_gfx1101.hip. Recover sums from staged Q8 fragments, keep per-32 scales, FP32 affine correction and split-K stores. Check skewed activations via teacher-forced full-vocabulary probes. Measure the draft separately. Reject losing dispatches and archive the source delta.
- [x] Test longest, newest, overlapping and colliding matches, cooldown, duplicates, masks and bounds in test_kfd_wave_abcd_ports.cpp. Index appended history once in kfd_df2_wave_bc.hpp. Combine continuation and neural proposals in the same 16 nodes. Preserve the verified root, stop handling and KV path. Compare the shared host merge with a GPU graft when the profile warrants it.
- [x] Run C++23, Lean, metadata, full CI and real A/B including unseen Japanese, editing, reasoning and transcription. Check exact hashes, forced KL ≤ 0.006, short Needle 3/3, 15872 MiB VRAM, zero swap and spills. Record failures, limits, and next action. No extrapolation to a second model.

Review focus covers row offsets and partial split-K, stale or absent sum buffers, token hash collisions, speculative paths after an EOS and branch truncation under the fixed budget.

[Results and deviations](../../bench-results/kfd-affine-history-20261225/README.md). Kept exact dequant over INT8, GPU merge with shared host tests. Full CI retains baseline failures.
