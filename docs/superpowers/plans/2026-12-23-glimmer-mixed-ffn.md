# Glimmer mixed FFN implementation plan

**Goal** Reduce verify time for the 16 IQ3_XXS gate / IQ3_S up and down layers. Evaluate Japanese, coding and reasoning equally.

**Architecture** Specialize the existing IQ3_S fused kernel for an XXS gate. Preserve the original SiLU, FP16 rounding and packed activation scale. Leave the separate launches as the default and for unsupported layouts and active gate/up adapters.

**Tech stack** C++20, HIP Wave32, ROCm 10.2, rocprofv3.

**Spec** [KLDQ-v4 §3A](../../research/RX7800XT_KLDQ_V4_NEXT_WAVE_DESIGN_2026_12_23.md)

- Test dispatch in glimmer_test_suite under the existing i8 policy. Cover disabled, LoRA, mismatched types and layout boundaries.
- Share the IQ3_S epilogue, signed-grid decode and scratch in glimmer_dflash2_gfx1101.hip. Route eligible projections in glimmer_e2e_runner.cpp and consume the packed result once.
- Build with Ninja. Inspect spills, count launches, compare greedy tokens, verify logits, Needle and swap. Compare task success on fixed prompts separately. Record any regression in the measured ledger.
