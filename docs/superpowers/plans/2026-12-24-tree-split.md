# Length-aware Split-K for tree verification and draft

Goal: shorten committed decode on long inputs on gfx1101. Compare the previous ordered attention with the prior four-wave trial and an eight-wave trial. The owner accepts roughly 0.003 KL. Keep the 0.006 hard gate and reject task regressions.

1. Establish fresh same-host short-suite measurements using the ordered FP16 KV runner. Check GGUF hashes and compare unconditional four-wave execution. Preserve the ordered source delta for replay.
2. In test_kfd_wave_abcd_ports.cpp exercise 512-key crossover, empty, uneven, wrapped and million-token prefix partitions. Run the native suite before and after adding shared partition helpers in glimmer_verify_w2_gfx1101.hpp.
3. Use the existing KFD static dispatches in strata_glimmer_kfd.cpp and kfd_df2_speculative.hpp. In glimmer_dflash2_gfx1101.hip and verify_w2 merge unnormalized per-wave statistics in LDS before consuming the masked suffix once. Preserve the short path and check both attention scales.
4. Compare committed tokens, per-round latency, prompt time, forced full-vocab KL and answers on existing and unseen workloads. Inspect memory, stability and swap. Record actual results and selection in the measured ledger and NEXT_ACTION.md.
