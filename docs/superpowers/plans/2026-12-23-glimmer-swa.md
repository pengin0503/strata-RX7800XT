# Glimmer SWA prefill and decode

**Goal** Keep the 2048-token window intact after a 512-row bulk KV write and reduce repeated FP16 KV reads.

**Design** Size the target ring for a full window plus the largest write. Keep the DF2 ring separate. Use the target modulus in batched, AR and captured AR paths. Keep the original logical window. Increase the planner reservation accordingly. Compare to single-query attention on the corrected ring. Group four adjacent queries, reading each K/V pair once and preserving token order within each row. Disable for verify. The old 16-query kernel had lower occupancy and slower prefill.

- [x] Simulate bulk writes at wrap and odd tails. Test budget accounting, then fix config, planner, runner and AR HIP indexing.
- [x] Exercise GPU attention over wrapped and partial tiles. Add the shared query specialization to glimmer_dflash2_gfx1101.hip.
- [x] Build HIP and CPU. Measure with fixed prompts, compare aligned logits, Needle and swap. Keep the performance option off unless validated. Separate old-ring output changes from kernel parity.
