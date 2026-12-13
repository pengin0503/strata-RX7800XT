# Swift next optimization roadmap (2026-12-13)

Research proposals, not implemented features or measured gains. Baseline from STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md: Swift IQ3_XXS 14.47 GiB, PLE Q8 direct IO, MTP Q4, 95,324-token draft vocabulary; gfx1101, 16 GiB VRAM, Ryzen 9700X, 32 GiB RAM. Short JA 113.13 tok/s, code 154.77–156.20 tok/s, 32K needle decode 150.97 tok/s. Rebaseline current HEAD before experiments.

| ID | Proposal | Approach | Hypothetical isolated speed gain |
|---|---|---|---|
| 1 | MTP LoRA | Freeze target; train draft on target logits/hidden states, rank 8/16/32/64; merge and requantize | 5–25% |
| 2 | Full MTP self-distillation | Extend existing scale-only distillation to draft transformer and head; separate train/validation/test | 10–30% |
| 3 | Dynamic speculative depth | Choose depth from acceptance, verification cost and workload | 5–15% |
| 4 | HC selective quantization | BF16 to Q8/Q6 per sensitivity; prioritize bandwidth-heavy tensors | 5–10% |
| 5 | Swift custom mixed quantization | Allocate precision by tensor sensitivity, expert frequency and actual latency under memory budget | TBD |
| 6 | Learned expert placement | Optimize placement against measured routing and latency, not frequency alone | 2–8% |
| 7 | Next-layer expert prefetch | Predict routing, overlap transfers, verify actual routing and bound wasted traffic | 2–8% |
| 8 | Dynamic expert precision | Evaluate alternate precision tiers with bounded memory and quality | TBD |
| 9 | gfx1101 weight repacking | Wave32-friendly layout, coalesced loads, reduce unpack overhead; account for mirror memory | 3–10% |
| 10 | Target lm_head acceleration | Optimize GEMV, reduction and layout without changing target sampling | 2–6% |
| 11 | Task-specific MTP vocabulary | JA/code/general draft vocabularies, exact target verifier and fallback | 3–10% |
| 12 | Tree speculative decoding | Verify multiple candidate branches; cap tree cost and preserve target distribution | 5–25% |
| 13 | PLE predictive prefetch | RAM-first cache and asynchronous SSD reads; bound queue depth and misses | TBD |
| 14 | PLE frequency mixed quantization | Preserve sensitive/frequent rows at higher precision; validate rare tokens | TBD |
| 15 | Adaptive GDN state compression | Per-state sensitivity, error accumulation and long-context validation | TBD |
| 16 | Dynamic KV demotion | Extend fixed cold pages to dynamic hot/cold promotion and demotion, restore parity | TBD |
| 17 | Rotated KV quantization | Compare rotated Q4 against existing cold KV; measure overhead and long-context quality | TBD |
| 18 | Shape-specific HIP graphs | Cache stable execution graphs by shape, handle invalidation and fallback | 2–8% |
| 19 | Ryzen 9700X CPU kernels | AVX-512/AVX2 dispatch, threading and memory locality; profile actual host bottlenecks | TBD |
| 20 | Hardware autotuner | Search kernels, launch parameters, residency and speculation under memory/quality constraints | TBD |
| 21 | Swift target quality-recovery LoRA | Recover quantization-induced errors with teacher distillation, merge and requantize; evaluate quality separately from speed | TBD |

## Execution order
1. MTP learning and adaptive speculation (1–3, 11).
2. Quantization and kernels (4–5, 9–10, 21).
3. Memory, routing and state (6–8, 13–17).
4. Graphs, CPU, autotuning and tree speculation (12, 18–20).

Cross-check existing Swift Q4Lite A/B, MTP distillation, KV hot window, nibble mirror and other current implementations before coding; extend rather than duplicate. Estimates overlap and must not be summed. Illustrative combined scenarios +15/35/60%: JA ~130/153/181 tok/s, code ~180/211/250 tok/s; not forecasts or benchmarks.

## Acceptance gates
Use at least three paired timed runs, held-out workloads and actual dispatch/profiler evidence. Existing short 8-token KLD <= 0.006 gate where applicable; exact parity for lossless changes; 32K needle 3/3; broader held-out quality and long-context tests for lossy changes. Preserve target verifier semantics for draft-only changes. Desktop VRAM cap 15360 MiB, no unintended spill or swap, only intentional PLE SSD reads. Report prefill/decode separately, acceptance, round latency, peak RAM/VRAM and regressions. Real gfx1101 validation required.

## Multi-LoRA follow-up
Nine adapters may be complementary or interfere. Compare base, each adapter alone, all adapters, leave-one-out, and optimized weighted merges. Tune coefficients on validation only; retain independent test. Compare linear delta merge with TIES/DARE or low-rank recompression where compatible. Merge in higher precision before final quantization; test the actual deployed GGUF. Separate target-quality adapters from draft acceptance adapters. No assumptions about the current nine adapters' identities or training objectives until their configuration is inspected.
