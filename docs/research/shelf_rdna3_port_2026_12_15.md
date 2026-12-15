# Shelf → Strata gfx1101: first port batch

Source pin: [kusuriya-labs/shelf c65c1d1](https://github.com/kusuriya-labs/shelf/tree/c65c1d1f1742e2f9f0ad2819a6e0222a2dd54578)
([MIT license](https://github.com/kusuriya-labs/shelf/blob/c65c1d1f1742e2f9f0ad2819a6e0222a2dd54578/LICENSE)).
Target baseline: Strata `ad12b69297b59adc2fcea6a71f1845ed84b5c866`, native Swift Qwen4 q4_lite GGUF.
These are adaptations to Strata's existing interfaces and tensor formats, not copies of Shelf kernels.
No default, target-verifier acceptance rule, quantization format, or SSD placement was changed.

## Landed opt-in paths

| Shelf technique | Strata integration | What the result does and does not show |
|---|---|---|
| [Dense identity selection](https://github.com/kusuriya-labs/shelf/blob/c65c1d1f1742e2f9f0ad2819a6e0222a2dd54578/src/shelf/kernels/optimized/qsa.hip#L1040-L1058) | `STRATA_SHELF_QSA_DENSE=1` checks the uploaded same-stream step records once per prefill chunk. On gfx1101 single-stage prefill, batches wholly inside the dense prefix use the existing reference ID writer without a score buffer. | For Swift's 2,051-cell budget and 256-row score batches starting at zero, skips eight batches × ten QSA layers (80 scorer submissions, 20,480 query-layer rows) before sparse selection, assuming a full 16K first chunk. Counts are a source-derived prediction, not GPU time; boundary batches, decode and graph replay are unchanged. |
| [2/4-gram associative lookup](https://github.com/kusuriya-labs/shelf/blob/c65c1d1f1742e2f9f0ad2819a6e0222a2dd54578/docs/developer/online_ngram.md) | `STRATA_SHELF_NGRAM=1` on the normal CLI/server suffix path. Uses Strata's existing committed history plus two fixed 16,384 × 4 position tables, and merges matches in newest-first order without duplicate consensus votes. Always compares real token IDs. Explicit Auto-SAM retains precedence. | At capacity 40,960 + 4,096, the index is 4 MiB → 512 KiB; the history is separate. The fixed capacity can evict useful hits. Less index memory does not mean lower per-round CPU cost. |
| [Cyclic suffix continuation](https://github.com/kusuriya-labs/shelf/blob/c65c1d1f1742e2f9f0ad2819a6e0222a2dd54578/src/shelf/runtime/online_ngram.cpp#L512-L525) | `STRATA_SHELF_PERIODIC=1` independently extends a plain match only when the match spans ≥8 tokens and contains a whole observed period of at least 2 tokens. Never extends from pending neural IDs or the consensus path. | At most the existing requested draft width is filled; no new verify shape or budget. Incorrect continuations are still rejected by the target. No benefit observed on the nonperiodic fixture below. |

The dense guard leaves cache/index append, Q/indexer state, attention and ID ordering untouched. Mixed dense/sparse batches still use the original score path. The GPU parity fixture passes a null score pointer to the identity writer, and checks all emitted IDs and untouched padding/sparse rows. The GPU fixture was compiled on the host against ROCm HIP headers but **not run on a GPU**.

### Token-ID replay

`suffix_drafter_test --simulate --k 4 FILE.ids` replays committed IDs using identical next tokens across arms. It reports tokens per verify step under a hypothetical equal step cost, not tok/s; the repo's old Benchy and parity tokens are not Swift GPU results.

| Fixture | Phase | Default | Shelf index | Periodic |
|---|---|---:|---:|---:|
| Benchy long, 2,185 IDs | continue | 1.08 | 1.08 | 1.08 |
| Benchy long, 2,185 IDs | copy | 4.70 | 4.92 | 4.70 |
| Qwen35 parity fixture, 289 IDs | continue / copy | 1.48 / 4.00 | 1.48 / 4.00 | 1.48 / 4.00 |
| Synthetic period-3, 40,960 IDs | continue | 4.00 | not evaluated | 5.00 |

Reproduce the last row with
`python3 -c 'print(" ".join(str(101+i%3) for i in range(40960)))' > /tmp/period3.ids`.
On a separate synthetic 32K prompt + 8K schedule with 16-token copied runs, Shelf and trigram both made 1,792 proposals; Auto-SAM made 1,650. CPU time varied widely and Shelf was not consistently faster at lookup. Neither fixture is an adoption gate.

## Other Shelf methods screened for RX 7800 XT

| Source technique | RDNA3 adaptation and disposition |
|---|---|
| QSA pooled-key min/max hierarchy and fine shortlist (`qsa_key_cache.hip`, `qsa.hip`) | Strongest long-context candidate. Adapt to existing FP32 pooled index keys in `qsa_select_scores_warp.cuh`; exact pruning needs a conservative bound including FP32 rounding, tail bonus, tie ordering, rollback and cache rebuild. Compare with existing two-pass selection, not with an intentionally slow reference. The direct Shelf shortlist is not an exact port or a quality result. |
| QSA single-pass 11/11/10 radix and per-wave identical-bin aggregation | Consider separate gfx1101 Wave32 variants for dispersed and tied logits; 2,048-bin LDS, VGPR pressure and spills must not eat the pass savings. Compare against Strata's existing narrow prefix stop, histogram layout and sparse/dense boundaries at 2K/32K/40K. |
| RotG4 codebook, 6-bit group scales, full-precision sink | Format ideas do not require RDNA4, but Shelf's WMMA ISA/payload do. First compare codebook/scale reconstruction using native Swift traces against Strata INT8/rotated Q4/K8V4 (already supports rotation and hot/cold policies). Port the sink as a page format only if it preserves Swift Needle and the ≤0.006 KL target. Shelf's own quality numbers do not clear that target uniformly. |
| Fused low-bit PLE gather → packed BF16 | Swift Q8_0 is not Shelf's PLE-Ngram4. Strata's new packed Q8 transfer/image path already uses that broad producer fusion idea. Benchmark those existing paths first; next adaptation is a GPU gather of unique packed Q8 rows, not another BF16 cast. Need measured row reuse and no growth in peak buffers or physical transfers. |
| EXL3 INT8 output rotate/scale and activation producer | Strip out the EXL3 trellis; test producer/consumer fusion on native Strata Q8_1/SwiGLU or grouped quantized GEMM outputs, using gfx1101's existing DPP/DOT/WMMA. Preserve rounding/order and compare the fusion with existing `FUSED_SWIGLU_Q81`. Do not transplant EXL3 kernels into GGUF tensors. |
| Persistent resident GPU graph/megakernel | Port subgraph scheduling, not gfx1201 code. Prototype only with pinned resident stages, no cross-workgroup global barrier, after tracing gaps against Strata's existing HIP Graph baseline. Costs on 16 GiB include register pressure, watchdog and staged expert dependencies. |
| Hybrid N-gram forwarding, bucketing, local cursor resume | Strata already has first-guess agreement, lookup-chain, adaptive windows and explicit verification. Evaluate cursor-recovery and acceptance feedback on real edit traces, not redundant bypass code. Context resumption must stay per request and use only committed history. Don't move Shelf widths 8/10/16 into Swift's current width-5 contract. |
| Radix prefix cache / VRAM–RAM–NVMe tier | Host logic is portable, but Strata QSA/GDN restore needs corresponding immutable per-prefix state, not just KV. Revisit only for multi-turn TTFT; first use RAM and no new writes/swap. Disk tier is not selected. |
| EXL3/WMMA/TP expert kernels | No direct copy of gfx1201 WMMA instructions or EXL3 weight layout. The scheduling/data reuse ideas above are portable; 2–4 identical R9700 throughput results don't establish anything for one RX 7800 XT or a mixed GPU pair. |

## Physical measurement

Use the common Swift assets and commands in [SWIFT_Q4LITE_AB.md](../SWIFT_Q4LITE_AB.md).
Run the three arms independently: `shelf-qsa-dense` (16K/32K prompt), `shelf-ngram`
(short JA and Code plus the 32K+2K/8K long suite), `shelf-periodic` (same controls plus a real
repetitive workload). The QSA arm rejects a no-op treatment and requires bit-exact sampled logits;
other arms require the realized n-gram configuration, exact generated IDs and the normal KL gate.
A periodic probe only means an extended proposal was produced (not accepted), and a report without
one is only a no-regression control. Check full qualitative KL/Needle and measured speed/resource
peaks on the real GPU before enabling any arm by default.
