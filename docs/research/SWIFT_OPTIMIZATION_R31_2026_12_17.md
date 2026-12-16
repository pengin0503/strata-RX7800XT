# Swift optimization sweep R31 (2026-12-17 JST)

Baseline: `1b9302c1039eb0c4079b19843a10c919580ec71d`, the verified `rx7800xt-opt` head at start. Runtime focus: Ubuntu, ROCm, RX 7800 XT (`gfx1101`, Wave32), Swift native IQ3_XXS with Q8_0 PLE. This record distinguishes source inspection, CPU checks, gfx1101 compilation, and physical evidence. No new board throughput or quality verdict is implied by a work count.

[Source-anchored implementation audit: 83 work-reduction points](R31_OPTIMIZATION_AUDIT_2026_12_17.md).

## Implemented mechanisms

### Decode and draft

- **Q6_K full-vocabulary greedy reducer:** Optional grouped weight read and 160-row partial reduction layouts retain all 248,320 output rows, tie order and fallback; run `q6-reduce-wide` (stock 32-row vs grouped 32-row), then `q6-reduce-compact` (grouped 32-row vs grouped 160-row). At 160 rows, groups 7,760 → 1,552; logical temporary traffic 62,080 → 12,416 B per direction. Grouped loads use 8 rather than 24 vector load instructions per eight-block row, but add 24 permutes and increase VGPRs 90 → 97 (no spill); allocation and schedule costs can offset the load count. Keep these layouts off pending matched board results.
- **2-bit verify head:** `STRATA_HEAD_SCREEN_X_CACHE=1` keeps Q8 words already read by the cooperative bias phase. The ordered candidate IDs and FP32 scores are the same target of the parity fixture; it does not change K, pruning semantics or the exact rescore. For T=4 static dual-address LDS loads 59→32 while VGPRs grow 92→121, so occupancy/issue tradeoffs still need board measurement.
- **Same-input T1 native dense fusion:** Extend the dispatch to additional quantizations only when both `STRATA_FUSE_DENSE_T1=1` and `STRATA_FUSE_DENSE_T1_EXTRA_FORMATS=1` are set. Existing T1 opt-ins keep their prior formats and still do not override packed/special RDNA routes.
- **DFlash2 host ring:** Swift log rows omit 576 unused bytes per logged position, 18 MiB for 32K or 576 MiB for 1M stored rows, not a VRAM claim. Keep the old stash admission charge to preserve lineage choices. Batch write and restore contiguous spans only inside the same chunk; skip unneeded copy-on-write at already invalid tails and copy of a branch that cannot be parked.
- **DFlash2 batched context tail:** Optional `STRATA_DF2_CONTEXT_TAIL=1` skips whole 8-row tiles only where the ring will overwrite them before a draft can use them, preserving the log and the surviving projections and tags. A single 8,192-row call with logs enabled skips 95 unused position launches and 48 redundant K/V rows. This is a per-call source schedule, not a claim that every full-engine 8K prompt is split this way. Off and unsupported routes use the original GPU schedule.
- **MTP serving slots:** One bounded graph map holds both ownership and LRU state; no second key allocation or shadow lookup. `STRATA_MTP_BATCH_CATCHUP_NO_INJECT=1` only changes the supported batch first front where a catch-up builds K/V and the second front replaces the injection. Static work removed: 32,768 multiply-adds per covered hidden row plus its shared injection-weight access. Use the post-sync `batch catchup no-inject` receipt for an actual activated comparison.
- **CPU suffix drafting:** Clear a sparse index by visited homes instead of clearing its full capacity. Threshold falls back to a dense reset. Numeric drafting visits only number spans, bounds parsed values to 48, and steps directly through fit columns; skip competing lookup only when a numeric draft already wins at full budget. Independent CPU differential checks compared 20,000 numeric histories and 13,500 index/reset sequences.

### Prefill and context

- **MoE slot/inverse metadata:** Opt-in `STRATA_PF_MOE_SLOT_INVERSE=1` wire format for eligible gfx1101 mapped single-device paths, not CPU/peer paths. For 8K K=8, transfer 524,288 → 131,072 logical bytes and replace two metadata kernels with one. Above the 16-bit limit the 32-bit single-plane form is retained. Exact expert order and inverse permutation are preserved.
- **Layer-major MoE metadata:** Pack only the used CSR token/offset ranges. The synthetic 8K test's metadata uploads were unchanged in order; observed bytes ranged from 852,008 to 1,311,872 B versus 1,313,828 B depending on grouping. Scratch is sized by the production schedule and undersized layouts are rejected.
- **GDN composition:** `STRATA_PF_GDN_COMPACT_SCAN=1` composes packed factors and shared RMS with narrow V staging/direct stores. LDS 32,960 → 20,672 B, SGPR 49 → 42, VGPR 231 → 234, private bytes/spills zero (gfx1101 static). CPU checks and compiled GPU parity fixtures do not replace an actual parity run.
- **QSA/PLE span preparation:** Bulk host QSA step fill for contiguous spans; use the original scalar fallback on unsupported inputs. Layer-major PLE rows use batched contiguous hashing and advance predecessor state from at most the final two IDs. A 3,145,728-token synthetic replay matched all QSA records and 50,331,648 PLE row IDs.
- **Elastic KV:** Scan the monotonically advancing VMM boundary rather than revisiting mapped chunks, bound owner/rank work to possible moves, use a capacity-run cursor for refill, and open blobs only for eligible slots. Example with 9,090 slots and a 2,048-chunk target: 3,652,016 → 2,048 mapping probes for the same donation band; 30,000 synthetic plan comparisons preserved assignments. Record asynchronous staging use before reusing its buffer.

### Host movement and serving

- **PLE compact demand:** Extend the existing default-off `STRATA_R21_PLE_WINDOW_DEDUP` to supported T2–16 windows without a matching prefetch. Tested raw reads 64→40; an entirely covered incremental test issues 16→0 new reads while preserving ticket drain and output order.
- **Conversation disk (existing opt-in):** Build one frame and seal just the two checksum words rather than copying, pre-hashing and rewriting the whole header. At 1M fixture IDs, a 4,194,582-byte rewrite became 16 B; final files identical including stored hashes. Short/EINTR cases seal correctly, zero progress fails without publication. This does not enable disk snapshots.
- **Router lookahead:** Swap worker-owned snapshots under the mailbox lock, skip dot/sort work for all-resident snapshots, preserve first-seen scoring order with cached positions, and combine stats prefix passes. Controlled five-layer host sample invoked dot/sort twice rather than five times, with identical wants.
- **Weight pack loading:** Keep at most four bounded file cursors; preserve reads and destination order while grouping short contiguous DMA across file transitions. An alternating-file fixture produced 32 → 4 copy submissions and 32 → 2 read-ahead hints at unchanged pinned capacity. Exact BF16 high-word extraction avoids scalar prefetch interference; native GGUF projections reuse the already resolved source/dispatch and the Q8_0 conversion keeps halfway-away rounding without per-weight libm calls.
- **Serving:** Stop re-parsing marker-free bodies already held for tool recovery, preserve exact live deltas, and avoid repeated scans/copies of historical tool markup or long shared IDs. The web SSE reader scans new bytes instead of revisiting every prior partial chunk. Tool schemas are consulted only for malformed call recovery; cache valid deferred definitions only within the same request. CPU-only exact tests cover Japanese/emoji, arbitrary segmentation, stops, cancellation, and recovery.

### Measurement loop

- **Swift trace input:** One pass accumulates proposal-depth and suffix evidence in bounded counters; the full timing bins, committed/rejected work, original histogram consistency, and prompt budgets are unchanged. On the same synthetic 131,071-round mixed trace the retained Python peak fell from 15.3 MB to 0.71 MB (including bins that must still exist). This is a host analysis result only.
- **Matched long prompts:** Deduplicate canonical prompt text/digest construction across runs with the same file identity. Four uses of the same 1,040,384-ID input now format once; each fresh launch still checks the pinned source and validates the real echoed IDs. Same-length input edits still fail.

## Examples not admitted

- Scalar aligned(2) Q6 load rewrite: gfx1101 compiler had already combined it, so it did not remove work. The distinct 27-owner map is separately isolated and cannot justify a blanket default.
- Positional LOGS header lookahead: synthetic 284 MB captures cut explicit seeks from 289 to about 97, but the non-digest path was neutral and matched audit with a digest did not demonstrate a gain. The old verifier reader remains.
- Discarding masked future V, dropping draft rows, approximate ranking, or changing model/LoRA: not part of these performance contrasts. R30 retains all K/V and physical live arithmetic.
- Bulk-clearing separate allocations, dropping the VMM zero-ordering barrier, and caching borrowed staged blobs across async reuse violate memory or dispatch invariants and were not implemented.
- Approximate tokenizer BPE batching and mutating borrowed handover ID lists were not taken: leftmost ties and request/cache ownership are observable.

## Board gate

Retain the prior target and use the same native assets, quantization, OS profile, expert placement and token budget across each one-flag matched AB/BA test. Use short Japanese/code, fresh 8K prefill, long prompt plus long thinking, exact outputs and verifier windows (including rejected rows), proposal-depth acceptance, KLD/Needle independently, zero swap/unintended storage activity, late generation bins and full wall time. When applicable use the existing Swift A/B runner and start from the same admissions and receipts, not startup flags alone. Do not combine unmeasured GPU experiments to claim a gain or promote based on CPU/static evidence.


### Isolated prefill contrasts

1. Run `ctest --test-dir "$B" --output-on-failure -R '^(hip_prefill_moe_metadata_parity|hip_gdn_compact_scan_parity)$'` on the RX 7800 XT and require execution, not skip.
2. Keep the chunk-major mode and CPU offload fixed, with the group-copy-pair experiment unset. Vary just `STRATA_PF_MOE_SLOT_INVERSE=0/1`; with `STRATA_PF_KV_AB_PROBE=1`, require the corresponding slot-mode receipt and check actual chunk rows. Near T=8191/8192/8193 the candidate should show 16/16/32 bits; forced-pageable has no candidate receipt.
3. Hold layer-major mode, group size and QSA step mode fixed and vary just `STRATA_PF_LM_CSR_COMPACT=0/1`. Compare the actual CSR words/full receipt with 8K/32K prompts.
4. Hold the supported GDN packed Gram, decay, factor and RMS-sharing flags fixed and vary just `STRATA_PF_GDN_COMPACT_SCAN=0/1`. Require a compact-path receipt for eligible full chunks; below 2048 a missing receipt is the expected fallback, not a performance sample.
5. In separate baseline/revision runs with these three trial flags unset, exercise layer-major QSA step modes 0 and 1, the 2,048/2,051 boundary, branched sessions at different absolute positions, and long resumed PLE prompts. Confirm IDs and independent Needle before performance or 24-hour trials.

Use receipt-on diagnostics separately from timed ABBA samples. A fallback, candidate identity mismatch, or changed draft distribution invalidates a speed comparison.
