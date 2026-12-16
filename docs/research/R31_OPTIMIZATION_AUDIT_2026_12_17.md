# R31 implementation audit

This counts **83 work-reduction points**, not 83 independent speedups, experiments, commits, or file changes. Related reductions may share one switch; host paths and measurement tooling are included. A type-generic mechanism is counted once even when used by several formats. Tests, file extraction, cleanup without a work reduction, compile fixes, and the MoE failed-fence correctness guard are excluded.

The [R31 report](SWIFT_OPTIMIZATION_R31_2026_12_17.md) separates CPU synthetic evidence, gfx1101 static results, rejected ideas, and physical acceptance. No new board speed, KLD, or stability result is claimed.

## Ordinary decode and screened verify (4)

1. `native_mmvq_fused.cuh::launch_fused_t1`, `mmvq_fused_plan.hpp::plan`: extend same-input two-row fusion to Q4_0, Q5_0, IQ4_NL, Q3_K, Q6_K. A matching pair or triple takes one launch instead of two or three. Only T=1, K=2048, aligned full tiles, generic paths behind both `STRATA_FUSE_DENSE_T1=1` and the new default-off `STRATA_FUSE_DENSE_T1_EXTRA_FORMATS=1`. Existing T1 opt-ins retain their prior formats. `verify_record.inl` calls it for split QKV+Z, `verify_record_qsa.inl` for compatible K/V/Q. New kernels VGPR 16/49/30/42/30 in that order, 768 B LDS, no scratch/spills; all 1,512 prior native device functions byte-identical. The Q6_K variant calls the exact single-row ordered dot rather than the multi-row trait's alternate FP contraction. Verify actual format and dispatch, not just the general shape marker.
2. `rdna_mmvq.cu::q6_head_partial_kernel`, `q6_head_reduce.hpp::owner_offset`: 27 halfword-aligned owners fetch the complete raw 210 B Q6_K block including scales. Final owner covers bytes 202..209, six overlapping bytes and no over-read. Logical lane bytes 288→216 per block, not a reduction in matrix size. Static weight loads 24→8 in eight unrolled blocks, but permutes 37→61 and VGPR 90→97. Launch count unchanged.
3. `rdna_mmvq.cu::q6_head_finish_kernel`, `q6_head_reduce.hpp::layout`: process 160 instead of 32 adjacent rows per wave on top of the owner treatment. The 16 nonfinite stripes remain independent: 15,520 = 485×32 = 97×160. All 248,320 rows evaluated. Waves and repeated activation gathers 7,760→1,552, intermediate bytes 62,080→12,416 each way. No scratch allocation savings claimed; only 194 first-pass groups remain vs 970, so parallelism may lose.
4. `head_screen_2bit.cu::head_screen_2bit_p1_kernel`: on an already-enabled **approximate** shortlist, retain the cooperative Q8 bias-pass words for the 32-row dot loop. T=3/4/5/6 static ds_load_2addr_b32 43/59/75/96→24/32/40/48; global load counts and LDS allocation unchanged. VGPR 75/92/115/139→98/121/144/167, no scratch/spills. Four new specializations, 14 previous device function bodies byte-identical.

## Speculative paths (23)

5. `engine/include/strata/core/df2_host_log.hpp::Chunk`: store the actual hidden width (2048 Qwen4, 2560 Flash-Next). Qwen4 goes from 2560 int8 + 80 FP32 + 1 valid byte to 2048 + 64 FP32 + 1, saving 147,456 payload bytes per allocated 256-row chunk (18 MiB for 32K fully logged, 576 MiB for 1M). Do not sum shared chunks as distinct physical storage. `bytes()` reflects actual payload per lineage, `charge()` intentionally retains 256 × 2881 per allocated chunk plus history capacity × 4, preserving stash hits, eviction and old default 256 MiB debit ceiling, not granting extra speculative branches.
6. `engine/src/core/dflash2_runtime.inl::context` staged event flush uses one store per contiguous chunk run; aligned 64 rows 128 → 2 payload memcpys. Same event waits.
7. `engine/src/core/dflash2_ring.inl::log_flush` post-decode bounded pending write uses the same store; 8 rows within a chunk 16 → 2 copies, COW only once if shared.
8. `rebuild` uses gathered sparse position runs rather than single rows; for 2048 contiguous aligned rows 4096 → 16 payload copies and one position copy; never crosses a chunk allocation or gathers through an unlogged hole.
9. `truncate` no longer explicitly resets every dropped shared pointer before resizing.
10. `truncate` also avoids COW of a shared last chunk with no live suffix, e.g. 590,080 B of Qwen4 payload not duplicated.
11. `dflash2_ring.inl` rewind avoids copying history and shared references into a guaranteed-rejected branch when stash is off or there are no chunks.
12. Lineage comparison uses bounded exact byte comparisons, immediate short-history rejection and a shorter no-log prefix min(ring_hi, resume); it never needs the mismatch index.
13. `STRATA_DF2_CONTEXT_TAIL=1` skips position iota work for pure logging batches: 95 dispatches removed per single 8192-row call with 64-row batches and logging enabled.
14. Same flag omits fully overwritten complete 8-column K/V tiles and their RoPE / device+host ring tags at the single discontinuity before the 2064-slot ring. At 8192, 48 rows = six paired GEMM tile launches per layer. Same HIP per-tile geometry and original absolute positions for surviving rows; never drops even a partial live tile.
15. With logging disabled ONLY, the same crossing also omits 48 input quantization / FC / hidden RMS rows; logged mode keeps all of them and offsets the K/V inputs instead. No re-count of already-skipped whole batches.
16. `engine/src/spec/suffix_drafter.cpp::reset`: sparse trigram reset for n ≤ slots/64 revisits original home keys, clears contiguous occupied runs including wrap until first empty. Previously cleared gaps are safe because their visit already cleared through the end of that run. Writes ≤ max(n−2,0) distinct slots, probes ≤ 2n; no auxiliary index added. Dense histories retain the original fill.
17. AutoSAM reset replays touched quad homes only for the same sparse ratio.
18. Shelf two/four-token direct reset follows original history boundaries and touches only indexed buckets for sparse turns.
19. Consensus stops on a too-early occurrence when all later candidates are older and cannot reach min_match.
20. A complete numeric proposal skips the competing suffix lookup because numeric wins ties, including pending-token lookups, and retains source/match metadata.
21. Numeric progression stores only number ranges and infers separator gaps; removes segment-index reconstruction (up to 400 segments plus 400 indices → ≤200 ranges).
22. Converts only the last ≤48 complete numbers (six samples × eight columns). No FP conversion: checked integral polynomial and decimal formatting; added 12-digit next-value golden beyond FP32 precision.
23. Finds each column's last sample directly and walks its six samples forward, removing repeated modulo scans and reversal. Same separators, partial-token and window rules.
24. `engine/include/strata/core/mtp_slot_graphs.hpp`: states_cu is an ordered subset of states_acc. Exact fixed key stores all ≤8 ordered pointers and a packed count, catch-up mask and omit bit. Eliminates per-entry heap key buffers. No hash truncation.
25. Co-locate exec + recency in one map: two tree lookups per hit → one, no second tree search on eviction, 64-entry bound, same pre-capture stream fence and explicit release.
26. `engine/src/core/mtp_batch_slots.inl::draft_slots`: eager execution skips the unused first capture call and key creation; graph-disable flag sampled once per draft batch rather than repeatedly per chunk.
27. `STRATA_MTP_BATCH_CATCHUP_NO_INJECT=1`: omit only the throwaway attention HC injection projection in the keep==2 catch-up K/V-only front (32,768 MAC terms per catch-up row; 64 KiB shared BF16 matrix per affected call, not per row). No omission of any accepted injection or any K/V update.

## Prefill (6)

28. prefill_run_moe_prep.inl / mmq_resident_sort.hpp / kernels.cu: mapped slot permutation only, reconstruct inverse on device, avoid host scatter of src; pack two 16-bit destinations per word through 65,536 routes, full width above; combine device copy/expansion into one launch. At 8K K=8 on eligible layers, mapped reads 524,288 -> 131,072 B vs stock 2 -> 1 launches. STRATA_PF_MOE_SLOT_INVERSE=0/1, COPY_PAIR must be unset, CPU/peer/debug excluded.
29. prefill_init.inl: omit pageable IDs, slots and src on fresh mapped setup (786,432 B at 8K); bound reuse by original stride plus actual trailer, not just current nominal bytes.
30. prefill_run_moe_prep.inl: reuse MMQ plan, no CPU list sort if no experts taken.
31. prefill_lm_experts.inl: fuse indexing of stager releases into expert splitting, fuse offsets and active expert traversal, avoid redundant offset/job resets; prefill_lm_run.inl: reserve known extent for active experts.
32. prefill_lm_experts.inl / mmq_resident_sort.hpp: keep just E+groups bounds, interleave each group's exact token and offset lists, avoid zero-filling fill cursors. STRATA_PF_LM_CSR_COMPACT=0/1 single GPU gfx1101 only. Full capacity preserved; initialized H2D prefix only. Synthetic 8K K=8 G=65536 original 1,313,828 -> 852,008 B concentrated / 1,311,872 B distributed / 1,210,112 B random.
33. kernels_gdn_hip_wmma.cuh / gdn_gram.hpp: packed Gram/decay/factors/RMS+half V in LDS, direct WMMA cell output in same path (no output LDS). STRATA_PF_GDN_COMPACT_SCAN=1 alongside GRAM_ONCE, DECAY_ONCE, FACTORS_ONCE, RMS_SHARE (all STRATA_PF_GDN_...=1) only, compact eligibility as in gdn_gram.hpp; gfx1101 static LDS 32,960 -> 20,672 B, VGPR 231 -> 234, SGPR 49 -> 42, scratch/spill 0. Scattered stores may cost speed.

## Long context and saved sessions (18)

34. generate.cpp / kvg_ensure: count monotonic VMM coverage once instead of rescanning the growing free band at every iteration.
35. generate.cpp / kvg_ensure: build owners only for donated slots and in the same walk as cold candidates.
36. generate.cpp / kvg_ensure: omit rank initialization when there is no cold tail to accept an expert move.
37. generate.cpp / kvg_ensure and kvg_trim: omit move recording on the legacy refill path that does not consume it, and move the retained plan rather than copying it.
38. generate.cpp / kvg_trim: reclaim using one forward mapped-chunk walk rather than repeating probes for neighboring slots.
39. generate.cpp / kvg_trim: resolve source blobs only when shape, capacity and residency indicate a refill can use them.
40. kv_grow_rules.hpp: filter resident and already queued IDs before requesting byte counts.
41. kv_grow_rules.hpp: keep a refill cursor within each homogeneous capacity run.
42. kv_grow_rules.hpp: omit the slot-owner inverse when there are no moves to undo.
43. kv_grow_rules.hpp: exit unchanged-band trims before reserving temporary tables.
44. prefill_run_chunk_setup.inl and prefill_lm_run.inl: bulk-fill contiguous QSA step spans with scalar fallback for unusual layouts.
45. prefill_lm_run.inl: batch contiguous PLE hash rows instead of invoking the scalar hash helper per token.
46. prefill_lm_run.inl: update PLE history from at most the final two IDs.
47. prefill_lm_run.inl: derive the absolute mixer ordinal instead of recounting the layer prefix.
48. prefill_lm_run.inl: reuse the per-layer QSA role rather than classifying it again in nested hot paths.
49. conversation_disk.cpp: encode one frame directly rather than duplicating a serialized header.
50. conversation_disk.cpp: compute header checksum only after the body checksum is available.
51. conversation_disk.cpp: replace whole-header rewrite with a 16-byte seal; preserve atomic publish and format bytes.

## Storage, weights and PLE (16)

52. weights.cpp:243,878,938 bounded one lazy descriptor per used pack (4 fixed), preserving stdio buffer and first bounded prefault pass. Alternating 32-row fixture: 32→2 binary opens; advice 32→2 calls / 8,704→1,024 B (overlapping hints stopped, not physical I/O).
53. weights.cpp:324,339,363,1044 next-offset cursor skips redundant absolute seeks for sequential copy and conversion reads. 32→0 explicit fseeko in same fixture. Large grouped pread does NOT advance stdio; mixed grouped+converted fixture covers it.
54. weights.cpp:928 drain source-copy runs independently from H2D batching. Adjacent eligible outputs can share a slot across files. 32→4 asynchronous transfer calls for 1,024 B; same 512 B pinned and byte equality. Short-file test rejects and drains.
55. weights.cpp:105,867,881,1109 all-skipped load omits idle stream, memory query and sync. No sync instead of 1, no slot created.
56. weights.cpp:295,603,1055 exact BF16 high-word conversion, no NTA prefetch/control branch per element on newly filled tiles; one branch-free kernel for CPU and DMA staging. GCC 14 -O3 vector report 16/8-byte loop, 65,536 high words plus tail match.
57. router_lookahead.inl:206 worker takes activation+residency snapshots via mailbox exchange instead of a second copy under lock. At 8 tokens × 2,048 features, 4 ahead × 256 slots saves 69,632 copied B/job when both active; first caller snapshot retained.
58. router_lookahead.inl:227 all-resident predicted layer bypasses CPU router dot and sort but emits empty callback and publishes stats. Mock projection calls 5→2, no skipping mixed rows. Only affects opt-in expert read-ahead, not GPU routing.
59. router_lookahead.inl:281 O(1) validated stale-slot index for stable first-occurrence order and rank-vote accumulation replaces two linear searches; persistent overhead 256×8=2,048 B per worker at 256 experts.
60. router_lookahead.inl:223,287 omit confidence math/vector writes for unscored callbacks; empty results skip atomic add-zero.
61. router_lookahead.inl:97 collect ordered unique misses while building active bitset instead of re-scanning routed IDs, quadratic dedup and redundant popcounts. Stats only.
62. router_lookahead.inl:125 incremental top-4/8/12 coverage walks ≤12 ranked votes instead of ≤24; no PCIe suffix search for absent experts. Stats only.
63. native_dense.cpp:606,644 cache native type support per projection across planning/upload. Split fixtures 3→2 (compat PLE) and 4→2 queries (native PLE).
64. native_dense.cpp:607,669,674,689 reuse shard-local mapped pointer for hint, upload and packed mirror; one resolution vs two or three. Validated spans and all drains unchanged; projection array grows by 16 B/entry on LP64 for these two caches.
65. native_dense.cpp:117 exact bounded lround via residual and integer adjustment, zero/nonfinite reciprocal writes one zero code block. One scalar libm call per weight removed. Separate from immutable Q8 payload uploads.
66. ngram.cpp:1219-1266, gather_batch T2–16 with no usable prefetched token, old slots drained: first-use row table now applied to demand, decode via physical inverse map in caller order, logical bytes_read remains full. Fixture 64→40 requested rows / 8,704→5,440 raw bytes; exact original 8,192 floats. Explicit resident no-staging path takes precedence, diagnostics bypass.
67. ngram.cpp:402,442,470,1129: incremental R21 append can cover all 16 rows of a new non-identical token via *other* token slots. Keep earlier tickets and ownership, no synthetic empty I/O, no false resident borrow, collect original dependencies before consumption. For prefix 24 unique rows + composite + 8 new rows: 48→32 issued rows (composite 16→0, 2,176 B); gather and scalar issue/collect with slot reuse and RAM_DECODE on/off pass.

## Serving and input preparation (14)

68. serve/frontend.py OutputParser.feed / finish — One buffered opaque-body path across wrapped/bare reasoning, JSON, invoke, and ordinary raw/nonstreamed calls. Defer marker-free pieces after a 512-char probe; materialize before '<', finalization or the same RCALL_MAX overflow tick. Streamed strings stay live.
69. serve/server_parts/core.py StopMatcher.push — Early return for short deltas with no possible initial character, no held tail, no empty stops. Long or ambiguous pieces still use the full matcher.
70. core.py _line_start / ToolMarkupHold._opener — Check only indentation and previous char, use count range instead of copying prefixes, skip opener regex when '<' absent.
71. core.py dead_markup_tail — Maintain two reverse cursors for mixed bare/wrapped tails instead of replaying earlier blocks for each closer. Preserve fence/whitespace semantics.
72. core.py ToolMarkupHold.push / drop — Retain original held events and bounded overlap instead of copying the growing unclosed body. Exact 512 Ki-character cap; materialize for disambiguation.
73. core.py ToolMarkupHold._send / reply_text — Incremental sent-text buffer, no list retaining each delta. Keep last 16 characters without prefixing large events.
74. core.py ToolMarkupHold.push — Skip empty release calls for reasoning or tool events when nothing was held.
75. serve/split.py SplitEngine.wants_handover / common_prefix — Reuse bounded native chunk comparisons for long ID prefixes. Only n-1 can hand over. Generic fallback kept for common_prefix.
76. serve/web/app.js generateReply — Scan only the newly decoded SSE chunk for line breaks, preserve trailing partial line, UTF-8 decoder tail and final no-LF DONE.
77. serve/frontend.py tool_arguments / serve/responses.py _arguments — Resolve declarations only on malformed JSON needing recovery, rather than scanning the schema tree for each valid historical call across all three APIs. No name matching change.
78. serve/frontend.py _stable_tool_order — Use one frozenset for both duplicate test and key. Skip rebuilding rank and sorting when sequence already matches, preserve lock and LRU.
79. serve/frontend.py anthropic_to_messages / _anthropic_callables — Reuse already validated top-level order within conversion, still copy before system additions.
80. serve/frontend.py _tool_references — Render deferred tool JSON once per referenced name per request; no cache across requests. Copy parts only on real substitution, return unchanged list otherwise.
81. serve/frontend.py pin_billing_stamp — Bound editable list to the first 236 characters including the last legal semicolon; preserve the exact same body and fields.

## Measurement (2)

82. bench_swift_q4lite.py / decode_bins: aggregate proposal-depth and suffix evidence in one pass without retaining each window for ordinary timings. The standalone correlation profiler still requests windows it needs.
83. bench_swift_long.py and bench_swift_q4lite.py: reuse canonical prompt text and digest across matching case identities without relaxing input or echoed-ID checks.

## Excluded from the count

- Existing designs: R30's causal prefix, group-copy-pair launch fusion, R21's original prefetch-hit dedup path, and R29's token byte caching.
- Neutral or duplicative rewrites: the aligned-only Q6 loads already combined by the compiler and the positional LOGS header scan.
- Unproven semantics changes: masked-V pruning, cross-stripe Q6 reduction, approximate BPE rank batching, borrowed cache mutation, and dropping staged DMA lifetime fences.
