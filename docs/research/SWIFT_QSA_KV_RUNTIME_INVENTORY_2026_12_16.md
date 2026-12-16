# Swift QSA, attention, and KV: runtime inventory and remaining gates

Audit baseline: `rx7800xt-opt` at `4b1146e`, Swift Q4-Lite, 40
layers including 10 QSA, 16 query heads / 2 KV heads / 256 dimensions,
4-cell index blocks and pages, indexer 4×128, width 2,051. Other models
and the CUDA / RDNA2 / RDNA4 kernels are not interchangeable controls.
“Live” below means a reachable code path, not an observed speedup.

## Prefill and decode paths in the engine

| Area | Reachable implementation and experiment boundary |
|---|---|
| Projection and authoritative state | `prefill_run_qsa.inl`, `prefill_lm_run.inl`, `verify_record_qsa.inl`, and `native_qsa*.cu` own Q/K normalization, rotary position encoding, KV append, indexer key collection and query. Fused K/V/Q projection, strided Q/gate extraction, single graph input records and batched append are real routes. Keep the prefill/decode and solo/batch proofs separate. |
| Prefill QSA work removal | `STRATA_SHELF_QSA_DENSE` combines chronological ID writes and drops dead fully dense query work; `STRATA_PF_QSA_QUERY_SUFFIX` keeps the same WMMA tile/lane assignment for the surviving suffix. `STRATA_PF_QSA_TERMINAL_STATE` does not omit terminal KV or indexer keys. `STRATA_PF_QSA_ROPE_SHARE`, `STRATA_PF_QSA_PAIR_RELOAD`, `STRATA_PF_QSA_INDEX_TAIL`, `STRATA_PF_SKIP_ATTN_MIX_STORE` and the RoPE-arena omission use separate admission gates; do not assume that one flag establishes all others' producer layouts. |
| Score stage | Stock warp scorer, decode shared-key multi-query/rows alternatives, long DX/tiled kernels on supported platforms, and prefill thread/stripe. `STRATA_PF_QSA_SCORE_COMPACT` limits workspace/pitch without dropping live blocks; `STRATA_PF_QSA_SCORE_STRIPE` reuses key/query traffic, not scores. Resume uses actual live positions from stepped records. Alternate tensor/SIMT and INT8 indexer scoring can change rounding and selector output; they are not interchangeable with the exact FP32 control. |
| Selection | Standard block-weighted chronological top-k; exact prefix/compact/wave-rank/Shelf masks are gated grid and register variants. Wide mask replay skips final score reloads but preserves threshold, chronological ties and all candidates. Legacy `STRATA_QSA_WIDE_MASKS` affects both prefill and decode. The new decode-only switch gives both physical arms matched **wide** selection without changing the prefill selector. |
| Decode attention | `qsa_decode_attn.cu` and chunk kernels use fixed capacity and runtime widths. Bounded v2 merge skips padded chunks, denominator-owner is a separate exact candidate, lane-cell/DPP and Q8/K8V4 specializations have distinct dispatch and operations. `STRATA_VERIFY_QSA_PAGE_WAVE` shares rank-to-page loads in canonical ID streams and can omit reading dense identity IDs; page remaps and `-1` are preserved. R25 dense verifier builds IDs once per graph and can resolve the last dense row's union. Split/tensor/CUDA legacy or gfx906-specific paths remain alternatives, not the same arithmetic. |
| Prompt attention | `qsa_prompt_attn.cu` and WMMA variants read selected pages; fused gate, staged identity rows, missing/mixed-format fallbacks remain explicit. The staged identity path needs the actual staging table and must not replace a remapped resident pool. Tensor arithmetic requires its own output/quality check, even when its selection is exact. |
| Streamed main KV | `layer_qsa_kv.inl`, `kv_stream.cu` implement resident map, CLOCK replacement, exact page copy/restore and optional HOT/SINK retention. `STRATA_PF_KV_PAGED` avoids full-prefix staging and resolves capacity-bounded selected-page groups. `STRATA_PF_KV_PAGE_CANDIDATES` uses strict chronological page endpoints and causal expansion with unchanged selected cells. `STRATA_KV_HOST_DMA` appends complete pages via DMA where eligible; partial pages retain their earlier cells. `STRATA_PF_LM_KV_REUSE` reuses already mirrored data for contiguous same-layer, same-segment subchunks only. |
| KV formats and policy | FP16, Q8, Q4, hybrid K8V4, conditional FP8, rotated cache, TQ4-V and cold prompt Q4 are distinct arms; KV byte changes cannot be called bit-exact across formats. `STRATA_KV_HOT_RECENT/SINK` is placement, not compression. MALL/NT and KV prefetch change caching/transfer policy, not selected pages. Compare them with the same layout and history. |
| Draft/MTP attention | Ring/window and native all-resident MTP arenas are distinct from main QSA. `STRATA_MTP_ATTN_LIVE_CHUNKS` caps chunk workgroups, not the live width or KV storage. On gfx1101 with two KV heads and a 32K ring, 120 groups per head vs 512; group strides preserve the full positional coverage and the v2 merger uses the live chunk count. Split attention takes precedence. |
| Experimental or alternate | PHOTON's runtime merge hook remains pending without non-null atom banks; an “armed” log is not execution of the atom merge. `STRATA_KVA` is approximate and model-gated. Legacy two-pass diagnostic/TC, CUDA cluster/split selectors, pattn/sm60, gfx103x/gfx906 and RDNA4-specific implementations are not proof of gfx1101 Swift gains. |

## Research, superseded contracts, and rejected shortcuts

- `r20_qsa_kv_hot_window.hpp` is a host-only planning/ABI contract.
  It is not the existing production CLOCK/HOT layout (the lane doc
  uses 4 KV heads, 128 dimensions and 64-cell pages).
- R21 QK/RoPE/INT8 fusion is a host numeric oracle, not one production
  Q+K+quantization launch. Existing separate normalization, rope,
  append, and shared-rope paths do not prove that new bundle.
- R22 60-CU split-KV planner, zero-copy rollback/state ring, and
  adaptive tiered compression guard are test-only prototypes. R22
  SplitKV's 32×128 model and proposed scheduling differ from Swift's
  existing 16×256 split/chunk kernels. Production rollback already
  has separate GDN and speculative KV state ownership; a host ring
  cannot substitute for it. Tiered compression needs measured
  per-head drift/quality before integration.
- Fixed Top-M/Shelf coarse scoring and shortlist pruning are not safe
  exact replacements. Block-score ties, small score differences
  (including FP32 rounding), the partial threshold block, and oldest
  tie order must not be approximated to get a favorable result. A
  stale cached bound without session/generation ownership is likewise
  not reusable across restores. Keep sparse point sets exact.
- Do not assume long-window grouped residency from overlap observed in
  sample workloads: once the visible domain exceeds slots, arbitrary
  adjacent queries can select disjoint pages. A wider union beyond
  the conservative bound would need runtime union/admission evidence,
  and a distinct producer, not a relaxed range check.

## R27 changes and physical checks still needed

1. Both prefill walks now use the closed form for contiguous records
   they themselves generated. Dense span, causal extension, disjoint
   bound, MALL boundaries and attention/resolve grouping are
   unchanged. General record arrays still use the checked scanner.
   Host ASan/UBSan replay checked 49,431 identical planned spans
   across page/selection boundaries through 1M and near int32 limits,
   plus 2,402 strict selected-page rows and 16,839 pre-existing
   coverage checks. This removes host scans, not GPU launches.
2. CLOCK clears stale tags before reusing epoch 1 (rare int32 rollover
   only); its full barrier retires global stamp writes before normal
   lookup. Counters use typed byte copies on host. The HIP TU builds;
   GPU parity injects old epoch-1 tags through both ordinary and
   grouped resolve launches. No practical measured throughput effect
   associated with this correctness fix.
3. `STRATA_VERIFY_QSA_WIDE_MASKS` exact 0/1 with
   `STRATA_AB_DECODE_PROBE=1` and legacy `STRATA_QSA_WIDE_MASKS=0` on
   both arms. Match first emitted position and all inputs; use a
   full solo graph whose positions reach 131,072, actual pitch >
   33,792 and <=262,146, and no old top-k. The completed-run witness
   requires all 10 Swift QSA layers, not startup capture. Unobserved
   route is not A or B. Prefill masks remain an independent legacy
   switch to benchmark separately.
4. Matched serial MTP: keep a 32K MTP ring, KV format and V2 merge,
   turn off Split attention/alternate chunk kernels, and compare
   live-chunks alone. The completion report counts actual neural
   steps that published valid draft IDs from the eligible graph;
   fallback/coupled/joined routes contribute to ineligible coverage.
   A fixed T3 run without suffix, relay, early confidence cut or
   context narrowing should witness `2 × (rounds − 1)` neural drafts
   on both arms. Do not confuse this with accepted/committed tokens.

No physical GPU with `/dev/kfd` was available for R27. Re-run strict
attention graph parity and both matched A/B pairs on RX 7800 XT
before interpreting any dependent performance result. Require equal
output, exact selection and token identity, matched latency/TTFT,
late-decode bins and separate long retrieval/KLD where applicable.
1M native completion and uninterrupted 24-hour stability are still
open; no change here establishes them or the throughput targets.

## R28: prompt WMMA page-wave (default OFF)

Use `tools/bench_swift_q4lite.py --arm pf-qsa-page-wave` with a fixed
expert placement, plain T1, resident INT8 KV, fresh prompt of at least
8,192 IDs, and no trace. The only changed switch is
`STRATA_PF_QSA_PAGE_WAVE=0/1`, not the **decode** switch. Both sides
pin Shelf dense selection, 256-row selector batches, the ordinary
split-FP16 WMMA schedule and a fused output gate. The runner requires
positive matched dispatch receipts from all 10 Swift QSA layers of
every eligible 256..65,535-row chunk, exact byte comparison of
teacher-forced logits and identical emitted IDs. A missing first mixed
chunk or a fallback is not a win. Layer-major, paged-resolve, rotated
KV, non-native, split and diagnostic runs stay on their original paths.

On the canonical four-cell selector only, each aligned four-rank
segment intersects at most two selected pages. The last endpoint's
offset determines how many ranks come from the last page. Quad DPP
broadcasts reconstruct the interior; one lane per page per Wave32
reads the actual remapping, including -1. No shortlist, attention
arithmetic change, or assumption of an identity page table. A width
of 2,051 needs 1,026 logical selected-ID loads per wave instead of
2,051; dense rows need none. This is not a count of DRAM transactions.
For a fresh mixed 8,192-row chunk, the first 2,048 dense rows no longer
need their identity selector launch or 8,392,704 bytes of ID writes
per layer. The 3 remaining dense rows in the mixed selector tile keep
their producer. If WMMA declines, rebuild the deferred prefix before
the ordinary attention path can read it. Allocated scratch is unchanged.

For Q4-Lite gfx1101 run `hip_prompt_attn_wmma --page-wave` (CTest
`hip_qsa_prefill_page_wave_parity`). It compares raw and gated WMMA,
including remapped/missing pages, an incomplete cut, misaligned runs,
and poisoned omitted IDs. The host replay checks the mapping, not
the GPU arithmetic. Build inspection: 247 VGPR vs 244 for the matched
gated kernel, 13,056 LDS bytes, no new spills. Physical parity,
speed, cache effects and quality still require the RX 7800 XT.

## R29: reuse the page-wave route with strict streamed KV

The separate `pf-qsa-paged-wave` comparison uses `STRATA_PF_KV_PAGED=1`
and `STRATA_PF_KV_PAGE_CANDIDATES=1` on both sides. Compare exact slot
placement, resident window (e.g. 8,192 cells), full prompt/quality input,
KV format and all other settings. Test a fresh long prompt exceeding the
streamed window, including the first mixed dense/sparse chunk. The
benchmark refuses incomplete coverage of any eligible chunk/layer, not
just gross differences in decode speed. It does not establish 1M context
by running a shorter prompt.

Strict resolve already derives the dense union from the last query's
step and never reads identity IDs. The candidate therefore does not
materialize that prefix (arena size is unchanged).
A declined group restores the prefix at most once, before any ordinary
attention can read it. Sparse groups still consume the same chronological
IDs, missing-page mask, CLOCK decisions, and resolve+copy schedule. The
launch inherits the original logical WMMA policy and per-group cache
policy, even when a sparse group is narrower than 256. The same 2,051-ID
sparse width reads 1,026 logical IDs per wave, and for 8,192 fresh rows
the first 2,048 dense identities save 8,392,704 bytes of logical writes
and a launch per QSA layer. No host slot allocation, resident page count,
or per-page KV copy format changes. In particular this does not claim
fewer PCIe KV payload bytes for the same page schedule.

No-op when unset, on layer-major, unproven page layouts, old attention
or two-pass/debug consumers. Rotated, hybrid, Q4 or cold host routes do
not compose with the new paged trial. The existing gfx1101 QSA parity
fixture now also checks split subgroups down to one row against the same
whole-window WMMA and poisons the unused IDs. Physical parity, end-to-end
quality, late-bin speed and a full 1M run require RX 7800 XT evidence.
