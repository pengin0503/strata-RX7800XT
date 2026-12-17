# Swift IQ3_XXS native GGUF: R34 review and board checklist

Target: Qwen4 Swift GSQ-RCO IQ3_XXS, native q4_lite, Linux HIP/gfx1101.
Starting branch revision: `7854ba5a1b0755efab1bf8266e593b4f9692a5e5`.
This round does not add MIX routes or change the performance targets. Native route selectors check the geometry/roster they actually consume, rather than matching a filename. Device candidates are opt-in. OFF preserves the comparison path; correctness fixes and exact CPU improvements are separate.

## Engine changes

| Area | Change | Evidence and limits |
| --- | --- | --- |
| QSA | Fuse the pooled indexer stages and assign independent rows to four waves. Hoist duplicate position pairs, RMS factors, first-key conversion, and buffer reads. Check overflow before converting coordinates. | Fresh 8192 × 10 layers, stock path: 30→10 launches and 20,520→5,120 workgroups; 64→32 RoPE pair evaluations and 128→32 RMS factors per pooled row. Source-level CPU differential tests and gfx1101 build, not GPU timing. |
| MoE prefill | Keep 0–255 expert IDs byte-wide from the router to eligible GPU, mapped-host, and layer-major consumers, including fused histogram/placement. Hoist the shared layer-major sigmoid out of the per-feature work. | For 8K × 40 layers, fused logical ID traffic 30→7.5 MiB, or layer-major D2H 10→2.5 MiB. These are alternative paths, not additive. Layer-major sigmoid evaluations 671,088,640→327,680 in the modeled case. |
| Layer-major experts | A gated H11P route replaces per-expert FP16 dequant/gather/GU/SwiGLU/down with grouped execution, reusing scratch and waiting at the group boundary. Preserve expert selection/order and FP32 scatter. Return explicit statuses for failed copies and table/shape checks. | 84,608→20,109 waits across 2,112 synthetic staging schedules. This is not a wait-time measurement. H11P may round differently; output and quality checks are mandatory. |
| Q6_K head | On the existing 2-bit shortlist, use pinned host-shape evidence without rewalking the weights; fold redundant weight fetch requests into owners. Separate fusion of stable bucket rank and exact Q6_K rescore. Existing shortlist size and T gate unchanged. | 384→216 logical requested bytes per Q6_K block in the owner path; gfx1101 compiled weight loads 5→1. Bucket fuse 4→3 launches. The separate cooperative P1 arm removes 10,429,440 modeled bias dot4s at T=3 with +1,152 B LDS, +2 VGPR and no added barriers. The underlying 2-bit screen remains approximate; equality to full-vocab greedy or stochastic sampling is not claimed. |
| DFlash2 context/restore | Batch FC/KV context updates within existing 64-row scratch; fuse position inputs and remove duplicate position/tag writes without changing log or attention order. Fix stale tag publication and run the Swift KV shape in parity tests. | For one 64-row context chunk, FC 8→1 and five-layer KV 40→5 projection launches; restore of 2042 rows: modeled 2816→352 for those groups. Device parity and timings pending. |
| DFlash2 host history | Store Swift codes and scales together, initialize validity only, and copy only surviving published rows on a fork or rollback. | Avoids 576 KiB of initialization at each 256-row Swift allocation (18 MiB at 8K) and cuts four allocations to two. Sparse host replay checked; GPU speed not inferred. |
| MTP prefill | Compact the prompt position/step packet, including direct pinned writes; E-4 replaces three metadata D2Ds with one Wave32 unpack. Keep mapped-path synchronization. | T=3 with 8192 live rows: 688,128→54,616 logical metadata bytes. Host differential, gfx1101 compilation; not a GPU measurement. |
| PLE and GGUF | Reuse partial and prefetched window rows, skip already-decoded misses, collapse duplicate requests, pass the exact packed representation through stream gather. Avoid needless prompt dictionaries and reject malformed row extents/types. | PLE example 64→40 requests. 4096-row raw staging 32→8.5 MiB in the tested streamed case, before duplicate reuse. Real host reader and DirectFile fixtures; no SSD bandwidth/latency claim. |
| Tokenizer | Exact ASCII-decimal fast paths for encode and count; preserve token IDs, quoted/special spans, and Unicode fallback. Legacy Swift packs read at most 8 KiB of the first native GGUF for identification, not full GGUF validation. | Same tokenizer from pinned [Swift metadata](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf). Paired warmed cloud-CPU medians: 120k digits encode 97.3→2.7 ms, count 102.1→0.18 ms; numeric JSON 159.9→52.4 ms and 164.4→44.0 ms. Short Japanese unchanged at timing resolution; one plain-ASCII prose fixture was slightly slower (43.5→43.8 ms encode, 45.1→45.9 ms count). This does not change decode token count or show a GPU throughput gain. |

## Measurement changes

The in-place queue requires exact weight hashes, drafter identity, a pinned binary, native model-pack and runtime route evidence, GPU identity/visibility, and continuous swap evidence. It compares exact output evidence before timing, rejects early EOS as a shorter workload, checks time bounds, and makes clean versus traced 8K schedules agree, including per-bin verifier work. Prompt shaping and repeated ID/STRP validation are cached only for matching comparison identities. Synthetic 22-arm/66-case fixture: prompt shaping 66→3, drafter-ID and STRP-rank checks 66→1 each.

## Run physical comparisons independently

Start with the same commit, ROCm, clocks, RX 7800 XT, exact Swift shards/PLE/drafters, prompt IDs, context budget, seed, and cache residency. First pass the relevant tests on the board (skip is not pass): `hip_pf_qsa_index_tail`, `hip_prefill_moe_metadata_parity`, `hip_prefill_h11p_products_parity`, the applicable `hip_prefill_route_tiles_*`, `screen_df2_parity_*`, `mtp_serial_meta_parity`.

| Arm | Flip only | Fixed controls and required route evidence |
| --- | --- | --- |
| QSA index | `--arm qsa-index-wave` in `tools/bench_swift_q4lite.py` | Fresh single ≥8191-row chunk, fixed slots, no decode-trace; ten completed layers and native GPU receipt required. |
| MoE ID width | `--arm pf-swift-lm-id8` (LM only), `STRATA_PF_SWIFT_ID8=0/1` manually for fused or mapped | Compare fused, mapped (`STRATA_PF_MOE_DIRECT_IDS=1`), and LM separately. The LM arm witnesses all 40 layers and the exact readback lengths. Manual runs need `STRATA_PF_KV_AB_PROBE=1` and `Swift ID8 mode=` on matching layer/row/path. |
| LM gate | `--arm pf-swift-lm-gate` | Same one-superchunk LM shape and 40 completed layers at 8K, fixed placement. |
| LM grouped H11P | `STRATA_PF_SWIFT_LM_H11P=0/1` | `STRATA_LM_HIP=1 STRATA_PREFILL_LAYER_MAJOR=1 STRATA_PF_MOE_FUSED_DEQUANT=1`. `Swift LM H11P mode=` for the same eligible FP16 expert layers. Check quality separately for rounding. |
| Swift head | `STRATA_SWIFT_SCREEN_ROUTE=0/1/2/3`, one pair at a time | `STRATA_HEAD_SCREEN_2BIT=1 STRATA_HEAD_SCREEN_WAVE_RESCORE=1 STRATA_AB_DECODE_PROBE=1` and existing admission. Require matching `swift_route=`; trace shows same shortlist width. Mode 3 also needs `STRATA_HEAD_SCREEN_X_CACHE=1` and T=3..6, and retains the old rescore. |
| DFlash2 context | `--arm df2-context-grid` (fresh only) | Fixed native Q4_0 5-layer DFlash2 with `--df2-pack`, `--df2-cap 4\|6`, and 1025–8193 prompt IDs. Verify completed FC/KV grids and fused-position tiles, not just the requested mode. The arm disables the host ring log on **both** sides to isolate fresh context. It does not qualify restore or continuation. |
| MTP packet | `--arm mtp-prefill-packet-mapped` or `--arm mtp-prefill-packet-e4` | Each compares only the compact metadata in one sync policy. Native Q4_K MTP, 95,324 draft IDs, fixed T=3 and 65–8193 prompt IDs. Require the complete row/word packet and identical speculative work. |

The five runner arms above take `--inplace-receipt`, `--receipt-root`,
`--expert-cache-slots` and `--decode-wall-receipt`; use untraced timing with
identical commands. The LM arms need exactly 8193 input IDs for 8192
conditioning rows, resident INT8 KV, and the full R arena in VRAM. Their
reports require exact logits for every logged quality row as well as timed
output IDs. A small DFlash2 tail of 1–8 rows deliberately keeps the old
FC/KV path and is disclosed by the receipt. Off-by-one conditioning,
different routes between arms, partial layer coverage or fallback are
not measurements of the candidate.

Reject a fallback before reading the speed. Then rerun with receipts off (same schedule), use balanced warmed repeats on short Japanese/code, fresh 8K, and native 32K + 8K continuation. Compare exact stream/continuation IDs where claimed, Needle and quality for rounding/approximation, TTFT, prefill, total wall, late 1K-bin decode, VRAM and zero swap. Compose only individually demonstrated wins; qualify the combined settings separately for long context and 24-hour stability. No R34 GPU throughput number or default promotion follows from the cloud evidence.
