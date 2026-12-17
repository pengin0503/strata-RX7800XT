# Swift IQ3_XXS native GGUF: R35

Scope: the current native Qwen4 Swift GSQ-RCO IQ3_XXS family on Linux/gfx1101. The baseline is `638da44739cf5fe0b6c636945015b30bb0e1aef6`. Non-Swift model paths, experiment promotion requirements, and the existing performance targets are unchanged.

## Exact host tokenization

The Qwen4 rule sees each ASCII digit as its own numeric match. The newly grouped alternative can skip per-character regex matches even when an otherwise Japanese or multilingual prompt has long ASCII runs. It still routes Unicode numbers (such as `１２`, `٣٤`, `Ⅶ` and `²`) through the original rule. For the current model all ten validated IDs fit in a byte; a byte translation emits the exact same IDs without a dictionary method call per digit. Tokenizers whose digit IDs do not fit take the original mapping, and non-Swift models do not select either change. No prompt text is truncated or rewritten.

Using the [pinned Swift shard metadata](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) and the R34 tokenizer as reference, 512 mixed Unicode/ASCII differential cases matched output IDs, resume marks, and token counts. Twelve paired warmed cloud-CPU thread-time samples per method produced these medians:

| Case | Encode ms, R34 → R35 | Count ms, R34 → R35 |
| --- | ---: | ---: |
| 120,000 ASCII digits | 1.607 → 0.383 | 0.082 → 0.082 |
| Numeric ASCII JSON (153k tokens) | 17.63 → 16.80 | 15.23 → 15.50 |
| Japanese/ASCII-number JSON (204k tokens) | 66.44 → 29.68 | 66.60 → 27.62 |
| Japanese prose (99k tokens) | 4.31 → 4.37 | 6.82 → 6.92 |
| Short Japanese (5 tokens) | 0.0022 → 0.0022 | 0.0021 → 0.0020 |

These are tokenizer-only fixtures, not GPU prefill or generation throughput. Prose and already-grouped ASCII counts did not improve in this sample.

## QSA elastic KV growth

`STRATA_SWIFT_KV_FRONTIER=1` caches each mapped prefix for eligible resident Swift QSA pools. It avoids rescans of mapped prefixes during capacity checks, demand estimation, growth, trim, and mapped-byte reporting. Old map/access/zero/unmap order and data are preserved. A failed map/access/zero/unmap disables the tracker and restores queries against actual mappings. No payload or GPU kernel changed.

Mocked real pool helpers matched 19,200 transitions (including injected failures). In an illustrative 16K→256K sequence with 8K growth steps, ten FP16 QSA layers and 2 MiB chunks, the four growing-path scans no longer probe 158,400 old mapped chunk entries. A theoretical 1M extrapolation is not a board-fit FP16 configuration. These are not wall-time or VRAM reductions. For a real comparison use the same resident elastic configuration with the flag absent and then `=1`; `STRATA_SWIFT_KV_FRONTIER_PROBE=1` must report the Swift pool. Verify both the full growth path and repeated shrink/regrow with identical output IDs, no unexpected map failures and no swap. Compare host launch/resize wall time separately from GPU decode speed.

## DFlash2 deferred replay

`STRATA_DF2_CATCHUP_64=1` uses a 64-row GPU landing tile when a compatible Swift drafter has been held back by serving-slot contention. Preserve absolute positions, wrap order, ring tags and retained suffix. Refuse an invalid contiguous host write that would overrun the end of the deferred ring. Keep the old 8-row replay if the optional allocation is not affordable. The new landing costs 2.5 MiB per admitted slot, plus the existing context scratch if not already allocated.

At 2,047 rows the modeled H2D tap calls drop from 256–257 to 32–33, metadata copy calls from 256 to 1, and D2H log copy calls from 512 to 64 when host logging is used. Byte volume is unchanged. The per-tile stream completions become one terminal sync plus 30 necessary slot-reuse fences when logging. Test with identical drafter/board and `STRATA_DF2_CONTEXT_GRID=0` on both sides. Require `STRATA_AB_DECODE_PROBE=1` with `deferred replay mode=1 ... tile=64`, compare ring K/V and tags with the stock path, then reproduce contention/recovery in serving and compare exact output IDs and wall time with receipts off. This is not a claim about uncongested single-slot decode.

## Other runnable comparisons

See the separate [layer-major PLE Q8 guide](SWIFT_LAYER_MAJOR_PLE_Q8_R35_2026_12_17.md) for its 0/1/2 control and route/byte receipts. At 8,192 eligible rows the dense device conversion sends 17 MiB instead of 64 MiB logically, without requiring the host to expand Q8_0 to FP32. This is independent from the tokenizer and the KV growth control.

The [R34 board checklist](SWIFT_NATIVE_GGUF_R34_2026_12_17.md) now links the five corresponding `bench_swift_q4lite.py` arms: fresh DFlash2 context grid, mapped and E-4 MTP packets, and the two Swift layer-major ID8 and gate paths. They reject route fallback, incomplete layer or row coverage, and output/quality mismatches before using wall times. The deferred replay, indexed PLE, and elastic KV controls above still require their own board runs.

## Q6_K output head

The Swift-only row-ordered output head transposes one disjoint row at a time on gfx1101. It uses the existing allocation and does not perform the host round trip that the legacy in-place packing needs. For 248,320 rows of 1,680 bytes, the modeled startup removes a 397.9 MiB D2H transfer and an equal-sized H2D transfer, and avoids about 795.7 MiB of transient host arrays. No startup wall time is claimed; the change trades the transfer for a GPU transpose. Once any in-place write has started, an error invalidates the head instead of dispatching a raw reader over partially transformed weights.

The row layout is an ordinary-decode comparison only. A DFlash2 request retains raw weights because it still has raw-weight consumers. For the pair hold `STRATA_Q6_PACKED=1 STRATA_Q6_PACKED_INPLACE=1 STRATA_HEAD_SCREEN_2BIT=0 STRATA_MMVQ_IL=0` fixed, vary only `STRATA_SWIFT_Q6_PACK_ROWS=0/1`, require the completed gfx1101 receipt and the matching head dispatch variant 66. Compare setup time separately from steady-state decode. Then, with row packing on both sides, isolate `STRATA_SWIFT_Q6_PACK_ACT_CACHE=0/1` for T1; variant 67 proves the add-on actually ran. The new CTests `swift_q6_row_pack_serial`, `swift_q6_row_pack_tsum`, and `swift_q6_row_pack_cache` cover the device paths on a compatible board. Both selectors are off by default.

## Prefill buffer lifetime

Two independent default-off changes skip unconsumed FP32 mix images and keep up to two live layer-major residual subchunks in their pre-existing device slots. At 8K × 40 layers the retained route avoids 10 GiB of logical residual copies each way (160 submissions total) without growing the GPU allocation; it does not reduce expert, PLE, or KV traffic. See the [paired comparison guide](SWIFT_LM_RESIDUAL_AND_MIXED_IMAGES_2026_12_17.md) for matching layouts, fallback controls, and tests.

## DFlash2 handoff correctness

Swift solo/batch slot handoff now materializes deferred source state, discards the old receiver's pending state only after a successful copy, and retains the source's pending taps when it is still an active checkpoint donor. A partially failed device copy invalidates the destination ring. The host regression covers both directions and failure handling. The device fixture uses separate stock and candidate allocations so old bytes cannot conceal missing writes, requires actual 64-row replay on a compatible board, and tests the deferred suffix during handoff.
