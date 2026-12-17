# Native Swift IQ3_XXS GGUF: exact Q8_0 PLE for layer-major prefill

Layer-major prefill previously expanded every 136-byte Q8_0 head row into
512 bytes on the CPU before uploading it. It now has an opt-in path to
reuse the exact Q8_0 image conversion that chunk-major prefill already
uses. No buffer allocation grows; no table is generated, copied to disk
or moved to a new residency tier. The layer order, PLE history,
predecessor IDs, upload stream and per-slot event lifetimes stay unchanged.

| `STRATA_PF_SWIFT_LM_PLE_Q8` | Layout |
| --- | --- |
| unset / `0` | FP32 control (default). |
| `1` | Encoded Q8_0 and fused device image conversion at pinned subchunks of 64 or more tokens. |
| `2` | As `1`, with the existing exact eight-head group dictionary when a 4,096–65,536-token subchunk meets the reuse threshold. Otherwise dense Q8_0. |

Admission requires a Linux HIP gfx1101/Wave32 build, the native Swift
IQ3_XXS expert roster, a single full-model GPU/segment, batched PLE
projections and a genuine Direct Q8_0 table. Pageable, short, diagnostic,
split and unsupported-model cases retain the old layout. Failed gathers
or image launches never report successful candidate coverage.

The dense candidate issues exactly the same row IDs as control.
Logical H2D is 2,176 B/token instead of 8,192 B/token (26.56% of the
control): 17,825,792 vs 67,108,864 bytes over 8,192 eligible tokens. This
also removes CPU-side Q8_0 decoding and the FP32 expansion buffer writes
for every eligible row; the GPU already needs a BF16 or F16 image for
the native PLE projections. The optional dictionary further removes
repeated encoded rows and may not be profitable on low-reuse prompts.
These are route/byte facts, not measured PCIe traffic, SSD reads or a
claimed speedup on the board.

## Board comparison

Pin the same Swift GGUF shards, separate Q8_0 PLE file, context settings,
input IDs, resulting binary and ROCm configuration for all runs. Force
layer-major with `STRATA_LM_HIP=1 STRATA_PREFILL_LAYER_MAJOR=1`, and use
`STRATA_PLE_BATCH=1` and Direct PLE (no CP2 or row diagnostics) on both
sides. Start with `0` vs `1`; only after its parity passes try `1` vs
`2` using a subchunk of at least 4,096 tokens: set `--prefill 4096` on both arms
and keep the layer-major super-chunk (`STRATA_PREFILL_LM_TOKENS`) at least as
large. The super-chunk setting alone does not guarantee a 4,096-row gather.
Use a 32K input that actually runs LM; include both natural long prompts
and a repetitive case for dictionary admission. Do not compare with a
chunk-major treatment.

For discovery add `STRATA_PLE_TRANSFER_PROBE=1` and require one
`strata prefill: Swift LM PLE Q8` receipt per prompt. Require equal
`rows` and `chunks`, with the baseline reporting zero packed/indexed
rows and `bytes = 8192*rows`. For dense treatment require nonzero
`packed`, zero `indexed`, and
`bytes = 2176*packed + 8192*(rows-packed)`. For indexed treatment require
nonzero `indexed` on a repeated-text prompt and fewer bytes than its
dense comparison. Missing receipt, fallback across the whole prompt,
wrong output IDs or failed image launch disqualifies speed claims.
Turn the receipt off for timed ABBA repetitions. Capture TTFT,
prefill, short and late decode, exact IDs, KLD/Needle and no swap/spill.
Keep default disabled until board parity and repeatable speed evidence.
