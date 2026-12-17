# Swift prefill: direct native embedding to residuals

`STRATA_PF_SWIFT_EMBED=1` fuses the in-place GGUF CPU-mapped or VRAM embedding
gather with the four residual stream copies. The per-format FP32 dequantizer is
the same as the original `iq_embed_rows` kernel. One Wave32 block stages its
256 values in 1 KiB of LDS, then copies the same words to the four streams.
Token IDs, original embedding placement, downstream equations and content of
the four residuals do not change. A full native Swift IQ3_XXS roster and
gfx1101/Wave32 are required. Split stages, picture input and nonmatching models
keep the original path. Unset (or explicit 0) keeps the original path.

`STRATA_PF_SWIFT_EMBED=2` is a separate comparison against mode 1. It may
also avoid duplicate token-row decodes and mapped table reads in a chunk.
It uses one existing int32 per input row: a nonnegative index is an anchor's
vocabulary ID; a negative value complements the prior anchor's row index.
The first launch decodes anchors; the second reads the first residual stream
of each anchor and copies it to the duplicate's four streams. No concurrent
writer touches an anchor during expansion. There is no new device arena or
extra descriptor upload. The plan uses up to 256 KiB of re-used CPU scratch and
only activates on mapped tables with ≥512 rows and at least half duplicate
IDs. Sparse repeats, VRAM embeddings and unavailable plan scratch keep mode 1.
These thresholds are conservative trial policy, not hardware-tuned choices.

## Logical work, not hardware throughput

For 8,192 processed tokens at width 2,048, mode 1 removes 64 MiB of
intermediate global writes and 256 MiB of source load operands from the old
four-stream copy (64 MiB of distinct source cells). The final residual writes
remain 256 MiB. Physical DRAM bytes may be much lower due cache/coalescing.
Embedding work changes from two launches to one, after one unchanged upload.
The existing FP32 scratch allocation is retained because it also holds later
block outputs.

Mode 2 has two launches and adds one 8 KiB anchor-read operand per duplicate.
For a purely illustrative Q6_K embedding with 8,192 tokens and 2,048 unique
IDs spread within one chunk, 49,152 of 65,536 dequantizing workgroups exit
without reading their table rows. Logical table payload falls from 13.125
to 3.28125 MiB; the expand launch reads 48 MiB of anchor operands. Total GPU
launch dimensions and actual PCIe/cache traffic are different quantities.
No speedup is inferred from this model.

## Board gate

Run `hip_prefill_native_batch --swift-embed` on RX 7800 XT: full-word equality
of all four planes and output canaries for Q8_0, Q6_K, IQ4_NL, IQ3_S and BF16.
The fixture includes signed zeros, special FP values and ragged 4,097-row
chunks. It returns 77 if the device is unavailable; a skip is not parity.
The host planner test is standalone:
`c++ -std=c++20 -O2 -Iengine/include engine/tests/swift_prefill_embedding_test.cpp -o /tmp/swift-embed-plan && /tmp/swift-embed-plan`.

Pin binary, exact Swift GGUF and actual embedding type/placement, prefill
geometry and clock cap. Compare 0→1 and 1→2 separately with
`STRATA_PF_KV_AB_PROBE=1` first to verify `requested/actual/decoded/mapped`;
turn the receipt off for warm ABBA. Use short JA and code prompts and 8K/32K
fresh prompts in normal and layer-major modes. Compare exact IDs, TTFT and
wall time, PCIe/GTT/swap/VRAM telemetry, 32K Needle and continuation. Include
a high-repetition prompt to exercise actual=2 and a diverse prompt to check
fallback overhead. Neither mode is default-on.
