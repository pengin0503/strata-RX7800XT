# Swift IQ3_XXS: retain live prefill representations

Both candidates are default-off and limited to the strict native Swift GGUF
roster on Linux gfx1101 Wave32. They skip storage or transport of values rather
than replace the floating-point math. Neither changes the decode path.

## Keep the two existing layer-major residual slots

`STRATA_PF_SWIFT_LM_RESIDUAL_SLOTS=0/1` compares host-backed layer-major
prefill with a route that keeps the live residuals in its already allocated
device ping-pong slots. With only one or two sub-chunks in a super-chunk,
their pointers never alias and both remain live across the entire layer walk.
The initial embeddings write the slots before use; expert compute consumes its
own tables, H and accumulator, not the residual slabs. The next layer reads
each unchanged slot. No intermediate host download, upload or residual copy
event is needed. No extra VRAM is requested.

Three or more sub-chunks share the slots cyclically and must use the stock
host copies. Multi-prompt and pipeline/split runs, and an already fully
device-resident residual arena, are excluded. When *all* possible super-chunks
in this layout fit in the two slots, skip growing the pinned host residual
arena as well. Previously allocated pinned capacity is not forcibly freed.

| Fixed sub-chunk / super-chunk | Host reference | Retained route |
|---|---:|---:|
| 4,096 / 8,192, 40 layers | 10 GiB D2H + 10 GiB H2D; 160 submissions | 0 residual-copy bytes/submissions |
| Four 8,192-token supers, 32,768 total | 80 GiB across both directions; 640 submissions | 0 residual-copy bytes/submissions |
| Host-pinned residual arena on a fresh 8,192-token plan | 256 MiB | No additional residual slab |

This is the logical residual payload, not a change to expert/PLE/KV transfers
or measured PCIe activity. Layer-major numerical behavior itself is not
guaranteed identical to chunk-major; compare only the same layer-major layout.

## Omit dead FP32 stream-mix images

`STRATA_PF_SWIFT_MIXED_IMAGES=0/1`:

- On chunk-major streamed and staged H11P layers, retain the BF16 (including
  the low plane where enabled) and FP16 images. Omit only the unconsumed FP32
  FFN image. The final dispatch rechecks the FP16 route; a capacity miss,
  wide batch, folded/alternate consumer, CPU share, unsupported pair and
  diagnostic inputs keep their old image. The staged int8 fallback now
  quantizes even when FP16 was requested but the actual H capacity would
  make the H11P consumer decline.
- On layer-major, omit the attention half's FP32 image, and also the FFN
  half's on layers whose experts use FP16 inputs. Block-input taps retain
  their reference path. When the entire walk has neither MMQ nor an XA
  consumer, also omit the allocation of the FP32 slab.
- One 8,192-token Swift half omits 64 MiB of logical FP32 writes. The
  compile-time roster has 39 H11P-supported pairs *with the corresponding
  fused-dequant mode* (one IQ1_M fallback); full admission would cut
  2,496 MiB across a single 8,192-token chunk. Actual coverage depends on
  cache, chunk and format policy. An all-FP16 layer-major run omits
  80 such half-layer images for the same 8,192 live tokens. Its arena
  saves 64 MiB for that super-chunk, or 256 MiB for a 32,768-token super-chunk.

## Reproduce the paired comparisons on the card

1. Pin the same binary, assets, input IDs, expert placement, prompt layout,
   I/O width, display cap and clocks in both arms. Do not test the two
   switches together before each passes independently.
2. For residual slots, retain the same layer-major configuration, including
   `STRATA_LM_HIP=1 STRATA_PREFILL_LAYER_MAJOR=1 STRATA_PREFILL_LM_R=host`.
   A fixed 4,096-token chunk with `STRATA_PREFILL_LM_TOKENS=8192` provides
   two slots on full 8K supers and one or two on ragged tails. Validate with
   an extra three-chunk super and a block-input tap control. For the
   separate mixed-images comparison, run an eligible chunk-major H11P arm
   and an eligible layer-major arm; on LM keep the actual super-chunk
   layout and the residual placement fixed to avoid a capacity confound.
3. With `STRATA_PF_KV_AB_PROBE=1`, require matching route and row receipts
   (`Swift LM residual slots` or `Swift mixed images`). Distinguish the
   streamed/staged (`path=stream/stage`), planned LM slab (`path=lm`), and
   actual LM store (`path=lm-store`) receipts. Turn the probe off for
   matched ABBA timing. Confirm exact generated and continuation IDs,
   Needle retrieval, matched-history logit comparisons, TTFT, total
   wall and prefill times, VRAM and zero swap.
4. Host coverage uses `prefill_route_tiles_test`; the production kernels in
   `hip_gr_upmix_exact_q8_*` compare FP16/BF16 images with and without the
   FP32 output (including ragged rows and guards). GPU skips are not
   passes. Dot cloud compilation and host simulation do not establish
   physical correctness, performance, or stability.
