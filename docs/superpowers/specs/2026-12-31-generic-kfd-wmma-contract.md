# Native gfx1101 WMMA and shared-row attention contracts

A model adapter binds exact resolved HSACO symbols to a format-specific slot,
not a name or nominal model-level quant. Keep raw GGUF and Tile16 distinct.
The same five verified packed-format ABIs can be used by another decoder that
validates the full architecture and per-tensor geometry independently.

- `strata/common/gfx1101_projection.hpp`: `prefill_projection` and
  `verify_projection` provide exact grid, threads, split count, dynamic LDS
  and the argument ABI for the supplied layout, activation precision and
  dimensions. Prefill requires FP16 at M=64/128/256/384/512; verification uses
  block-major signed I8 plus FP32 scales for IQ3, FP16 for K-quants, M=16/32 and
  SplitK=1/2/4. `emit_wmma_arguments` serializes the same explicit COv5 data
  and rejects missing required buffers. The caller must allocate the full
  split output (M*N*SplitK floats), perform the corresponding reduction and
  bind actual repacked weights. Plan calls do not allocate or transform tensors.
- Preserve old optional-kernel fallbacks, including different IQ3_XXS and IQ3_S
  PF128 availability rules. Keep fused pair/FFN and specialized LM-head
  selection separate: they have additional graph/precision constraints.
- `kfd_shared_row_attn.hpp`: explicit 32 query / 2 KV, head dim 128, F32 query
  with F16 KV and sigmoid gate, checked same split/combine dimensions, scratch
  views, tree pointers and nonempty bound outputs. The current two-pass emitter
  consumes the plan and retains split traversal order. Other geometry, KV
  precision or attention semantics must use a separately compatible operator.

This is a native execution admission/dispatch primitive, not a new complete
model adapter or a throughput measurement. The legacy prefill/verify emitters'
25 direct dispatch syntax sites become two actual emit sites using the same
serializer; no GPU dispatch count reduction is claimed. Host tests compare
18,000 prefill choices across all sixteen availability masks and matrix
shapes (including N=4096 and N=16384 boundaries), 480 verify ABI/grid
combinations, explicit COv5 address payloads, and negative geometry/input
cases. Shared-row tests preserve 16/64 split order and reject mismatched views.
Promotion of another graph still requires model-level output and board
`tools/rx7800xt_fast_board_loop.py` qualification.
