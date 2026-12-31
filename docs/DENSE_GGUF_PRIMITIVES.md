# Extending shared GPU dense projections

The CUDA/HIP engine's dense loader, byte planner, multi-column decode dispatch and
prefill expansion use `engine/include/strata/kernels/dense_formats.def`. It is
not a model support list. A recognized GGUF block layout alone does not make an
operation executable; e.g. expert-only encodings are not admitted automatically.

* Reuse the reader's wire ID and layout in `strata/artifact/gguf_block_geometry.hpp`.
* Register a concrete Q8_1 dot and expansion: `flat` means contiguous FP16/FP32
  only; `group` adds BF16 and padded FP16; `wide` additionally has an aligned
  8-value kernel. Keep specializing existing kernels where possible. The
  generated switches call kernels directly and preserve device-specific selection.
* Independent new trial formats need their own opt-in, host reference and GPU
  parity. Never admit by filename or enable other formats under the same toggle.

Q4_1 (32 values / 20 bytes) combines the existing affine dot with a grouped
FP16/BF16/FP32 expansion, including strided FP16. It is off by default. On a
CUDA/HIP build with the parity targets enabled run
`STRATA_DENSE_Q4_1=1 ./native_dense_parity --only=Q4_1` (no model),
then compare the same model and inputs with/without the switch. This applies
only to shared dense projections, not to every operator, the AMD native KFD
scheduler, or every model family. It does not establish a speedup on either GPU.

Q2_K (256 values / 84 bytes) now has an independently gated dense route
(`STRATA_DENSE_Q2_K=1`): existing Q2_K × Q8_1 integer dot plus exact FP32,
FP16/BF16 and padded FP16 group expansion. Qualify it with
`STRATA_DENSE_Q2_K=1 ./native_dense_parity --only=Q2_K`. Both Q2_K and Q4_1
remain off until their own board tests pass; each selector is strict.

## Expert and embedding operators

`strata/kernels/iq_format_list.hpp` is the GPU registry of the 27 IQ operator
encodings, including K-quants, trellis and BF16. Each row specifies the wire
type, GPU packed struct, concrete flat dequant function, and separate
gate/up, down, MMVQ and general dequant capabilities. Do not infer a new
capability from wire geometry. All rows support embedding; Q6_K's generic
dequant/expert roles are compile-gated. Both dispatcher and host checks
derive from the same list. Compile-time block-size and element-count checks
guard its GPU implementation against the reader. The same overflow-checked
expert blob calculator handles both admission and allocating/uploading
`[gate|up|down|optional NVFP4 scale tail]`. Invalid/partial rows return zero
bytes rather than truncation. The arithmetic of the existing kernels is
unchanged.

Run the model-free CTests `iq_format_contract_on`,
`iq_format_contract_off`, `dense_format_contract_q2_k` and
`native_dense_q2_k_parity` (latter requires GPU). The CPU tests compare each
IQ wire size to the independent scalar codec table and cover mixed expert
layouts with/without Q6K experts; native GPU parity tests are still mandatory
before changing defaults.
