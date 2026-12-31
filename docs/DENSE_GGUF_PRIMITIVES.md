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
