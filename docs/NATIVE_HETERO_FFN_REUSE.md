# Reusing the RX 7800 XT + RTX 3060 native FFN

This is a component contract, **not** a claim that the Glimmer executable
implements an arbitrary model graph. The caller must implement the architecture's
activation, norms, attention, routing and cache semantics first. Never rename
an unsupported architecture or GGUF quant ID to enter an existing kernel.

* For a new GGUF mixture of implemented formats, use each tensor's actual type
  and dimensions. The joint KFD/CUDA contract in
  `engine/src/kfd_native/ffn_quant_contract.hpp` describes raw storage and the
  activation required by the projection. At present it covers Q4_K, Q5_K, Q6_K,
  IQ3_XXS and IQ3_S, in complete 256-element superblocks. Gate/up and down need
  not share a type. Exact-sized [columns, rows] payloads are checked across all
  FFN layers before CUDA FFN initialization; an unknown type is not Q6_K.
* The SM86 dispatcher retains the IQ3 fused gate/up kernels, Q4/Q5 fused
  kernels where their batch shape is implemented, and separate projections for
  other mixed pairs. Both backends and the relay consult one contract for
  activation representation. Reuse a primitive only when storage, accumulation,
  activation and output agree with the new model. A new *encoding* still needs
  a real decoder/repack + projection on both sides, not just a table entry.
* `HeteroSplitPlan::compute` accepts intermediate width, weight bytes, actual
  device budgets and verify mode, not a filename. For the historical 78-block
  shape it retains the measured Gen3 x4 settings. For other widths it scales the
  reference fraction and clamps to feasible VRAM on both devices. This is an
  **initial hypothesis**, not a measured optimum. A fixed split cannot admit
  the optional head screen if the extra reservation does not fit.
* Qualify a new route against its reference output, then compare AMD-only and
  feasible two-GPU placements on the actual host. Keep the model, prompt,
  context, output length and precision fixed; record prefill, decode, waits and
  memory separately. No host-only result proves a throughput gain.
