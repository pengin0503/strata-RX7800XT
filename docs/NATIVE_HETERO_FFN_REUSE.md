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

## Memory and transfer preflight (native relay)

The native entry point also uses `HeteroExecutionShape` before initialization:

* The physical AMD VRAM total caps the configured policy budget; snapshot
  resident VRAM is subtracted. CUDA chooses the compatible visible sm_86
  device with most actual free VRAM (ties preserve enumeration order).
  Restrict visible CUDA devices with CUDA_VISIBLE_DEVICES. Other architectures
  are not routed into an sm_86-only implementation.
* Each feasible split pays its two live input/output slots and intermediate
  scratch allocations. The 384 MiB legacy reserve remains a floor, not a
  fixed size for every hidden dimension. The separately selected Q6_K head
  pays its full upload peak. Actual allocation may still fail due to concurrent
  VRAM use, allocator fragmentation, or driver overhead.
* Device raw FFN repack scratch now tops out at 4 MiB instead of a second
  raw matrix. Each chunk contains whole groups of eight rows, repacks into
  its original Tile8 byte interval and serializes scratch reuse with the
  same CUDA stream. The two pinned host slots still pipeline staging.
  For H=4096, I_nv=6656, a full Q6_K temporary used 21.33 MiB; the new
  bound is 4 MiB. This is an allocation reduction, **not** a measured
  loading or inference speed gain. LM head uses its separate chunked loader.
* Input/output staging and GTT relay allocations must fit the existing
  available-host/cgroup pin budget; no pageable or SSD substitution is used.
  This is not proof that the whole OS has swap disabled.
* For AR at an unseen intermediate width, the planner's seed estimates
  per-token weight reads at 624/360 GB/s and serialized relay bytes at the
  measured stable 3.19 GB/s Gen3 x4 rate. It clamps that estimate to feasible
  capacity and retains the original measured 78-block settings. The
  estimate is deliberately optimistic and cannot model latency, layer
  variance, compute or overlap. Compare AMD-only against the candidate on
  the target board. Speculative verify retains the scaled reference share.
* Startup prints predicted FFN relay bytes for AR, Verify16 and the configured
  prefill tile, separately accounting FP16 and FP32 returns. These are
  whole-layer payload predictions, excluding LM-head/other traffic;
  they are not profiler timings or a claim that Prefill throughput is
  memory-bound. No new route has been physically timed here.
