# Swift prefill: exact router handoff and staging reductions

The experimental routes have no new GPU arithmetic. They target the full
single-device native Swift IQ3_XXS roster on gfx1101 / Wave32 and are off
unless explicitly selected. They do not change split-device behavior.

## Mapped layer-major router egress

`STRATA_PF_SWIFT_LM_ROUTER_MAP=0` keeps the baseline device router slabs and
readback DMAs. Set `1` to direct the ID output to the existing pinned host slab,
or `2` to route both IDs and FP32 weights directly to their host destinations.
If the device-weight experiment is requested, mode 2 preserves the weights'
device slab and may direct only the IDs. A failed mapping/allocation falls
back. The previous device slabs remain allocated, so this is not a VRAM
capacity claim. A packed ID8 plane still reserves the same space before
weights. Sub-chunk offsets are unique, and overlapping mapped writes do not
occur. The same stream synchronization checks completion before consuming any
ID or weight; the error guard drains work before returning. This follows the
[HIP mapped memory visibility contract](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html).

For a single 8,192-row super-chunk with all 40 Swift MoE layers, the ID arm
replaces 40 explicit D2H copies (10 MiB of int32s, or 2.5 MiB with ID8). The
FP32 weights arm replaces another 40 copies (10 MiB). Under mode 2, the same
data still crosses PCIe as mapped GPU stores; this is not a PCIe byte savings
claim. It does avoid each mapped plane's former device-slab write and DMA
source read. These stores may be slower than DMA on some hardware.

## Demand-only identity rows

`STRATA_PF_SWIFT_MMQ_IDS_LAZY=1` enqueues the existing identity initialization
only at the first real local MMQ or staged-I8 user on the same stream. A
32-bit padded table, when demanded, still has every element initialized; the
device's MMQ padding invariant is unchanged. No initialization state is
reused across borrowed arenas, prompts or stages. This is one omitted launch
and 73,856 int32 stores (295,424 logical bytes) when the provisioned
chunk is 8,192 and the walk never demands the table. A walk that does demand
the table still writes it once. Control is unset or `0`.

## Host prefetch cleanup

Build the same pending expert jobs directly in resident/pinned visitation
order, without first allocating and traversing a second list of expert IDs.
When every expert is already resident or pinned, even the temporary job
vector stays unallocated. An empty staging generation needs no explicit
stager finish stores/wake; any actual work and any interrupted request
still drain through the scope guard. No expert upload order changes.

## Verification and hardware gate

The host fixture `engine/tests/swift_lm_router_handoff_test.cpp` checks
int32 and byte layouts, FP32 bit words, sub-chunk offsets, untouched padding,
capacity and missing aliases. Existing `lm_walk_rule_test` and
`mmq_ids_margin_test` cover ordering and identity demand, respectively.
`hip_prefill_moe_metadata_parity` additionally compares the actual GPU
router's IDs and full-weight bits for both mapped planes with poisoned
guards and explicit stream fences. Skip 77 is not a parity pass.

Use identical physical RX 7800 XT setup, binaries, exact Swift bundles,
placement/clocks, prompt IDs, prefill chunk/S and all other controls.
Verify `STRATA_PF_KV_AB_PROBE=1` shows actual map mode and altered readback
bytes, or actual identity launches/entries. Run proof and timing separately;
disable receipts for alternating warm ABBA at short, fresh 8K and 32K with
continuation. Check TTFT, full wall time, exact IDs, Needle, zero swap/spill and
physical PCIe/timing telemetry. Select map 0→1→2 and lazy 0→1 in isolated
arms; don't treat the hypothetical DMA/write reductions as measured speed.
