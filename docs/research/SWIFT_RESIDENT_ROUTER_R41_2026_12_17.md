# Swift verifier: exact resident router plans

Two independent opt-in changes for Linux ROCm gfx1101 / native Swift
IQ3_XXS, K=8, 256 experts. Reference configurations remain unchanged.
The candidate switches are read at verifier initialization and default OFF.

- `STRATA_SWIFT_T1_ROUTER_PLAN=1`: for full-stage, solo T=1 and an
  all-resident graph, one 32-thread workgroup runs the existing Wave32 FP64
  router and its expert-placement plan. It preserves the T1 projection,
  deterministic ordering, weights, original router hooks and invalid
  resident-slot error path. Old, decoupled, logit-first or fast-exp router
  settings reject the arm and take normal dispatch. Removes one graph node
  per eligible layer (40 per eligible token). This does not make experts
  resident or change the VRAM policy.
- `STRATA_SWIFT_RESIDENT_PLAN_MASK=1`: in solo verification groups with
  4–8 rows, use an exact two-plane membership mask per expert for the
  GPU-resident entries. With 8 rows, the old planner's 4,096 ID comparisons
  become 512 LDS zero stores, up to 64 member-bit ORs and rank/count
  operations. Both full residency and the existing on-device partial
  hit path are eligible. Invalid slots still stop the full-resident
  plan; partial hits still exclude misses and do not change the CPU
  doorbell path. Group order remains the experts' first appearance;
  token/rank rows inside each group remain ascending.

Neither arm changes router K or prunes experts, and neither is enabled for
a split, pipelined or batch graph. The mask arm does not replace a
pre-existing fused router plan or Swift middle-layer pruning; it leaves
those paths alone. A mask launch only replaces a launch, not an additional
graph node; its benefit is removing a scan, not removing a kernel.

## Physical A/B

Pin ROCm, gfx1101, Swift GGUF, expert cache and exact model/draft hashes.
Run each switch separately, maintaining the same expert-cache policy.
For T=1, require the capture graph's one-wave resident router/plan and
one fewer node per admitted layer; the all-resident path must actually
run. For repeated or speculated expert IDs, keep the existing
`STRATA_FUSE_ROUTER_PLAN=0` when comparing mask vs old standalone plan;
test both full residency and a controlled device-hits run. Confirm the
native graph names or dispatch trace rather than assuming a requested
flag was accepted. Compare same-prompt token IDs and accepted tokens per
window before comparing short and long decode. Measure actual latency
and use the A/B controls; finite CPU case coverage and statically
compiled kernels alone do not demonstrate a faster physical GPU.
