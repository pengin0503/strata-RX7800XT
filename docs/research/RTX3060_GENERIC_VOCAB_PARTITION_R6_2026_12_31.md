# Generic native CUDA/KFD vocabulary partition (R6)

Base `cf59a43ff66f03ab562ad1dc972d41d844e2d6d1`. No physical speed or
numerical equivalence claim for newly admitted models. New flag:
`STRATA_CUDA_SM86_GENERIC_LM_SPLIT=1` (default OFF).

The measured 202048-row Glimmer Q6_K head retains its existing 65/35 route.
Other native KFD model vocabularies can reuse exactly the existing AMD
Tile16 Q6_K argmax and RTX3060 Tile8 Q6_K argmax, with complete disjoint
vocabulary coverage and stable original token IDs. Require exact canonical
GGUF output tensor geometry, argmax-only mode, and available pair-reduction
kernel. Never change `--dump-logits`, `STRATA_KFD_NO_LM_SPLIT`, or DFlash2:
its draft head currently uses the AMD prefix and a new split would narrow
its candidate vocabulary/alter acceptance. Other native model-admission
contracts remain unchanged.

For each possible FFN k, AMD head capacity gives the upper prefix limit;
CUDA head capacity and host pin reserve impose a monotone lower prefix
limit. Binary search gives the exact feasible interval in 128-row units,
which also aligns the remaining CUDA suffix to 32 rows. For each feasible
interval, compare the two adjacent aligned rows around the nominal
weight-read + Gen3 x4 activation/result wire balance. Prefer the existing
calibrated FFN block seed (or explicit requested k), never moving farther
from that seed than a feasible incumbent unless the explicit AMD row
request selects a different arrangement. A capacity-feasible baseline
also rejects auto candidates whose nominal LM stage is not better; if the
baseline cannot fit, the split may be accepted for capacity. This is a
candidate estimator, not a GPU speed prediction: 624/360 GB/s nominal and
3.19 GB/s stable measured PCIe are not end-to-end inference rates. Exact
`HeteroSplitPlan` reserves, LM resident bytes, upload/partials scratch and
host pin ceiling are all enforced. No implicit SSD or swap.

New-host tests exercise 32768..320000 vocabulary sizes, exact force
parameters, overflow and no-fit negatives, and exhaustive comparison to
all legal k/prefix pairs in 54 asymmetric small-capacity fixtures. The
CUDA-enabled native KFD translation unit is syntax-checked on Linux;
existing acceleration kernels are reused without changing their arithmetic.

## R20: joint native FFN + vocabulary planning

Set `STRATA_KFD_HETERO_JOINT_PLAN=1` to compare joint placements during
native two-GPU AR decode. Default OFF. A feasible legacy 202048-row
placement remains first choice. The planner now reserves its actual CUDA
head weights, staging, scratch and pin-safe RAM **before** committing the
FFN geometry. If the historical LM split is impossible, a fully AMD LM
head can still be paired with CUDA FFN; a rejected LM route no longer
disables its optional head screen. The opt-in can additionally try other
aligned vocabulary partitions that fit both GPUs and the remaining
pin-safe host budget, without the historical fixed 2 GiB proxy. DFlash2
still cannot select an arbitrary new vocabulary partition, and a logits
dump or explicit no-LM-split never uses the split-head path.

For each feasible FFN block count, minimize the nominal LM stage time as
above, then compare the **sum** of FFN and LM stage times against the
actual unsplit-head baseline. A closer FFN seed is not necessarily the
faster complete step. The FFN estimate is the larger of AMD weight-read
time and CUDA weight-read time plus Gen3 relay time. These are placement
estimates only, not measured overlap or tok/s. No automatic SSD/swap
path or model-name veto is added.

A host exhaustive oracle over 81 combinations of budgets and geometries
found 45 split-head optima; 9 had a better nominal objective than the
older distance-first choice. A separate tight-capacity fixture preserves
an explicit 4-block FFN partition by using at most 65536 AMD LM rows
instead of an infeasible 131328. Neither result is a GPU speed claim.
On hardware, compare OFF/ON with identical GGUF and prompt, stable
placement/pin limits, hashes/quality, wall time and zero swap; qualify
short decode, long prefill and late decode separately before promotion.

## Successful production CUDA launch receipts

Set `STRATA_CUDA_SM86_RECEIPTS=1` in **both** sides of controlled A/B.
Default OFF. The actual native FFN kernel dispatch branches count eligible
opportunities and selected FUSE_Q45_M1 / CP_ASYNC_MT1 kernels. A graph capture
stores the counts as metadata; it does not count as a run. Direct/pinned/
chunked calls and graph replay aggregate only after successful GPU launch,
D2H and synchronization. Multi-chunk calls do not publish partial receipts
on error. The process emits one line per flag at normal exit:

```
[STRATA FLAG] STRATA_CUDA_SM86_FUSE_Q45_M1 selected=N eligible=M
[STRATA FLAG] STRATA_CUDA_SM86_CP_ASYNC_MT1 selected=N eligible=M
```

`M>0`, same eligible count in A/B, baseline selected=0 and enabled
selected=eligible are required for an observed comparison. Unsupported
shapes, disabled receipts, capture alone, graph failure and partial pipeline
completion cannot establish that a candidate ran. No instrumentation kernel
or extra synchronization, only optional host counters and a launch-error
check. Graph and direct arithmetic remain unchanged; host tests and actual
nvcc SM86 compilation pass. Physical receipt execution awaits hardware.

## Mixed-device LM head load staging and lifetime

`STRATA_CUDA_SM86_LM_STAGE_PIPE=1` (default OFF) uses at most 4 MiB of
whole Tile8-group device upload staging and two equally sized host-pinned
slots only if a second chunk exists. The same-stream H2D event fences
host slot reuse (rather than waiting for the full pack compute), while the
single device stage remains protected by stream ordering. Existing Q6_K
repacker and final layout remain unchanged. At H=4096, row wire bytes=3360,
V_nv>=4096, old GPU and pinned scratch were each 13,762,560 B. New GPU
scratch is 4,193,280 B and pinned scratch at most 8,386,560 B, savings of
9.125 MiB and 5.127 MiB respectively. Logical input bytes do not change;
load speed and overlap are unmeasured. Shared preflight reports the actual
separate slots and respects host pin ceiling, including generic vocab split.

CUDA LM head resident accounting now includes the FP16 activation, both
partial argmax planes and results (not just resident weights). Rebind first
fences prior stream work, validates final global token ID extent and finite
output multiplier, subtracts prior resident allocation exactly, and refuses
an invalid staging contract before disturbing a valid prior head. Capture
and direct use one LM enqueue recipe, verify every enqueue, always finish
capture, and only install graphs on successful instantiate; failed capture
falls back to the existing direct route, not an incomplete graph. Failed
direct execution fences before pinned reuse and cannot return stale output.
Host geometry tests and the actual sm86 FFN TU pass; hardware not measured.

## Q6-involving fused Gate/Up for sm86

`STRATA_CUDA_SM86_FUSE_Q6_GU=1` (default OFF). Five previously separate
Gate/Up pairs (Q6/Q6, Q6/Q4, Q4/Q6, Q6/Q5, Q5/Q6) now reuse the existing
format-specific scalar/MMA projection arithmetic and SiLU epilogue, avoiding
both full FP32 G/U planes and two kernel launches. This is an independent
common primitive for all compatible native models, not five different
optimizations merely because there are five format combinations. M=1 uses
both exact existing scalar dot orders in one kernel; M=2..32 shares one
FP16 activation staging tile and the existing MMA per-format accumulation
order, with optional pre-existing cp.async for the smaller tile. M>32 uses
8 warp CTA split four per projection: one shared 64-row X tile, one
accumulator set per thread, then reuse the X union for the two partials and
one warp-level SiLU/quant output. This replaced three 255-register spilling
MT4 variants from the initial implementation; final MT4 109–116 registers,
32 KiB shared, no spills. MT1/MT2 123–168 registers, M1 92–93, all no spills.
New paths eliminate logically 16*M*I_nv bytes of FP32 G/U writes and reads
(e.g. 6,815,744 B at 64 x 6656) and keep the existing weights and output
precision. All eligible pairs can also avoid the generic G/U allocations
with the separate compact scratch opt-in. The original 72 measured CUDA
kernels retain their source bodies and identical ptxas resource reports;
new helpers deliberately keep exact per-format operation order rather than
forcing one quant format's order onto another. Host exhaustive ownership,
all format/row admission and finite FMA order tests pass, and all 25 new
kernel specializations compile without spills. Actual output parity and
speed must be measured before promotion. No new GGUF wire format admitted.

The optional `STRATA_CUDA_SM86_RECEIPTS=1` also emits one process line:
`[STRATA FLAG] STRATA_CUDA_SM86_FUSE_Q6_GU selected=N eligible=M`. The same
successful-fence / graph-replay policy applies. It does not count five
format combinations as five distinct performance mechanisms.
Final verification with NVIDIA CUDA 13.2.86 `cuobjdump --extract-elf all`:
compared every original cubin `.text.*` section directly against the final
SM86 object. 72/72 present, byte-identical, zero differences; 25 added
fusion kernels have zero ptxas spills, zero compiler warnings/errors.
This verifies unchanged existing machine code, not physical performance
or new-kernel output equivalence.
