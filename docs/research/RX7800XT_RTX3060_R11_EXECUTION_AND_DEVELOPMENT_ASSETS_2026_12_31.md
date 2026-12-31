# R11 execution, model intake and development assets

Baseline `9f73996e1f65575fa548528eea84787805e62337`, branch
`rx7800xt-opt`. Preserve native AMD KFD/gfx1101 and NVIDIA CUDA/sm_86,
quality, no implicit swap, no new SSD inference offload, and existing
acceleration defaults. Counts are distinct implementation mechanisms,
not kernel variants, tests, edge cases, file moves or documentation.

| Area | Independent mechanisms |
|---|---:|
| CPU quant, artifact readers, tokenizer/loader | 42 |
| Native KFD resource and execution boundary | 26 |
| CUDA and heterogeneous execution | 19 |
| Shared expert runtime, asynchronous ownership | 20 |
| Qualification, build, CI | 23 |
| Desktop host and search/store | 32 |
| Terminal model intake, manifest and HTTP | 21 |
| **Total** | **183** |

## CPU / artifact (42)

MIX1 reader physical section/plane/range, geometry, role/vocab/profile
contracts (10); common quantized dot and activation admission, null,
row/stride/overflow constraints (3); Glimmer weight-map descriptor identity,
typed metadata, exact physical shape/range and redundant scan removal
(14); Tekken bounded regular input, special-marker scan, exact BPE
invariant prefix/suffix direct emission (3); GGUF buffered bulk read,
failed skip position, buffer-toggle integrity, BOOL skip, array
type/count/depth (5); Nemo checkpoint common dtype/geometry, strict index,
safe names/headers, atomic publication and bounded JSON residency (7).

Tekken 262K-byte synthetic sparse CPU comparison 24.451→6.043 ms
(4.05×), special-containing 29.447→6.458 ms (4.56×). Dense
202.288→204.417 ms (near equal); dense with specials 56.546→54.703 ms.
6,000 randomized old/new cases exact. A malformed Glimmer map-path
replacement reproduced old tensor bytes being published under the new
tensor name; reads now bind the actual mapped descriptor. Normal
Glimmer GPU weights are not measured here. CPU dot/act self-test
80+9 tests green; common primitive test 17/17 green.
ARM-specific guard source is included, ARM hardware/cross-compile not tested.

## Native KFD (26)

[Detailed queue/resource review](RX7800XT_KFD_QUEUE_RESOURCE_REVIEW_R11_2026_12_31.md).
PM4/ACE/SDMA admission, actual rptr and staging rollback (5);
resource retirement, queue failure quarantine and VA/VRAM ownership
(8); strict topology/CWSR geometry, GPU ID/IP/memory accounting (7);
HSACO regular descriptor/segment/symbol/VA protection (6).
No GPU kernel source changes for this lane. 14 previously compiled
ROCm 10.2 COv5 gfx1101 code objects/828 descriptors accepted by the
new loader; the unsafe synthetic cases rejected. Host KFD 16 tests.

## CUDA / heterogeneous execution (19)

- [DF2 index and loader](RTX3060_DF2_INDEX_AUDIT_R11_2026_12_31.md)
  (6): checked numbers, complete grammar/tap alias, shape/extent,
  canonical device and ABI-safe initialization.
- [DF2 head workspace](RTX3060_DF2_HEAD_WORKSPACE_R11_2026_12_31.md)
  (4): opt-in screened-head unused scratch removed (95K example 2.59 MiB);
  staged conversion temporary 52.19→2.25 MiB, thread lifetime, bind contract.
- [FFN upload lifetime](RTX3060_FFN_UPLOAD_LIFETIME_R11_2026_12_31.md)
  (6): source extent, resident totals, immutable finalized state,
  DMA/staging retirement and failure propagation.
- [Planner admission](RX7800XT_RTX3060_PLANNER_ADMISSION_R11_2026_12_31.md)
  (3): exact shared kernel axis limits, non-fit scratch overflow,
  LM staging bounds.

CUDA 13.2 sm_86 target compiles on the changed paths. DF2 35 kernel
.text bodies (413,440 bytes) and FFN 294 kernel .text bodies (9,472,512
bytes) match the baseline code-size/SHA multisets. Host allocation and
admission changes can still affect real GPU behavior; no performance or
parity claim until physical-board qualification.

## Shared expert runtime (20)

Worker publication and per-owner lifetime, race and allocation-failure
rollback, exact fallback/wake (6); Linux direct I/O completion ID/IOCB
verification and positive destroy/retire before buffer reuse (2);
Foresight DMA overwrite/drain/queue/verify and immutable antithrash
state (6); Universal H2D and cache fill after enqueue-then-error (2);
ExpertCache ring retirement, owner device, holes in packed piece DMA,
and real-payload scratch sizing (4). Synthetic 8-slot staging with
4096-byte configured slots and 17-byte payload: pinned storage
32,768→512 bytes (8×64B); dense transfer retains its one-copy path.
ROCm 10.2 targeted compilation and actual host/O_DIRECT/ASan/UBSan
fixtures passed. Windows guard source only; not counted as independently
validated Windows operation.

## Verification and development workflow (23)

- Actual compiler, launcher, AR/RANLIB/link tool and generated CMake cache
  identity; safe stable file/lock parsing (5).
- Fast build timer uses the same CMake File API evidence, successful
  pre/post stamps, serialized build root, existing generator and validated
  targets (6).
- CI driver cleans stranded process groups; nested workers share CPU
  budget; respects load_tests/decorated discovery; strict TAP/footer
  summary, rejects fake successful unknown result and avoids unnecessary
  Node reruns (6).
- Actual ROCm compiler/device libraries identity and compiler cache
  profile; compile environment changes, no-swap build-duration gate,
  CMake argument boundary, ledger/handoff regular-file bounds (6).

This does not weaken tests to speed iteration. Explicit build prechecks
and result artifacts distinguish fast development runs from qualification.

## Desktop (32)

Search/storage 20: actual authoritative revision and source inode/stat
identity reconciliation, no stale resurrection or stale overwrite,
bounded startup repair, linear map/set reconciliation, batched stale
removal, changed-message-only FTS writes, rowid deletion, content digest
shortcut, reuse committed envelope, visible-message-only privacy scope,
valid envelope identity, multiple message matching, Unicode scalar
trigram/short token, all-term filter before candidate cap, one SQL join,
stale/deleted filter and detached chat summaries.

Chat persistence/model/launch 12: import-if-absent commit, missing delete
no-op, exclusive temporary ownership and stale versus active pruning,
depth-aware canonical discovery, skip empty/projector/drafter files,
distinct lexical complete shard sets, XDG autostart path, atomic/no-op
autostart, primary safe Exec entry, no-swap recheck across all managed
backends, verified Swift model/sidecar identities and worker preflight,
complete diagnostic-line offload receipt. Old R10 autostart E2E and
chat-store-api inventories pass; 34 new regressions green; 188 of 189
selected tests pass, one missing actual KFD binary receipt skipped;
TypeScript typecheck passes. Integrated subset separately checked.

## Terminal intake, manifest, HTTP (21)

1. Keep broken primary GGUF links in discovery for named, aggregated
   missing-shard diagnostics, while regular-file admission stays strict.
2. Refuse auto-selection from an incomplete capped direct directory inventory.
3. Bound recursive directory queue itself and signal incomplete search
   before selecting a model from only part of the tree.
4. Physical MIX1 prefix/version/extent/identity preflight for explicit
   candidate and direct setup; no model-graph admission implied.
5. MIX1 suffix support across setup, model config, reuse and missing-file checks.
6. Nonblocking descriptor-bound STRATA prefix.
7. STRATA header/section read bound to the actual descriptor, rejecting
   a forged or stale supplied section position.
8. Zstd block type, payload length and declared raw/RLE extent validation.
9. Zstd content/window/block-count budgets before decompression.
10. Exactly one payload frame and only valid trailing skippable alignment.
11. Bounded streaming real Zstd decode and actual content-length validation.
12. Strict manifest JSON without duplicate or nonfinite fields.
13. Typed, nonconflicting architecture/family evidence.
14. Bounded Linux native engine --info output, timeout/reaping and fallback.
15. Duplicate/multiple info records cannot identify the model.
16. Executable, manifest and prefix/preview identity rechecks before
    admitting a family result.
17. Inkling tokenizer reuses the same strict manifest reader rather than
    a separate unbounded decoder.
18. Large fixed HTTP body grows from actual bounded chunks instead of
    requesting the announced entire allocation at once.
19. Peer body-read timeout produces explicit HTTP 408 rather than a
    controller/connection error.
20. Optional Hub Range cache publication never waits on another process lock.
21. Local GGUF glob inventory and lexical sibling expansion are bounded.

R11 source no longer reports missing symlinked shards as an unrelated empty
folder; the direct model path remains available. Legacy tests making
synthetic invalid MIX bytes were updated to a physical prefix fixture,
not a weight execution claim. The Zstd path verifies real compressed and
checksummed sample frames and rejects corrupt tails. The tokenizer and
model intake now share the contract, avoiding divergent interpretations.

## Scope of validation

Actual physical RX7800 XT/RTX3060 GPU numerical parity, sustained bandwidth
and token speed remain unmeasured; no candidate is promoted on cloud
compile evidence. No automatic swap or SSD offload. Build/test shortcuts
are only accepted with matching artifacts/settings and positive receipts.


Integrated checkpoint Python: 1,883 tests, 13 skipped, 9 expected failures,
2 static audit failures caused by the extracted worker class and shared
wire registry replacing duplicate source definitions. Both were updated
to verify the actual production paths and passed in the final tree.
The separate legacy pytest-only wide-opt source-literal check still has
a pre-existing obsolete literal; it was not presented as a new regression.
The repository deduplication policy link is restored. R10 Hardware-Free
CI's CMake failure was independently identified as the outdated
zero-dimension SafeTensors expectation; R11 corrects the test to the
order-independent zero-sized tensor contract and checks real overflow.
Final focused qualification 65 tests/7 subtests, integrated serving
602/732 subtests, terminal intake 193 tests, Desktop 150/1 skip, KFD
16/16 and CUDA-enabled main syntax succeed. Lean compiler was absent
(one actual invocation excluded) and LSan was disabled only for the
cloud sandbox; no CI leak check was weakened.
