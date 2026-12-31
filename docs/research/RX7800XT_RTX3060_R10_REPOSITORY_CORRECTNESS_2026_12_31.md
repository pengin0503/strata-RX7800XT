# R10 whole-repository correctness and reusable fast paths

Baseline: `03f39131cf3e54cd3d0041763f1a2a56336cc9a8` on
`rx7800xt-opt`. Preserve quality, native gfx1101/KFD and sm_86/CUDA,
no implicit swap or SSD offload, and existing acceleration defaults.
The counts below are independent implementation mechanisms, not tests,
branches, kernel variants or files. Host fixtures/compiles do not establish
actual GPU throughput or numerical behavior on the physical boards.

## Ledger

| Area | Independent mechanisms |
|---|---:|
| Model wire/load/tokenizer/CPU quant | 30 |
| KFD, HSACO, command execution | 22 |
| CUDA and heterogeneous execution | 22 |
| Mixed IPC, conversation state and cache ownership | 18 |
| Build, benchmark, qualification | 25 |
| Desktop and managed inference host | 24 |
| Serving, native helper and model intake | 24 |
| **Total** | **165** |

### Host model and quantization (30)

- Strict Lite SafeTensors physical tensor byte size, overlap, file extent,
  decoded Unicode/standard escapes, skipped JSON scalar grammar, bounded
  shape rank, duplicate metadata and empty names; descriptor identity;
  nonblocking regular-file-only and NUL-path admission shared across
  loaders; order-independent zero-size geometry.
- GGUF discarded string bounds, strict bool including skipped arrays,
  overflow-safe array byte counts and impossible metadata count rejection.
- Base64 zero-copy input path when no whitespace, canonical pad bits,
  failure does not expose a parsed prefix; Tekken duplicate rank/special
  name/ID checks and minimum single-byte alias rank. Empty reserved
  special-token slots remain compatible and are not registered.
- Glimmer duplicate/mistyped tokenizer metadata rejection, exact BOS/EOS
  vocabulary membership, token-type cardinality.
- Native .strata frame/trailing-data validation (permitted Zstd skippable
  alignment retained), bounded manifest decompression window, no partial
  expert/section results, null destination guard; safe artifact dequant
  decoded-row extent and common wire geometry.
- Generic CPU Q8_0/Q8_1/Q4_0 finite extreme saturation before conversion.
  160,000 ordinary scalar/AVX512 comparison cases remained byte-exact;
  quant self-test 80 dot + 9 activation tests passed. The proposed
  Q8_K combined sum loop was rejected (39.670→50.968 ms), not counted.

### Native AMD execution (22)

See [KFD execution-boundary review](RX7800XT_KFD_EXECUTION_BOUNDARIES_REVIEW_2026_12_31.md).
ELF/code-object/architecture and load/relocation bounds (8), exact module
binding and safe dispatch (5), SDMA actual fence/ownership and range
checks (5), typed kernarg and physical IB alias bounds (2), PM4 ring
capacity/replay stream validation (2). Real ROCm 10.2 produced 14 gfx1101
HSACO, 828 descriptors validated; 28 manifest/optional binding checks.
Existing GPU kernel source unchanged. Host KFD 13/13 passed.

### CUDA and dual GPU (22)

See [FFN execution](RTX3060_FFN_EXECUTION_FAILURE_AUDIT_R10_2026_12_31.md),
[heterogeneous relay](RX7800XT_RTX3060_RELAY_BOUNDARY_AUDIT_R10_2026_12_31.md),
[DFlash2 execution](RTX3060_DF2_EXECUTION_AUDIT_R10_2026_12_31.md).
FFN kernel launch validation independent of profiling/receipts, quarantine
after asynchronous failure, current device binding, event failure handling
and geometry overflow guard. Relay GTT bounds, worker handshakes, arm
mode/row/sequence contract, checked atomic LM winner merge, bounded waits,
metric publication, transactional strided/slice transfers. DFlash2
position/anchor, graph/event failure and ring poisoning, epoch/pending
ownership and actual profiling evidence. DFlash2 pack checks every real
tensor's shape/type/extent before upload; scratch shape is derived from the
pack, physical ring reserves 16 speculative rejection positions, serial
context upload allocates one slot (Qwen example 2.5 MiB each VRAM and pinned
host saved) while pipelined mode keeps two, and initialization fails closed.
Previous 294 FFN and 35 DFlash2 kernel machine code were identical on the
corresponding unchanged arithmetic paths with CUDA 13.2 sm_86.

### Core runtime (18)

ConversationBuffer allocation transaction and append rollback (2);
SCM_RIGHTS and packet-format validation, FD/payload allocation failure
cleanup (3); stdio collisions and spawn-resource lifetime (2); per-KV
and live checkpoint async receipt ownership (2); ordinary GDN checkpoint
receipt (1); in-flight RAM charge, conservative failed physical release,
budget after exchange and active-pool accounting (4); existing explicit
persistence paths wait successful snapshot receipt, reject unrepresentable
state, move metadata instead of copying and survive callback/receipt failure
(4). No new SSD offload or default enablement. Host cache over 75K assertions,
segment pool 3,785, session 219 and disk legacy 120 checks in lane validation.

### Qualification (25)

- Bounded nonblocking artifact/receipt reads, trusted protected digest DB,
  receipt revision/JSON/timestamp validation (4).
- Loader-injection/blocking guards, strict search directory scope, stable
  prompt reads (3).
- Shared generic both-device no-swap boundary, upfront both binaries/builds,
  reject after cross-device artifact changes (4).
- Campaign shared artifact/swap boundary, baseline proof before candidate,
  stable depth JSON and valid comparison geometry (5).
- Loader search/HWCAPS/cache identity, actual ELF dependency corroboration,
  independent inventory and proof reuse, correct KFD direct-module scope (4).
- Independent KL runner and artifact/forced-input identity, deadline/stop
  with explicit prior timings, vectorized identical-row shortcut (3).
- Shared flag OFF receipt and strict numeric/ASCII/candidate receipt
  gate (2).

Identical finite rows (17×248,320 logits) KL comparison median
1,903.766→2.969 ms on host, same zero KL/identical count. This measures
the verification shortcut, not GPU inference or whole KLD end-to-end.

### Desktop host (24)

Cancelled last subscriber releases a queued header scan; isolate worker
failures; cold split sum not first shard size; lexical alias and hard-link
identity; validate general.type on every shard; pre-abort handling;
empty GGUF reject; owned model reference snapshot; recheck full identity
before commit; no unchanged add/absent remove write; actual CUDA tensor
split support; positive memory reserve; help cache bound to environment;
unique nonempty target set; complete-only server load log receipts; iterative
FIFO drain for synchronously throwing work; experimental native graph
admission; valid explicit placement; stop failed uncommitted engine;
cancel disconnected HTTP inspections/import; terminal SSE required;
HTTP200 error frame not success; bounded request history and map lookup.
24 new regression cases passed. Existing ZeroCLI autostart failure independently
reproduced at base; not a new regression.

### Serving/model intake (24)

1. Reject unsupported/duplicate transfer coding instead of treating bytes as JSON.
2. Common strict Content-Length controls for JSON/control/drain.
3. Absolute control-body deadline including trickled chunk lines/trailers;
   read/discard bounded fixed bodies, never accept expired partial body.
4. Ambiguous duplicate Host/Origin headers fail before dispatch.
5. Malformed control-route Origin refuses with HTTP 403.
6. Request numeric exponent overflow is explicitly invalid, even hidden by duplicate keys.
7. Excessive request nesting refused before prompt or settings work.
8. FIFO sorted waiters with one targeted wake rather than every waiter scanning the queue.
9. Shared finite-number predicate returns false for huge integers that cannot convert.
10. Common strict JSON parse rejects nonfinite floating conversion and reports parser depth.
11. Native helper absolute path/cwd binding, including relative-directory re-resolution.
12. Helper environment snapshot used for both cache key and actual child process.
13. Inconsistent subprocess error envelope/exit status falls back instead of rejecting a valid model.
14. Malformed-result schema validator errors fall back.
15. Signed feed/signature and remote metadata parsing reject ambiguous duplicate keys.
16. Feed schema version must be a real integer.
17. Owner-local management bridge responds with one valid failure document on malformed numeric/deep input.
18. LoRA request reader refuses scalar/array/null instead of dispatching.
19. LoRA's body limit is enforced before allocation on actual HTTP route.
20. Pinned GGUF Range cache digest binds the exact key/extent, not merely data.
21. Broken optional range-cache lock does not block a correct network inspection.
22. Hub metadata responses must remain on the requested pinned API path.
23. All Hub tree rows count toward the aggregate inspection cap.
24. A complete GGUF model set must contain tensors; metadata-only first
    shards remain valid in tensor-bearing splits, not as a standalone model.

The old data-only Range cache checksum format is deliberately refreshed
on the next online inspection. This is metadata caching, not inference
weight spill. Three stale serving regressions that expected removed
tool schemas instead of a stable KV-cache prefix were updated to assert
prompt identity and actual suppression of both declared and recovered
calls, including streaming. Vision lifecycle tests now gate the actual
cached artifact stat and initialize the real lock contract. These test
repairs are **not counted** as production improvements. R9 CI also exposed
older valid-model fixtures writing duplicate tensor names across their own
shards, a tokenizer lock stub lacking a template, and an obsolete open()
probe hook. Fixture generators now create physically distinct tensors,
use the real descriptor reader and initialize the real template contract.
The opaque-file preview preserves its existing actionable error text.
These test/wording adjustments are excluded from the count.

The CPU FIFO stress comparison (sorted 32/96 threads, identical grant
order) had median release/drain 16.462→3.728 ms and 68.532→7.786 ms.
The slow trickle raw HTTP regression reproduced the old blocked control
reply and now receives a 400 before the 3 s client deadline.

## Validation boundaries

Integrated clean checkpoint: Python root suite 1,865 tests (13 skips,
9 expected failures, no unexpected failures; one actual Lean invocation
omitted because its compiler is unavailable). Updated targeted tests were
run after the checkpoint. Integrated serving: 599 passed + 732 subtests,
no unexpected failures. Integrated Desktop: 116 passed, 1 hardware/binary
capability skip at checkpoint; targeted actual compile receipt rechecked
separately. Final focused qualification: 127 passed, 1 skipped, 66 subtests;
terminal/model/helper intake 176/176, plus 23 targeted split fixtures.
KFD 13/13, mixed 2/2, CUDA-enabled host main syntax passed. Full cloud Release builds of all runtime backends are not
required to iterate here; physical GPU speed, long-context quality and
model-weight execution are still board-side qualification. Full update-feed
suite has three sandbox-dependent key-generation errors because the cloud
sandbox supplies a dummy parent .git marker; signed FeedChecks and direct
control regressions pass. The key safety rule was not weakened. The broad standalone own-file fixture
invocation also hit five sandbox home-directory setup errors and a broken
link classification assertion (2 vs 5), which are not claims of a green
entire terminal suite. The tensor-less model admission defect was fixed.
