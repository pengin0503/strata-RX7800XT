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

### Read-only intake: choose model-free fixtures for a new GGUF

`python3 tools/model_kernel_plan.py /path/new-model.gguf` reads the tensor
directory (including all numbered shards), not tensor payloads. It groups
ordinary recognized dense projections by real GGUF wire format and shape;
it groups gate/up/down expert triplets by actual hidden size, FF size and
format pair. Shared shape/format across layers requires only one synthetic
trial, not one per layer. Unsupported names, unknown wire layouts, unmatched
expert triplets and shape coverage gaps must be examined separately.

For a configured and built HIP or CUDA build, save its CTest inventory:
```sh
ctest --test-dir build-rx --show-only=json-v1 > rx-tests.json
python3 tools/model_kernel_plan.py /path/new-model.gguf --ctest-json rx-tests.json --build-dir build-rx
```
The plan prints the relevant existing executable targets and synthetic
commands. It does not assume CUDA-only fixtures exist on HIP, or select
negative/refusal tests. Use an incremental build only for the listed targets
when they need rebuilding. The expert fixture can consume multiple unique
pairs at one H/FF size in one process with its existing dimension overrides;
no model weights are loaded. A dense fixture with a matching format but a
different shape is still a coverage gap in the legacy fixed sweep. The
intake now keeps that sweep intact and additionally chooses up to four exact
dimensions per format (use `--exact-dense-limit 0` to run only the legacy
sweep, maximum eight). It ranks deduplicated dimensions across layers and
related models by tensor count, then reference size. Each additional shape
must satisfy the actual format block, K alignment, 8,192 per dimension and
2,097,152 element reference budget. Unknown rank-two `.weight` roles can
suggest bounded synthetic shapes, **without** identifying their operators.
Budget exclusions and untested shapes remain in `dense_shape_selection`;
the receipt must identify every requested K and N exactly once. Q4_1 and
Q2_K candidates receive only that format's trial toggle. This checks
primitive numerical parity, not the real tensor values or graph semantics.

Optional `--execute --backend hip --build-dir build-rx --amd-uuid GPU-... --nvidia-uuid GPU-...`
re-reads the *local* current CTest inventory, checks the configured target
architecture and both physical device UUIDs, then runs the existing fixtures
serially on the selected board. For CUDA use its separate sm_86 build and
`--backend cuda`. The current mixed-device verification expects RX 7800 XT
and RTX 3060 12 GB. Exit 77, skipped or absent individual receipts, failures,
artifact changes and nonzero/unknown swap are never a pass. Do not treat this
as the full-model graph, placement, routing, Hadamard semantics, attention,
real expert counts, speed or release qualification. A successfully tested
synthetic pair does not by itself authorize changing runtime flags or
enabling a new model path.

For successive model drops, optionally add `--reuse-receipts /path/private-fixture-receipts`
to `--execute`. This is a **prior synthetic evidence cache**, not a current board
qualification. The same fixture executable is fingerprinted once per invocation;
cross-invocation reuse binds the exact argv, full runtime environment digest,
selected GPU UUID/backend, working directory, current Linux boot/kernel/driver
identity, executable digest, resolved linked-library digests and visible GPU
driver-library candidates. A changed dependency, configuration or reboot
forces a fresh execution. Unresolved loader inventory, instrumentation
preloads and nonprivate cache directories cannot provide reusable evidence.
Exact-dimension dense cases use a versioned, deterministic seed derived from
wire ID, K and N, independent of their batch order. With the private receipt
cache enabled, an earlier complete same-board synthetic batch can therefore
satisfy overlapping cases from a later model: only missing dimensions
launch the next batch. A failed, partial, legacy or mismatched-seed log
cannot supply individual case evidence. The prior full batch's raw receipt
is retained and each reused case reports its original receipt time and batch
dimensions; no old timing is credited. The legacy fixed suite's seeds and
whole-batch evidence are unchanged.
A valid cache hit is labeled `executed_this_run=false`, preserves the prior
receipt date and has no measured wall time; the report explicitly says current
board execution was not complete. No model data, generation output, throughput,
placement or release decision is cached. Runtime libraries loaded by arbitrary
external plugins or later device changes are not proven by a past receipt.
Omit the reuse option for a fresh model-free run; full model quality and real
performance gates always remain separate.

A configured local HIP/CUDA build with tests enabled can instead use
`--execute --build-selected --jobs N`. The unbuilt CTest catalog determines
which positive native dense/expert fixtures can apply; the guarded CMake loop
builds just those targets once, then reads the catalog again to get the actual
executables. No unrelated full build or CUDA test on a HIP-only configuration
is requested. The optional same-boot receipt cache can still avoid repeating
successful synthetic execution after CMake confirms its binary is unchanged.

For a new model's quantization variants, pass additional GGUFs with
`--related-model /path/another.gguf` (up to eight distinct artifact sets).
Each model retains its own inventory, missing/unsupported roles and layer IDs;
the joint fixture list deduplicates the actual dense wire IDs and expert
H/FF/format pairs across every input. Exact duplicate artifact sets and shared
shard headers are read once. Unclassified logical tensor roles are grouped by
real format and shape, not automatically treated as dense or expert support.

With `--execute --backend both --hip-build-dir build-rx --cuda-build-dir build-nv`
and both UUIDs, a single intake verifies the configuration of each separate
backend and runs its matching synthetic fixtures serially. `--build-selected`
optionally builds those targets and `--reuse-receipts` remains available.
A single-backend execution now needs only that device's UUID; the unrelated
runtime/GPU probe is not required. Both-device mode still validates both
physical cards, and the configured positive fixtures are kept separate.
This is primitive-level evidence, not a mixed-GPU execution or a model pass.


### Native KFD Q8/Q4 block32 projection intake (no ROCm runtime)

The same read-only inventory can select the fixed native KFD model-free
Q8_0 or Q4_0 Tile16 projection fixture when an actual rank-two tensor has K divisible
by 256 and N divisible by 16. Unknown operators are not thereby identified.
No model payload is read. Q4 is new capability admission rather than an OFF/ON comparison; its M16 and M32 are both new primitives. The fixture checks the M16 implementation,
M32, actual repacked bytes, and an independent CPU reference for every existing M/S case (145,840
comparisons at fixed K=1024, N=80). It is not a full-model speed comparison,
quality qualification or evidence of exact real-model shape coverage.

```sh
cmake -S engine/src/kfd_native -B build-kfd-native -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_OFFLINE_HSACO=ON
python3 tools/model_kernel_plan.py /path/new-model.gguf --backend kfd
python3 tools/model_kernel_plan.py /path/new-model.gguf --backend kfd --execute --build-dir build-kfd-native --build-selected
```

One selected-format target builds the shared benchmark and exactly its required offline
HSACO files (two for Q8, one for Q4). Both formats may share one incremental build; the full inference executable/all offline objects are not
required. The runner refuses ambiguous KFD boards and requires the uniquely
identified RX 7800 XT (60 CU, 16 GB), its actual GPU/render ID receipt and
zero swap. Add `--reuse-receipts /path/private-fixture-receipts` to reuse a
successful same-boot synthetic result only when the consumed code object set, binary,
dependencies, device identity and execution environment still match. Prior
receipts do not represent current GPU execution or timing.


### Native RTX 3060 FFN intake

The native CUDA worker has its own model-free FFN fixture, distinct from
the generic CUDA dense projection tests. Intake groups actual complete
dense/shared-expert gate, up, and down tensor triplets by shape and GGUF
wire IDs, including mixed Q4_0/Q8_0 formats. It does not infer these
operators from rank or filenames. The fixture reports exact tested
quantization combinations and other combinations, but always uses a
fixed synthetic H=512, FF=256, not real model shapes. A disabled upload
rejection is new-capability admission, not a speed A/B baseline.

```sh
cmake -S engine/src/kfd_native -B build-native-cuda -DCMAKE_BUILD_TYPE=Release -DSTRATA_KFD_ENABLE_CUDA_SM86=ON
python3 tools/model_kernel_plan.py /path/new-model.gguf --backend native-cuda
python3 tools/model_kernel_plan.py /path/new-model.gguf --backend native-cuda --execute \
  --build-dir build-native-cuda --build-selected --nvidia-uuid GPU-...
```

One target builds the shared native FFN fixture; when both quantization
families are needed, their suites execute serially on the verified RTX 3060
12 GB only. All M rows, input/output modes and graph cases must pass their
existing numerical thresholds and the actual GPU UUID receipt. The same
optional private same-boot synthetic receipt cache is bound to executable,
driver dependencies, device UUID/BDF, arguments and environment. No model
load, AMD runtime, throughput claim, or automatic promotion is involved.

The SM86 fixture precomputes the CPU FFN reference for all 129 input rows
once and checks each requested M against the identical result prefix.
The input vectors and row-major scale tables also share that prefix.
The optional `bench_cuda_q8_ffn_sm86 --host-only --reference-check` (add
`--q4` for all three mixed-Q4 triplets) independently recomputes the old
reference at every M and performs bitwise comparisons; it emits no GPU
qualification receipt. The default GPU suite retains every existing mode
and numerical threshold.


For the optional block32 direct-A M1 implementation add
`--kfd-m1-direct` to the KFD intake command (or `--m1-direct` to the
standalone benchmark). This retains the complete baseline projection fixture
and checks eight distinct M=1/S=1 activation rows through the same production
selector, the actual direct kernel and completed fence. Both candidate and
M16 reference outputs are poisoned first to reject stale or incomplete
writes. All 640 outputs per selected format must match M16 bitwise and the
CPU reference. The additional module is built and fingerprinted only in this
mode; its prior receipt cannot satisfy the baseline fixture or vice versa.
This is synthetic numerical evidence, not a claim of full-model flag adoption
or speed.

The guarded incremental build records the top-level CMakeLists digest.
A new standalone fixture target therefore triggers one configure before
a multi-target GNU Make invocation, instead of hitting a stale Makefile's
"no rule to make target" on the first run; stable subsequent builds still
skip explicit configure and retain CMake's own dependency checks.


The incremental guard also queries the CMake File API once to record actual
configure inputs: nested CMakeLists, external/toolchain includes, generated
CMake inputs and CMAKE_CONFIGURE_DEPENDS. It does not scan the entire source
tree. A changed or absent input (including replacement with preserved mtime)
or a previously unknown target triggers configure before Make parses its
target list. A change during the build rejects the result. Compiler-launcher
executables are part of the toolchain revision check. Warm unchanged builds
still run CMake's native dependency/CONFIGURE_DEPENDS glob checks, but skip
the explicit configure call.

Native KFD also selects validated IQ4_NL and Q4_1 fixed projection fixtures
(`--iq4-nl` / `--q4-1` on the shared standalone benchmark). The generated
runtime capability registry must agree with the fixture's exact wire, required
HSACO files and base symbols; a recognized but absent/mismatched native
registration is reported rather than tested as admitted. Each new format
builds and reads its own one HSACO, which also contains its optional M1
direct symbol. No old Q4/Q8 module is needed for these new modes.

Each format retains all 145,840 M16/M32/CPU comparisons plus full raw/repacked
byte comparison. IQ4_NL uses the canonical nonlinear nibble table; Q4_1
retains independent scale/min sanitation and one FP16 rounding of the affine
weight. The dyadic integer CPU reference is checked against an independently
decoded sequential float reference on all four formats. Reused output
buffers are poisoned before every comparison launch to prevent an omitted
write from matching a stale earlier row. These are model-free numerical
admission checks, not a performance comparison to an unsupported OFF route.


The native SM86 fixture now supports all sixteen ordered gate/up pairs and
all four down formats among Q4_0, Q8_0, IQ4_NL and Q4_1. The generated native
capability registry must admit every wire with its exact enable flag before
the model-derived fixture is scheduled. The default intake keeps every case
of the selected legacy/new preset suites and additionally schedules any
actual compatible triplet those presets did not cover. Use
`--native-cuda-exact` for a shorter, explicitly actual-triplet-only screen;
`--native-cuda-share-x` additionally checks the synthetic shared-X bitwise
OFF/ON result, not speed.

Identical synthetic triplets are deduplicated across related models and
scheduled in groups of at most eight in one process/device session. A
successful complete batch must provide every numerical lane, actual UUID,
per-triplet completion and matching final count. Same-boot prior proof now
reuses only matching individual triplets from complete batches, allowing
overlapping model updates to execute only the missing triplets in a new
process. All legacy preset CLI suites are still available; no old numerical
threshold or test lane was removed. No prior GPU timing is reused.


### One native fixture command for both boards

For a standalone build configured with both `STRATA_BUILD_OFFLINE_HSACO=ON`
and `STRATA_KFD_ENABLE_CUDA_SM86=ON`, use:

```sh
python3 tools/model_kernel_plan.py /path/new-model.gguf --backend native-both \
  --execute --build-dir build-dual --build-selected --nvidia-uuid GPU-...
```

Model metadata is read once and only the union of the selected native KFD
projection and SM86 FFN fixture targets is incrementally built in one
invocation. Both backend runners use the same explicit CMake options as
their standalone commands. All required local artifacts and selected
physical boards are checked before any fixture process starts; the two
backend suites run serially and share a global no-swap/board-stability
boundary. Unselected backends are not probed. Prior synthetic receipts do
not contribute current board time. A successful aggregate does not claim
that the actual model, mixed-GPU inference or placement is qualified.

### Header ledger before downloading a model

A complete one-model operator ledger from the read-only header inspector
can drive the same synthetic fixture plan, including an actual HF directory
inspection with no tensor payload download:

```sh
python3 terminal/tools/quant_formats.py --hf org/repo revision directory \\
  --model-set path/model.gguf --operator-ledger --json operator-ledger.json
python3 tools/model_kernel_plan.py --operator-ledger operator-ledger.json --backend native-both --native-cuda-exact
```

Repeat `--operator-ledger` for up to eight related model reports. Duplicate
report bytes are grouped once. The bounded schema, one-model grouping,
complete operator directory, wire/block geometry, declared storage bytes,
unique exact role/layer roster and shape compatibility must agree; broad
roles without an exact operator name are not promoted to a weight triplet.
Unknown formats remain uncovered. Local and ledger paths use the same
primitive grouping rather than reconstructing a model. The ledger remains
advisory and `payload_verified=false`; synthetic `--execute` may test the
fixed hardware primitive independently but can never certify the original
model payload, runtime graph or actual speed.


Add `--kfd-fused-gu` (or standalone `--fused-gu`) for the optional
same-codec native fused Gate/Up F16 SiLU candidate. It retains all previous
projection checks and repacks a second, distinct synthetic weight matrix.
The production planner must choose the actual fused symbol and both
candidate and independent legacy Gate/Up plus SiLU dispatches must complete
their fences. Every F16 output for all nine supported M rows (112,080 per
format), plus eight M1 direct row cases when requested, must match the
legacy result bitwise. Independent CPU checks cover both projections,
repacked bytes are checked separately, and poisoned outputs reject stale
or incomplete writes. The additional fused and baseline-SiLU module
identities and mode are part of the receipt cache key. This is numerical
primitive parity, not full-model flag adoption or speed.
