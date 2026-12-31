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
