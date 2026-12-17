# Strata R33: existing-code review and fixes

Review base: `468198619abbac3ed975fadc666180caf8627908` on `rx7800xt-opt`. The starting point was the current implementation, not just the R32 diff. Parallel lanes covered native request and draft execution, GPU prefill and transport, model and PLE I/O, Python serving, desktop and web, and measurement/CI. Root also reviewed the optional multi-card transport and the shared Safetensors reader. These are review areas, not a claim that every line of every backend was inspected. Historical records, vendored libraries and unsupported hardware execution were not rewritten. A regression case, a changed line and a distinct fixed cause are different counts.

## Native runtime and GPU prefill

- Keep STOP/BSTOP/BYIELD attributable to the right request. Validate generation, co-read, VRAM and image fields before adaptation or session state changes. Retain a failed refill's pending work and do not publish residency, restored image position or readback success before all required operations complete. Restore the smaller borrowed arena's published slots and scrub its empty tail. Preserve valid low positive temperatures and reject values that would round silently to a different mode.
- Join the expert-copy issuer before any captured planning state leaves scope. Do not publish a skipped or failed copy as valid, reuse release metadata early, or advance PLE history past an unsuccessful copy fence. Checked error propagation covers direct, threaded, routed, staged, layer-major and CPU activation paths. Fence the previous stage before reusing alternating layer-major prompt slots. These changes preserve the existing experiment defaults.

## Model loading

- Validate GGUF shard metadata, tensor type geometry and family compatibility before resolving the tensor layout. Validate native MTP sidecars and preserve the owning MTP configuration for batched drafter slots, including Q4 projection and hidden-normalization selection. Shared state remains guarded by its owner lifetime.
- Shared Safetensors reads now check for a complete advertised range on the opened Linux descriptor before allocating output. An ordinary copied-but-truncated file returns a short-read error without replacing the existing output. Parallel read scopes join every worker even if a later launch fails, avoid empty workers, and signal failure without constructing strings on worker threads. Byte outputs were compared across several worker counts; tested under ASan/UBSan.

## Optional MPI/NCCL transport

- Failed composite packet writes leave the previously valid frame intact; wire booleans use an explicit byte. MPI shutdown is idempotent, rejects a subsequent collective before touching the finalized runtime, and avoids adding an arbitrary timeout to a clock endpoint. Reuse the small gather displacement buffer while recalculating offsets for each new layout. CMake TP tests exercised real Open MPI with 1–4 ranks, unequal and in-place gathers, long requests and the expected mismatch failure.
- NCCL checks the communicator and transfer arguments before submission, avoids a single-rank device self-copy, and uses a single elapsed budget across stream query and asynchronous communicator status. Bounds, cleanup and timeout control were verified using host mocks. A physical NCCL run was not performed.

## Serving and local UI

- Match the real native LoRA acknowledgements and preserve startup/runtime scale, activation, mask and generation ownership. Preserve the launcher's validated ROCm and Track 1–4 environment instead of discarding a returned normalization.
- Keep delayed log-probabilities with the request that generated them; preserve UTF-8 text through streaming write boundaries, consistent usage accounting, exact seeds, and tokenizer/cache ownership. Exercise the OpenAI, Anthropic and Responses contracts and the shared MIX launch/resume paths.
- Linux desktop telemetry no longer classifies unknown displays as headless or rounds away one-unit overages before enforcing limits. It rejects a known conflicting PCI address and unsupported SMI units, preserves partial sensor data, and reports small swap usage. This is improved instrumentation, not an inference speed result.

## Measurement, reliability and CI

- Check actual native Swift DONE records, request identity, prompt reuse and dispatch around replay and transfer. Gate stage results on explicit coverage/counters and reject incoherent telemetry rather than recording it as a pass.
- Stabilize engine subprocess startup/shutdown and remove old output/overrides before launching the next benchmark. Reject incompatible or duplicate arms and apply the declared timeout and swap guard.
- Require the Swift campaign workflow to pass in the aggregate hardware-free check, alongside the Python, CMake and sanitizer jobs. Retain the existing aggregate check name.

## Additional passes

- The adaptive draft policy calibrates observed widths consistently, keeps fixed and live decisions separate, and loads/saves calibration without taking a partial invalid table or accepting a stale duplicate. The file formats retain numerical precision and a locale-independent representation.
- Keep old browser poll/detail results from overwriting newer data. Avoid re-fetching finished captures, release streaming readers on both completion and error, and update long monitoring series incrementally. Database-open and write failures remain observable and do not wedge later requests.
- POSIX DirectFile and PLE handle failed and partially submitted batches without losing completions, leave no unjoined workers on startup/fault paths, and only use rows with a confirmed extent and sector/CP2 accounting.
- LoRA benchmark ranking no longer fills missing Top-1 or VRAM evidence with a good result. Reject aliased output paths, duplicate jobs, contradictory rate records and short generations compared against a full budget.
- Peer prefill grouping accounts for skipped ring positions and narrow slot sets; keep a resident range live until all its readers finish. Remove redundant or unused bounds copies where the launch already owns the prefix/window. Host schedule simulation covered 27,648 cases. Physical peer-device runtime is unverified.
- Read IQ-pack v4's third extent without shifting the subsequent plane metadata; preserve v3, validate geometry and offsets, and compute the BF16 host row count with the third dimension. The native pack writer and reader use the same index order again.
- The MIX adapter marks its cached prefix invalid only after a successful LoRA change, matching resident state in the native engine. Tokenizer import verifies ID identity and avoids partial writes under concurrent cache construction.
- The desktop A/B screen explicitly asks for the absolute MIX model path required by the existing MIX runner. It does not imply that this runner measures the Swift native GGUF route. Auto-apply now needs a successful run, a genuine PROMOTE verdict, and per-arm proof; it chooses one measured combination, not a synthetic union of flags from unrelated runs. Reload cannot race a pending benchmark/apply.
- Native fatal recovery signals use the same server failure channel as existing GPU shutdown. The frontend reports temporary engine failure rather than falsely describing the request as invalid.
- GPU diagnostics read CVEC rows with their actual pitch, keep QSA diagnostic buffers and counters local to a run/device, and propagate capture/write failures. These tests exercise the diagnostic schedules, not speed or GPU output parity.
- Auto-LoRA selection on native HTTP now changes shared adapter state only after a request has been admitted and holds the generation turn. A two-client forced-interleave regression covers the former request crossing. Multi-slot serving refuses this global auto-routing combination instead of guessing per-slot isolation; the feature-off path is unchanged.
- A copied suffix drafter now isolates SAM state before advancing or resetting it. Pipelined slot construction retains the requested Shelf lookup method instead of changing behavior when it exchanges state with the solo path.
- A standalone gfx1101 MIX compile probe also uncovered pre-existing invalid string literals in the KV pool diagnostics and a namespace-bearing sampler header included inside the runtime class. Fix both compile blockers. The production MIX translation-unit command passes the syntax probe; this is not a MIX inference or parity run.
