# New GGUF models on RX 7800 XT + RTX 3060 (Desktop)

Native Strata routes remain the first choice when the complete GGUF matches a
compatible native tensor-role/layout/operator contract and available backend capabilities. Model names or catalog entries alone do not decide eligibility. For a new architecture or quantization not yet
supported natively, Desktop can use an already installed, trusted `llama-server`
as a temporary execution path without importing, repacking or copying weights.

1. Install a `llama-server` build that supports the selected model and target
   GPU(s). Point `STRATA_LLAMA_SERVER_BIN` to its absolute executable path if
   it is not already on PATH. Check the actual binary:
   `llama-server --list-devices`. A two-GPU launch needs the RX 7800 XT and
   the CUDA RTX 3060 visible through compatible backend libraries in the same server process. AMD does not use CUDA. See upstream
   [build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
   and [multi-GPU runtime options](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md).
   Support depends on the backend libraries built and installed together; a
   device list is not proof that all graph operators work across those devices.
2. In Desktop, choose the GGUF (any part of a complete split set is accepted).
   Select context and GPU configuration: Auto, RX 7800 XT only, or both GPUs.
   Auto uses a conservative model/KV size estimate to avoid an unnecessary
   OCuLink crossing for a small model. Two cards use contiguous layer splitting,
   not cross-vendor tensor parallelism. The planner prefers HIP/ROCm for the RX
   if exposed by the external binary and CUDA for the RTX; Vulkan may serve as
   the RX fallback. This is not a change from native KFD + CUDA.
3. The launcher validates all shards and binary identity before replacing the
   old engine and requests full layer GPU offload. System-wide swap use does
   not block a desktop launch. It disables optional fit/lazy modes only if the installed binary
   advertises the exact flags. It registers chat only with positive server
   load receipts (complete layer count plus a model buffer on each chosen
   device). A partial layer offload or missing receipt fails visibly. A
   successful receipt does **not** establish zero CPU operations: upstream may
   legitimately keep embeddings or other buffers on the CPU, and it may lack
   some GPU kernels. It is not a no-SSD/quality/speed qualification.
4. The context is capped by the server's slot receipt when available. The
   requested context is never silently reduced by the launcher. An identical,
   already-ready launch can be reused by the API when `reuseIfRunning` is
   specified; explicit reload remains available. Device topology/free memory
   is probed on new launches; only help text is cached by binary identity.

The wire-byte per-layer ledger is derived from the actual GGUF tensor directory
and registered block layouts; unrecognized wire types or incomplete layer
coverage disable the byte-based partition candidate. KV estimates cover
attention only; recurrent state, scratch, repacking, allocator overhead and
cross-backend copies are not measured. The layer boundary uses the upstream
layer split implementation ([model loader](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model.cpp));
actual allocation and graph compatibility remain the server's responsibility.
No hardware or throughput measurements are claimed for this new route. On the
board, confirm GPU memory, no unintended spill, output quality and short/long
inference using matched A/B before adopting a speed claim.

## Experimental native Block32 projection admission

The Q4_0, Q8_0, IQ4_NL and Q4_1 projection adapters are recognized by graph/role geometry,
not by the GGUF file's overall quantization label. They do not broaden the
Glimmer graph, tokenizer, embedding or output-head contract.

- Q4_0: `STRATA_KFD_Q4_0_PROJECTION=1`.
- Q8_0: `STRATA_KFD_Q8_PROJECTION=1`.
- IQ4_NL: `STRATA_KFD_IQ4_NL_PROJECTION=1`.
- Q4_1: `STRATA_KFD_Q4_1_PROJECTION=1`.
- A mixed CUDA split additionally needs the corresponding compiled CUDA adapter
  and `STRATA_CUDA_SM86_Q4_0_FFN=1`, `STRATA_CUDA_SM86_Q8_FFN=1`,
  `STRATA_CUDA_SM86_IQ4_NL_FFN=1` or `STRATA_CUDA_SM86_Q4_1_FFN=1`
  for formats actually used by FFN projections. Attention-only experimental
  formats do not require an unrelated CUDA FFN adapter. To test only AMD, select GPU2 off.
  `STRATA_KFD_BLOCK32_FUSED_GU=1` is separately opt-in for the compatible native
  same-codec Gate/Up plus F16 SiLU consumer.

Desktop's projection registry is generated from the native C++ manifest by
`python3 tools/sync_native_projection_registry.py`. It checks actual symbols,
flags and module identities, not counts alone. Large headers are inspected in
a bounded worker and concurrent previews of the same set share a scan; validated
summaries are reused only while the file identities remain current.

With these explicit flags, the Desktop picker can display an experimental
native candidate. Auto asks the installed KFD executable for
`--native-projection-capabilities`, checks the concrete HSACO set, then
revalidates the binary, HSACO and GGUF identities before transition. If the
installed build cannot qualify the candidate, Auto can still use the local
external GPU engine. Explicit native launch refuses the candidate before
releasing the current model. The compiled receipt and files alone are **not**
evidence of GPU execution, numerical quality or measured speed.

The external engine's optional
`STRATA_LLAMA_TARGET_BANDWIDTH_GBS=624,360` (AMD GB/s, CUDA GB/s; example
inputs, not measured on the board) enables an analytical choice of either
contiguous layer order and capacity-feasible boundary. Use measured sustained
bandwidths if available. The score is serialized recognized wire+attention
bytes divided by the input bandwidths, not predicted decode throughput.
Unset retains the previous placement policy. The same full-offload receipts
are still required, and unknown geometry never becomes a measured claim.

For a recognized external-model tensor ledger, the preview also reports an
advisory attention-context capacity envelope for AMD alone and both contiguous
GPU orders. The bound uses actual wire bytes and per-layer KV geometry; it is
not a memory-fit receipt and never silently reduces the requested context.
