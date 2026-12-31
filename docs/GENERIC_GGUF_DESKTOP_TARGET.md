# New GGUF models on RX 7800 XT + RTX 3060 (Desktop)

Native Strata routes remain the first choice when the complete GGUF matches a
qualified native model profile. For a new architecture or quantization not yet
supported natively, Desktop can use an already installed, trusted `llama-server`
as a temporary execution path without importing, repacking or copying weights.

1. Install a `llama-server` build that supports the selected model and target
   GPU(s). Point `STRATA_LLAMA_SERVER_BIN` to its absolute executable path if
   it is not already on PATH. Check the actual binary:
   `llama-server --list-devices`. A two-GPU launch needs both RX 7800 XT and
   RTX 3060 via CUDA in the same executable. See upstream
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
   old engine, refuses configured Linux swap, and requests full layer GPU
   offload. It disables optional fit/lazy modes only if the installed binary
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
