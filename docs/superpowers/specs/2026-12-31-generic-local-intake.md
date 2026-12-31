# Local model intake: compatible by construction, fast when proved

On Linux, choose a model from Desktop once. Prefer the existing native implementation when structural requirements match. Otherwise try an installed, trusted local llama-server; “candidate” is not “supported”. Do not guess an architecture from a filename, silently downgrade requested GPUs, download models, or enable swap/spill. Known native sidecars and settings remain required.

Options: native-only delays each new format until a new port; external-only discards measured native gains. The selected hybrid keeps upstream runtime compatibility and gradually promotes qualified native paths. GGUF container recognition, tensor storage layout, operator/shape support, memory fit, runtime readiness and measured performance are distinct evidence. Neither nominal 28 GiB nor a successful host test proves speed or usable capacity.

Promotion: match architecture semantics (tokenizer, position/KV, attention/recurrent/MoE graph), per-role tensor types and dimensions, backend and target. Reuse existing kernels where compatible rather than duplicating model-specific kernels. Require reference output/quality, no unintended spill, and paired short/long prefill and decode on the actual machines. Model changes must invalidate old measurements. New codecs and new graph semantics need real implementations.

Track publication → first valid local completion, first controlled benchmark and native promotion separately. Record source revision, artifact/shard identity, binary/driver, GPU topology and current link, placement & context, prompt/decode settings, TTFT, prefill, late decode, peak per-card VRAM, host/spill and quality. A missing reading is unknown, not zero.

First implementation: the real KFD repacker and row projection emitter use
`strata/common/gfx1101_projection.hpp`. An adapter supplies the actual GGUF
wire ID, verified Tile16 layout, N/K/rows and resolved kernels for that row
count on gfx1101. The plan selects the existing FP16, IQ3-with-scales or Q6 WMMA
ABI. It is not permission to attach a raw tensor, share a tokenizer, accept a
whole graph, or infer speed. Q8_0 has a repacker, not a row-projection entry.
Larger WMMA and speculative verify have different ABIs and retain their call paths.
Desktop examines actual matrix encodings and dimensions before offering a native
profile; the loader, complete graph/sidecars, reference and board remain the gates.
Use `tools/rx7800xt_fast_board_loop.py` for short-to-full qualification and
`tools/kfd_unified_bench.py` for the controlled KFD comparison. External two-card
discovery and placement remain explicit in `tools/strata_hetero_vulkan.py`;
automatic Desktop deployment on two cards is not part of this slice.
