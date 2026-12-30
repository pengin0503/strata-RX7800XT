# RX 7800 XT + RTX 3060: experimental native Swift config

> **Active vs. Experimental Clarification (`rx7800xt-opt`, 2026-12-29):** Same-process Stage 1/2 CUDA `dlopen` offload on RTX 3060 (`libstrata_cuda_ple_sm86.so` + `libstrata_cuda_dflash2_sm86.so`, keeping `gfx1101` as primary HIP engine) is **active and verified** on Ubuntu 24.04.5 LTS. The two-process prefix/tail split documented below remains an optional experimental mode.

This option splits **one native Swift IQ3_XXS model** across two devices on Linux.
The RTX 3060 runs the prefix layers in a CUDA process. The RX 7800 XT remains
the main engine in HIP and runs the tail, output head and sampling. The boundary
uses host memory; this is not peer DMA or a single pool of VRAM. Stock
single-card startup and profiles are unchanged.

## What you need

- Two distinct local binaries from the **same Strata revision**, built with
  `STRATA_MIXED_SPLIT=ON`, `STRATA_GEOMETRY=q4_lite`, and native experts ON.
  Enable HIP with explicit gfx1101 for the host and CUDA with explicit 86
  for the front. The tool checks each binary's local CMake cache. A cache
  check is not a binary provenance or compatibility receipt; keep the two
  builds in separate directories and smoke-test their runtime libraries first.
- Your existing one-card Swift native config with `"backend": "hip"`,
  an in-place `--pack`, the first `--native` GGUF shard, a separate
  128-wide `--ple-gguf` Q8_0 table and the intended `--max-context`.
  Use the same pack and files that already passed single-card validation.
  The config tool checks the GGUF geometry, all 120 trunk expert tensor
  shapes/types/extents, and the PLE header. It does not read the weight
  payloads, convert a pack, or reverify the file hashes. Packed expert or
  Hadamard overrides are refused.
- The two **GPU UUIDs**, from `rocminfo` and `nvidia-smi -L`. Copy the
  RX 7800 XT's full `GPU-` plus 16 hex digits, not the iGPU and not
  `GPU-XX`. If the runtime cannot identify it by UUID, this launch mode
  refuses instead of guessing a GPU number. The tool rechecks both IDs
  against the driver inventory.
- A cut from 2 through 39, chosen with the
  [capacity planner](../tools/swift_mixed_stage_plan.py) and then checked
  on the machine. For a cut of 13, CUDA owns layers 0–12 and HIP 13–39;
  13 is only an example, not a claim that it fits or is fastest.

## Build from this checkout

Use installed ROCm and NVIDIA CUDA toolchains. Build separately; do not enable
both backends in one CMake invocation. Both executable paths in the following
section refer to these two fresh build directories.

```bash
cmake -S engine -B build-mixed-hip -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_MIXED_SPLIT=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DSTRATA_ENABLE_KV_FP8=OFF
cmake --build build-mixed-hip --target strata
cmake -S engine -B build-mixed-cuda -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_MIXED_SPLIT=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_ENABLE_KV_FP8=OFF
cmake --build build-mixed-cuda --target strata
```

The serial transport includes a Linux host test with a real subprocess and
mock stages. It can also be tested by configuring `engine/mixed_split` alone.
The CUDA/HIP shared-handoff probes and full inference still need both cards.

## Prepare and launch

```bash
python3 tools/strata_mixed_native_config.py /absolute/path/to/strata-swift.json \
  --hip-exe /absolute/path/to/build-hip/strata \
  --front-exe /absolute/path/to/build-cuda/strata \
  --front-layers 13 \
  --rocm-uuid <RX7800XT-UUID> --cuda-uuid <RTX3060-UUID> \
  --output ./strata-swift-mixed.json
python3 terminal/serve/server.py --engine strata --config ./strata-swift-mixed.json --offline
```

Replace the UUID placeholders (including angle brackets) with the exact
strings. Without `--output`, the tool prints the JSON only on stdout.
Add `--pcie-report` to print the selected AMD and NVIDIA PCIe addresses
and each visible link's current/maximum speed and lane width on stderr.
It is a startup snapshot, not a measurement of OCuLink bandwidth. Some
attributes may be unavailable, and an idle link may downshift; check again
under load rather than treating the idle value as the link limit.
The inventory also rejects the 8 GB RTX 3060 before either engine starts. Existing files
are never overwritten. The generated API listens on `127.0.0.1:8096` unless
you set another `--port`. Keep any configured API key separately; launch
hooks, auth keys, custom environment and old GPU ordinals are not copied.
Use the desktop's “Add server” flow with `http://127.0.0.1:8096/v1` after
the server is ready. Do not start a second independent model on the same
two cards while validating mixed memory use.

Keep the generated GPU configuration intact. The HIP host uses a single
ROCr UUID. The child receives its own CUDA UUID; putting
`CUDA_VISIBLE_DEVICES` into the HIP environment masks HIP too. The config
uses `HSA_ENABLE_SDMA=0` **only for the experimental mixed run**, following
the upstream driver warning. It also disables HIP graph replay in this
profile. Neither is a new global default. Stop with Ctrl-C and allow both
processes to shut down cleanly.

This initial route is serial text only: `--spec 1`, no draft or speculative
pipeline, no images/control vectors, no batch slots and no saved-session
handoff. With matching IDs and quality already established, a second A/B can isolate
`STRATA_MIXED_PF_AHEAD=1` (default off). CUDA can read the next prompt chunk
into the other buffer while HIP processes the current one. Keep every other
setting fixed; do not confuse the prompt speed with steady-state decode.

Alternatively, pass `--serial-prefill` to the config tool (or set
`STRATA_MIXED_PF_SERIAL=1` with read-ahead disabled). This is a separate
experimental arm, not a new default: one synchronous front RPC replaces
`PfStart` + `PfWait` and no second prompt slot is registered. At a chunk
of 1,024 / 4,096 / 8,192 rows, the shared mapping is smaller by 32 / 128 /
256 MiB respectively. This is one shared host allocation, not a VRAM
saving on each GPU. The inter-stage residual bytes, front D2H fence,
CUDA/HIP split, and the decode route are unchanged. Confirm the
`serial prefill completed ... RPCs=1` receipt before comparing physical
speed. Never enable serial prefill and read-ahead simultaneously.

Compare output IDs before accepting any performance results, then
measure identical clean prompts and late decode under the same context and
sampling budget. A failed worker must not silently start an AMD-only
comparison. Actual VRAM, pinned RAM, negotiated PCIe link, swap, end-to-end
performance and stability all require physical measurements.

The config structure was adapted from
[civcode/Strata’s mixed config tool](https://github.com/civcode/Strata-MixedGPU/blob/9d80eefab5a8d91d5da55d595a4cebd8b4bc9c35/mixed_split/tools/make_mixed_config.py)
under MIT. This fork validates Swift and chooses both physical devices explicitly
rather than importing the upstream defaults for Qwen3.8, MTP or vision.


## What to measure first

1. Use the same Swift shards, PLE table, context and prompt IDs as the HIP-only
   control. Fix both arms to T=1, no drafter and the same sampling settings.
   Start with identical small explicit prefill chunks (for example 512 or
   1024); a stage that cannot keep the agreed chunk must refuse, not change
   the handoff's shape silently.
2. Confirm the CUDA process runs layers 0 through K−1 and the HIP process runs
   K through 39 plus the head. Before comparing dates or speeds, look for
   both the mixed startup and a completed T=1 front+tail commit. Reject a
   single-card fallback, stalled peer, non-finite logits, or swap. The
   shared handoff carries 32,768 payload bytes per Swift prompt row and
   40,976 per verification row, not layer weights.
3. Compare greedy output IDs, per-step logit drift against HIP alone, Needle
   retrieval, short Japanese/code, 8K and 32K plus continuation, stage times,
   and aggregate wall time. Record each card's peak VRAM, pinned host RAM,
   and negotiated PCIe width/speed. Sweep nearby cuts independently; nominal
   16+12 GiB does not make a contiguous 28 GiB allocation.
4. A failed front process cannot be replaced mid-request by the HIP stage:
   the missing layers and their KV are elsewhere. Stop both processes and
   restart with the original single-card config when needed.

The first port deliberately does not enable upstream pipelined speculation,
DFlash2, cross-stage image input, or session-file restore. The
[source release](https://github.com/civcode/Strata-MixedGPU/tree/9d80eefab5a8d91d5da55d595a4cebd8b4bc9c35)
demonstrates a different model and GPU pair, not an RX 7800 XT/RTX 3060 result.
The incorporated transport and guarded hooks retain their MIT attribution
in [the port directory](../engine/mixed_split/).

An independent option is the [llama.cpp dual-device launcher](HETEROGENEOUS_VULKAN.md)
for a compatible *complete* original GGUF. It does not load a Strata-only pack
or preserve Strata's tuned Swift route. HIP and CUDA replicas are useful for
separate requests, not for pooling model capacity.
