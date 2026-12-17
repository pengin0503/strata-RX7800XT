# Optional RX 7800 XT + RTX 3060 with llama.cpp

This is a separate **llama.cpp** layer-split comparison, not Strata's native
HIP/CUDA engine. Use a trusted, already-installed Linux llama-server/llama-cli
and keep the executable, backend libraries, models and driver versions pinned.
The launcher verifies only the executable's SHA-256. It never builds, downloads,
installs, patches or assembles backend libraries.

| `--backend-pair` (AMD, NVIDIA) | IDs from the same binary's `--list-devices` |
| --- | --- |
| `vulkan-vulkan` (default) | `VulkanN`, `VulkanM` |
| `vulkan-cuda` | `VulkanN`, `CUDAM` |
| `rocm-cuda` | `ROCmN`, `CUDAM` |

The [Vulkan loader](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/docs/LoaderInterfaceArchitecture.md)
can enumerate both driver ICDs but does not combine them into a
[single Vulkan device group](https://docs.vulkan.org/guide/latest/extensions/device_groups.html).
For ROCm + CUDA, use a compatible build that discovers both backends **in one
process**. See llama.cpp's
[dynamic backend build documentation](https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/docs/build.md)
and the
[Linux toolkit's reproduced dual-backend setup](https://github.com/daimonionnn/multi-gpu-llm-toolkit/blob/ab228f58924b3c3c55e1e172b71b6fbe5141d759/linux/README.md#what-has-actually-been-verified).
That report concerns **R9700 + RTX PRO 6000**, not your Radeon + RTX pair.
Build libraries that agree on the same llama.cpp revision/ABI and target
`gfx1101` (RX 7800 XT) and `sm_86` (RTX 3060); renaming or mixing binaries
from incompatible releases is not a workaround. A Vulkan-only build cannot
run the native pair. The launcher neither forces P2P nor changes pinning or
driver visibility. AMD and NVIDIA remain separate devices in all three modes.

## Discover and plan

```bash
b=/path/to/llama-server
# Record this from the trusted pinned build, not a freshly downloaded binary.
h=$(sha256sum "$b" | cut -d ' ' -f 1)
python3 tools/strata_hetero_vulkan.py --binary "$b" --binary-sha256 "$h" \
  --backend-pair rocm-cuda --list-devices
```

Use the first of **all original GGUF shards**, or a complete one-file GGUF.
llama.cpp's
[`qwen4exp` model implementation](https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/src/models/qwen4exp.cpp)
contains GDN, QSA, HC and PLE code, but that does not establish that your
particular binary and artifact combination loads or agrees with Strata. Swift
needs the original `per_layer_token_embd.weight`, not Strata's stripped trunk
plus separate Q8 PLE, expert pack or MTP directory. Same model architecture
does not imply R35 optimizations, output parity or throughput.

```bash
args=(--binary "$b" --binary-sha256 "$h" --model "/data/Swift-00001-of-00002.gguf"
      --ratio 16,12 --ctx-size 4096)
# Example IDs; use the values from your own --list-devices output.
python3 tools/strata_hetero_vulkan.py "${args[@]}" --backend-pair rocm-cuda \
  --amd-device ROCm0 --nvidia-device CUDA0 --dry-run
# Repeat the exact arguments with --run after reviewing the plan.
```

The wrapper selects only two explicit **GPU IDs** in AMD,NVIDIA order. It
rejects iGPU/CPU/other board selections, unexpected IDs, duplicate IDs and
missing or invalid free-memory figures; it does not substitute a backend.
It also refuses ambient llama.cpp `config.ini` (a pinned binary can otherwise
still inherit RPC, MoE offload or tensor overrides), ignores ambient llama/RPC
argument variables, custom GGML backend paths, fake CUDA device counts and
the CUDA/HIP unified-memory spill knob; normal trusted driver/library search
paths remain active. Run with no OS swap. The server binds to loopback
(`127.0.0.1`) with one slot. To check local CLI loading instead, use the
matching pinned `llama-cli` with `--mode cli --prompt '…'`.

The [llama.cpp layer split](https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/docs/multi-gpu.md)
places contiguous layer groups and their KV on each device. The launcher
subtracts the planning reserves (default `2048,2048` MiB) from reported free
VRAM and checks the proportional **model file bytes**, not computed device
allocations. These figures are **not VRAM caps or a fit guarantee**. Real
model tensors, KV, graph buffers, other processes and display usage consume
headroom. Capacity may improve while batch-1 decode slows if the RTX and
OCuLink handoff add more time than using one GPU. Inspect actual placement
and offload in llama.cpp logs; no retry is attempted on another model, CPU
or backend if loading fails.

## Board comparison: capacity and speed are separate

1. If all backends are present in one pinned build, compare `vulkan-vulkan`
   → `vulkan-cuda` (change NVIDIA only) → `rocm-cuda` (change AMD only).
   Capture `--list-devices`, dry-run receipts, per-device layer allocation,
   GPU/PCIe clocks and memory plus host RAM/swap. When separate builds are
   unavoidable, record the library hashes and treat the build as another
   changed variable.
2. Hold the GGUF hash, layer placement, context, batch, fixed prompt token IDs,
   deterministic sampler and generation cap constant. Start with one short
   code and one Japanese prompt; at long context, use the same prefill length
   and number of **evaluated** output tokens. Require correct output and no
   silent CPU expert offload before comparing timings. Keep a same-model
   single-GPU reference where it fits. Nothing compares speed fairly if one
   path is silently changing prompt length, quality or layer placement.
3. On warmed A/B runs record prefill, TTFT, decode, peak VRAM per card and
   sustained decode at the end of a long generation. Report max model/context
   that fits separately from tokens/s. A difference during OCuLink warm-up
   is not a decode speedup; repeat before choosing a default.
