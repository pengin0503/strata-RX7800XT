---
trigger: glob
globs: "engine/src/**/*.cu, engine/src/**/*.cpp, engine/src/**/*.hip, engine/src/**/*.h, engine/src/**/*.hpp"
description: Ruthless RX 7800 XT (gfx1101) + RTX 3060 (sm_86) kernel optimization rules without compatibility crutches.
---

# RX 7800 XT (`gfx1101`) Kernel Rules

- Target architectures are strictly **AMD RDNA 3 (`gfx1101`, Wave32, 16 GB GDDR6, 624 GB/s, 64 MiB MALL / Infinity Cache, headless `15,872 MiB` cap)** as primary GPU + **NVIDIA Ampere (`sm_86`, 12 GB, OCuLink Gen3 x4, CUDA `--gpu2` hetero relay)** as active secondary GPU (28 GB 2-GPU, Linux-only).
- Zero compatibility constraints: do not keep Windows, Wave64, non-`gfx1101` AMD archs, C++17, or avoidable dispatch overhead that degrades measured performance. **KEEP and optimize active RTX 3060 (`sm_86`) CUDA / `--gpu2` / 2-GPU hetero paths alongside `gfx1101`.** All engine paths may be rewritten, fused, or replaced directly in-place.
- Preserve zero unintended SSD spill (`0 B` swap; deliberate PLE placement is allowed) within Ubuntu VRAM budgets (`15,360 MiB` dGPU Display / `15,872 MiB` Headless iGPU, retunable with measured headroom).
- Validate winning `gfx1101` kernels, native KFD/PM4/SDMA dispatches, and active `sm_86` CUDA / `--gpu2` hetero relay kernels with A/B `tok/s`, `0 B` swap, `ΔKLD <= 0.005` (hard cap `0.006`), Needle `3/3`, and stability checks.

- Apply the [model openness policy](../../AGENTS.md#model-openness-and-meaningful-validation-owner-2026-12-31): match operator/layout/geometry/device capabilities; unsupported fast paths fall through to a compatible implementation. Keep new unmeasured paths opt-in, not model-wide gates.
