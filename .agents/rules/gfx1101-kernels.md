---
trigger: glob
globs: "engine/src/**/*.cu, engine/src/**/*.cpp, engine/src/**/*.hip, engine/src/**/*.h, engine/src/**/*.hpp"
description: Ruthless RX 7800 XT (gfx1101) kernel optimization rules without compatibility crutches.
---

# RX 7800 XT (`gfx1101`) Kernel Rules

- Target architecture is strictly **AMD RDNA 3 (`gfx1101`, Wave32, Linux-only)** with 16 GB GDDR6 (624 GB/s) and 64 MiB MALL / Infinity Cache.
- Zero compatibility constraints: do not keep CUDA, Windows, Wave64, C++17, HIP/ROCr fallback shims, or default-OFF guards that degrade performance or complicate hot paths. All engine paths may be rewritten, fused, or replaced directly in-place.
- Preserve zero unintended SSD spill (`0 B` swap; deliberate PLE placement is allowed) within Ubuntu VRAM budgets (`15,360 MiB` dGPU Display / `15,872 MiB` Headless iGPU, retunable with measured headroom).
- Validate winning `gfx1101` kernels and native KFD/PM4/SDMA dispatches with A/B `tok/s`, `0 B` swap, `KLD <= 0.006`, Needle `3/3`, and stability checks.
