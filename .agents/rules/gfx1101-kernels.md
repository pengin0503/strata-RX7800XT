---
trigger: glob
globs: "engine/src/**/*.cu, engine/src/**/*.cpp, engine/src/**/*.hip, engine/src/**/*.h"
description: Enable architectural kernel optimization while preserving measured quality and hardware safety.
---

# RX 7800 XT (`gfx1101`) Kernel Guardrails

- Target architecture is **AMD RDNA 3 (`gfx1101`, Wave32)** with 16 GB GDDR6 (624 GB/s) and 64 MB Infinity Cache.
- All engine paths, including q4lite and split, may be rewritten or replaced without per-experiment approval. Inkling is frozen and not an active optimization target, but changes are permitted when justified. Use reversible experiment branches and preserve baseline commits.
- Preserve zero unintended SSD spill (deliberate PLE placement is allowed) and use OS-specific reference VRAM budgets (`14,848 MiB` Windows 11 WDDM / `15,360 MiB` Ubuntu 24.04 Display / `15,872 MiB` Ubuntu 24.04 Headless iGPU).
- Any new `gfx1101` kernel or XeStrata MIX1 (`mix-s`, `FWHT128 + L=12` trellis) decoder integration must pass A/B decode `tok/s` and `rocm-smi` / `/proc/vmstat` 0-SSD verification before adoption, alongside KLD <= 0.006, Needle 3/3 and stability checks. Reference VRAM budgets may be retuned on the target OS with measured safe headroom.
