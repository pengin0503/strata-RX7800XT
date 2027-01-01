# OpenCode (`ds`) Execution Discipline — RX 7800 XT

Follow `AGENTS.md` and `docs/NEXT_ACTION.md`. Apply these rules automatically:

1. **Fast iteration loop (2-stage verify)**:
   - Build only the target you need (`bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer` or `cmake --build build --target <target> -j`).
   - For VGPR/spill tuning, check compiler resource usage (`-Rpass-analysis=kernel-resource-usage` or `rocprofv3` with `--max-tokens 16`) before running full benchmarks—discard spills or VGPR regressions immediately.
   - During rapid prototyping, test with `--verify-gpu-cpu` + a quick single run (or `--repeat 3` in one process to avoid repeated 30B GGUF load). Run full quality gates on winning candidates.
   - Minimize round-trips on large files (`glimmer_e2e_runner.cpp`, `glimmer_dflash2_gfx1101.hip`): use `grep -n` to locate target functions and read only the needed line range.
2. **Full-tree sweep once validated**: Once a bug fix (e.g., Wave32 DPP `bound_ctrl:0`, indirect state guards) or kernel optimization (e.g., FP16 WMMA A-swap, `readfirstlane` SGPR scalarization) is verified, run `grep -rn` across `engine/src/glimmer/` (and relevant `engine/src/` paths) to apply it to **all** sibling sites in the same pass.
3. **Don't stop at the first working speedup**: After a kernel speeds up, check VGPR/occupancy, redundant launch counts, and the next top-3 hotspots before closing the iteration.
4. **Interrupt-safe progress**: When resuming after an interruption, check `git status` / `git diff` / latest commit first, and replace the affected row in `docs/NEXT_ACTION.md` with its current gate and evidence. Keep raw measurements and dead ends in the linked ledger, not the queue.
5. **Active scope**:
   - Focus strictly on Ubuntu 24.04.5 LTS + **RX 7800 XT (`gfx1101`, 16 GB, `15872 MiB` headless cap) + RTX 3060 (`sm_86`, 12 GB, OCuLink Gen3 x4, `--gpu2` active 2-GPU hetero)** maximum performance for **Muse Glimmer 1.5-30B** and **Native Strata** (`Qwen4-35B-A3B`). **KEEP and optimize active CUDA `sm_86` / `--gpu2` / 2-GPU hetero relay paths**; zero compatibility retention for Windows/WDDM, SYCL, Metal, non-`gfx1101` AMD archs, or legacy fallbacks.
   - Keep `SWAP = (0, 0)`, and never emit `v_dot4_i32_i8` or `bound_ctrl:1` on Wave32 DPP `row_shr` max/min reductions.
   - Promote validated fast paths directly to default ON and remove superseded slow paths instead of keeping default-OFF guards.
6. **Lightweight 1-line progress updates**: Before switching phases (investigate -> edit -> build -> measure) or running a long command, output one short Japanese line stating what you are doing and why.
7. **Parallel background subagents (GPU-safe)**: Keep all GPU runs strictly single-process in the parent session to avoid VRAM contention across the 28 GB 2-GPU budget (`15872 MiB` RX 7800 XT + 12 GB RTX 3060). Launch CPU-only background subagents in parallel while building/benchmarking.
