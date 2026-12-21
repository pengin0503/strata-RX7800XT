# OpenCode (`ds`) Execution Discipline — RX 7800 XT

Follow `AGENTS.md` and `docs/NEXT_ACTION.md` as usual. Apply these rules automatically without extra slash commands:

1. **Fast iteration loop (2-stage verify)**:
   - Build only the target you need (`bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer` or `cmake --build build --target strata-glimmer -j`).
   - For VGPR/spill tuning, check compiler resource usage (`-Rpass-analysis=kernel-resource-usage` or `rocprofv3` with `--max-tokens 16`) before running full benchmarks—discard spills or VGPR regressions immediately.
   - During rapid prototyping, test with `--verify-gpu-cpu` + a quick single run (or `--repeat 3` in one process to avoid repeated 30B GGUF load). Run the full `tools/rx7800xt_glimmer_i8_quality_gate.py` only on winning candidates.
   - Minimize round-trips on large files (`glimmer_e2e_runner.cpp`, `glimmer_dflash2_gfx1101.hip`): use `grep -n` to locate target functions and read only the needed line range; batch independent shell checks into one command.
2. **Full-tree sweep once validated**: Once a bug fix (e.g., Wave32 DPP `bound_ctrl:0`, HIP Graph `d_pos_ptr` guard) or kernel optimization (e.g., FP16 WMMA A-swap, `readfirstlane` SGPR scalarization) is verified to work, run `grep -rn` across `engine/src/glimmer/` (and relevant `engine/src/` paths) to apply it to **all** sibling sites in the same pass, or note why any site was skipped.
3. **Don't stop at the first working speedup**: After a kernel speeds up, check VGPR/occupancy, redundant launch counts (fusable quantize/norm launches), and the next top-3 hotspots before closing the iteration.
4. **One reversible topic per step (interrupt-safe)**: Scope each step to one measurable hypothesis. When resuming after an interruption, check `git status` / `git diff` / latest commit first for missed sweeps or unrun gates, and record completed measurements, dead ends, and the next concrete action in `docs/NEXT_ACTION.md` before stopping.
5. **Active scope & promotion gates**:
   - Focus on **Muse Glimmer 1.5-30B** and **Native Strata** (`Qwen4-35B-A3B`). Skip `engine/src/mix/` (`mix-s`) and Windows.
   - Keep `GPU_MAX_HW_QUEUES` unset, `SWAP = (0, 0)`, and never emit `v_dot4_i32_i8` or `bound_ctrl:1` on Wave32 DPP `row_shr` max/min reductions.
   - Keep new fast paths (e.g., `STRATA_GLIMMER_IQ3_I8_WMMA`) default OFF (`kDefaultEnableIq3I8Wmma = false`) until `tools/rx7800xt_glimmer_i8_quality_gate.py` returns `PASS_DEFAULT_ON_READY`.
6. **Lightweight 1-line progress updates**: Before switching phases (investigate -> edit -> build -> measure) or running a long command, output one short Japanese line stating what you are doing and why (e.g., `[計測] i8_kernel の VGPR と上位カーネルを確認します`). Keep it to 1 line—no long reasoning dumps.
7. **Parallel background subagents (GPU-safe)**: Keep all GPU runs (benchmarks, `--verify-gpu-cpu`, `rocprofv3`) strictly single-process in the parent session to avoid 16 GB VRAM contention. While waiting on builds or benchmarks—or when exploring large files (`glimmer_dflash2_gfx1101.hip`, `glimmer_e2e_runner.cpp`)—launch background subagents in parallel to keep parent context lean: `Explore` (next hotspot lookup), `sweep-auditor` (`grep` sibling sweep & RDNA3 checks), `kernel-reviewer` (VGPR/LDS/Wave32 diff review), and `cpu-tester` (CPU-only C++/Python/Lean checks).
