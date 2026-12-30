# Strata RX 7800 XT + RTX 3060 (28 GB 2-GPU) Agent Operating Guide

- **Repo / branch**: `pengin0503/strata-RX7800XT` (`~/Strata` on Ubuntu), `rx7800xt-opt`. No Releases or tags.
- **Target**: Ubuntu 24.04.5 LTS + **AMD Radeon RX 7800 XT (`gfx1101`, 16 GB, KFD Native / ROCm 10.2) + NVIDIA RTX 3060 (`sm_86`, 12 GB, OCuLink Gen3 x4, CUDA FFN/PLE/DFlash2/LM-Head relay)** — Linux-only 28 GB heterogeneous 2-GPU machine. Zero compatibility obligation to Windows/WDDM, SYCL, Metal, non-`gfx1101` AMD archs, portable x86 fallbacks, or C++17. **KEEP and optimize CUDA `sm_86` / `--gpu2` / 2-GPU hetero paths.**

## Mission

- **Sole primary objective (owner, 2026-12-15):** pursue the full theoretical-limit [performance and quality specification][spec]: **260 tok/s non-speculative decode, 1,000 committed tok/s speculative decode, 12,000 tok/s fresh 8K prefill, native 1,048,576-token context**, and its full context-length, resource, quality and stability targets. The final target is always the first target. No phased, intermediate, lowered substitute or stopping-point goals. Split work and measurements, not the objective. Report gaps and measured limits; partial gains are not completion. Pursue substantiated higher limits.
- **Quality improvement is coequal in the primary objective (owner, 2026-12-15):** improve practical reasoning, coding, Japanese/multilingual, long-context and agent-task quality, not just parity. Explore precision recovery, PLE precision, numerical fixes, target LoRA/distillation and inference policy under matched budgets. Measure task success independently of execution parity, quantization fidelity and draft acceptance. Never invent gains or sacrifice quality for speed by default.
- **Ruthless performance-first execution:** remove anything that impedes maximum RX 7800 XT (`gfx1101`) + RTX 3060 (`sm_86`) 2-GPU speed — including compatibility layers, legacy fallbacks, default-OFF crutches, unused backend code (Windows/WDDM/DXGI, SYCL, Metal, non-`gfx1101` AMD archs, portable CPU paths), unnecessary abstraction/indirection, and artificial CI or directory-freeze friction. **Preserve and optimize active RTX 3060 (`sm_86`) CUDA / `--gpu2` / 2-GPU hetero relay paths.**
- Pursue breakthroughs: breaking changes, full rewrites (including direct `/dev/kfd` + PM4 + SDMA v6 bypassing HIP/ROCr, C++23, kernel fusion, scheduling, custom layouts, quantization, and repartitioning) are encouraged directly in-place. No engine source paths are protected or frozen. Preserve Git rollback for recovery.
- Profile, implement, build, measure and iterate autonomously. Reversible in-scope changes, including breaking changes and deletions of superseded paths, need no approval. Escalate only irreversible user data loss or physical hardware damage risks.

## Target hardware & Ubuntu profile

Stock RX 7800 XT (`gfx1101`, 60 CUs, Wave32, LDS <= 32,768 B, 64 MiB MALL, 16 GB VRAM) + NVIDIA RTX 3060 (`sm_86`, 12 GB VRAM, OCuLink Gen3 x4, active `--gpu2` hetero relay) = 28 GB 2-GPU; Ryzen 7 9700X (8C/16T Zen 5, AVX-512, `gfx1036` iGPU), ASUS TUF GAMING B650-PLUS WIFI, 32 GB DDR5-5600. Permanent iGPU display via board DP 1.4 so RX 7800 XT is headless (`15872 MiB` cap).

- **Ubuntu 24.04.5 LTS + apt ROCm 10.2:** `amdrocm10.2-gfx1101` and `amdrocm-core-sdk10.2-gfx1101`; never use `amdgpu-install`. Native KFD/amdgpu driver stack (no WDDM TDR).
- **VRAM Caps:** `STRATA_HIP_SAFE_CAP_MIB`: **15872 MiB** headless (active; `15360 MiB` legacy dGPU-display fallback only).
- **Host Memory:** `vm.swappiness=0`, swap=0, 2 MiB HugePages / `mlock` via `tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh`. Windows `K:\Models` mounted **read-only** at `/mnt/win-k-models`.

## Cold start and workflow

1. Read this guide. In a local checkout run `python3 tools/agy_context_pack.py --compact` (`/session-resume`).
2. Read [next actions](docs/NEXT_ACTION.md) for priorities and the [measured ledger](docs/RX7800XT_MEASURED_LEDGER.md) for evidence. Follow the [experiment protocol][protocol].
3. Choose experiments from current profiling evidence; don't repeat identical failures.
4. Check KLD, Needle and zero unintended spill with `tools/agy_kld_regression_guard.py`; record via `tools/agy_session_logger.py`. Remote agents: run hardware-free verification, leave hardware reproduction commands, and never fabricate hardware measurements.

## Hard invariants

- OS swap and unintended SSD spill: **0 B**. Keep `STRATA_DRIVE_TEMP` UNSET. Deliberate RAM/SSD PLE placement is allowed when measured.
- Adopt reproducible target-hardware gains with **ΔKLD ≤ 0.005 (hard cap 0.006)**, **Needle 3/3**, stability, and zero unintended spill. Delete superseded paths directly after validation; Git history is the rollback mechanism.
- Never delete `docs/bench-results/`, `docs/history/`, `docs/research/` or `PROGRESS.md`.
- Keep shared helpers clean where it does not hurt hot-path performance; never let deduplication or abstraction rules block kernel specialization, inlining, or zero-overhead dispatch.

[RX 7800 XT invariants][os] are always-on; [kernel rules][kernels] apply to `engine/**`.

[spec]: docs/research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md
[protocol]: docs/ARCHITECTURE_EXPERIMENT_PROTOCOL.md
[os]: .agents/rules/dual-os-invariants.md
[kernels]: .agents/rules/gfx1101-kernels.md

- **OpenCode (`ds`) discipline**: See [docs/OPENCODE_DS_GUIDE.md](docs/OPENCODE_DS_GUIDE.md) (auto-loaded by `opencode.json`).

## Context SSOT maintenance (anti-drift)

- Keep mutable hardware/OS/gate specs centralized in `AGENTS.md`; reference `AGENTS.md` from skills, rules, and guides instead of duplicating values.
- Whenever hardware, OS, VRAM caps, or policy change: update `AGENTS.md` first, add obsolete terms to `banned` in `tools/check_context_ssot.py`, and run `python3 tools/check_context_ssot.py`.
- Enforced automatically via GitHub Actions (`.github/workflows/context-ssot.yml`), `tools/test_rx7800xt_invariants.py`, and optional local pre-commit hook (`bash tools/install_context_hooks.sh`).
