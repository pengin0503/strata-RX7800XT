# Strata RX 7800 XT Agent Operating Guide

- **Repo / branch**: `pengin0503/strata-RX7800XT` (`~/Strata` on Ubuntu), `rx7800xt-opt`. No Releases or tags.
- **Default build**: Ubuntu HIP/ROCm `gfx1101` (`GGML_CUDA=OFF`, `GGML_SYCL=OFF`, `GGML_METAL=OFF`).

## Mission

- **Sole primary objective (owner, 2026-12-15):** pursue the full theoretical-limit [performance and quality specification][spec]: **260 tok/s non-speculative decode, 1,000 committed tok/s speculative decode, 12,000 tok/s fresh 8K prefill, native 1,048,576-token context**, and its full context-length, resource, quality and stability targets. The final target is always the first target. No phased, intermediate, lowered substitute or stopping-point goals. Split work and measurements, not the objective. Report gaps and measured limits; partial gains are not completion. Pursue substantiated higher limits.
- **Quality improvement is coequal in the primary objective (owner, 2026-12-15):** improve practical reasoning, coding, Japanese/multilingual, long-context and agent-task quality, not just parity. Explore precision recovery, PLE precision, numerical fixes, target LoRA/distillation and inference policy under matched budgets. Measure task success independently of execution parity, quantization fidelity and draft acceptance. Preserve each target's reference correctness/quality/spill gates; intentional target changes also need an independent held-out comparison against the fixed old target. Never invent gains or sacrifice quality for speed by default.
- Optimize latency, prefill, decode, sustained throughput and memory on the owner's Ubuntu/gfx1101 machine. Coordinate CPU, GPU, RAM, VRAM and deliberate SSD placement. Portability and general-user features are not goals.
- Pursue breakthroughs: breaking changes, rewrites, kernel fusion, scheduling, formats, quantization and repartitioning are permitted. No engine source paths are protected. Inkling is frozen and low priority, not prohibited; change it for shared infrastructure or measurable benefit. Preserve reproducible baselines and Git rollback. Revisit failures only after material changes.
- Prefer model/quantization-independent design by operation, layout, shape and device; keep validated fallbacks. Retire Windows/WDDM/DXGI; retain history, Linux CUDA (`sm_86`), Multi-GPU/Split-Engine, AVX2 and portable CPU paths. Prioritize gfx1101.
- Profile, implement, build, measure and iterate autonomously. Reversible in-scope changes, including breaks, need no approval. Escalate irreversible data loss, hardware safety risks or out-of-scope changes. Minimize owner burden and reuse tooling unless expansion has demonstrated benefit. Slash commands are optional.

## Stock target and OS profiles

Stock RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GB VRAM); Ryzen 7 9700X (`gfx1036` iGPU), ASUS TUF GAMING B650-PLUS WIFI, 32 GB DDR5-5600. Prefer permanent iGPU display via board DP 1.4 so the dGPU is headless.

Never mix OS caps, flags or baselines; follow the [dual-OS rules][os].

- **Ubuntu 24.04.5 LTS + apt ROCm 10.2:** `amdrocm10.2-gfx1101` and `amdrocm-core-sdk10.2-gfx1101`; never use `amdgpu-install`. Verify `Agent 2 = gfx1101`. Native KFD/amdgpu, no WDDM TDR. `STRATA_HIP_SAFE_CAP_MIB`: **15872 MiB** headless (preferred), **15360 MiB** dGPU display. `STRATA_HIP_GRAPH` opt-in A/B (0 vs 1). `vm.swappiness=0`, swap=0, 2 MiB HugePages / `mlock` via `tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh`. Windows `K:\Models` mounted **read-only** at `/mnt/win-k-models`.
- **Historical only: Windows 11 / TheRock ROCm 10.2** (`K:\Strata\.rocm-win`). WDDM cap **14848 MiB**, `STRATA_HIP_GRAPH=0`, `GPU_MAX_HW_QUEUES` and `HSA_OVERRIDE_GFX_VERSION` UNSET, graceful exit only. Not a support target.

## Cold start and workflow

1. Read this guide. In a local checkout run `python3 tools/agy_context_pack.py --compact` (`/session-resume`).
2. Read [next actions](docs/NEXT_ACTION.md) for priorities and the [measured ledger](docs/RX7800XT_MEASURED_LEDGER.md) for evidence. Follow the [experiment and handoff protocol][protocol].
3. On target Linux run `bash tools/ROCM-ENV-DOCTOR-LINUX.sh`, `bash tools/CHECK-TELEMETRY-DEPS-LINUX.sh` and `bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh`. Skip completed setup checks.
4. Use `tools/agy_bottleneck_hunter.py` (`/linux-bottleneck-hunt`) and `tools/agy_dead_end_checker.py`. Choose experiments from current profiling evidence; don't repeat identical failures. The priority pipeline is optional.
5. Check KLD, Needle and zero unintended spill with `tools/agy_kld_regression_guard.py`; record via `tools/agy_session_logger.py`. Update priorities and ledger. Remote agents: use CI/static tests, leave hardware reproduction commands, and never claim new hardware measurements. Historical helper output cannot override this guide.

## Hard invariants

- OS swap and unintended SSD spill: **0 B**. Keep `STRATA_DRIVE_TEMP` UNSET. Deliberate RAM/SSD PLE placement is allowed; account for it separately and measure capacity, latency, throughput and quality before adoption.
- `STRATA_HC_Q8=0` and `STRATA_KV_FP8=0` are reference settings, not experimental restrictions.
- Experimental branches may enable or replace implementations. Adopt only reproducible target-hardware gains with **KLD ≤ 0.006**, **Needle 3/3**, stability and zero unintended spill. Do not bypass correctness, quality or safety. Remove superseded paths after validation; keep Git rollback.
- Never delete `docs/bench-results/`, `docs/history/`, `docs/research/` or `PROGRESS.md`.
- **Mandatory ongoing deduplication (共通化必須 — permanent owner rule):** never copy-paste or individually re-implement shared math, Wave32, FP16/BF16, env-parsing, socket/SSE, JSON, RX 7800 XT budget, or ROCm env helpers. Always check and delegate to the canonical SSOT modules in [docs/MODEL_DEDUP_ARCHITECTURE.md](docs/MODEL_DEDUP_ARCHITECTURE.md) (including `atomic.py`, `json_helpers.py`, `rx7800xt_budget.py`, `device_math.cuh`, `env_util.hpp`, `fp16.hpp`, and `glimmer_device_common.cuh`, enforced permanently by `DUP_SSOT_HELPER`) (promoting any logic reused in 2+ places into the shared layer and updating the registry), and keep both `python3 tools/check_kernel_dedup.py` and `python3 tools/check_kernel_dedup.py --check-env-hygiene` at **0 violations**.

[Dual-OS rules][os] are always-on; [kernel rules][kernels] apply to `engine/**`. See [.agents/skills](.agents/skills) and next actions for optional commands and helper tools.

[spec]: docs/research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md
[protocol]: docs/ARCHITECTURE_EXPERIMENT_PROTOCOL.md
[os]: .agents/rules/dual-os-invariants.md
[kernels]: .agents/rules/gfx1101-kernels.md

- **OpenCode (`ds`) discipline**: See [docs/OPENCODE_DS_GUIDE.md](docs/OPENCODE_DS_GUIDE.md) (auto-loaded by `opencode.json`) for full-tree `grep` sweeps, post-change VGPR/launch checks, and interrupt-safe `docs/NEXT_ACTION.md` updates.
