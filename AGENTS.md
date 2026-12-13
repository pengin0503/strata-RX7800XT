# Strata — RX 7800 XT (`gfx1101`) Agent Operating Guide

- **Repository**: `pengin0503/strata-RX7800XT` (Ubuntu default clone: `~/Strata`)
- **Primary Branch**: `rx7800xt-opt`
- **Build Scope**: HIP/ROCm `gfx1101` only (`GGML_CUDA=OFF`, `GGML_SYCL=OFF`, `GGML_METAL=OFF`). No GitHub Releases or tags.

## Mission and operating principles

- Maximize local LLM inference performance on the owner's specific PC, primarily Ubuntu 24.04 LTS and gfx1101. Portability and general-user features are not goals.
- Optimize prefill, decode, latency, sustained throughput, memory capacity and efficiency while preserving correctness, quality and stability. Use CPU, GPU, RAM, VRAM and deliberate SSD placement as a coordinated system.
- Actively pursue architectural breakthroughs, including breaking changes, full rewrites, kernel fusion, execution scheduling, model formats, quantization, and CPU/GPU/memory repartitioning. No engine source path is protected from optimization. Inkling development is frozen and low priority, not prohibited; change it only when justified by shared infrastructure or measurable benefit. Preserve reproducible baselines and rollback via Git; revisit failed approaches when assumptions or implementations materially change.
- Work autonomously within scope: profile, implement, build, measure, analyze and iterate without routine confirmation. Reversible breaking code changes within the optimization mission need no approval. Escalate irreversible data loss, hardware safety risks or changes outside the mission.
- Minimize owner management burden. Keep current priorities in NEXT_ACTION and measured evidence in the ledger; keep this guide focused on durable policy. Reuse and consolidate tooling rather than expanding it without demonstrated benefit.
- These rules apply to all agents, not only Antigravity. Slash commands are optional conveniences; underlying scripts are the portable interface.
- Windows is a historical comparison/fallback environment, not a coequal optimization target.

## Target Hardware (Stock-Clocked)

- **GPU**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GB VRAM)
- **CPU / Board / RAM**: Ryzen 7 9700X (iGPU `gfx1036`) on **ASUS TUF GAMING B650-PLUS WIFI**, 32 GB DDR5-5600
- **Preferred Ubuntu Target**: Permanent 9700X iGPU display (board DP 1.4) + **headless RX 7800 XT (`STRATA_HIP_SAFE_CAP_MIB=15872`, `15.50 GiB`)**

## Zero-History Cold-Start Protocol (100% Repo-Backed)

1. Read this guide first. If a local checkout is available, run `python3 tools/agy_context_pack.py --compact` (`/session-resume`).
2. Read `docs/NEXT_ACTION.md` and `docs/RX7800XT_MEASURED_LEDGER.md`. Follow `docs/ARCHITECTURE_EXPERIMENT_PROTOCOL.md` for experiments and handoff.
3. On the target Linux machine, run `bash tools/ROCM-ENV-DOCTOR-LINUX.sh`, `bash tools/CHECK-TELEMETRY-DEPS-LINUX.sh`, and `bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh`.
4. Hunt bottlenecks via `tools/agy_bottleneck_hunter.py` (`/linux-bottleneck-hunt`) and screen ideas via `tools/agy_dead_end_checker.py` — avoid identical retries; reassess when conditions change.
5. Select experiments from current profiling evidence; the priority pipeline is optional, not mandatory. Validate KLD/Needle/zero unintended SSD spill with `tools/agy_kld_regression_guard.py`, and log via `tools/agy_session_logger.py`.

Remote agents must not claim hardware measurements; use CI/static tests and leave reproducible hardware validation commands. Skip completed setup checks. Historical helper output cannot override this guide.

## Dual-OS Operating Summary (Strictly Separated)

Never merge or cross-apply numeric caps between OSes. See `.agents/rules/dual-os-invariants.md`.

- **Ubuntu 24.04.5 LTS + apt ROCm 10.2** (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`; never `amdgpu-install`; verify `Agent 2 = gfx1101`):
  - Native KFD/amdgpu (no WDDM 2s TDR).
  - **VRAM cap**: `15872 MiB` (`15.50 GiB`) headless (preferred) / `15360 MiB` (`15.00 GiB`) display fallback.
  - `STRATA_HIP_GRAPH`: opt-in A/B testable (`0` vs `1`).
  - Host memory: `vm.swappiness=0`, Swap=`0`, 2 MiB HugePages / `mlock` (`tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh`); Windows `K:\Models` RO-mounted at `/mnt/win-k-models`.
- **Windows 11 + TheRock ROCm 10.2** (`K:\Strata\.rocm-win`):
  - WDDM cap: `STRATA_HIP_SAFE_CAP_MIB=14848` (`14.50 GiB`), `STRATA_HIP_GRAPH=0`, `GPU_MAX_HW_QUEUES` UNSET, `HSA_OVERRIDE_GFX_VERSION` UNSET, graceful exit only.

## Shared Hard Invariants

- **Zero unintended SSD spill**: Keep OS swap and unintended memory-pressure spill at `0 B`; keep `STRATA_DRIVE_TEMP` UNSET for the existing spill mechanism. Explicit PLE placement across RAM and SSD is permitted to free RAM. Treat intentional placement separately from spill in measurements; benchmark capacity, latency, throughput and quality before adoption. Do not weaken existing spill or quality gates.
- **Precision baselines**: `STRATA_HC_Q8=0` and `STRATA_KV_FP8=0` are reference settings, not experimental restrictions.
- **Adoption gates**: Experimental branches may enable or replace implementations directly. Adopt only after reproducible target-hardware gains, KLD (`<= 0.006`), Needle `3/3`, stability and no unintended spill. Remove superseded implementations when validated; retain Git rollback.
- **Protected evidence**: Never delete `docs/bench-results/`, `docs/history/`, `docs/research/`, or `PROGRESS.md`.

## Rules, Skills (15) & Helper Tools

- **Rules**: `.agents/rules/dual-os-invariants.md` (`always_on`), `.agents/rules/gfx1101-kernels.md` (`glob: engine/**`)
- **Skills (15)**: `/session-resume`, `/linux-igpu-headless`, `/linux-day1-pipeline`, `/linux-build`, `/linux-bench`, `/linux-profile`, `/linux-bottleneck-hunt`, `/linux-power-cost`, `/linux-longctx`, `/zero-config-autotune`, `/dead-end-audit`, `/log-result`, `/win11-build`, `/win11-bench`, `/rx7800xt-real-hw-autofix`
- **Build & Env**: `tools/BUILD-STRATA-LINUX-ROCM102.sh`, `tools/CHECK-TELEMETRY-DEPS-LINUX.sh`, `tools/ROCM-ENV-DOCTOR-LINUX.sh`, `tools/DETECT-GFX1101-HEADLESS-LINUX.sh`, `tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh`, `tools/LINUX-QUICKSTART-CLONE-AND-RUN.sh`
- **Pipelines & Auto-Tuner**: `tools/agy_priority_pipeline_runner.py`, `tools/strata_zero_config_autotuner.py`, `tools/LINUX-DAY1-FULL-SUITE.sh`, `tools/LINUX-LONGCTX-NEEDLE-BENCH.sh`
- **Wave 4 Ports & Gates**: `tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh`, `tools/BENCH-MULTITURN-20T-LINUX.sh`, `tools/ZERO-SPILL-AUDIT-LINUX.sh`, `tools/TUNE-HIPBLASLT-SAFE-LINUX.sh`, `tools/agy_bottleneck_hunter.py`, `tools/rocm_power_thermal_cost.py`, `tools/linux_vs_win11_ab_reporter.py`, `tools/agy_kld_regression_guard.py`, `tools/agy_dead_end_checker.py`, `tools/agy_pr24_readiness_report.py`, `tools/agy_context_pack.py`, `tools/agy_session_logger.py`
