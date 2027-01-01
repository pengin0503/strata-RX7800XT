# Strata RX 7800 XT + RTX 3060 (28 GB 2-GPU) Agent Operating Guide

- **Repo / branch**: `pengin0503/strata-RX7800XT` (`~/Strata` on Ubuntu), `rx7800xt-opt`. No Releases or tags.
- **Target**: Ubuntu 24.04.5 LTS, RX 7800 XT (native KFD / ROCm 10.2) + RTX 3060 (CUDA), 28 GB 2-GPU. No obligation to retain non-target backends/architectures or C++17 fallback overhead. **KEEP and optimize CUDA `sm_86` / `--gpu2` / 2-GPU hetero paths.**

## Mission

- **Primary objective (owner, 2026-12-31): new models, quantizations and techniques should run fast soon after release.** Reuse fast operators by their exact layout, shape, graph semantics and backend; specialize a new kernel only for a measured gap. Match per-role encodings, never just filenames or model-wide quant labels. Preserve measured Swift/Glimmer paths.
- A trusted, installed local engine is an interim route when the native graph is incompatible. Keep recognized, runnable, correct and measured-fast separate. Use explicit RX/RTX placement; no silent CPU, swap or SSD substitution.
- Historical [performance/quality stretch targets][spec]: **260 tok/s ordinary decode, 1,000 committed tok/s speculative decode, 12,000 tok/s fresh 8K prefill, native 1,048,576-token context**. Do not promise these for new artifacts. Test short/long quality, reasoning, code, Japanese and stability.
- Prioritize first valid inference and benchmark. Reuse incremental Linux builds and checked fixtures; compare identical artifacts and mark unavailable metrics unknown. Prefer KFD on AMD, CUDA on NVIDIA and preserve proven paths.
- **Do not wait idly for the board.** Finish offline correctness/build/fixture checks first; put hardware-only work in BOARD with exact commands and completion gates. Use [prepared, shared-baseline screening](docs/KFD_2GPU_RELAY.md#配置候補が多数ある場合の短時間探索) to reduce model loads; keep screening, interrupted receipts and full qualification distinct. Continue independent NOW/NEXT work, not concurrent resource-heavy work during timed measurements.
- **Real long-context adoption:** 64K/256K actual input, not just an allocated cap or shorter surrogate. [Long-position component replay](docs/SWIFT_LONG_AB.md#reduce-full-context-development-time-without-reducing-qualification) helps development; do not use it or cached state/results to accept/reject full-model changes. Fresh matched E2E at the affected real lengths and original quality gates are mandatory for adoption.
- **Remote validation (owner, 2026-12-31):** cloud full builds optional. Use `python3 tools/ci_hardware_free_all.py --quick --changed-only` (+ `--base-rev REV` for committed changes), and `tools/cmake_target_loop.py --tu`. State unverified board results.
- Iterate autonomously on reversible in-scope changes, including replacing superseded paths; escalate irreversible data loss or hardware damage risks.

## Model openness and meaningful validation (owner, 2026-12-31)

One shared branch: no persistent stable/model/backend branches. No model-name, quant-label, catalog or arbitrary-cap veto. Choose compatible routes by actual metadata, geometry, operators and available resources; record justified constraints, not invented limits. Fast-path refusal is not model refusal. Preserve real no-swap, no unintended spill, quality and safety. Follow the mandatory [model openness rule](.agents/rules/model-openness.md).

## Target hardware & Ubuntu profile

Stock RX 7800 XT (`gfx1101`, 60 CUs, Wave32, LDS <= 32,768 B, 64 MiB MALL, 16 GB VRAM) + NVIDIA RTX 3060 (`sm_86`, 12 GB VRAM, OCuLink Gen3 x4, active `--gpu2` hetero relay) = 28 GB 2-GPU; Ryzen 7 9700X (8C/16T Zen 5, AVX-512, `gfx1036` iGPU), ASUS TUF GAMING B650-PLUS WIFI, 32 GB DDR5-5600. Permanent iGPU display via board DP 1.4 so RX 7800 XT is headless (`15872 MiB` cap).

- **Ubuntu 24.04.5 LTS + apt ROCm 10.2:** `amdrocm10.2-gfx1101` and `amdrocm-core-sdk10.2-gfx1101`; never use `amdgpu-install`. Native KFD/amdgpu driver stack (no WDDM TDR).
- **VRAM Caps:** `STRATA_HIP_SAFE_CAP_MIB`: **15872 MiB** headless (active; `15360 MiB` legacy dGPU-display fallback only).
- **Host Memory:** `vm.swappiness=0`, swap=0, 2 MiB HugePages / `mlock` via `tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh`. Windows `K:\Models` mounted **read-only** at `/mnt/win-k-models`.

## Cold start and workflow

1. Read this file and [the live queue](docs/NEXT_ACTION.md). Start NOW; WAIT is an unblock condition, not work. BOARD needs the owner’s hardware. No chat, full CI, archive, or other document is required to choose.
2. Before executing NOW, run `python3 tools/next_action.py` (offline first row and base digest; repair errors, never guess); `python3 tools/agy_context_pack.py --compact` adds optional host context. Read linked evidence only for the selected row.
3. Replace rows by ID, never append a session log. Save measurements in the [ledger](docs/RX7800XT_MEASURED_LEDGER.md) under the [experiment protocol][protocol]. Keep completion gates, board waits, and evidence distinct. For concurrent edits use `python3 tools/next_action.py --apply CANDIDATE --expect BASE_SHA256`; check before publishing (including API edits).

## Hard invariants

- Check access to `/dev/kfd` and the RX render node on board. Cloud compilation is not GPU execution.

- OS swap and unintended SSD spill: **0 B**. Keep `STRATA_DRIVE_TEMP` UNSET. Deliberate RAM/SSD PLE placement is allowed when measured.
- Adopt reproducible target-hardware gains with **ΔKLD ≤ 0.005 (hard cap 0.006)**, **Needle 3/3**, stability, and zero unintended spill. Delete superseded paths directly after validation; Git history is the rollback mechanism.
- Never delete `docs/bench-results/`, `docs/history/`, `docs/research/` or `PROGRESS.md`.
- Keep shared helpers clean where it does not hurt hot-path performance; never let deduplication or abstraction rules block kernel specialization, inlining, or zero-overhead dispatch. See the shared contracts in [MODEL_DEDUP_ARCHITECTURE.md](docs/MODEL_DEDUP_ARCHITECTURE.md).

[RX 7800 XT invariants][os] are always-on; [kernel rules][kernels] apply to `engine/**`.

[spec]: docs/research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md
[protocol]: docs/ARCHITECTURE_EXPERIMENT_PROTOCOL.md
[os]: .agents/rules/dual-os-invariants.md
[kernels]: .agents/rules/gfx1101-kernels.md

- OpenCode loads the same two sources. Optional [GPU review guide](docs/OPENCODE_DS_GUIDE.md).

## Context SSOT maintenance (anti-drift)

- Keep mutable hardware/OS/gate specs in `AGENTS.md`; link from skills, rules and guides.
- Whenever hardware, OS, VRAM caps, or policy change: update `AGENTS.md` first, add obsolete terms to `banned` in `tools/check_context_ssot.py`, and run `python3 tools/check_context_ssot.py`.
- Local checks and optional pre-commit (`bash tools/install_context_hooks.sh`) are primary; GitHub Actions backs them up.
