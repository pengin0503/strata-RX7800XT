# AGY Last Handoff

- **Timestamp (UTC)**: `2026-12-27T11:57:36+00:00`
- **Repository**: `/home/pengin0503/Strata`

## Git State
- **Available**: `True`
- **Branch**: `rx7800xt-opt`
- **HEAD**: `c47637983`
- **Dirty Files**: `21`
- **Recent Commits**:
  - `c47637983 Merge commit '9dda296b1' into rx7800xt-opt`
  - `9dda296b1 docs(kfd): record dual-GPU FFN resource deltas and hardware checks`
  - `407b25d28 perf(gfx1101): shorten PF128 fragment lifetimes and pack Q6_K plane shifts`
  - `8a26eeadd test(kfd): check RTX FP16 outputs against CPU-rounded FP32 projections`
  - `2cbf47592 perf(sm86): unpack four Q6_K weights together and bound register use`

## OS Profile (2026-12-27 snapshot — regenerate via `python3 tools/agy_context_pack.py --write-handoff` on target HW)
- **Profile ID**: `linux-headless` (simulated: `False`)
- **Platform**: Ubuntu 24.04.5 LTS (Headless, Ryzen 7 9700X iGPU display) — **RX 7800 XT (`gfx1101`, 16 GB, ROCm 10.2 KFD native) + RTX 3060 (`sm_86`, 12 GB, OCuLink Gen3 x4, `--gpu2` active 2-GPU hetero)** = 28 GB 2-GPU.
- **Safe VRAM Cap**: `STRATA_HIP_SAFE_CAP_MIB=15872` (15.50 GiB, RX 7800 XT headless cap)
- **HIP Graph Policy**: `STRATA_HIP_GRAPH=opt-in A/B`
- **Note**: KFD native headless reference budget (~0.50 GiB reserve, 15872 MiB); retune only with measured safe headroom.
- **Note**: STRATA_HIP_GRAPH is opt-in A/B only (default OFF, requires KLD gate).

## Linux Live Probes
- **ROCm**: available=`True`, hipcc=`/usr/bin/hipcc`, dirs=`['/opt/rocm']`
- **Model Mount (`/mnt/win-k-models`)**: mounted=`False`, read_only=`False`, fstype=`None`
- **Swap (0-SSD Check)**: ok=`False`, swappiness=`0`, active_swaps=`['/swap.img']`

## Hard Invariants
- **0-SSD**: Zero unintended SSD spill and OS swap; deliberate PLE SSD placement is allowed.
- **GPU_MAX_HW_QUEUES**: Must remain UNSET (do not export or override in launch scripts).
- **STRATA_HC_Q8=0**: Reference baseline 0; controlled experiments may vary it, adoption requires quality gates.
- **STRATA_KV_FP8=0**: Reference baseline 0; controlled experiments may vary it, adoption requires quality gates.
- **Protected Evidence**: No engine source paths are protected or frozen; all engine paths are editable. Preserve historical evidence (`docs/bench-results/`, `docs/history/`, `docs/research/`, `PROGRESS.md`).
- **Adoption Gates**: Experimental branches may replace implementations; adoption requires measured gains, KLD <= 0.006, Needle 3/3, stability and zero unintended spill.

## Current Records / Next Action Queue / Historical Failures — superseded pointer

This 2026-12-27 handoff copied the active records, next action queue and historical failures verbatim into this page. Those bodies are now superseded by the single-source canonical pages (untouched):

- **Current records & next action queue**: [NEXT_ACTION.md](NEXT_ACTION.md) (includes 2026-12-28/29 real-HW verified 2-GPU records, Glimmer ports 01–47, and 2026-12-30 Strata v0.2.45–46 port order).
- **Measured results & rejected experiments**: [RX7800XT_MEASURED_LEDGER.md](RX7800XT_MEASURED_LEDGER.md) and [RX7800XT_REJECTED_EXPERIMENTS_SSOT.md](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md).
- **2026-12-27 measurement entry**: [measured ledger §hetero-2gpu-20261227](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261227) and [Glimmer desktop/dual-GPU verification](bench-results/kfd-desktop-prefill-20261227/README.md).

Snapshot-only action items from this handoff that are not in the canonical queue (preserved for no content loss; historical, no longer active):
- Replug display cable to Ryzen 7 9700X iGPU (`gfx1036`) to reclaim `~1.0–1.2 GiB` VRAM on RX 7800 XT so `2-GPU Q4_K_M + DFlash-2` auto-plans `k=22` instead of `k=30` (headless `15,872 MiB` full cap).
- With explicit user approval (`sudo`), A/B benchmark RTX 3060 power limits (`150 W → 100 / 110 / 120 W` via `sudo nvidia-smi -pl`) for optimal `tok/s` vs `tok/J` and JPY/1M tokens.

The handoff snapshot metadata above (Git State, OS Profile, Linux Live Probes, Hard Invariants) and the Available Skills list below are unique to this page and are kept. Filename unchanged for external link stability.

## Available Skills
- `dead-end-audit` (`.agents/skills/dead-end-audit`): Mandatory pre-flight audit BEFORE implementing, toggling, or benchmarking any new Strata RX 7800 XT optimization hypothesis. Checks historical ledgers, historical failures, and OS-specific failure boundaries so zero-history agy sessions avoid unchanged retries.
- `linux-bench` (`.agents/skills/linux-bench`): Run reproducible RX 7800 XT A/B benchmarks, long-context needle tests, and fixed-baseline KLD verification on Ubuntu 24.04.5 LTS + ROCm 10.2 (gfx1101) for Qwen4-35B-A3B (IQ3_XXS + PLE Q5_1 + GPU LoRA) with zero prior chat history.
- `linux-bottleneck-hunt` (`.agents/skills/linux-bottleneck-hunt`): Hunt RX 7800 XT (gfx1101) kernel bottlenecks and optimization keys on Ubuntu 24.04.5 LTS + ROCm 10.2 by combining rocprofv3 traces, agy_bottleneck_hunter.py, agy_dead_end_checker.py, and Strata's 98 cross-platform Python analysis tools.
- `linux-build` (`.agents/skills/linux-build`): Configure, build, and smoke-test `strata` and `strata-q4-lite` on Ubuntu 24.04.5 LTS with apt-installed ROCm 10.2 (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`) targeting AMD Radeon RX 7800 XT (`gfx1101`).
- `linux-day1-pipeline` (`.agents/skills/linux-day1-pipeline`): Execute the unified Priority 1 to Priority 5 Ubuntu 24.04.5 LTS ROCm 10.2 optimization pipeline in ~/Strata, enforce 0-SSD sysctl/HugePages/mlock, hunt bottlenecks, compare against Win11 2026-12-07 records, and emit structured ledger/PROGRESS.md updates.
- `linux-igpu-headless` (`.agents/skills/linux-igpu-headless`): Configure, verify, and benchmark headless Radeon RX 7800 XT (gfx1101) compute with Ryzen 7 9700X iGPU (gfx1036) display offload on Ubuntu 24.04.5 LTS / ROCm 10.2 (15872 MiB safe cap). Trigger whenever working on iGPU, headless, 15872, 9700X, dual-GPU pinning, VRAM reclamation, or ヘッドレス, ディスプレイ移行, iGPU出力, デュアルGPU setups and benchmarks.
- `linux-longctx` (`.agents/skills/linux-longctx`): Run Priority 5 long-context 96K, 192K, and 256K VRAM-Fast + Needle-in-a-Haystack 3/3 verification on Ubuntu 24.04.5 LTS headless RX 7800 XT (15872 MiB) with /proc/vmstat 0-SSD swap guard, KLD regression gate (<= 0.006), and Win11 2026-12-07 A/B comparison. 長文コンテキスト（96K/192K/256K）、ニードル3/3、VRAM-Fast、0-SSD検証、KLD品質ゲートに使用。
- `linux-power-cost` (`.agents/skills/linux-power-cost`): Measure RX 7800 XT (gfx1101) and Ryzen 7 9700X power draw, thermal safety limits, and 31 JPY/kWh electricity cost (JPY/hour, JPY/1M tokens, tok/J) on Ubuntu 24.04.5 LTS + ROCm 10.2 using amd-smi --json/--csv and lm-sensors (sensors -j). 消費電力、温度監視、サーマルゲート、電気代計算（31円/kWh）、tok/J 効率計測に使用。
- `linux-profile` (`.agents/skills/linux-profile`): Profile AMD Radeon RX 7800 XT (gfx1101) HIP kernels on Ubuntu 24.04.5 LTS with ROCm 10.2 using Linux-native rocprofv3 kernel traces, llvm-objdump/readelf VGPR and flat-scratch spill audits, amd-smi and sysfs hwmon telemetry, and 31 JPY/kWh power-efficiency analysis.
- `log-result` (`.agents/skills/log-result`): Record every measured Strata RX 7800 XT benchmark win, neutral result, regression, or dead end across Dual-OS (Ubuntu 24.04.5 LTS and Windows 11), refresh zero-history handoff state, run hardware-free CI, and push safely.
- `rx7800xt-real-hw-autofix` (`.agents/skills/rx7800xt-real-hw-autofix`): Autonomous agy runbook to resolve the remaining real-hardware and upstream-CI gates (LGPL v3 sync, ComposerControls ring wiring, upstream terminal/tools & cpu CMake triage, and mix-s A/B real-hardware verification) on pengin0503/strata-RX7800XT.
- `session-resume` (`.agents/skills/session-resume`): Zero-history cold-start workflow for continuing RX 7800 XT (gfx1101) optimization in pengin0503/strata-RX7800XT across Ubuntu 24.04.5 LTS (ROCm 10.2) and Windows 11. Automatically activates on fresh chats or when the user says "resume", "continue optimization", "pick up where we left off", "cold start", "続きから", "最適化を再開", "チャット履歴なし", or "Linux移行".
- `zero-config-autotune` (`.agents/skills/zero-config-autotune`): Automatically tune temperature, dynamic 0-SSD context size, prompt-length-adaptive batch size, acceptance-rate-adaptive MTP drafter n, and min-p/top-p/repeat-penalty via tools/strata_zero_config_autotuner.py.
