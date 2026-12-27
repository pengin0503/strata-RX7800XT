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

## OS Profile
- **Profile ID**: `linux-headless` (simulated: `False`)
- **Platform**: Ubuntu 24.04.5 LTS (Headless) (ROCm KFD native)
- **Safe VRAM Cap**: `STRATA_HIP_SAFE_CAP_MIB=15872` (15.50 GiB)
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
- **Protected Evidence**: All engine paths are editable; preserve historical benchmark, research and progress evidence. Inkling is frozen, not forbidden.
- **Adoption Gates**: Experimental branches may replace implementations; adoption requires measured gains, KLD <= 0.006, Needle 3/3, stability and zero unintended spill.

## Current Records
- **2026-12-27 [Linux-ROCm10.2-headless]** — [Glimmer desktop and dual-GPU verification](bench-results/kfd-desktop-prefill-20261227/README.md). The merged Q4_K_M path passed Needle 3/3 at 256K and 32K with llama4 splitting and the new prefill tail plan. Chat decode measured 83.395 and 111.815 tok/s respectively. The 32K fixed-length run fell from 144.908 to 128.031 tok/s. Next on `rx7800xt-opt`, profile draft rejection positions on held-out code edits with the splitter enabled, comparing full and shortlisted draft heads at the same FFN split. Preserve the transfer, KLD and memory checks. Long-context testing at the full 256K length remains open.
- **2026-12-27 (`rx7800xt-opt` real-HW verified, RX 7800 XT + RTX 3060 Gen3 x4 `+0` replays, `SWAP=(0,0)`, Lean 4 53/53 PASS, CI `--kfd-fast` 11/11 PASS):** See [2026-12-27 measured ledger](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261227) and [Rejected SSOT](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md).
- **2-GPU `Q4_K_M` Verify16 (`k=19`):** **`36.51 → 33.60 ms/r`** (`-2.91 ms/r`, `min=33.29 ms/r`, `Argmax 16/16` exact, full-vocab KLD **`0.000400` GOLD**); **2K Prefill (`k=20`):** **`806.3 → 870.4 tok/s`** (`PF512 1,133.3 tok/s`, `Q6_K PF128` KLD **`0.000014` GOLD**); **14-prompt Fixed Decode:** **`125.80 → 143.00 tok/s` (`+13.68%`)** (even under ~1.2 GiB display load; `vram_ok=true` via live external VRAM cap guard).
- **1-GPU `IQ3_S`:** Verify16 **`39.61 → 39.30 ms/r`**, DFlash-2 Draft **`4.867 → 4.709 ms/r` (`-3.3%`)**, Fixed Decode **`136.62 → 139.38 tok/s` (`+2.02%`)**, Needle `3/3`.
- **Full 49-tensor `DFlash-2 Q8_0`** + `[WARN] [DF2 BASE-MODEL MISMATCH]` guard wired and verified (on-disk `Muse-Glimmer-30B-DFlash2-Q8_0.gguf` confirmed v1.0 `context_length=131072`; use v1.5 `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`).
- **Immediate next actions:**
- Replug display cable to Ryzen 7 9700X iGPU (`gfx1036`) to reclaim `~1.0–1.2 GiB` VRAM on RX 7800 XT so `2-GPU Q4_K_M + DFlash-2` auto-plans `k=22` instead of `k=30` (headless `15,872 MiB` full cap).
- With explicit user approval (`sudo`), A/B benchmark RTX 3060 power limits (`150 W → 100 / 110 / 120 W` via `sudo nvidia-smi -pl`) for optimal `tok/s` vs `tok/J` and JPY/1M tokens.

## Next Action Queue
- [Check FFN routing and DFlash-2 loading against `f2310fb92`](KFD_RX7800XT.md#ffn-review). Rebuild the binary and HSACOs together. The post-norm kernel names changed. Cloud Clang 19 failed the zero-scratch check on the same 66 kernels in both builds. Run the strict ROCm 10.2 check before any hardware trial.
- Prioritize wrong outputs, stability and frequent inference costs. Compare against `a4a1957c9` first, especially 2,048/2,049 and 8,192-token prompts, Tree16/32, short tails and strict appends. Verify the combined ACE command and vector tap layout on hardware. Check CPU detokenization timing separately.
- Rerun `python3 tools/ci_hardware_free_all.py -j 2` on the saved revision. The clean baseline failed the Python and Node gates. Compare failures before investigating lower-priority cases.
- Rebuild both host binary and HSACOs on ROCm 10.2. Verify Wave32, zero private scratch and LDS ≤ 32 KiB.
- Check SDMA startup and repeated loads. Compare load+repack+IB time separately from generation.
- [Compare against ef15fc3d5](KFD_RX7800XT.md#compare) on one RX 7800 XT using the current runner on both sides.
- Check isolated, batch and streaming modes with Japanese prompts. Investigate any changed output hashes.
- Exercise Tree32 upper branches and compressed Tree16 ring wrap separately. Check prompt replay near SWA wrap.

## Historical Failures (Reassess Changed Mechanisms)
- **`STRATA_HC_EXACT_Q8_FUSED=1` (Exact-Q8 Down + Compact Up, `+20 MiB` net VRAM):** Even without GTT paging (`free = 1,482–1,958 MiB`), consistently slower than BF16 Down + Compact Up across all 6 cases (`115.84 → 115.13`, `194.68 → 191.51`, `230.27 → 223.95`, `174.25 → 173.47`) because Exact-Q8 Down unpack is VALU-bound on RDNA3. Keep OFF.
- **`STRATA_MMVQ_NT_WEIGHTS=1` (`rdna_mmvq.cu` unaligned K-quant dense projections):** `-0.3 to -1.1 tok/s` across T=1, MTP, DF2. Keep OFF.
- **`STRATA_GDN_STATE_VEC4=1`**, **`STRATA_HEAD_SCREEN_WAVE_RESCORE/WAVE_PICK/X_CACHE=1`**, **`STRATA_GR_FUSED_BLOCKS=60/90`**, **`STRATA_DF2_GEMM_TC=1`**, **`STRATA_PLE_BATCH_PREFETCH=1`**, **`STRATA_VERIFY_EARLY_PLE_FLAG=1`** (`-0.47 ms/r`), **`STRATA_PF_GEMM=0`** (`1,668 tok/s`): neutral or slower. Keep OFF.
- **CI & Formal Verification:** `~/.elan/bin/lean proofs/lean/StrataOptProofs.lean` (`LEAN_OK`, 22/22 theorems), `python3 tools/ci_hardware_free_all.py --quick` (`8/8 PASS`).
- **Remaining Gap to Theoretical-Limit Spec (`260 plain / 1,000 spec / 12,000 8K prefill / 1M ctx`):** Plain `T=1` `115.84 tok/s` (`2.24×` gap), Spec `226.83` (peak `230.27`) Code / `174.30` (peak `177.91`) JA (`4.41×` gap), 8K Prefill `3,783.5 tok/s` (`3.17×` gap). Next highest-leverage fronts: (1) Heretic/Agent-matched DFlash2 drafters (`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`, `BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2` to push `tpr` `3.60 → 5.0+` = `300–450+ tok/s`), (2) 8K Prefill top-4 kernels (`native_h11p` `494.5 ms`, `pfg::kernel_bk64` `385.7 ms`, `gr_upmix+norm+hcdown` `378.0 ms`, `prompt_attn_wmma` `250.8 ms`), (3) `server.py` DFlash2 enablement for Qwen4 Swift, and (4) headless iGPU (`15872 MiB`) + native 1M context.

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
