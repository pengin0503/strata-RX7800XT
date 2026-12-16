# AGY Last Handoff

## Paused by owner on 2026-12-16 — no LoRA

See [board results](RX7800XT_MEASURED_LEDGER.md#2026-12-16--linux-display-board-measurements-interrupted-by-owner). GDN bundle neutral. MoE wave8 incomplete, layer-major KV planned only. No jobs scheduled. On resumption preserve the measured binary, rebuild strata with the QSA rounding fix and rerun HIP tests, JA/code, KLD and 32K Needle before adoption. Restart MoE and KV with fresh output directories and matched binaries. Earlier LoRA plans are suspended.

- **Timestamp (UTC)**: `2026-12-16T10:30:33+00:00`
- **Repository**: `/home/pengin0503/Strata`

## Git State
- **Available**: `True`
- **Branch**: `rx7800xt-opt`
- **HEAD**: `36a14bcdd`
- **Dirty Files**: `14`
- **Recent Commits**:
  - `36a14bcdd Build native GGUF LoRA projection sidecars and measure matched MTP task outcomes`
  - `15c45ca00 Record Swift T1 fidelity recovery and compare per-task tokens and latency`
  - `5602aaade Pair gfx1101 GDN projections with GSU3 and isolate Swift fast-stack drift`
  - `f48361ed0 Add opt-in gfx1101 GSU3 HC inject and measure Swift fast-stack fidelity`
  - `169e69d54 Verify MTP tail adapter ownership without requiring a local variable name`

## OS Profile
- **Profile ID**: `linux-display` (simulated: `False`)
- **Platform**: Ubuntu 24.04.5 LTS (Display) (ROCm KFD native)
- **Safe VRAM Cap**: `STRATA_HIP_SAFE_CAP_MIB=15360` (15.00 GiB)
- **HIP Graph Policy**: `STRATA_HIP_GRAPH=opt-in A/B`
- **Note**: KFD native memory management with desktop compositor VRAM reserve (~1.00 GiB).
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
- On Linux display, Swift IQ3_XXS with direct Q8_0 PLE scored 13/15 plain and 10/15 with matched MTP. STEM RFT v4 + MTP took 25.848 s for 2274 tokens, 11/15 with two length stops. Single sweep, no new default.
- [Verified output IDs and reconstructed inputs](bench-results/native-lora-replay-20261216.json) cover all 105 requests in [the seven arms](bench-results/native-lora-20261216.json). Plain vs MTP differed on 6 base, 6 Japanese-Fix and 7 STEM prompts. The first difference occurs at token 1 on two base prompts.
- [Native LoRA conversion](NATIVE_LORA.md) worked for Japanese-Fix and STEM. Preserve dense BF16 where the pack requires it. Full Super-LoRA still needs SSM alpha/beta support.
- **16K prefill**: 4,278.3 tok/s for the prefill chunk; 4,046.9 tok/s including overhead.
- **32K Needle**: 4,211.6 tok/s prefill chunk, 150.97 tok/s after prefill, 3/3 needles.
- **Short JA / Code**: 113.13 / 154.77 tok/s with the 95K draft vocabulary. Code 156.20 tok/s used a separate 64K vocabulary; don't compare it as if the vocabulary were unchanged.
- **Historical pair**: `~/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix` with `Qwen4-35B-A3B-PLE-Q8_0.gguf` in the same directory.
- **Historical executable**: `build-mix-router/strata-mix`.

## Next Action Queue
- First replay the original target on ja_03_business_email and trace2 with the saved input IDs and original GEN 384 budget. Check generated ID 1 (plain vs MTP 2 vs 97155 and 58 vs 15 respectively). Capture the last prompt row, target logits and selected ID before first emission. Repeat in reversed process order with cold caches and the same profile.
- If logits differ, compare prefill boundaries, final hidden state and head dispatch with T1 switches removed one at a time. If logits match, inspect selection and emission. Keep verify width fixed within an arm. Run reason_01_mod_exp through six identical tokens and inspect token 7 across all three targets. Record actual IDs before detokenization.
- Repeat with both LoRAs and matched MTP. Validate each target against its own plain reference and use new held-out tasks against the fixed original. Compare successful task time, token counts, truncation and TTFT. Require KLD ≤ 0.006, Needle 3/3, stability and zero unintended spill for adoption. Keep optimizations conditional on operation, dimensions, layout and device.
- **Reachable Swift paths, first**: A/B the existing GDN commit, verify/sampler guard, mapped commit/PLE wait and stream overlap options individually. Run the native GGUF executable, not `strata-mix`; reject an arm that produces a flag banner but does not take the expected kernel on the Swift workload.
- **Swift-only ports**: Prioritize exact dense projection fusion and draft head execution, then measure suffix-assisted speculation separately. Verify target logits/accepted tokens and measure accepted tokens per second, not just launch or acceptance counts. Keep experiments off by default.
- **Quality-sensitive and long-context paths**: Gate adaptive routing and cold KV changes separately against baseline hashes, 32K Needle, memory pressure, and longer contexts before considering adoption. Existing single-format host/GPU paging alone does not prove mixed-format cold KV.
- **Model assets**: Build a Swift expert-frequency profile from Swift JA and code runs; do not reuse the older `UD-IQ3_S` frequency table as a candidate. Keep training and hardware changes separate from code A/B.

## Historical Failures (Reassess Changed Mechanisms)
- **`STRATA_QSA_SEL_BATCH=64`** | `ja` decode **-8.04%**, `code` **-3.19%** | **REJECTED** (Wave 15 followup). Keep default OFF.
- **`STRATA_L2_PF=2`** | `+0.26 tok/s` (noise), `KLD = 0.006608` (> 0.004) | **REJECTED** (Wave 15). Also `const volatile` bypasses RDNA3 MALL (`glc=1 dlc=1`); test `STRATA_L2_PF=3` instead.
- PR #10 Wave 3–4 kernels: **Measured & rejected/reverted in Steps 11–12** (see Section 6).
- **CONFIRMED REJECTED / DO-NOT-RETRY (measured slower on RX 7800 XT):**
- **Rejected**: `mix_mad1_gemv_batch_kernel` `CHUNK_ROWS=16` for `T=2,3` regressed Code `--spec 2` `96.47 → 86.91 tok/s` (occupancy drop); reverted to `CHUNK_ROWS=8`.
- **Stage 1-1 (`--kv int8` / `--kv k8v4`, `--kv fp8` strictly rejected)**: Wired `attn_set_kv_format()` + dynamic `kv_res_mib` (`int8=11`, `k8v4=8 MiB/1K`). **96K `--kv int8`**: **`1,559.3 tok/s`** (**+42.2%** vs `fp16` `1,096.6`, **`10,240/10,240 = 100.0%` experts in VRAM**, `0-SSD=(0,0,0)`). Exact single-token KLD: `int8` `JA-26=0.000084` (Gold) / `Code-21=0.005257` (mean `0.00267 <= 0.005`, `top1=100%`); `k8v4` `JA-26=0.009627` / `Code-21=0.030694` (`top1=100%`, opt-in for 192K/256K).
- Enabling `STRATA_QSA_PREFILL_FUSE_GFX11=1 + STRATA_PA_FAST=1 + STRATA_QSA_PATTN_W32=1 + STRATA_QSA_ROWS=1 + STRATA_GDN_FUSE_GFX11=1 + STRATA_GDN_CHUNKED=1` cut 10L QSA attention `2,051 ms → 498.7 ms` (**4.1×**, `1,876.2 → 2,288.3 tok/s`, **`EXACT` parity**). Confirmed `STRATA_RDNA3_BF16_FA=1` (`2,051.8`) slower and `STRATA_QSA_INDEXER_INT8=1` (`757.4`, DIFF) dead end on `gfx1101`. Custom `mix_f16_wmma_gemm_128x128_v2` microbenchmarked **`28.0 TFLOPS`** vs `hipblasGemmEx` `7.8 TFLOPS` (`3.59×`).
- **CONFIRMED DEAD ENDS (Do Not Retry on `mix-s`)**:
- **Cap Limit Recorded**: `--expert-cache 9000` (`4,110 + 11,548 = 15,658 MiB`) cleanly rejected by `15360 MiB` guard (`rc=1`); max safe `linux-display` value is `8700` (`9,949 slots`).
- **Tested & Rejected (Do Not Adopt Default-ON)**:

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
