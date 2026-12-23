# AGY Last Handoff

- **Timestamp (UTC)**: `2026-12-23T02:52:01+00:00`
- **Repository**: `/home/pengin0503/Strata`

## Git State
- **Available**: `True`
- **Branch**: `rx7800xt-opt`
- **HEAD**: `573686767`
- **Dirty Files**: `38`
- **Recent Commits**:
  - `573686767 docs(research): save KLDQ-v4 next-wave roofline analysis & 4-wave design`
  - `5c5a6a045 perf(glimmer): KLDQ-v4 Q5_K/Q6_K Tile-SOA + Q6_K lm_head argmax + SWA Split-K4 + IQ3_S PF64 + multi-format DF2 (Lean 228/228)`
  - `04b6cecf6 perf(glimmer): select KLDQ-v4 MCKP-IQ3_S, add IQ3_S Tile-SOA SWAR i8-WMMA & GQA-4x shared-KV SWA (Lean 4 Thm 199-204)`
  - `a2fcd5f04 feat(glimmer): S11P80 RX 7800 XT 100.82 tok/s decode, 562.6 tok/s prefill, KLDQ-v4 MCKP-IQ3_S GPU support & S11P79 fixes`
  - `5e8fc08dd S11P79 deep kernel/backend optimisation cumulative patch (287 files from 430e08a; delta on S11P77)`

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
- [Paired MTP QKV and LoRA checks](RX7800XT_MEASURED_LEDGER.md#2026-12-16--paired-mtp-qkv-and-lora-target-checks-linux-rocm102-display) matched all three plain targets on the 32K screen. Paired QKV 111.98 → 112.54 committed tok/s in one pair, unconfirmed. The following historical scores used mismatched short-read widths.
- On Linux display, Swift IQ3_XXS with direct Q8_0 PLE scored 13/15 plain and 10/15 with matched MTP. STEM RFT v4 + MTP took 25.848 s for 2274 tokens, 11/15 with two length stops. Single sweep, no new default.
- [Verified output IDs and reconstructed inputs](bench-results/native-lora-replay-20261216.json) cover all 105 requests in [the seven arms](bench-results/native-lora-20261216.json). Plain vs MTP differed on 6 base, 6 Japanese-Fix and 7 STEM prompts. The first difference occurs at token 1 on two base prompts.
- [Native LoRA conversion](NATIVE_LORA.md) worked for Japanese-Fix and STEM. Preserve dense BF16 where the pack requires it. Full Super-LoRA still needs SSM alpha/beta support.
- **16K prefill**: 4,278.3 tok/s for the prefill chunk; 4,046.9 tok/s including overhead.
- **32K Needle**: 4,211.6 tok/s prefill chunk, 150.97 tok/s after prefill, 3/3 needles.
- **Short JA / Code**: 113.13 / 154.77 tok/s with the 95K draft vocabulary. Code 156.20 tok/s used a separate 64K vocabulary; don't compare it as if the vocabulary were unchanged.
- **Historical pair**: `~/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix` with `Qwen4-35B-A3B-PLE-Q8_0.gguf` in the same directory.

## Next Action Queue
- **Wave 1–5 Landed (`SWAP = (0, 0)`, Lean 4 `88/88 PASS`, `glimmer_test_suite` `115/115`, `strata-glimmer --self-test` `20/20`, CI `8/8`):**
- Fast incremental build (`bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer`): **`1.06s`** (`.hip`) / **`2.77s`** (`.hip` + `.cpp`), model load **`0.88s`**.
- Plain decode (`4K ctx`, `free = 5,140 MiB`, `VGPR 6–64, SCR = 0 B`, CPU FP32 parity `cosine = 1.00000000`): **`39.73 tok/s`** EN (peak `39.77`, `+47.9%` vs v0) / **`40.54 tok/s`** JA (`+49.7%`, `548 GB/s` on `IQ3_XXS` = 87.9% peak HBM BW); Uncensored LoRA (`F32, r=1`) **`37.09 tok/s`**; Fable 5.1 Coder LoRA (`F16, r=16`) **`31.51 tok/s`**.
- **Immediate Execution Queue (Owner-Approved 2026-12-20, Lean 4 Proofs First + RDNA3 ASM & `lxe/inference-optimization` porting):**
- **Step 1 — DFlash-2 + `REPACK16` + Fast LoRA + 256K `Q8_0` Global KV + Desktop App (LANDED — `84.16 tok/s` Code / `77.60 tok/s` Fable LoRA / `58.22 tok/s` 256K+2-LoRA stacked, `SWAP=(0,0)`, Lean 4 `119/119`, `strata-glimmer --serve` live UTF-8 SSE + Desktop `GlimmerLocalCard`):** Next break past the `IQ3_XXS` LDS bank-conflict ceiling (`~250 GB/s` on `s_grid_h2`) via register/DPP/VALU-only dequant or `Q4_K`/`IQ4_XS` quant comparison + overlapped side-stream DFlash-2 context commit + 16-node Zero-Entropy tree verify (`lxe/inference-optimization`) + FlashAttention-2 tiled prefill for 256K long-context prefill.
- **Step 2 — Long-Context 256K Prefill & Multi-Turn Prefix KV Reuse:** Add prompt prefix KV reuse in `strata-glimmer --serve` (avoid re-prefilling conversation history on multi-turn Desktop chat!) + tiled FlashAttention-2 prefill for `Q8_0` Global KV so 32K–256K prefill stays fast.
- **Measure the wait first.** On Ubuntu 24.04.5 / ROCm 10.2 / RX 7800 XT (`gfx1101`, no swap), record clean and incremental build times, model load and warm-up, short smoke, controlled A/B, profiling, and report generation separately. Track edit-to-first-valid-result time (the same small change across repeated runs), full qualification time, GPU occupancy time for the validation job, and hands-on steps. Keep cold and warm timings separate.
- **Make the common iteration cheap.** Reuse the configured build directory and unchanged dependencies; rebuild only affected targets and preserve a clean-build check. Try compiler caching only where ROCm/HIP correctness and cache hits are verified. Cache validity must include source inputs, compiler/ROCm, flags, and target architecture. Run relevant host tests and Lean 4 checks before using board time; overlap independent host work where it does not disturb GPU timings.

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
