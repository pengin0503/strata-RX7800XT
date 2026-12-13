# Next Action — RX 7800 XT (`gfx1101`) Dual-OS Authoritative Runbook

**Last Updated**: `2026-12-13`
**Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM) + AMD Ryzen 7 9700X (with iGPU) on **ASUS TUF GAMING B650-PLUS WIFI**
**Preferred Ubuntu Target**: Permanent Ryzen 7 9700X iGPU display (board DP 1.4) + **headless RX 7800 XT (`15872 MiB` / `15.50 GiB`)** in `~/Strata`
**Working branch**: use the current experiment branch based on `rx7800xt-opt`; PR #24 is historical.
**CI Status**: `RX 7800 XT Hardware-Free Invariants CI` **100% PASS**
**Only supported inference configuration**: `strata-mix` with `Qwen4-35B-A3B-mix-s.mix` and `Qwen4-35B-A3B-PLE-Q8_0.gguf`. Use this pair for every optimization and quality run. Keep kernel and scheduling logic independent of model names and quantization where possible. Other combinations below are historical evidence.

> **Cold-Start Entry Point**: Starting a fresh coding-agent session on Ubuntu (`~/Strata`) with zero prior chat history? Start with [`AGENTS.md`](../AGENTS.md), run `python3 tools/agy_context_pack.py --compact` (or `bash tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh`), and follow this runbook. For copy-paste Japanese prompts, see [`AGY_LINUX_COLDSTART_PLAYBOOK.md`](AGY_LINUX_COLDSTART_PLAYBOOK.md). For **ASUS TUF GAMING B650-PLUS WIFI** BIOS & permanent DP 1.4 swap steps, see [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md). For Wave 5 `~/Strata` bring-up & Priority 1→5 auto-pipeline, see [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md). For 5-pillar Zero-Config Auto-Tuner ("おまかせ / Auto" mode), see [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md).

## Current Records — Linux display, 2026-12-13

- **Only supported pair** is `~/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix` with `Qwen4-35B-A3B-PLE-Q8_0.gguf` in the same directory.
- **Experimental executable** is `build-mix-router/strata-mix`. Use the CMake command below. Do not substitute a prebuilt executable for the same-source control.
- **32K Determinism Fixed + Zero-`ds_bpermute` Decode + Bucketed WMMA Prefill Gains** (`rx7800xt-opt`, stock `auto` profile, MTP e45bb952, spec 3, int8 KV, no LoRA, `0-SSD PASS`):
  - **Priority 1 RESOLVED**: Making `STRATA_MIX_PF_HIPBLASLT_AUTOTUNE` opt-in (default OFF) restored **100% byte-exact 32K Needle repeatability (`KLD = 0.000000`, `max_abs_diff = 0.0`)**. Fixed double-sigmoid bug in `mix_router_topk_sg_kernel`. Merged `dot/correctness-pass` (PLE lifecycle wait fix) and `dot/inference-review` (PLE spec-mismatch prefetch reuse + QSA MALL fix).
  - **Decode (3-run median, 100% bit-exact `KLD = 0.000000`)**: JA **`91.09 → 96.88 tok/s` (+6.36%; `--spec 2` = `103.92 tok/s`, +14.1%)**, Code **`149.66 → 158.87 tok/s` (+6.15%, peak `160.03`)** via zero-`ds_bpermute` direct unaligned `load_raw_word<3>/<5>`, reduced-VGPR `moe_dedup` (`cnt==2` split + `__launch_bounds__`), fused `router+dedup_plan`, fused PLE `key+value`, and balanced dual-stream HIP-Graph overlap.
  - **Out-of-the-Box Prefill**: Default `prefill_chunk = -1` + `STRATA_QSA_PREFILL_FUSE_GFX11=1` + `STRATA_MIX_PF_WMMA_ROUTER=1` + `STRATA_MIX_PF_HC_FUSE=1` + GPU bit-bucket compaction & low-VGPR `bm64` WMMA (`mix_mad1_bm64_split.cuh`) jumps 16K prefill from **`1,064.0 → 2,878.6–2,881.3 tok/s` (+171% vs 1,064 / +36.2% vs 2,115)** and 32K Needle to **`2,672.3 tok/s`** (**+32.5% vs 2,017.5**, post-32K decode **`90.17 tok/s`**, Needle **`3/3` PASS**: `AMBER-7419` / `Morimoto` / `418.75`, `0-SSD PASS`).
  - **Opt-in Accelerators**: `STRATA_MIX_SHORT_BATCH_PF=1` (opt-in; faster 29-tok TTFT but lowers JA MTP accept `30.1% → 24.5%`, keep default OFF), `--spec 2` (`103.92 tok/s` JA), `--spec auto` (tuned `k2`/`k3` hysteresis).

## 1. Strictly Separated OS VRAM Profiles (Never Mix Across OSes)

Every benchmark, build, and runtime check MUST declare its OS profile explicitly. Never reuse a Linux VRAM cap on Windows WDDM, and never benchmark Linux under the conservative Windows WDDM cap unless running a controlled A/B comparison.

| OS Profile | Driver / Runtime | Display Output | `STRATA_HIP_SAFE_CAP_MIB` | Effective Cap | `STRATA_HIP_GRAPH` | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Windows 11 (WDDM)** | TheRock ROCm 10.2 | RX 7800 XT (dGPU) | **`14848`** | `14.50 GiB` | `0` (WDDM blocked) | Verified baseline (`2026-12-07`) |
| **Ubuntu 24.04.5 LTS (KFD, Headless dGPU)** | apt ROCm 10.2 (`gfx1101`) | Ryzen 7 9700X iGPU | **`15872`** | `15.50 GiB` | `0` (baseline) → **`1` (A/B target)** | **Preferred Active Day-1 Target (`2026-12-09`)** |
| **Ubuntu 24.04.5 LTS (KFD, dGPU Display)** | apt ROCm 10.2 (`gfx1101`) | RX 7800 XT (dGPU) | **`15360`** | `15.00 GiB` | `0` (baseline) → `1` (opt-in) | Fallback if display remains on dGPU |

## 2. Historical Windows 11 measurements (`2026-12-07` — Authoritative Win11 Baseline)

All Windows 11 numbers below remain the authoritative WDDM reference for Linux A/B delta evaluation. Do not overwrite or discard these records when adding Linux measurements.

### Local Windows Paths (Preserved)
- **Repository Root**: `K:\Strata`
- **Qwen 4 PR20 Model Directory**: `D:\Models\Qwen4-35B-A3B-PR20`
- **Qwen 4 Strata IQ3_S Directory**: `K:\Qwen4-35B-A3B\strata-iq3s`

### Historical throughput (`STRATA_HIP_SAFE_CAP_MIB=14848`, `STRATA_HIP_GRAPH=0`, `0-SSD`)

- **`IQ3_XXS` 32K decode**: `ja 126.42 tok/s` (no LoRA) / `109.73 tok/s` (GPU LoRA) | `code 161.03 tok/s` (GPU LoRA)
- **`IQ3_XXS` + GPU LoRA 16K prefill**: `3,904.19 tok/s` (chunk `4,092.4`), post-prefill decode `87.21 tok/s`
- **`UD-IQ3_S` 32K/96K/192K**: `ja 118.00 / code 143.47`, `p16k 4,152`, `96K 3,732 (needle 3/3)`, `192K 3,271 (needle 3/3)`
- **40-layer verify window anchor (Win11)**: `~11.86–12.01 ms/round` (GDN / QSA / MoE / `lm_head` / MTP `3.0 ms/round`)

| Quant / Configuration | Context / Workload | Measured Result | Notes |
| :--- | :--- | :--- | :--- |
| **`IQ3_XXS`** (no LoRA) | 32K decode (`ja`) | **`126.42 tok/s`** | Peak Win11 Japanese decode baseline |
| **`IQ3_XXS`** + GPU LoRA | 32K decode (`ja`) | **`109.73 tok/s`** | GPU-resident LoRA active |
| **`IQ3_XXS`** + GPU LoRA | 32K decode (`code`) | **`161.03 tok/s`** | Peak Win11 code decode baseline |
| **`IQ3_XXS`** + GPU LoRA | 16K prefill (`p16k`) | **`3,904.19 tok/s`** (chunk **`4,092.4`**) | Post-prefill decode: **`87.21 tok/s`** |
| **`UD-IQ3_S`** | 32K decode (`ja` / `code`) | **`ja 118.00 tok/s` / `code 143.47 tok/s`** | Full 32K reference |
| **`UD-IQ3_S`** | 16K prefill (`p16k`) | **`4,152 tok/s`** | Win11 WDDM reference |
| **`UD-IQ3_S`** | 96K prefill + needle | **`3,732 tok/s`** (**needle `3/3`**) | 0-SSD verified |
| **`UD-IQ3_S`** | 192K prefill + needle | **`3,271 tok/s`** (**needle `3/3`**) | 0-SSD verified |

Full historical detail: [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) and [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md).

## 3. Ubuntu 24.04.5 LTS + apt ROCm 10.2 Environment (`2026-12-09`)

### Verified Stack
- **OS**: Ubuntu 24.04.5 LTS (Dual-boot alongside Windows 11, default repo path `~/Strata`)
- **ROCm Distribution**: apt ROCm 10.2 packages (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`; never run `amdgpu-install`)
- **GPU Detection**: `rocminfo` confirms **`Agent 2 = gfx1101`** (AMD Radeon RX 7800 XT)
- **Preferred Display Topology**: Monitor permanently connected to **ASUS TUF GAMING B650-PLUS WIFI** rear DisplayPort 1.4 (Ryzen 7 9700X iGPU, `UMA Frame Buffer Size = 512M`) so RX 7800 XT runs **headless** at `15872 MiB` (`15.50 GiB`, `+512 MiB` over dGPU display / `+1,024 MiB` over Win11 WDDM)
- **Shared Model Storage (Read-Only NTFS)**:
  - Windows `K:\Models` (`nvme1n1`) mounted **read-only** at `/mnt/win-k-models`
  - Mount script: `tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh`
  - **Safety Rule**: Never mount the Windows NTFS volume read-write while Windows Fast Startup / hibernation could exist; always use the read-only helper script.

### Pre-Flight Verification Commands (Linux `~/Strata`)
```bash
# 1. Check telemetry/build deps (amd-smi, sensors, rocprofv3, cmake, ninja, ccache) & apply 0-SSD sysctl
bash tools/CHECK-TELEMETRY-DEPS-LINUX.sh
sudo bash tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh --apply

# 2. Build the active HIP target from source, including its shared router
cmake -S engine/src/q4lite -B build-mix-router -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1101 -DGPU_TARGETS=gfx1101 \
  -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2 -DSTRATA_ENABLE_KV_FP8=OFF \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/lib/llvm/bin/clang++
cmake --build build-mix-router --target strata-mix q4_router_wave_test -j 6
HIP_VISIBLE_DEVICES=0 ctest --test-dir build-mix-router -R '^q4_router_wave_test$' --output-on-failure

# 3. Verify 9700X iGPU display + headless RX 7800 XT (15872 MiB) & 0-SSD
bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh
bash tools/ZERO-SPILL-AUDIT-LINUX.sh --json
python3 tools/agy_pr24_readiness_report.py
```

Detailed Linux setup guides: [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md), [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md), [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md), [`WIN11_TO_LINUX_TOOL_MATRIX.md`](WIN11_TO_LINUX_TOOL_MATRIX.md), [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md), [`RX7800XT_WAVE3_OPERATIONS_GUIDE.md`](RX7800XT_WAVE3_OPERATIONS_GUIDE.md), and [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md).

## 4. Next Action Queue — mix-s + PLE Q8_0

1. **Priority 1 — Restore long-prompt repeatability**. Compare identical mix-s + PLE Q8_0 runs before tuning. The old router diverged from itself at 32K (KLD 0.044293). Bisect prompt length and compare per-chunk states, PLE inputs, QSA selections and MoE plans. Recheck against a stable reference before adoption.
2. **Priority 2 — Short prompt prefill**. Profile the serial prompt loop in `engine/src/mix/mix_main.cpp` for prompts up to 64 tokens with MTP. Preserve the drafter KV history when testing batched execution.
3. **Priority 3 — Decode scheduling**. Compare accepted tokens per second across verify window lengths using the same Japanese and code inputs. Include acceptance rates, TTFT and a sustained run.
4. **Priority 4 — Long context**. Repeat the Japanese Needle workload at longer contexts with the detected display profile and check memory pressure. Require 3/3, KLD <= 0.006, stable execution and zero unintended spill before promotion.

Use the launch arguments in the latest [measured ledger](RX7800XT_MEASURED_LEDGER.md). Check for `PLE LOADED` with `format=Q8_0` and `MIX1 LOADED` before accepting results. The historical IQ3 commands in older guides are retired.

## 5. Authoritative References (Verified Links)

- [`AGENTS.md`](../AGENTS.md) — Repo-wide agent contract, invariants, and workflow rules
- [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md) — 5-pillar Zero-Config Auto-Tuner ("おまかせ / Auto" mode) specification
- [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md) — Wave 5 `~/Strata` bring-up, `sysctl`/HugePages/`mlock`, & Priority 1→5 auto-pipeline
- [`AGY_LINUX_COLDSTART_PLAYBOOK.md`](AGY_LINUX_COLDSTART_PLAYBOOK.md) — Zero-history Japanese/English cold-start prompts
- [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md) — Exact ASUS TUF GAMING B650-PLUS WIFI BIOS & permanent DP 1.4 guide
- [`WIN11_TO_LINUX_TOOL_MATRIX.md`](WIN11_TO_LINUX_TOOL_MATRIX.md) — Win11-to-Linux tool reuse matrix (98 `.py` + Wave 1–4 `.sh` ports)
- [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md) — Ryzen 7 9700X iGPU display + headless RX 7800 XT (`15872 MiB`) guide
- [`RX7800XT_WAVE3_OPERATIONS_GUIDE.md`](RX7800XT_WAVE3_OPERATIONS_GUIDE.md) — Day-1→Priority 5 operations & `31 JPY/kWh` telemetry runbook
- [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md) — Canonical Win11 & Linux benchmark ledger
- [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md) — Ubuntu 24.04.5 LTS + apt ROCm 10.2 setup & dual-OS guide
- [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) — Preserved Win11 `2026-12-07` milestone summary
