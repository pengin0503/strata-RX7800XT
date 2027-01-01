# Windows 11 + AMD HIP SDK / ROCm 運用・検証 Runbook — RX 7800 XT (`gfx1101`)

<!-- docs-status: historical -->
> **履歴 / Historical reference.** Windows 11 WDDM 記録の再現用。現行の開発・実機構成は Linux。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。
# Windows 11 + AMD HIP SDK / ROCm Operations & Verification Runbook — RX 7800 XT (`gfx1101`)

> **Primary Target OS / 主ターゲット OS**: **Windows 11 24H2+** (WDDM 3.x, 100% native — no Linux dual-boot required)  
> **Workspace / ローカル作業ディレクトリ**: `K:\Strata` (PR #20, branch `feat/rx7800xt-breakthrough-phase-abc`, updated 2026-12-07)  
> **Hardware / ハードウェア**: AMD Radeon RX 7800 XT 16 GiB (`gfx1101`, 60 CUs / 30 WGPs, Wave32, 64 MiB MALL) + AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512) + 32 GB DDR5-5600  
> **Hard Caps / ハード上限**: Dedicated VRAM **`14.50 GiB` (`14,848 MiB`)** / Host RAM **`25.50 GiB` (`26,112 MiB`)** / Strict **0-SSD** (Zero Pagefile/Swap & Zero NVMe weight paging)

本 Runbook は、`K:\Strata` 上で Windows 11 ネイティブのビルド・OS チューニング・モデル取得・256K VRAM-Fast サービング・KLD ゲート＆0-SSD 検証・Task Scheduler 常駐化・障害トリアージを一気通貫で実施するための日英バイリンガル公式手順書です。  
This bilingual runbook is the authoritative end-to-end guide for building, tuning, serving (`256k_vram_fast` / `512k_zero_ssd`), verifying (Fixed-Baseline KLD gate + strict 0-SSD), scheduling via Windows Task Scheduler, and troubleshooting Strata on native Windows 11 at `K:\Strata`.

---

## 1. Hardware Target & Mandatory Windows 11 WDDM Invariants（ターゲット構成＆必須ハード不変条件）

| Item / 項目 | Specification / 仕様・固定値 |
|---|---|
| **GPU** | AMD Radeon RX 7800 XT (`gfx1101`, Navi 32, 60 CUs / 30 WGPs, Wave32, 16 GiB VRAM, 64 MiB MALL) |
| **CPU** | AMD Ryzen 7 9700X (8C / 16T, Zen 5, AVX-512, Single-CCD) |
| **System RAM** | 32 GB DDR5-5600 — safe process ceiling **`25.50 GiB`** (`STRATA_RAM_SAFE_CAP_MIB=26112`, strict 0-SSD) |
| **OS & Driver** | Windows 11 24H2+ + AMD Software: Adrenalin Edition (26.x+) + AMD HIP SDK / ROCm for Windows (`ROCm 10.2` / TheRock) |
| **Repository & Models** | Repo: `K:\Strata` / Default Models: `D:\Models\Qwen4-35B-A3B-GSQ-RCO\` (or `K:\models` via `-ModelDir` / `$env:STRATA_MODELS_DIR`) |
| **Official Model Stack** | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) **`IQ3_XXS`** (`15.54 GB`, built-in `blk.40` `Q4_K` MTP `--spec 3`) + **`Q5_1` PLE** (`15.36 GB` / `14.31 GiB`, Gold `ΔKLD +0.0006`) + [`executionakata/Qwen4-35B-A3B-ja-kit`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit) (`output-head-ja-cond-a20-q6_k.gguf`, `397.85 MiB`) |
| **Primary / Extended Targets** | Primary: **`256k_vram_fast`** (`262,144 tok`, full `K8V4` KV resident in VRAM) / Extended: **`512k_zero_ssd`** (`524,288 tok`, Host-RAM KV offload) |

### 1.1 Mandatory WDDM Safety Invariants（絶対厳守の不変条件）

Every build, benchmark, serve, and Antigravity (`agy`) verification run on Windows 11 **must** preserve these invariants:

| Environment Variable / Setting | Required Value | Rationale / 違反時の障害 |
|---|---|---|
| `GPU_MAX_HW_QUEUES` | **UNSET** (`Remove-Item Env:GPU_MAX_HW_QUEUES`) | `=1` regresses 16K prefill by `-38.1%`; `=6` triggers `gfx1101` TheRock #9306 queue hang/deadlock. |
| `HSA_OVERRIDE_GFX_VERSION` | **UNSET** (`Remove-Item Env:HSA_OVERRIDE_GFX_VERSION`) | Native `gfx1101` ISA required; spoofing `11.0.0` causes ISA/kernel mismatch. |
| `STRATA_LINUX_PLE_MLOCK` | **UNSET** | Linux-only `mlock()` flag; must stay cleared on Windows. |
| `STRATA_HIP_GRAPH` | **`0`** | Mandatory OFF on Windows 11 WDDM (HIP Graph replay causes WDDM overhead & TDR hangs). |
| `STRATA_HIP_SAFE_CAP_MIB` | **`14848`** (**`14.50 GiB`**) | Hard WDDM Dedicated VRAM cap on 16 GiB RX 7800 XT (prevents DWM contention & VRAM eviction). |
| `STRATA_RAM_SAFE_CAP_MIB` | **`26112`** (**`25.50 GiB`**) | Hard Host RAM cap on 32 GB DDR5 (leaves OS headroom and prevents Pagefile/Swap spill). |
| `STRATA_WDDM_ANTI_SAWTOOTH` | **`1`** (`RESERVE_MIB=1024`, `--vram-reserve-mib 1024`) | Single reserve + `WddmDxgiReclaimTracker` against DXGI `local.Budget` (~1.75 GiB reclaimed). |
| `STRATA_PREFILL_CPU_SHARE` | **`0`** | Prevents CPU/GPU prefill overlap PCIe stalls on WDDM. |
| `STRATA_PLE_AUTO_RAM` | **`0`** | Prevents Win32 `VirtualLock` failure `ERROR_WORKING_SET_QUOTA (1453)` on 14.31 GiB PLE. |
| `STRATA_PLE_RAM_NOPIN` / `STRATA_STRICT_ZERO_SSD` | **`1` / `1`** | Keeps `Q5_1` PLE in unpinned Host RAM with strict zero NVMe paging. |
| `STRATA_ARENA_RAM_FALLBACK` / `STRATA_SSD_KEEPALIVE` | **`0` / `0`** | Forbids silent fallback to `--mmap-experts` and idle NVMe keepalive reads. |
| Fixed KLD Baseline (`base_w9`) | **IMMUTABLE** | `K:\Strata\bench-results\opt_sweep_phase2\base_w9` must **never** be overwritten or auto-rebased. |

### 1.2 BIOS / UEFI Pre-Check（BIOS 推奨設定）

| Setting / 設定項目 | Recommended / 推奨値 | Reason / 理由 |
|---|---|---|
| **Primary Display / 画面出力** | **Ryzen 7 9700X iGPU (recommended)** | Keeps Windows DWM & browser VRAM off the RX 7800 XT so the full `14.50 GiB` budget stays clean. |
| **Above 4G Decoding** | **Enabled** | Required for full 16 GiB PCIe BAR mapping. |
| **Re-Size BAR (Smart Access Memory)** | **Enabled** | Maximizes Host↔VRAM transfer throughput and expert cache efficiency. |
| **DDR5 EXPO / XMP** | **Enabled (DDR5-5600)** | Directly governs `Q5_1` PLE RAM lookup speed and `512k_zero_ssd` Host-RAM KV bandwidth. |

---

## 2. AMD HIP SDK / ROCm for Windows Setup（HIP SDK・ROCm 環境構築）

### 2.1 Prerequisites（前提ソフトウェア）

1. **AMD Software: Adrenalin Edition** (26.x+ supporting RX 7800 XT `gfx1101` & ROCm/HIP runtime).
2. **AMD HIP SDK / ROCm for Windows** (`ROCm 10.2` / TheRock):
   - Auto-detected locations: `$env:HIP_PATH`, `$env:ROCM_PATH`, `K:\Strata\.rocm-win` (portable TheRock), or `C:\Program Files\AMD\ROCm\<version>`.
3. **Visual Studio 2022 Build Tools** ("Desktop development with C++" + Windows 11 SDK), **CMake >= 3.28**, **Ninja**, **Git**, and **Python 3.11+**.

### 2.2 PowerShell Environment Verification & Hygiene（認識確認＆環境ハイジーン）

```powershell
Set-Location K:\Strata

# 1) Configure ROCm / HIP SDK root (portable .rocm-win or Program Files)
$env:ROCM_PATH = if (Test-Path 'K:\Strata\.rocm-win') { 'K:\Strata\.rocm-win' } else { 'C:\Program Files\AMD\ROCm\10.2' }
$env:HIP_PATH  = $env:ROCM_PATH
$env:PATH      = "$env:ROCM_PATH\bin;$env:ROCM_PATH\lib\llvm\bin;$env:PATH"

# 2) Enforce environment hygiene across Process scope (clear User/Machine scopes too if present)
Remove-Item Env:GPU_MAX_HW_QUEUES        -ErrorAction SilentlyContinue
Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_LINUX_PLE_MLOCK   -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = '0'

# 3) Verify native gfx1101 device detection (Windows uses hipinfo, not rocminfo)
hipinfo | Select-String -Pattern 'name:|gcnArchName:|totalGlobalMem'
# Expected: AMD Radeon RX 7800 XT / gfx1101 / ~16368 MiB
```

> **Multi-GPU / iGPU note**: If the Ryzen 7 9700X iGPU (`gfx1036`) appears as device 0 in `hipinfo`, set `$env:HIP_VISIBLE_DEVICES` to the index of the RX 7800 XT (`gfx1101`).

---

## 3. Windows 11 OS Tuning: Large Pages, WDDM TDR, EcoQoS OFF（OS 最適化）

Use the turnkey setup script **`tools\SETUP-WIN11-ROCM-RX7800XT.ps1`** (with read-only `-Mode Check`, preview `-Mode DryRun`, and elevated `-Mode Apply`). Reboot after `-Mode Apply` so WDDM TDR, HAGS, and `SeLockMemoryPrivilege` take full effect.

```powershell
Set-Location K:\Strata

# 1) Read-only audit of OS, HIP SDK, toolchain, env hygiene, SeLockMemoryPrivilege, TDR, EcoQoS
.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode Check -SkipBuild

# 2) Preview exact registry, powercfg, and Ninja/clang-cl build commands without modifying the OS
.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode DryRun

# 3) Apply OS tuning (Administrator PowerShell required; reboot after applying)
.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode Apply -SkipBuild
```

*(For lightweight registry-only tuning/rollback, `.\tools\strata_win11_os_tune.ps1 -Mode Check|Apply|Rollback` is also available.)*

### 3.1 WDDM TDR, HAGS & Memory Management（WDDM TDR・HAGS・メモリ設定）

| Parameter / 設定項目 | Registry / Command | Target Value | Effect & Safety Note / 効果・注意点 |
|---|---|---|---|
| **HAGS** (Hardware-Accelerated GPU Scheduling) | `HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\HwSchMode` | `1` (**OFF**) | Eliminates RDNA3 WDDM paging stalls and unexpected GPU timeouts. |
| **WDDM TDR Level** | `HKLM:\...\GraphicsDrivers\TdrLevel` | `3` (**Recover**) | **Never set to `0`** (disabling recovery causes BSOD/hard lock on GPU hang). |
| **WDDM TDR Delay / DDI Delay** | `TdrDelay` / `TdrDdiDelay` | `60` / `60` sec | Prevents false TDR resets during long 128K–256K prefills and hipBLASLt tuning. |
| **Memory Compression** | `Disable-MMAgent -mc` | **Disabled** | Eliminates background CPU compression spikes on 32 GB DDR5. |
| **SysMain (Superfetch)** | `Set-Service SysMain -StartupType Disabled` | **Disabled** | Prevents standby cache churn competing with `Q5_1` PLE RAM pages. |
| **Windows Pagefile** | System Properties → Virtual Memory | **ON (System Managed / 16–32 GB)** | Keep enabled for OS stability; **never run ISLC / periodic standby cleaners** during inference (breaks 0-SSD). |

### 3.2 Large Pages (`SeLockMemoryPrivilege`)（2 MiB ラージページ権限）

Enabling `SeLockMemoryPrivilege` unlocks `STRATA_WIN32_LARGE_PAGES=1` (`engine/include/strata/platform/large_pages_win32.hpp`), backing 12–20 GB MoE expert arenas with **2 MiB Large Pages** on Ryzen 7 9700X (reducing TLB pressure by **512x**, with safe automatic fallback to standard `VirtualAlloc` if unavailable or fragmented; `ΔKLD = 0.0`).

- **GUI (`secpol.msc`)**: Press `Win + R` → `secpol.msc` → `Local Policies` → `User Rights Assignment` → **`Lock pages in memory`** (`メモリ内のページのロック`) → add your Windows user account.
- **CLI (Administrator PowerShell)**:
  ```powershell
  $sid = ([System.Security.Principal.WindowsIdentity]::GetCurrent()).User.Value
  $cfg = Join-Path $env:TEMP 'strata_secpol.cfg'
  secedit /export /cfg $cfg | Out-Null
  $text = Get-Content $cfg -Raw
  if ($text -match 'SeLockMemoryPrivilege\s*=') {
      $text = $text -replace 'SeLockMemoryPrivilege\s*=.*', "SeLockMemoryPrivilege = *$sid"
  } else {
      $text = $text -replace '\[Privilege Rights\]', "[Privilege Rights]`r`nSeLockMemoryPrivilege = *$sid"
  }
  Set-Content -Path $cfg -Value $text -Encoding Unicode
  secedit /configure /db "$env:WINDIR\security\local.sdb" /cfg $cfg /areas USER_RIGHTS
  ```
- **Verify after sign-out/reboot**:
  ```powershell
  whoami /priv | Select-String 'SeLockMemoryPrivilege'
  ```

### 3.3 EcoQoS (Power Throttling) OFF & Zen 5 Core Affinity（EcoQoS 無効化＆コア固定）

Windows 11 aggressively applies **Efficiency Mode (EcoQoS)** to background console/service processes, throttling Ryzen 7 9700X clocks. `SERVE-RX7800XT-WIN11.ps1` disables EcoQoS dynamically at launch via Win32 `SetProcessInformation`, and you should also register permanent binary exemptions:

```powershell
# Activate High Performance power plan
powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c

# Permanently disable EcoQoS / Power Throttling for Strata binaries (Administrator PowerShell)
foreach ($exe in @(
    'K:\Strata\build-win11-gfx1101\Release\strata_generate.exe',
    'K:\Strata\build-win11-gfx1101\Release\strata.exe',
    'K:\Strata\build-gfx1101-win11\Release\strata_generate.exe',
    'K:\Strata\build-gfx1101-win11\Release\strata.exe',
    'K:\Strata\build-q4lite-gfx1101\strata-q4-lite.exe'
)) {
    powercfg /powerthrottling disable /path $exe
}
powercfg /powerthrottling list
```

- **Ryzen 7 9700X (Single-CCD Zen 5) Affinity**:
  - **Decode (7 physical cores, Core 0 reserved for HIP/WDDM/DWM)**: `-t 7 -C 0x5554 --cpu-strict 1 --prio 2` (max priority `HIGH`; **never** `REALTIME`).
  - **Prefill (8 physical cores, no SMT)**: `-tb 8 -Cb 0x5555`.
  - Pass `-PinZen5Cores` to `SERVE-RX7800XT-WIN11.ps1` or `INSTALL-WIN11-TASK-SERVICE.ps1` to apply automatically.

---

## 4. Ninja + `clang-cl` Source Build (`gfx1101`)（ソースビルド手順）

### 4.1 Turnkey Build via `SETUP-WIN11-ROCM-RX7800XT.ps1`（自動ビルド）

```powershell
Set-Location K:\Strata
.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode Check -BuildDir K:\Strata\build-win11-gfx1101 -Jobs 8
```

### 4.2 Manual Ninja + `clang-cl` CMake Configure & Build（手動 CMake 構成）

Qwen4-35B-A3B requires **`-DSTRATA_GEOMETRY=q4_lite`**; RDNA3 (`gfx1101`) requires **`-DSTRATA_ENABLE_KV_FP8=OFF`** (#8089) and explicit **`--rocm-device-lib-path`** (Windows #8010):

```powershell
# 1) Import Visual Studio 2022 x64 Native Tools environment into PowerShell
cmd /c "`"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" && set" |
  ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') {
      [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
    }
  }

Set-Location K:\Strata
$env:ROCM_PATH = if (Test-Path 'K:\Strata\.rocm-win') { 'K:\Strata\.rocm-win' } else { 'C:\Program Files\AMD\ROCm\10.2' }
$env:PATH      = "$env:ROCM_PATH\bin;$env:ROCM_PATH\lib\llvm\bin;$env:PATH"
Remove-Item Env:GPU_MAX_HW_QUEUES, Env:HSA_OVERRIDE_GFX_VERSION, Env:STRATA_LINUX_PLE_MLOCK -ErrorAction SilentlyContinue

$bitcode = Join-Path $env:ROCM_PATH 'lib\llvm\amdgcn\bitcode'
$clangCl = Join-Path $env:ROCM_PATH 'lib\llvm\bin\clang-cl.exe'
$hipCc   = Join-Path $env:ROCM_PATH 'lib\llvm\bin\clang++.exe'

# 2) Configure with Ninja + clang-cl + HIP gfx1101
cmake -S engine -B build-win11-gfx1101 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER="$clangCl" `
  -DCMAKE_CXX_COMPILER="$clangCl" `
  -DCMAKE_HIP_COMPILER="$hipCc" `
  -DCMAKE_PREFIX_PATH="$env:ROCM_PATH" `
  -DSTRATA_ENABLE_HIP=ON `
  -DSTRATA_ENABLE_CUDA=OFF `
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 `
  -DGPU_TARGETS=gfx1101 `
  -DSTRATA_GEOMETRY=q4_lite `
  -DSTRATA_NATIVE_EXPERTS=ON `
  -DSTRATA_OWN_CPU_QUANT=ON `
  -DSTRATA_ENABLE_KV_FP8=OFF `
  -DSTRATA_BUILD_TESTS=ON `
  -DCMAKE_HIP_FLAGS="--rocm-device-lib-path=$bitcode"

# 3) Build & Run CTest
cmake --build build-win11-gfx1101 --config Release --parallel 8
ctest --test-dir build-win11-gfx1101 --output-on-failure -C Release
```

### 4.3 Standalone Host C++17 Regression Test & Side-by-Side `q4lite` Build（回帰テスト・補助ビルド）

```powershell
# Host C++17 regression test (no HIP runtime required; validates Wave S–W & 0-SSD invariants)
& $clangCl /std:c++17 /O2 /EHsc /Iengine\include engine\tests\core\wave_vw_regression_test.cpp /Fe:build-win11-gfx1101\wave_vw_regression_test.exe
.\build-win11-gfx1101\wave_vw_regression_test.exe

# Side-by-side strata-q4-lite.exe build
.\tools\IMPORT-AND-BUILD-Q4LITE-WIN11.ps1 -RocmRoot $env:ROCM_PATH -SkipImport -SkipPatches

# Wave32 zero-spill register audit (gfx1101)
.\tools\zero_spill_audit.ps1 -SourceFile engine\src\q4lite\q4_hc.cu
```

---

## 5. Model Stack Download & Strict 0-SSD Memory Budget（モデル取得＆メモリバジェット）

### 5.1 Download Official Stack (`DOWNLOAD-QWEN4-STACK-WIN11.ps1`)

Requires **>= 36 GB** free disk space. Auto-detects `hf`, `huggingface-cli`, Python `huggingface_hub`, or resumable `curl.exe -fL -C -`.

```powershell
Set-Location K:\Strata

# Preview disk/RAM fit & resolved URLs (no files downloaded)
.\tools\DOWNLOAD-QWEN4-STACK-WIN11.ps1 -ModelDir D:\Models\Qwen4-35B-A3B-GSQ-RCO -DryRun

# Download IQ3_XXS + Q5_1 PLE + ja-kit native head (add -WithJaLora if Multilingual Fix LoRA is needed)
.\tools\DOWNLOAD-QWEN4-STACK-WIN11.ps1 -ModelDir D:\Models\Qwen4-35B-A3B-GSQ-RCO -PleRepo "<your-ple-hf-repo>"
```

| Role / 役割 | Env Variable | Standard Windows Path | Size |
|---|---|---|---|
| **Base Model (`IQ3_XXS`, Shard 1/2)** | `STRATA_MODEL_SHARD1` | `D:\Models\Qwen4-35B-A3B-GSQ-RCO\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | `15.54 GB` (2 shards) |
| **`Q5_1` PLE Table** | `STRATA_PLE_Q51` | `D:\Models\Qwen4-35B-A3B-GSQ-RCO\ngram\Qwen4-35B-A3B-engram-Q5_1.gguf_file` | `15.36 GB` (`14.31 GiB`) |
| **Japanese Output Head (`ja-kit`)** | `STRATA_NATIVE_HEAD_GGUF` | `D:\Models\Qwen4-35B-A3B-ja-kit\strata\output-head-ja-cond-a20-q6_k.gguf` | `397.85 MiB` |

### 5.2 Exact 0-SSD Memory Budget (`14.50 GiB` VRAM / `25.50 GiB` RAM)

| Component / コンポーネント | **`256k_vram_fast`** (`262,144 tok`, Primary) | **`512k_zero_ssd`** (`524,288 tok`, Extended) | Calculation & Win11 WDDM Notes / 算出根拠 |
|---|---:|---:|---|
| **VRAM: Dense / Shared / Embd / Head / MTP** | `2.05 GiB` | `2.05 GiB` | Resident weights incl. `blk.40` `Q4_K` MTP (`--native-head-gguf` adds `+0.39 GiB`, absorbed from Expert cache) |
| **VRAM: `K8V4` KV Cache** | **`1.99 GiB`** (`2,040 MiB`) | **`0.25 GiB`** (`255 MiB`) | `816 B/cell × 10 QSA layers` (256K full VRAM / 512K uses `--kv-resident 32768` active window) |
| **VRAM: QSA Indexer + GDN State** | `0.35 GiB` (`352 MiB`) | `0.66 GiB` (`672 MiB`) | FP32/INT8 Indexer + 30 GDN states (`STRATA_QSA_INDEXER_INT8=1` reduces further) |
| **VRAM: Prefill Workspace Cap** | `≤ 2.00 GiB` (Decode `~0.40 GiB`) | `≤ 2.00 GiB` (Decode `~0.40 GiB`) | `STRATA_PF_VRAM_CAP_MIB=2048` (`STRATA_HIP_GRAPH=0` adds zero graph workspace) |
| **VRAM: Routed Expert Cache** | **`8.11 GiB`** (up to `9.71 GiB` decode) | **`9.54 GiB`** (up to `11.14 GiB` decode) | `STRATA_WDDM_ANTI_SAWTOOTH=1` + `--vram-reserve-mib 1024` (`65–78%` / `77–90%` resident) |
| **VRAM Total (Win11 Cap `14.50 GiB`)** | **`≤ 14.50 GiB`** (`14,848 MiB`) | **`≤ 14.50 GiB`** (`14,848 MiB`) | Enforced by `STRATA_HIP_SAFE_CAP_MIB=14848` (`~1.50 GiB` reserved for WDDM/DWM) |
| **Host RAM: `Q5_1` PLE Table** | `14.31 GiB` (`15.36 GB`) | `14.31 GiB` (`15.36 GB`) | `--ple-io ram` + `STRATA_PLE_RAM_NOPIN=1` + `STRATA_PLE_AUTO_RAM=0` (zero SSD reads) |
| **Host RAM: `K8V4` KV Offload** | `0.00 GiB` | **`3.98 GiB`** (`4,080 MiB`) | Full 512K KV (`524,288 × 816 B × 10 layers`, unpinned pageable RAM) |
| **Host RAM: Expert Spillover + Runtime** | `~3.20–4.80 GiB` | `~3.40–4.00 GiB` | `STRATA_HOST_EXPERT_SPILLOVER_ONLY=1` (`STRATA_WIN32_LARGE_PAGES=1` supported) |
| **Host RAM Total (Cap `25.50 GiB` / 32 GB)** | **`~17.5–19.1 GiB`** (`~6.4–8.0 GiB` free) | **`~21.7–22.3 GiB`** (`~3.2–3.8 GiB` free) | Fits cleanly inside 32 GB DDR5 alongside Windows 11 OS (`~4–6 GiB`), **Pagefile delta = 0 (strict 0-SSD)** |

---

## 6. 256K VRAM-Fast Serving (`SERVE-RX7800XT-WIN11.ps1`)（サービング起動）

`tools\SERVE-RX7800XT-WIN11.ps1` launches the OpenAI-compatible server (`http://127.0.0.1:8080/v1`), enforces all WDDM caps (`14.50 GiB` VRAM / `25.50 GiB` RAM / `STRATA_HIP_GRAPH=0`), clears `GPU_MAX_HW_QUEUES` & `HSA_OVERRIDE_GFX_VERSION`, sets High process priority, and disables Windows 11 EcoQoS.

| `-Profile` | Target Use Case / 用途 | Key Switches / 主な構成 |
|---|---|---|
| **`256k_vram_fast`** *(default)* | Primary 256K VRAM-Fast | `K8V4`, `--spec 3`, `--think-temp 0.9 --answer-temp 0.6`, Wave S/T/U, `STRATA_HIP_SAFE_CAP_MIB=14848`, strict 0-SSD |
| **`512k_zero_ssd`** | Extended 512K Host-RAM KV | `--max-context 524288 --kv-resident 32768`, Host-RAM KV offload, `<= 25.50 GiB` RAM, strict 0-SSD |
| **`ja_quality`** | Japanese Chat Optimal | 256K, `--spec 2` (avoids JA prose cliff), `--top-k 20`, DRY `0.8/1.75/2`, `-NativeHeadPath` (`ja-kit`), optional `-ScriptBanPath` |
| **`coding_agent`** | Coding Agent (IDE/CLI) | 256K, Wave S/T/U + verified Win11-safe Wave X/AA `ΔKLD=0.0` flags, low answer temp `0.2` |
| **`balanced`** | Desktop Multitasking | 128K `K8V4`, extra VRAM/RAM headroom for concurrent Windows apps |
| **`zero_kld`** | Strict Reference Baseline | All opt-in flags OFF (`ΔKLD = 0.0000`) |

```powershell
Set-Location K:\Strata

# Dry-run to inspect generated config and command line
.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile 256k_vram_fast -HostAddr 127.0.0.1 -Port 8080 -DryRun

# Launch primary 256K VRAM-Fast server (with Zen 5 physical core pinning)
.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile 256k_vram_fast -HostAddr 127.0.0.1 -Port 8080 -PinZen5Cores

# Launch Japanese-optimized server with ja-kit native output head
.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile ja_quality `
  -NativeHeadPath 'D:\Models\Qwen4-35B-A3B-ja-kit\strata\output-head-ja-cond-a20-q6_k.gguf' `
  -HostAddr 127.0.0.1 -Port 8080 -PinZen5Cores

# Launch extended 512K Zero-SSD server
.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile 512k_zero_ssd -HostAddr 127.0.0.1 -Port 8080

# Health check
Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/models' | ConvertTo-Json -Depth 4
```

- **Sampling Invariant**: Always keep `presence_penalty=0.0`. When using `ja-kit` / zeroed head, keep `top_k <= 40` (recommended `20`) or `min_p >= 0.01` (recommended `0.05`).

---

## 7. KLD Gate & 0-SSD Verification Pipeline（検証・合否ゲート）

### 7.1 Turnkey 6-Stage Verification + Live Telemetry（一括自動検証）

```powershell
Set-Location K:\Strata

# 1) Start live WDDM VRAM / RAM / Pagefile telemetry watcher in a separate PowerShell window (or background job)
Start-Process powershell -ArgumentList @(
    '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'K:\Strata\tools\ROCM-TELEMETRY-WATCH-WIN11.ps1',
    '-IntervalSec', '1', '-Format', 'jsonl', '-CsvOut', 'K:\Strata\bench-results\rx7800xt_telemetry.csv',
    '-VramAlertGiB', '14.50', '-RamAlertGiB', '25.50'
)

# 2) Dry-run all 6 verification stages (Preflight -> Build -> CTest -> hipBLASLt -> Bench -> 05b_kld_gate -> Report)
.\tools\AGY-VERIFY-RX7800XT-WIN11.ps1 -DryRun -WriteReport

# 3) Full 6-stage verification (includes Stage 05b_kld_gate via tools\verify_kld_gate.py vs fixed base_w9)
.\tools\AGY-VERIFY-RX7800XT-WIN11.ps1 -WriteReport -UseFullRamPle -StrictNvmeZero `
  -ModelShard1 'D:\Models\Qwen4-35B-A3B-GSQ-RCO\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf' `
  -PlePath 'D:\Models\Qwen4-35B-A3B-GSQ-RCO\ngram\Qwen4-35B-A3B-engram-Q5_1.gguf_file'

# 4) Japanese + Coding quality verification against live server (or -SelfTest offline)
.\tools\BENCH-JAPANESE-QUALITY-WIN11.ps1 -SelfTest
.\tools\BENCH-JAPANESE-QUALITY-WIN11.ps1 -ServerUrl 'http://127.0.0.1:8080/v1' -Model 'qwen4-35b-a3b' -FailOnKldReject
```

### 7.2 Targeted Benchmarks & hipBLASLt Calibration（個別深掘り計測）

```powershell
# hipBLASLt gfx1101 calibration (+30-80% dense prefill; isolated 1-case-per-process avoids Strata #1233)
.\tools\TUNE-HIPBLASLT-GFX1101-WIN11.ps1 -Build -Mode isolated -WorkspaceMiB 32 -InstallToRepo -StageToBuild

# Interleaved A/B/A/B Wave X/Y/AA/AB + fixed base_w9 KLD gate
.\tools\BENCH-WAVE-XY-AB-WIN11.ps1 -Arms WaveX,WaveY,WaveAA,WaveAB -Pairs 2 -UseFullRamPle -StrictNvmeZero

# Long-context matrix (16K–256K / 512K Coding+NIAH & Japanese)
.\tools\BENCH-LONGCTX-RX7800XT-WIN11.ps1 -Contexts 16k,64k,128k,256k -Workloads code_niah,ja_long -Arms LongCtxMatrix -UseFullRamPle -FailOnReject

# Standalone IQ3_XXS + Q5_1 PLE A/B matrix & logit dump
.\tools\BENCH-GSQ-RCO-IQ3XXS-WIN11.ps1 -PleMode Q5_1 -Preset ABMatrix -UseFullRamPle -DryRun
```

### 7.3 Exact Acceptance Gates（厳密合否基準）

| Gate / ゲート | Pass Criterion / 合格条件 | Verification Method / 検証方法 |
|---|---|---|
| **KLD Gold (Recommended)** | **`ΔKLD <= 0.001`** vs fixed `base_w9` | `python tools\verify_kld_gate.py` against `bench-results\opt_sweep_phase2\base_w9` (**auto-rebase strictly forbidden**) |
| **KLD Silver (Hard Ceiling)** | **`ΔKLD <= 0.005`** (`> 0.005` = immediate **REJECT**) | Zero-KLD `zero_kld` / baseline arm must report `ΔKLD = 0.0000` |
| **Strict 0-SSD Gate** | **Dedicated VRAM `<= 14.50 GiB`**, **Host RAM `<= 25.50 GiB`**, **Pagefile delta `== 0`**, **NVMe weight read `== 0 B/s`** | `ROCM-TELEMETRY-WATCH-WIN11.ps1` (`zero_ssd_ok == True`) & `-StrictNvmeZero` |
| **`256k_vram_fast` (Primary)** | `262,144 tok` full `K8V4` KV in VRAM (`1.99 GiB`), VRAM `<= 14.50 GiB`, RAM `~17.5–19.1 GiB`, zero OOM/TDR | `SERVE-RX7800XT-WIN11.ps1 -Profile 256k_vram_fast` & `BENCH-LONGCTX-RX7800XT-WIN11.ps1` |
| **`512k_zero_ssd` (Extended)** | `524,288 tok` (`--kv-resident 32768`), VRAM `<= 14.50 GiB`, RAM `~21.7–22.3 GiB / 25.50 GiB cap`, zero OOM/swap | `SERVE-RX7800XT-WIN11.ps1 -Profile 512k_zero_ssd` |
| **Japanese + Coding Quality** | Simplified-Chinese / Cyrillic / Hangul leakage **`0.00%`**, Python AST & JSON valid, `draft_n_accepted > 0` | `BENCH-JAPANESE-QUALITY-WIN11.ps1` (`presence_penalty=0.0`, `top_k <= 40`) |

---

## 8. Windows Task Scheduler Background Service（常駐サービス化）

> **Important WDDM Rule / 重要**: ROCm/HIP on Windows 11 requires an **interactive user WDDM GPU session** (standard Windows Services run in Session 0 without WDDM GPU access). `tools\INSTALL-WIN11-TASK-SERVICE.ps1` registers a user-session Scheduled Task (`Strata-RX7800XT-Server`) that starts at user logon or on-demand while preserving full GPU access.

```powershell
Set-Location K:\Strata

# 1) Preview registration without changing Task Scheduler
.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action install -RepoDir K:\Strata -Profile 256k_vram_fast -Port 8080 -PinZen5Cores -DryRun

# 2) Install and start immediately (auto-starts at user logon; add -OnDemandOnly to disable logon trigger)
.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action install -RepoDir K:\Strata -Profile 256k_vram_fast -Port 8080 -PinZen5Cores -StartNow

# 3) Check task status & HTTP /v1/models reachability
.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action status

# 4) Operational lifecycle commands
.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action stop
.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action start
.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action uninstall
```

- Switch profiles cleanly at any time by re-running `-Action install` with `-Profile ja_quality`, `-Profile coding_agent`, or `-Profile 512k_zero_ssd` (pass `-NativeHeadPath` when using `ja_quality`).

---

## 9. Troubleshooting（障害トリアージ＆即効対処）

| Symptom / 症状 | Root Cause / 主因 | Fix / 対処手順 |
|---|---|---|
| `ERROR_WORKING_SET_QUOTA (1453)` on PLE load | `STRATA_PLE_AUTO_RAM=1` tries to `VirtualLock` 14.31 GiB PLE on 32 GB Win11 | Set `STRATA_PLE_AUTO_RAM=0`, `STRATA_PLE_RAM_NOPIN=1`, `STRATA_STRICT_ZERO_SSD=1`. |
| Screen blackout / WDDM TDR GPU reset during prefill | HAGS ON, `TdrDelay=2` (default), `STRATA_HIP_GRAPH=1`, or `GPU_MAX_HW_QUEUES=6` | Run `SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode Apply -SkipBuild` + reboot; ensure `STRATA_HIP_GRAPH=0` and `GPU_MAX_HW_QUEUES` unset. |
| VRAM OOM or sawtooth tok/s collapse | DWM/browser occupying RX 7800 XT VRAM or Anti-Sawtooth disabled | Move monitor to Ryzen iGPU; verify `STRATA_HIP_SAFE_CAP_MIB=14848`, `STRATA_WDDM_ANTI_SAWTOOTH=1`, `--vram-reserve-mib 1024`. |
| Sudden severe slowdown when terminal is minimized | Windows 11 EcoQoS (Efficiency Mode) throttled the process | Run `powercfg /powerthrottling disable /path <exe>`, activate High Performance plan, or launch via `SERVE-RX7800XT-WIN11.ps1`. |
| `STRATA_WIN32_LARGE_PAGES=1` falls back silently | `SeLockMemoryPrivilege` missing, no reboot/re-logon after grant, or RAM fragmented | Confirm `whoami /priv \| Select-String SeLockMemoryPrivilege`; reboot cleanly before launching large arenas. |
| `tune_hipblaslt.exe` aborts mid-run with empty output | Strata #1233 (single failing shape aborts batch mode) | Run `TUNE-HIPBLASLT-GFX1101-WIN11.ps1 -Build -Mode isolated -WorkspaceMiB 32 -InstallToRepo -StageToBuild`. |
| `clang-cl` / HIP build fails with device bitcode error | Windows #8010 (ROCm device-lib bitcode path unresolved) | Pass `-DCMAKE_HIP_FLAGS="--rocm-device-lib-path=$env:ROCM_PATH\lib\llvm\amdgcn\bitcode"`. |
| Scheduled Task starts but fails to detect GPU | Task configured to run when user is logged off (Session 0 has no WDDM GPU) | Re-register with `INSTALL-WIN11-TASK-SERVICE.ps1 -Action install` (interactive logon session). |
| Stage `05b_kld_gate` reports **REJECT (`ΔKLD > 0.005`)** | An opt-in optimization flag perturbed logits beyond Silver threshold | **Never rebase `base_w9`**. Immediately disable the offending flag (`0`), re-verify `zero_kld` (`ΔKLD = 0.0000`), and bisect one flag at a time. |

---

## 10. Secondary / Optional Reference: Linux Bare-Metal（参考：Linux 運用）

Ubuntu 24.04.5 LTS + ROCm 10.2.0 / KFD scripts (`tools/*-LINUX.sh`) and [`docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md`](AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md) remain maintained as a **secondary/optional** workflow. Use this Windows 11 runbook as the primary operational and verification reference for `K:\Strata`.
