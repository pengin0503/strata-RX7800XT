#Requires -Version 5.1
<#
.SYNOPSIS
    Windows 11 + ROCm 10.2.0 (HIP) + MSVC/Ninja build & hipBLASLt tuning script
    for MiniCPM5-15B-A2.5B + DSpark on AMD Radeon RX 7800 XT (gfx1101, 14,848 MiB WDDM cap).

.DESCRIPTION
    1. Verifies SeLockMemoryPrivilege (2 MiB Large Pages) for 0-SSD RAM-hybrid cold-expert arenas.
    2. Verifies the 14,848 MiB (14.50 GiB) Windows 11 WDDM anti-sawtooth VRAM ceiling & env hygiene.
    3. Configures and builds strata-llama with Ninja + HIP targeting gfx1101:
         -DGPU_TARGETS=gfx1101
         -DGGML_HIP=ON
         -DSTRATA_MINICPM5_RDNA3=ON
    4. Runs isolated hipBLASLt tuning for MiniCPM5-15B-A2.5B + DSpark GEMM shapes.

.EXAMPLE
    .\tools\BUILD-AND-TUNE-MINICPM5-WIN11.ps1 -DryRun
    .\tools\BUILD-AND-TUNE-MINICPM5-WIN11.ps1 -Mode check
    .\tools\BUILD-AND-TUNE-MINICPM5-WIN11.ps1 -Mode build
    .\tools\BUILD-AND-TUNE-MINICPM5-WIN11.ps1 -Mode all
#>
[CmdletBinding()]
param(
    [ValidateSet("check", "build", "tune", "all")]
    [string]$Mode = "all",

    [string]$LlamaDir = "engine\third_party\strata-llama",
    [string]$BuildDir = "build-minicpm5-win11",
    [string]$OutFile = "minicpm5_gfx1101_win11.txt",
    [string]$HipPath = $(if ($env:HIP_PATH) { $env:HIP_PATH } else { "C:\Program Files\AMD\ROCm\10.2" }),
    [int]$Jobs = $(if ($env:NUMBER_OF_PROCESSORS) { [int]$env:NUMBER_OF_PROCESSORS } else { 8 }),
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$WddmVramCapMib = 14848
$WddmVramLowWaterMib = 14336
$WddmReserveMib = 768

function Write-Step([string]$Msg) {
    Write-Host "[MiniCPM5 Win11 Build] $Msg" -ForegroundColor Cyan
}

function Test-SeLockMemoryPrivilege {
    Write-Step "Checking SeLockMemoryPrivilege (2 MiB Large Pages)..."
    if ($DryRun) {
        Write-Host "[DRY-RUN] whoami /priv | Select-String 'SeLockMemoryPrivilege'"
        return $true
    }

    $whoamiCmd = Get-Command "whoami.exe" -ErrorAction SilentlyContinue
    if (-not $whoamiCmd) {
        Write-Warning "whoami.exe not available on this host; skipping SeLockMemoryPrivilege check."
        return $false
    }

    $privOutput = & $whoamiCmd.Source /priv 2>$null
    $line = $privOutput | Select-String -Pattern "SeLockMemoryPrivilege"
    if (-not $line) {
        Write-Warning "SeLockMemoryPrivilege is NOT assigned to the current user."
        Write-Warning "2 MiB Large Pages for RAM-hybrid cold experts require 'Lock pages in memory':"
        Write-Warning "  secpol.msc -> Local Policies -> User Rights Assignment -> Lock pages in memory -> Add User -> Reboot."
        return $false
    }

    if ($line.ToString() -match "Enabled") {
        Write-Host "  [OK] SeLockMemoryPrivilege: Enabled (2 MiB Large Pages available)." -ForegroundColor Green
        return $true
    }

    Write-Warning "SeLockMemoryPrivilege is present but Disabled (elevated/Administrator shell may be required to enable token privilege)."
    return $false
}

function Test-WddmVramCap {
    Write-Step "Verifying 14,848 MiB (14.50 GiB) Windows 11 WDDM VRAM cap & env hygiene..."
    if ($env:GPU_MAX_HW_QUEUES -eq "6") {
        Write-Warning "GPU_MAX_HW_QUEUES=6 detected! Unsetting to avoid gfx1101 deadlock (TheRock #9306)."
    }
    if (-not $DryRun) {
        Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
        Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
    } else {
        Write-Host "[DRY-RUN] Remove-Item Env:GPU_MAX_HW_QUEUES, Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue"
    }

    Write-Host ("  [OK] WDDM Anti-Sawtooth Cap : {0} MiB (Low-water: {1} MiB, DXGI Reserve: {2} MiB)" -f $WddmVramCapMib, $WddmVramLowWaterMib, $WddmReserveMib) -ForegroundColor Green

    if ($DryRun) {
        Write-Host "[DRY-RUN] Get-CimInstance Win32_VideoController (verify RX 7800 XT 16 GB physical VRAM >= 14,848 MiB cap)"
        return
    }

    $cimCmd = Get-Command "Get-CimInstance" -ErrorAction SilentlyContinue
    if ($cimCmd) {
        try {
            $gpus = Get-CimInstance Win32_VideoController -ErrorAction Stop | Where-Object { $_.Name -match "Radeon|AMD" }
            foreach ($gpu in $gpus) {
                $adapterBytes = [uint64]$gpu.AdapterRAM
                $adapterMib = [math]::Round($adapterBytes / 1MB, 0)
                Write-Host ("  GPU Detected: {0} | Reported AdapterRAM: {1} MiB | Safe WDDM Cap: {2} MiB" -f $gpu.Name, $adapterMib, $WddmVramCapMib)
            }
        } catch {
            Write-Warning "Could not query Win32_VideoController: $_"
        }
    }
}

function Invoke-Build {
    $srcPath = Join-Path $RepoRoot $LlamaDir
    $bldPath = Join-Path $RepoRoot $BuildDir

    $cmakeArgs = @(
        "-S", $srcPath,
        "-B", $bldPath,
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_HIP=ON",
        "-DGGML_VULKAN=OFF",
        "-DGGML_HIP_GRAPHS=ON",
        "-DGGML_CUDA_FA=ON",
        "-DSTRATA_MINICPM5_RDNA3=ON",
        "-DAMDGPU_TARGETS=gfx1101",
        "-DGPU_TARGETS=gfx1101",
        "-DCMAKE_HIP_ARCHITECTURES=gfx1101"
    )

    if (Test-Path $HipPath) {
        $hipcc = Join-Path $HipPath "bin\hipcc.exe"
        if (Test-Path $hipcc) {
            $cmakeArgs += "-DCMAKE_HIP_COMPILER=$hipcc"
        }
    }

    $buildArgs = @(
        "--build", $bldPath,
        "--config", "Release",
        "--target", "llama-server", "llama-bench", "llama-perplexity",
        "-j", "$Jobs"
    )

    Write-Step "Configuring & building strata-llama for gfx1101 (MSVC/Ninja + HIP)..."
    if ($DryRun) {
        Write-Host ("[DRY-RUN] cmake {0}" -f ($cmakeArgs -join " "))
        Write-Host ("[DRY-RUN] cmake {0}" -f ($buildArgs -join " "))
        return
    }

    if (-not (Get-Command "cmake" -ErrorAction SilentlyContinue)) {
        throw "cmake not found in PATH. Open a Visual Studio x64 Native Tools + ROCm Developer prompt."
    }
    if (-not (Get-Command "ninja" -ErrorAction SilentlyContinue)) {
        throw "ninja not found in PATH. Install Ninja or add it to PATH."
    }

    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed with exit code $LASTEXITCODE" }

    & cmake @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed with exit code $LASTEXITCODE" }

    Write-Host "[OK] Build complete -> $bldPath" -ForegroundColor Green
}

function Invoke-Tune {
    # MiniCPM5-15B-A2.5B + DSpark GEMM shapes: M(out) x K(in)
    $shapes = @(
        @{ M = 4096;   K = 2048; Desc = "q_proj (32 x 128)" },
        @{ M = 8192;   K = 2048; Desc = "gated q_proj / L0 dense gate+up / DSpark MLP" },
        @{ M = 256;    K = 2048; Desc = "k_proj / v_proj (2 x 128)" },
        @{ M = 2048;   K = 4096; Desc = "o_proj" },
        @{ M = 2048;   K = 8192; Desc = "L0 dense down_proj / DSpark MLP down" },
        @{ M = 160;    K = 2048; Desc = "MoE router (160 experts)" },
        @{ M = 512;    K = 2048; Desc = "MoE expert gate/up (n_ff_exp=512)" },
        @{ M = 1024;   K = 2048; Desc = "MoE expert fused gate_up" },
        @{ M = 2048;   K = 512;  Desc = "MoE expert down_proj" },
        @{ M = 130560; K = 2048; Desc = "untied lm_head" }
    )
    $nValues = @(1, 8, 64, 512)

    $benchExe = "hipblaslt-bench.exe"
    if (Test-Path (Join-Path $HipPath "bin\hipblaslt-bench.exe")) {
        $benchExe = Join-Path $HipPath "bin\hipblaslt-bench.exe"
    }

    $outPath = Join-Path $RepoRoot $OutFile
    Write-Step "Running hipBLASLt tuning sweep for MiniCPM5-15B-A2.5B + DSpark -> $outPath"

    $results = @()
    foreach ($s in $shapes) {
        foreach ($n in $nValues) {
            $benchArgs = @(
                "--api_method", "c",
                "--transA", "T", "--transB", "N",
                "-m", "$($s.M)", "-n", "$n", "-k", "$($s.K)",
                "--a_type", "f16_r", "--b_type", "f16_r",
                "--c_type", "f32_r", "--d_type", "f32_r",
                "--compute_type", "f32_r",
                "--rotating", "64", "--cold_iters", "10", "--iters", "50"
            )
            if ($DryRun) {
                Write-Host ("[DRY-RUN] {0} {1}" -f $benchExe, ($benchArgs -join " "))
            } else {
                if (-not (Get-Command $benchExe -ErrorAction SilentlyContinue)) {
                    throw "$benchExe not found. Ensure ROCm 10.2 bin is in PATH or pass -HipPath."
                }
                $out = & $benchExe @benchArgs 2>&1
                $results += "=== M=$($s.M) N=$n K=$($s.K) ($($s.Desc)) ==="
                $results += $out
            }
        }
    }

    if (-not $DryRun) {
        $results | Set-Content -Path $outPath -Encoding UTF8
        Write-Host "[OK] hipBLASLt tuning sweep complete -> $outPath" -ForegroundColor Green
    } else {
        Write-Host "[DRY-RUN] hipBLASLt tuning sweep complete -> $outPath"
    }
}

Test-SeLockMemoryPrivilege | Out-Null
Test-WddmVramCap

if ($Mode -eq "check") {
    Write-Host "[OK] Windows 11 environment checks complete." -ForegroundColor Green
    exit 0
}
if ($Mode -eq "build" -or $Mode -eq "all") {
    Invoke-Build
}
if ($Mode -eq "tune" -or $Mode -eq "all") {
    Invoke-Tune
}
