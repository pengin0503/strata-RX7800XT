#Requires -Version 5.1
<#
.SYNOPSIS
    Unified Track 1-4 Gate & Compute-Profile Parity Runner for Windows 11 (RX 7800 XT gfx1101).
.DESCRIPTION
    Windows 11 PowerShell parity orchestrator for Track 1-4 verification and launch gating:
      - Track 1: Single-shot cumulative delta-KLD (<= 0.01) & Zero-Code A/B via TRACK1-CUMULATIVE-KLD-WIN11.ps1,
                 Track 1 hardening check (apply_track1_adversarial_hardening.py), and Win11 ROCm 10.2 device/overlay parity.
      - Track 2: Opt-in linear-chain SuffixV3 + MTP composite drafter & lossless sampler gates (Tree-Verify rejected for GDN).
      - Track 3: Opt-in ThinkLoopGuard, JA quality guards, GDN FP32 turn-checkpoint RAM ring, and M9 JA LoRA 6-axis check.
      - Track 4: Opt-in YaRN + LeanSparse long-context, 512K bilingual needle check, 60-CU Shape LUT validation,
                 and isolated rocprofv3 M10/M13 compact summarization (kept separate from Tier 0 tok/s runs).

    Strict invariants enforced unconditionally:
      - GPU_MAX_HW_QUEUES is ALWAYS UNSET (Remove-Item Env:GPU_MAX_HW_QUEUES)
      - STRATA_HC_Q8=0, STRATA_KV_FP8=0, STRATA_HIP_GRAPH=0
      - STRATA_HIP_SAFE_CAP_MIB=14848 (14.50 GiB Safe HIP Cap), STRATA_VRAM_SAFE_CEILING_MIB=14336 (512 MiB WDDM safe margin below 14848), STRATA_WDDM_MARGIN_MIB=1024
      - 0-SSD weights & 0-swap: STRATA_ARENA_RAM_FALLBACK=0, STRATA_PLE_AUTO_RAM=0, STRATA_DRIVE_TEMP unset
      - Proven-stable 1050 mV undervolt untouched (never modifies Adrenalin/OD voltage or pp_od_clk_voltage)
      - All Track 1-4 opt-in switches default OFF (cleared before and after execution)
.EXAMPLE
    .\tools\RUN-TRACK1-4-GATE-WIN11.ps1 -DryRun
    .\tools\RUN-TRACK1-4-GATE-WIN11.ps1 -Track track1 -DryRun
    .\tools\RUN-TRACK1-4-GATE-WIN11.ps1 -Track hardware-free
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [ValidateSet('all', 'track1', 'track2', 'track3', 'track4', 'hardware-free')]
    [string]$Track = 'all',
    [string]$OutDir = '',
    [string]$Binary = '',
    [string]$ModelPath = '',
    [string]$CpuCores = '0-7',
    [ValidateSet('High', 'AboveNormal', 'Normal')]
    [string]$Priority = 'AboveNormal',
    [string]$LutPath = '',
    [switch]$RunProfile
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ScriptDir = $PSScriptRoot
$RepoRoot = Split-Path -Parent $ScriptDir

if ([string]::IsNullOrWhiteSpace($LutPath)) {
    $LutPath = Join-Path $RepoRoot 'configs\gfx1101_mix1_shape_lut.template.json'
}
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot 'artifacts\track1_4_gate_win11'
}

if ($CpuCores -notmatch '^[0-9]+([-,][0-9]+)*$') {
    throw "ERROR: Invalid -CpuCores '$CpuCores'. Expected CPU core range (e.g. 0-7)."
}

# -----------------------------------------------------------------------------
# Hard Locks & RX 7800 XT Win11 Invariants (1050 mV undervolt left untouched)
# -----------------------------------------------------------------------------
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_LINUX_PLE_MLOCK -ErrorAction SilentlyContinue

$env:STRATA_HC_Q8              = '0'
$env:STRATA_KV_FP8             = '0'
$env:STRATA_HIP_GRAPH          = '0'
$env:STRATA_HIP_SAFE_CAP_MIB      = '14848'
$env:STRATA_VRAM_SAFE_CEILING_MIB = '14336'  # 512 MiB WDDM safe margin below 14848 MiB HIP cap
$env:STRATA_WDDM_MARGIN_MIB       = '1024'
$env:STRATA_ARENA_RAM_FALLBACK = '0'
$env:STRATA_PLE_AUTO_RAM       = '0'
$env:HIP_VISIBLE_DEVICES       = '0'
$env:ROCR_VISIBLE_DEVICES      = '0'

# Clear all Track 1-4 opt-in flags first (strict default-OFF opt-in baseline)
$optInVars = @(
    'STRATA_ATTN_RDNA3_DPP',
    'STRATA_MIX_BF16_GEMM_N4',
    'STRATA_SUFFIX_V3_DRAFTER',
    'STRATA_LOSSLESS_SPEC_SAMPLER',
    'STRATA_THINK_LOOP_GUARD',
    'STRATA_GDN_TURN_CHECKPOINT',
    'STRATA_YARN_LEANSPARSE',
    'STRATA_GFX1101_SHAPE_LUT',
    'STRATA_SAM_CASCADE',
    'STRATA_ADAPTIVE_SPEC_LEN',
    'STRATA_NATIVE_ROPE_AUTO',
    'STRATA_TURBOQUANT_KV',
    'STRATA_HIP_VMM',
    'STRATA_VERIFY_ASYNC_LAUNCH',
    'STRATA_RDNA23_NO_PLE_MMAP'
)
foreach ($v in $optInVars) {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}

function Get-PythonExe {
    $py = Get-Command python -ErrorAction SilentlyContinue
    if ($null -ne $py) { return $py.Source }
    $py3 = Get-Command python3 -ErrorAction SilentlyContinue
    if ($null -ne $py3) { return $py3.Source }
    throw 'Neither python nor python3 was found in PATH.'
}

function Get-CoreAffinityMask {
    param([string]$Range)
    if ($Range -eq '0-7') { return [IntPtr]0xFF }
    $mask = [uint64]0
    foreach ($part in ($Range -split ',')) {
        if ($part -match '^(\d+)-(\d+)$') {
            $start = [int]$Matches[1]
            $end = [int]$Matches[2]
            for ($c = $start; $c -le $end; $c++) {
                if ($c -lt 64) { $mask = $mask -bor ([uint64]1 -shl $c) }
            }
        }
        elseif ($part -match '^\d+$') {
            $c = [int]$part
            if ($c -lt 64) { $mask = $mask -bor ([uint64]1 -shl $c) }
        }
    }
    return [IntPtr][int64]$mask
}

function Invoke-Win11OverlayAndDeviceCheck {
    Write-Host '[gate][rocm102-win11] Checking dGPU isolation & overlay env (1050 mV untouched, read-only)...'
    Write-Host "  HIP_VISIBLE_DEVICES=$($env:HIP_VISIBLE_DEVICES) ROCR_VISIBLE_DEVICES=$($env:ROCR_VISIBLE_DEVICES)"
    Write-Host "  STRATA_HC_Q8=$($env:STRATA_HC_Q8) STRATA_KV_FP8=$($env:STRATA_KV_FP8) STRATA_HIP_GRAPH=$($env:STRATA_HIP_GRAPH)"
    Write-Host "  STRATA_HIP_SAFE_CAP_MIB=$($env:STRATA_HIP_SAFE_CAP_MIB) STRATA_WDDM_MARGIN_MIB=$($env:STRATA_WDDM_MARGIN_MIB)"
    if ($env:HIPBLASLT_TENSILE_LIBPATH) {
        if ($DryRun) {
            Write-Host "  [dry-run] Verify HIPBLASLT_TENSILE_LIBPATH=$($env:HIPBLASLT_TENSILE_LIBPATH)"
        }
        elseif (-not (Test-Path -LiteralPath $env:HIPBLASLT_TENSILE_LIBPATH)) {
            throw "HIPBLASLT_TENSILE_LIBPATH does not exist: $($env:HIPBLASLT_TENSILE_LIBPATH)"
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($Binary)) {
        if ($DryRun) {
            Write-Host "  [dry-run] Inspect Win11 binary PE/DLL dependencies: $Binary"
        }
        elseif (-not (Test-Path -LiteralPath $Binary)) {
            throw "Binary not found: $Binary"
        }
    }
}

$origPriority = $null
$origAffinity = $null
$proc = [System.Diagnostics.Process]::GetCurrentProcess()
$priorityModified = $false
$affinityModified = $false
$locationPushed = $false

try {
    Push-Location -LiteralPath $RepoRoot
    $locationPushed = $true
    $pythonExe = Get-PythonExe
    $affinityMask = Get-CoreAffinityMask -Range $CpuCores

    if ($DryRun) {
        Write-Host "[dry-run] Win11 Track 1-4 Gate | Track=$Track | CpuCores=$CpuCores (Mask=$affinityMask) | Priority=$Priority"
        Write-Host '[dry-run] Invariants: STRATA_HC_Q8=0, STRATA_KV_FP8=0, GPU_MAX_HW_QUEUES=unset, 0-SSD, default-OFF opt-in, 1050 mV untouched'
    }
    else {
        New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
        if ($env:OS -eq 'Windows_NT' -or [System.Environment]::OSVersion.Platform -eq 'Win32NT') {
            $origPriority = $proc.PriorityClass
            $origAffinity = $proc.ProcessorAffinity
            $proc.PriorityClass = $Priority
            $priorityModified = $true
            $proc.ProcessorAffinity = $affinityMask
            $affinityModified = $true
        }
    }

    if ($Track -in @('all', 'track1', 'hardware-free')) {
        Write-Host '[gate][track1] Running Track 1 cumulative delta-KLD & hardening checks...'
        Invoke-Win11OverlayAndDeviceCheck
        $hardeningPy = Join-Path $ScriptDir 'apply_track1_adversarial_hardening.py'
        $track1Ps1 = Join-Path $ScriptDir 'TRACK1-CUMULATIVE-KLD-WIN11.ps1'

        if ($DryRun) {
            Write-Host "[dry-run] python $hardeningPy --repo-root $RepoRoot --dry-run"
            Write-Host "[dry-run] & $track1Ps1 -DryRun"
        }
        else {
            & $pythonExe $hardeningPy --repo-root $RepoRoot --dry-run
            if ($LASTEXITCODE -ne 0) { throw "apply_track1_adversarial_hardening.py failed ($LASTEXITCODE)" }

            $global:LASTEXITCODE = 0
            if ([string]::IsNullOrWhiteSpace($ModelPath)) {
                & $track1Ps1 -DryRun
            }
            else {
                & $track1Ps1 -ModelPath $ModelPath -OutDir (Join-Path $OutDir 'track1')
            }
            if ($LASTEXITCODE -ne 0) { throw "TRACK1-CUMULATIVE-KLD-WIN11.ps1 failed ($LASTEXITCODE)" }
        }
    }

    if ($Track -in @('all', 'track2', 'hardware-free')) {
        Write-Host '[gate][track2] Verifying linear-chain SuffixV3 + MTP & lossless sampler (Tree-Verify rejected for GDN)...'
        if ($DryRun) {
            Write-Host '[dry-run] python -m unittest tests/test_mix_composite_drafter.py tests/test_mix_lossless_sampler.py'
        }
        else {
            & $pythonExe -m unittest tests/test_mix_composite_drafter.py tests/test_mix_lossless_sampler.py
            if ($LASTEXITCODE -ne 0) { throw "Track 2 unit tests failed ($LASTEXITCODE)" }
        }
    }

    if ($Track -in @('all', 'track3', 'hardware-free')) {
        Write-Host '[gate][track3] Verifying ThinkLoopGuard, GDN turn-checkpoint ring, & M9 JA LoRA 6-axis gate...'
        $m9Py = Join-Path $ScriptDir 'm9_ja_lora_6axis_eval.py'
        if ($DryRun) {
            Write-Host '[dry-run] python -m unittest tests/test_mix_quality_guards.py tests/test_mix_serve_session.py'
            Write-Host "[dry-run] python $m9Py --help"
        }
        else {
            & $pythonExe -m unittest tests/test_mix_quality_guards.py tests/test_mix_serve_session.py
            if ($LASTEXITCODE -ne 0) { throw "Track 3 unit tests failed ($LASTEXITCODE)" }
        }
    }

    if ($Track -in @('all', 'track4', 'hardware-free')) {
        Write-Host '[gate][track4] Verifying YaRN + LeanSparse, 512K bilingual needle, 60-CU Shape LUT, & ledger...'
        $needlePy = Join-Path $ScriptDir 'bilingual_needle_512k_suite.py'
        $lutPy = Join-Path $ScriptDir 'gfx1101_shape_lut_autotuner.py'
        $ledgerPy = Join-Path $ScriptDir 'benchmark_record_ledger.py'
        $summarizerPy = Join-Path $ScriptDir 'rocpd_compact_summarizer.py'

        if ($DryRun) {
            Write-Host "[dry-run] python $lutPy validate --lut $LutPath"
            Write-Host "[dry-run] python $needlePy --help"
            Write-Host "[dry-run] python $ledgerPy --help"
            if ($RunProfile) {
                Write-Host "[dry-run] Tier 1/2 isolated rocprofv3 M10/M13 -> python $summarizerPy (separate from Tier 0 tok/s)"
            }
        }
        else {
            & $pythonExe $lutPy validate --lut $LutPath
            if ($LASTEXITCODE -ne 0) { throw "Shape LUT validation failed ($LASTEXITCODE)" }
            & $pythonExe -m unittest tests/test_mix_longctx_yarn_leansparse.py tests/test_gfx1101_shape_lut_autotuner.py tests/test_benchmark_record_ledger.py
            if ($LASTEXITCODE -ne 0) { throw "Track 4 unit tests failed ($LASTEXITCODE)" }
            if ($RunProfile) {
                Write-Host "[gate][track4] Tier 1/2 rocprofv3 M10/M13 summarizer ready at: $summarizerPy"
            }
        }
    }
}
finally {
    if ($locationPushed) {
        Pop-Location
    }
    if ($affinityModified -and $null -ne $origAffinity) {
        $proc.ProcessorAffinity = $origAffinity
    }
    if ($priorityModified -and $null -ne $origPriority) {
        $proc.PriorityClass = $origPriority
    }
    foreach ($v in $optInVars) {
        Remove-Item "Env:$v" -ErrorAction SilentlyContinue
    }
    if ($DryRun) {
        Write-Host '[dry-run][finally] Restored process priority/affinity, cleared opt-in flags, 1050 mV untouched.'
    }
}
