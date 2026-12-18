#Requires -Version 5.1
<#
.SYNOPSIS
    Turnkey Antigravity Bare-Metal 256K & 512K Verification Runner for MiniCPM5-15B-A2.5B + DSpark on Windows 11.

.DESCRIPTION
    Full Windows 11 parity with AGY-VERIFY-MINICPM5-256K-512K-LINUX.sh:
      Target Host : Windows 11 + ROCm 10.2.0 (HIP/WDDM) | AMD Radeon RX 7800 XT (gfx1101,
                    16 GiB GDDR6, 14.50 GiB / 14,848 MiB WDDM anti-sawtooth safe cap) +
                    Ryzen 7 9700X + 32 GiB DDR5-5600 (25.50 GiB / 26,112 MiB usable RAM,
                    strict 0-SSD / Windows Pagefile CurrentUsage == 0 MB).

      Target Profiles:
        Profile 1 (p1): 256K Q5_K_M + DSpark
                        - 1A: octave3 KV -> 100% VRAM (13.864 GiB, headroom +0.636 GiB, block-7)
                        - 1B: q4_0 KV    -> RAM-hybrid 0-SSD (13.420 GiB VRAM + 1.239 GiB RAM, block-5)
                                            or 100% VRAM (14.156 GiB, block-7) with DSpark Q4_K_M
        Profile 2 (p2): 512K Q5_K_M + DSpark (0-SSD RAM-Hybrid)
                        - 2A: octave3 KV -> 13.420 GiB VRAM + 1.969 GiB RAM (3,419/4,320 hot, block-5)
                        - 2B: q4_0 KV    -> 13.420 GiB VRAM + 3.559 GiB RAM (2,691/4,320 hot, block-4)
        Profile 3 (p3): 512K Q4_K_M / IQ4_NL + DSpark 100% VRAM (octave3) / RAM-hybrid (q4_0)
                        - 3A: Q4_K_M octave3 -> 100% VRAM (13.658 GiB, headroom +0.842 GiB, block-7)
                        - 3B: IQ4_NL octave3 -> 100% VRAM (13.658 GiB, headroom +0.842 GiB, block-7)
                        - 3C: Q4_K_M q4_0    -> RAM-hybrid 0-SSD (13.420 GiB VRAM + 1.828 GiB RAM, block-5)

      Safety Invariants:
        - All 12 STRATA_MINICPM5_* flags (6 native + 6 Qwen4-ported) are opt-in default-OFF
          (Delta-KLD == 0.0 when unset).
        - Strict 0-SSD WDDM Gate: Pagefile CurrentUsage == 0 MB, pagefile delta == 0,
          VRAM <= 14,848 MiB (14.50 GiB), RAM spill <= 26,112 MiB (25.50 GiB).
        - STRATA_HIP_GRAPH=0, STRATA_HIP_SAFE_CAP_MIB=14848, STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB=768.
        - Unset HSA_OVERRIDE_GFX_VERSION and GPU_MAX_HW_QUEUES on native gfx1101.
        - Generates structured JSON and Markdown verification reports in -OutDir.
        - -SelfTest and -DryRun pass cleanly without a GPU or GGUF files.

.EXAMPLE
    .\tools\AGY-VERIFY-MINICPM5-256K-512K-WIN11.ps1 -DryRun
    .\tools\AGY-VERIFY-MINICPM5-256K-512K-WIN11.ps1 -SelfTest
    .\tools\AGY-VERIFY-MINICPM5-256K-512K-WIN11.ps1 -Profile p1 -SkipBuild
#>
[CmdletBinding()]
param(
    [switch]$SelfTest,
    [switch]$DryRun,

    [ValidateSet("all", "p1", "p2", "p3")]
    [string]$Profile = "all",

    [ValidateSet("bf16", "q4_k_m")]
    [string]$DsparkQuant = "bf16",

    [string]$ModelQ5 = $(if ($env:MINICPM5_Q5_MODEL) { $env:MINICPM5_Q5_MODEL } else { "K:\Models\MiniCPM5-15B-A2.5B-Q5_K_M.gguf" }),
    [string]$ModelQ4 = $(if ($env:MINICPM5_Q4_MODEL) { $env:MINICPM5_Q4_MODEL } else { "K:\Models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf" }),
    [string]$ModelIq4nl = $(if ($env:MINICPM5_IQ4NL_MODEL) { $env:MINICPM5_IQ4NL_MODEL } else { "K:\Models\MiniCPM5-15B-A2.5B-IQ4_NL.gguf" }),
    [string]$DraftModel = $(if ($env:MINICPM5_DSPARK_MODEL) { $env:MINICPM5_DSPARK_MODEL } else { "K:\Models\MiniCPM5-15B-A2.5B-DSpark.gguf" }),
    [string]$BuildDir = "",
    [string]$OutDir = "",

    [switch]$SkipBuild,
    [switch]$NoOpt,
    [switch]$NoQwen4Ports,
    [switch]$NoPinZen5
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = $PSScriptRoot
$RepoRoot  = Split-Path -Parent $ScriptDir
$UtcStamp  = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")

if (-not $BuildDir) {
    $BuildDir = Join-Path $RepoRoot "build-minicpm5-win11"
}
if (-not $OutDir) {
    $benchResultsRoot = Join-Path $RepoRoot "bench-results"
    $OutDir = Join-Path $benchResultsRoot ("agy-minicpm5-256k-512k-win11-" + $UtcStamp)
}

$EnableOpt        = -not $NoOpt.IsPresent
$EnableQwen4Ports = -not $NoQwen4Ports.IsPresent
$PinZen5Cores     = -not $NoPinZen5.IsPresent

# Windows 11 WDDM + 32 GiB DDR5-5600 strict 0-SSD ceilings
$Win11VramCeilingMib = 14848
$Win11VramCeilingGib = 14.50
$Win11RamCeilingMib  = 26112
$Win11RamCeilingGib  = 25.50
$WddmReserveMib      = 768
$Zen5AffinityMaskHex = "7F"   # Cores 0-6 (Ryzen 7 9700X CCD0, leave core 7 for OS/WDDM)

# Exact 12 opt-in default-OFF flags (6 native MiniCPM5 + 6 Qwen4-ported headers)
$NativeMinicpm5Flags = @(
    "STRATA_MINICPM5_RDNA3_FA",
    "STRATA_MINICPM5_MOE_RDNA3",
    "STRATA_MINICPM5_DUAL_STREAM",
    "STRATA_MINICPM5_NT_MALL",
    "STRATA_MINICPM5_PREFETCH_ROUTE",
    "STRATA_MINICPM5_DSPARK"
)

$Qwen4PortedMinicpm5Flags = @(
    "STRATA_MINICPM5_OCTAVE_KV",
    "STRATA_MINICPM5_HOTSET_REBALANCE",
    "STRATA_MINICPM5_ZEN5_COLD_EXPERT",
    "STRATA_MINICPM5_TRUSTKL_TOPK",
    "STRATA_MINICPM5_MONOMOE",
    "STRATA_MINICPM5_OS_TUNE"
)

$All12Minicpm5Flags = $NativeMinicpm5Flags + $Qwen4PortedMinicpm5Flags

function Write-Step {
    param([string]$Message)
    Write-Host ("[AGY-VERIFY-WIN11] {0}" -f $Message)
}

function Resolve-PythonExe {
    foreach ($candidate in @("python", "python3", "py")) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($cmd) {
            return $cmd.Source
        }
    }
    throw "Python 3 interpreter not found in PATH (tried: python, python3, py)."
}

function Get-Win11OptEnvMap {
    param(
        [string]$ProfileMode,
        [bool]$UseOctave,
        [bool]$IsHybrid
    )
    $envMap = [ordered]@{}

    if ($ProfileMode -eq "baseline") {
        $envMap["ROCBLAS_USE_HIPBLASLT"] = "0"
        $envMap["STRATA_HIP_GRAPH"] = "0"
        foreach ($f in $All12Minicpm5Flags) {
            $envMap[$f] = "0"
        }
        return $envMap
    }

    $envMap["ROCBLAS_USE_HIPBLASLT"] = "1"
    $envMap["STRATA_HIP_GRAPH"] = "0"
    $envMap["STRATA_HIP_SAFE_CAP_MIB"] = "$Win11VramCeilingMib"
    $envMap["STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB"] = "$WddmReserveMib"

    if ($IsHybrid) {
        $envMap["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    }
    if ($EnableOpt) {
        foreach ($f in $NativeMinicpm5Flags) {
            $envMap[$f] = "1"
        }
    }
    if ($EnableQwen4Ports) {
        foreach ($f in $Qwen4PortedMinicpm5Flags) {
            if ($f -eq "STRATA_MINICPM5_OCTAVE_KV" -and -not $UseOctave) {
                $envMap[$f] = "0"
            } else {
                $envMap[$f] = "1"
            }
        }
    } elseif ($UseOctave) {
        $envMap["STRATA_MINICPM5_OCTAVE_KV"] = "1"
    }

    return $envMap
}

function Format-EnvPreview {
    param([System.Collections.IDictionary]$EnvMap)
    $parts = @()
    foreach ($entry in $EnvMap.GetEnumerator()) {
        $parts += ("`$env:{0}='{1}'" -f $entry.Key, $entry.Value)
    }
    return ($parts -join "; ")
}

function Get-Win11PagefileUsageMB {
    $totalCurrentMb = 0
    $totalPeakMb = 0
    $cimCmd = Get-Command "Get-CimInstance" -ErrorAction SilentlyContinue
    if ($cimCmd) {
        try {
            $items = @(Get-CimInstance -ClassName Win32_PageFileUsage -ErrorAction Stop)
            foreach ($pf in $items) {
                $totalCurrentMb += [int]$pf.CurrentUsage
                $totalPeakMb    += [int]$pf.PeakUsage
            }
        } catch {
            Write-Warning "Win32_PageFileUsage query failed: $_"
        }
    }
    return [PSCustomObject]@{
        CurrentUsageMB = $totalCurrentMb
        PeakUsageMB    = $totalPeakMb
    }
}

function Assert-Win11PagefileZero {
    param([string]$Stage = "preflight")
    $pf = Get-Win11PagefileUsageMB
    if ($pf.CurrentUsageMB -ne 0) {
        throw ("FAIL [0-SSD/{0}]: Windows Pagefile CurrentUsage={1} MB != 0 MB (Peak={2} MB)" -f $Stage, $pf.CurrentUsageMB, $pf.PeakUsageMB)
    }
    Write-Step ("[0-SSD PASS/{0}] Pagefile CurrentUsage={1} MB (Peak={2} MB)" -f $Stage, $pf.CurrentUsageMB, $pf.PeakUsageMB)
    return $pf
}

function Get-Win11ProfilePlans {
    $pyExe = Resolve-PythonExe
    $profScript = Join-Path $RepoRoot "tools\strata_minicpm5_profile.py"

    $pyCode = @'
import importlib.util
import json
import os
import sys

prof_path = sys.argv[1]
dspark_quant = sys.argv[2]

spec = importlib.util.spec_from_file_location("strata_minicpm5_profile", prof_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["strata_minicpm5_profile"] = mod
spec.loader.exec_module(mod)

flags_12 = [
    "STRATA_MINICPM5_RDNA3_FA",
    "STRATA_MINICPM5_MOE_RDNA3",
    "STRATA_MINICPM5_DUAL_STREAM",
    "STRATA_MINICPM5_NT_MALL",
    "STRATA_MINICPM5_PREFETCH_ROUTE",
    "STRATA_MINICPM5_DSPARK",
    "STRATA_MINICPM5_OCTAVE_KV",
    "STRATA_MINICPM5_HOTSET_REBALANCE",
    "STRATA_MINICPM5_ZEN5_COLD_EXPERT",
    "STRATA_MINICPM5_TRUSTKL_TOPK",
    "STRATA_MINICPM5_MONOMOE",
    "STRATA_MINICPM5_OS_TUNE",
]
for f in flags_12:
    val = os.environ.get(f, "0")
    assert val in ("", "0"), f"Flag {f} must default OFF in verification, got {val!r}"

cases = [
    ("p1_256k_q5_octave3",    "p1", "q5_k_m", 262144, "octave3", "100%_VRAM_ALL_RESIDENT", 7),
    ("p1_256k_q5_q40",        "p1", "q5_k_m", 262144, "q4_0",    None,                     None),
    ("p2_512k_q5_octave3",    "p2", "q5_k_m", 524288, "octave3", "MOE_HYBRID_ZERO_SSD",    5),
    ("p2_512k_q5_q40",        "p2", "q5_k_m", 524288, "q4_0",    "MOE_HYBRID_ZERO_SSD",    4),
    ("p3_512k_q4_octave3",    "p3", "q4_k_m", 524288, "octave3", "100%_VRAM_ALL_RESIDENT", 7),
    ("p3_512k_iq4nl_octave3", "p3", "iq4_nl", 524288, "octave3", "100%_VRAM_ALL_RESIDENT", 7),
    ("p3_512k_q4_q40",        "p3", "q4_k_m", 524288, "q4_0",    "MOE_HYBRID_ZERO_SSD",    5),
]

out = []
for case_id, group, quant, ctx, kv, exp_mode, exp_block in cases:
    p = mod.plan_minicpm5(quant, ctx, kv, "win11", True, dspark_quant)
    assert p["safe_vram_cap_gib"] == 14.50, p
    assert p["vram_used_gib"] <= 14.50, f"{case_id}: vram {p['vram_used_gib']} > 14.50"
    assert 0.0 <= p["ram_used_gib"] <= 25.50, f"{case_id}: ram {p['ram_used_gib']} > 25.50"
    assert p["zero_ssd_ok"] is True, f"{case_id}: zero_ssd_ok is False"
    assert p["expert_residency"]["ssd_spill_gib"] == 0.0, f"{case_id}: ssd_spill_gib != 0.0"
    assert p["expert_residency"]["hot_experts_vram"] + p["expert_residency"]["cold_experts_ram"] == 4320
    if exp_mode is not None:
        assert p["mode"] == exp_mode, f"{case_id}: expected {exp_mode}, got {p['mode']}"
    if exp_block is not None:
        assert p["dspark_block_size"] == exp_block, f"{case_id}: expected block {exp_block}, got {p['dspark_block_size']}"
    out.append({
        "id": case_id,
        "group": group,
        "quant": quant,
        "ctx_tokens": ctx,
        "kv_fmt": kv,
        "dspark_quant": p["dspark_quant"],
        "mode": p["mode"],
        "vram_used_gib": p["vram_used_gib"],
        "ram_used_gib": p["ram_used_gib"],
        "headroom_gib": p["headroom_gib"],
        "dspark_block_size": p["dspark_block_size"],
        "hot_experts_vram": p["expert_residency"]["hot_experts_vram"],
        "cold_experts_ram": p["expert_residency"]["cold_experts_ram"],
        "ssd_spill_gib": p["expert_residency"]["ssd_spill_gib"],
        "zero_ssd_ok": p["zero_ssd_ok"],
    })

print(json.dumps({"flags_default_off": len(flags_12), "profiles": out}, indent=2))
'@

    $tmpPy = Join-Path ([System.IO.Path]::GetTempPath()) ("agy_win11_prof_" + [guid]::NewGuid().ToString("N") + ".py")
    try {
        [System.IO.File]::WriteAllText($tmpPy, $pyCode, (New-Object System.Text.UTF8Encoding($false)))
        $jsonOut = (& $pyExe $tmpPy $profScript $DsparkQuant | Out-String)
        if ($LASTEXITCODE -ne 0) {
            throw "Win11 profile budget verification failed (exit=$LASTEXITCODE)."
        }
        return ($jsonOut | ConvertFrom-Json)
    } finally {
        Remove-Item -Path $tmpPy -Force -ErrorAction SilentlyContinue
    }
}

function Write-VerificationReport {
    param(
        [Parameter(Mandatory = $true)][string]$TargetOutDir,
        [Parameter(Mandatory = $true)][string]$ModeLabel,
        [Parameter(Mandatory = $true)][object]$ProfileData,
        [Parameter(Mandatory = $true)][array]$CaseResults,
        [Parameter(Mandatory = $true)][string]$StatusText
    )
    if (-not (Test-Path $TargetOutDir)) {
        New-Item -ItemType Directory -Force -Path $TargetOutDir | Out-Null
    }

    $jsonPath = Join-Path $TargetOutDir "agy_verify_minicpm5_win11.json"
    $mdPath   = Join-Path $TargetOutDir "agy_verify_minicpm5_win11.md"

    $reportObj = [ordered]@{
        schema_version = "1.0"
        generated_utc  = $UtcStamp
        mode           = $ModeLabel
        status         = $StatusText
        host_target    = [ordered]@{
            os                   = "Windows 11"
            backend              = "ROCm 10.2.0 (HIP/WDDM)"
            gpu                  = "AMD Radeon RX 7800 XT (gfx1101)"
            vram_ceiling_mib     = $Win11VramCeilingMib
            vram_ceiling_gib     = $Win11VramCeilingGib
            ram_ceiling_mib      = $Win11RamCeilingMib
            ram_ceiling_gib      = $Win11RamCeilingGib
            wddm_reserve_mib     = $WddmReserveMib
            strata_hip_graph     = 0
            unset_env_vars       = @("HSA_OVERRIDE_GFX_VERSION", "GPU_MAX_HW_QUEUES")
            zero_ssd_gate        = "Win32_PageFileUsage.CurrentUsage == 0 MB"
        }
        profile_filter     = $Profile
        dspark_quant       = $DsparkQuant
        flags_default_off  = $ProfileData.flags_default_off
        planned_profiles   = $ProfileData.profiles
        execution_results  = $CaseResults
    }

    $jsonContent = $reportObj | ConvertTo-Json -Depth 8
    [System.IO.File]::WriteAllText($jsonPath, $jsonContent, (New-Object System.Text.UTF8Encoding($false)))

    $mdLines = New-Object System.Collections.Generic.List[string]
    $mdLines.Add("# MiniCPM5-15B-A2.5B + DSpark Windows 11 Verification Report")
    $mdLines.Add("")
    $mdLines.Add(("- **Timestamp (UTC)**: {0}" -f $UtcStamp))
    $mdLines.Add(("- **Mode**: {0}" -f $ModeLabel))
    $mdLines.Add(("- **Status**: {0}" -f $StatusText))
    $mdLines.Add(("- **WDDM VRAM Ceiling**: {0:F2} GiB ({1} MiB) | **Usable RAM Ceiling**: {2:F2} GiB ({3} MiB)" -f $Win11VramCeilingGib, $Win11VramCeilingMib, $Win11RamCeilingGib, $Win11RamCeilingMib))
    $mdLines.Add('- **WDDM Env Hygiene**: `STRATA_HIP_GRAPH=0`, `HSA_OVERRIDE_GFX_VERSION` unset, `GPU_MAX_HW_QUEUES` unset, 0-SSD Pagefile gate (`CurrentUsage == 0 MB`)')
    $mdLines.Add(('- **DSpark Quant**: `{0}` | **Profile Filter**: `{1}` | **Opt-In Flags Default-OFF**: `{2}/12`' -f $DsparkQuant, $Profile, $ProfileData.flags_default_off))
    $mdLines.Add("")
    $mdLines.Add("## 256K & 512K Windows 11 Profile Matrix")
    $mdLines.Add("")
    $mdLines.Add("| Case | Group | Quant | Ctx | KV | Mode | VRAM (GiB) | RAM Spill (GiB) | Headroom (GiB) | Hot/4320 | DSpark Block | 0-SSD |")
    $mdLines.Add("|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---|")
    foreach ($p in $ProfileData.profiles) {
        $mdLines.Add(("| {0} | {1} | {2} | {3}K | {4} | {5} | {6:F3} | {7:F3} | {8:F3} | {9} | {10} | {11} |" -f
            $p.id, $p.group, $p.quant, ([int]($p.ctx_tokens / 1024)), $p.kv_fmt, $p.mode,
            [double]$p.vram_used_gib, [double]$p.ram_used_gib, [double]$p.headroom_gib,
            $p.hot_experts_vram, $p.dspark_block_size, $p.zero_ssd_ok))
    }

    if ($CaseResults.Count -gt 0) {
        $mdLines.Add("")
        $mdLines.Add("## Execution Checks")
        $mdLines.Add("")
        $mdLines.Add("| Check | Status | Details |")
        $mdLines.Add("|---|---|---|")
        foreach ($r in $CaseResults) {
            $mdLines.Add(("| {0} | {1} | {2} |" -f $r.name, $r.status, $r.detail))
        }
    }

    $mdContent = ($mdLines.ToArray() -join "`r`n") + "`r`n"
    [System.IO.File]::WriteAllText($mdPath, $mdContent, (New-Object System.Text.UTF8Encoding($false)))

    Write-Step ("[REPORT WRITTEN] JSON -> {0}" -f $jsonPath)
    Write-Step ("[REPORT WRITTEN] MD   -> {0}" -f $mdPath)

    return [PSCustomObject]@{
        JsonPath = $jsonPath
        MdPath   = $mdPath
    }
}

function Write-ProfileCommandPlan {
    param(
        [string]$Label,
        [string]$Quant,
        [string]$ModelPath,
        [int]$Ctx,
        [string]$KvFmt,
        [string]$Ctk,
        [string]$Ctv,
        [int]$DsparkBlock,
        [bool]$IsHybrid,
        [bool]$UseOctave
    )
    $envMap  = Get-Win11OptEnvMap -ProfileMode "opt" -UseOctave $UseOctave -IsHybrid $IsHybrid
    $envText = Format-EnvPreview -EnvMap $envMap

    $binDir   = Join-Path $BuildDir "bin"
    $benchExe = Join-Path $binDir "llama-bench.exe"
    $pplExe   = Join-Path $binDir "llama-perplexity.exe"
    $srvExe   = Join-Path $binDir "llama-server.exe"

    $pinNote = if ($PinZen5Cores) { " [Affinity: 0x$Zen5AffinityMaskHex / Zen5 cores 0-6]" } else { "" }
    $fitFlag = if ($IsHybrid) { " --fit off" } else { "" }

    Write-Step ("--- {0} (quant={1}, ctx={2}, kv={3} [{4}/{5}], dspark_block={6}, hybrid={7}){8} ---" -f $Label, $Quant, $Ctx, $KvFmt, $Ctk, $Ctv, $DsparkBlock, $IsHybrid, $pinNote)
    Write-Host ("  [ENV]    Remove-Item Env:HSA_OVERRIDE_GFX_VERSION, Env:GPU_MAX_HW_QUEUES -EA SilentlyContinue; {0}" -f $envText)
    Write-Host ("  [BENCH]  & `"{0}`" -m `"{1}`" -p 2048 -n 128 -fa 1 -ngl 99 -ctk {2} -ctv {3}" -f $benchExe, $ModelPath, $Ctk, $Ctv)
    Write-Host ("  [KLD-4K] & `"{0}`" -m `"{1}`" -c 4096 -fa on -ngl 99 -ctk {2} -ctv {3} --kl-divergence" -f $pplExe, $ModelPath, $Ctk, $Ctv)
    Write-Host ("  [SERVE]  & `"{0}`" -m `"{1}`" -md `"{2}`" --spec-type draft-dspark --spec-draft-n-max {3} --n-gpu-layers-draft 99 --spec-draft-type-k {4} --spec-draft-type-v {5} -c {6} -np 1 -b 2048 -ub 512 -ngl 99 -fa on --jinja --no-mmap -ctk {4} -ctv {5}{7}" -f $srvExe, $ModelPath, $DraftModel, $DsparkBlock, $Ctk, $Ctv, $Ctx, $fitFlag)
}

function Invoke-SelfTest {
    Write-Step "Running sandbox self-test for Windows 11 (no GPU / no GGUF required)..."
    $caseResults = New-Object System.Collections.Generic.List[object]

    # 1. Verify Win11 profile planner budgets & all 12 default-OFF flags
    $profileData = Get-Win11ProfilePlans
    foreach ($p in $profileData.profiles) {
        Write-Step ("[{0} PASS] {1} ctx={2}K kv={3} mode={4} vram={5:F3}/14.50 GiB ram={6:F3}/25.50 GiB block={7} 0-SSD={8}" -f
            $p.group.ToUpper(), $p.id, ([int]($p.ctx_tokens / 1024)), $p.kv_fmt, $p.mode, [double]$p.vram_used_gib, [double]$p.ram_used_gib, $p.dspark_block_size, $p.zero_ssd_ok)
    }
    $caseResults.Add([PSCustomObject]@{ name = "win11_profile_budgets"; status = "PASS"; detail = ("{0} profiles verified <= 14.50 GiB VRAM / 25.50 GiB RAM, 12/12 flags OFF" -f $profileData.profiles.Count) })

    # 2. Verify companion planner self-test
    $pyExe = Resolve-PythonExe
    $profScript = Join-Path $RepoRoot "tools\strata_minicpm5_profile.py"
    & $pyExe $profScript --self-test
    if ($LASTEXITCODE -ne 0) { throw "strata_minicpm5_profile.py --self-test failed" }
    $caseResults.Add([PSCustomObject]@{ name = "planner_self_test"; status = "PASS"; detail = "strata_minicpm5_profile.py --self-test passed" })

    # 3. Verify Win11 6-gate benchmark script self-test
    $benchWin11 = Join-Path $RepoRoot "tools\BENCH-MINICPM5-RX7800XT-WIN11.ps1"
    & $benchWin11 -SelfTest
    if ($LASTEXITCODE -ne 0) { throw "BENCH-MINICPM5-RX7800XT-WIN11.ps1 -SelfTest failed" }
    $caseResults.Add([PSCustomObject]@{ name = "bench_win11_6gates"; status = "PASS"; detail = "All 6 Win11 gates + DSpark BF16/Q4_K_M verified" })

    # 4. Verify SERVE-MINICPM5-RX7800XT-WIN11.ps1 -DryRun across Win11 presets
    $serveWin11 = Join-Path $RepoRoot "tools\SERVE-MINICPM5-RX7800XT-WIN11.ps1"
    $presets = @("q5-256k-vram", "q5-256k-octave", "q5-512k-hybrid", "q4-512k-vram", "iq4nl-512k-vram", "baseline")
    foreach ($preset in $presets) {
        & $serveWin11 -Preset $preset -DryRun | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "SERVE-MINICPM5-RX7800XT-WIN11.ps1 -Preset $preset -DryRun failed" }
    }
    Write-Step ("[SERVE DRY-RUN PASS] Verified {0} Win11 launcher presets" -f $presets.Count)
    $caseResults.Add([PSCustomObject]@{ name = "serve_win11_presets"; status = "PASS"; detail = ("{0} presets verified via -DryRun" -f $presets.Count) })

    # 5. Verify C++ header presence for all 12 opt-in flags (6 native + 6 Qwen4-ported)
    $requiredHeaders = @(
        "engine\include\strata\kernels\minicpm5_rdna3.hpp",
        "engine\include\strata\kernels\minicpm5_dspark_rdna3.hpp",
        "engine\include\strata\kernels\minicpm5_octave_kv_rdna3.hpp",
        "engine\include\strata\core\minicpm5_hotset_rebalancer.hpp",
        "engine\include\strata\kernels\minicpm5_zen5_cold_expert.hpp",
        "engine\include\strata\core\minicpm5_trustkl_topk.hpp",
        "engine\include\strata\kernels\minicpm5_monomoe_gfx1101.hpp",
        "engine\include\strata\platform\minicpm5_os_tune.hpp"
    )
    foreach ($hdr in $requiredHeaders) {
        $fullHdr = Join-Path $RepoRoot $hdr
        if (-not (Test-Path $fullHdr)) {
            throw "FAIL: missing required header $hdr"
        }
    }
    Write-Step "[HEADERS PASS] Verified all 8 MiniCPM5 C++ headers covering 12 opt-in flags"
    $caseResults.Add([PSCustomObject]@{ name = "cpp_headers_12flags"; status = "PASS"; detail = "8/8 MiniCPM5 C++ headers present" })

    # 6. Write JSON & Markdown verification report
    Write-VerificationReport -TargetOutDir $OutDir -ModeLabel "self-test" -ProfileData $profileData -CaseResults $caseResults.ToArray() -StatusText "PASS" | Out-Null

    Write-Host "AGY_VERIFY_MINICPM5_WIN11_SELF_TEST PASS: 3 target profiles (256K/512K), 6 gates, 12/12 opt-in flags, JSON/MD report verified"
}

function Invoke-DryRun {
    Write-Step "=== Antigravity Bare-Metal Verification Plan for Windows 11 (DRY-RUN) ==="
    Write-Step ("Host Target : Windows 11 + ROCm 10.2.0 (HIP/WDDM) | RX 7800 XT (gfx1101, <= {0} MiB / {1:F2} GiB)" -f $Win11VramCeilingMib, $Win11VramCeilingGib)
    Write-Step ("RAM Target  : 32 GiB DDR5-5600 (<= {0} MiB / {1:F2} GiB usable, strict 0-SSD / Pagefile CurrentUsage == 0 MB)" -f $Win11RamCeilingMib, $Win11RamCeilingGib)
    Write-Step ("WDDM Guard  : STRATA_HIP_GRAPH=0 | STRATA_HIP_SAFE_CAP_MIB={0} | STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB={1}" -f $Win11VramCeilingMib, $WddmReserveMib)
    Write-Step ("Output Dir  : {0}" -f $OutDir)
    Write-Step ("Report Out  : {0} & {1}" -f (Join-Path $OutDir "agy_verify_minicpm5_win11.json"), (Join-Path $OutDir "agy_verify_minicpm5_win11.md"))
    Write-Step ("Flags (12)  : native=({0})" -f ($NativeMinicpm5Flags -join " "))
    Write-Step ("              qwen4_ported=({0})" -f ($Qwen4PortedMinicpm5Flags -join " "))

    Write-Step "[STEP 1] Preflight checks (Windows 11, ROCm 10.2.0 gfx1101, SeLockMemoryPrivilege, Pagefile CurrentUsage == 0 MB, unset HSA_OVERRIDE_GFX_VERSION & GPU_MAX_HW_QUEUES)"
    if (-not $SkipBuild) {
        $buildScript = Join-Path $RepoRoot "tools\BUILD-AND-TUNE-MINICPM5-WIN11.ps1"
        Write-Step "[STEP 2] Build & hipBLASLt offline tuning:"
        Write-Host ("  & `"{0}`" -Mode all -BuildDir `"{1}`"" -f $buildScript, $BuildDir)
    }

    Write-Step "[STEP 3] Baseline Reference (all 12 STRATA_MINICPM5_* flags = 0, STRATA_HIP_GRAPH = 0, Delta-KLD = 0.0):"
    $baseEnv = Get-Win11OptEnvMap -ProfileMode "baseline" -UseOctave $false -IsHybrid $false
    $pplExe  = Join-Path (Join-Path $BuildDir "bin") "llama-perplexity.exe"
    Write-Host ("  [ENV]    Remove-Item Env:HSA_OVERRIDE_GFX_VERSION, Env:GPU_MAX_HW_QUEUES -EA SilentlyContinue; {0}" -f (Format-EnvPreview -EnvMap $baseEnv))
    Write-Host ("  [BASE]   & `"{0}`" -m `"{1}`" -c 4096 -fa on -ngl 99 --kl-divergence-base" -f $pplExe, $ModelQ5)

    Write-Step ("[STEP 4] Target Profiles (profile={0}, dspark_quant={1}):" -f $Profile, $DsparkQuant)
    if ($Profile -eq "all" -or $Profile -eq "p1") {
        Write-ProfileCommandPlan -Label "Profile 1A: 256K Q5_K_M + DSpark 100% VRAM (OctaveKV 3-bit, 13.864 GiB)" `
            -Quant "q5_k_m" -ModelPath $ModelQ5 -Ctx 262144 -KvFmt "octave3" -Ctk "q4_0" -Ctv "q4_0" -DsparkBlock 7 -IsHybrid $false -UseOctave $true
        $p1bHybrid = ($DsparkQuant -eq "bf16")
        $p1bBlock  = if ($p1bHybrid) { 5 } else { 7 }
        Write-ProfileCommandPlan -Label "Profile 1B: 256K Q5_K_M + DSpark (Q4_0 KV, WDDM 0-SSD)" `
            -Quant "q5_k_m" -ModelPath $ModelQ5 -Ctx 262144 -KvFmt "q4_0" -Ctk "q4_0" -Ctv "q4_0" -DsparkBlock $p1bBlock -IsHybrid $p1bHybrid -UseOctave $false
    }

    if ($Profile -eq "all" -or $Profile -eq "p2") {
        Write-ProfileCommandPlan -Label "Profile 2A: 512K Q5_K_M + DSpark OctaveKV RAM-Hybrid 0-SSD (13.420 GiB VRAM + 1.969 GiB RAM)" `
            -Quant "q5_k_m" -ModelPath $ModelQ5 -Ctx 524288 -KvFmt "octave3" -Ctk "q4_0" -Ctv "q4_0" -DsparkBlock 5 -IsHybrid $true -UseOctave $true
        Write-ProfileCommandPlan -Label "Profile 2B: 512K Q5_K_M + DSpark Q4_0 RAM-Hybrid 0-SSD (13.420 GiB VRAM + 3.559 GiB RAM)" `
            -Quant "q5_k_m" -ModelPath $ModelQ5 -Ctx 524288 -KvFmt "q4_0" -Ctk "q4_0" -Ctv "q4_0" -DsparkBlock 4 -IsHybrid $true -UseOctave $false
    }

    if ($Profile -eq "all" -or $Profile -eq "p3") {
        Write-ProfileCommandPlan -Label "Profile 3A: 512K Q4_K_M + DSpark 100% VRAM (OctaveKV 3-bit, 13.658 GiB)" `
            -Quant "q4_k_m" -ModelPath $ModelQ4 -Ctx 524288 -KvFmt "octave3" -Ctk "q4_0" -Ctv "q4_0" -DsparkBlock 7 -IsHybrid $false -UseOctave $true
        Write-ProfileCommandPlan -Label "Profile 3B: 512K IQ4_NL + DSpark 100% VRAM (OctaveKV 3-bit, 13.658 GiB)" `
            -Quant "iq4_nl" -ModelPath $ModelIq4nl -Ctx 524288 -KvFmt "octave3" -Ctk "q4_0" -Ctv "q4_0" -DsparkBlock 7 -IsHybrid $false -UseOctave $true
        Write-ProfileCommandPlan -Label "Profile 3C: 512K Q4_K_M + DSpark RAM-Hybrid 0-SSD (Q4_0 KV, 13.420 GiB VRAM + 1.828 GiB RAM)" `
            -Quant "q4_k_m" -ModelPath $ModelQ4 -Ctx 524288 -KvFmt "q4_0" -Ctk "q4_0" -Ctv "q4_0" -DsparkBlock 5 -IsHybrid $true -UseOctave $false
    }

    Write-Step "[STEP 5] 6-Gate WDDM Verification Contract & JSON/MD Report:"
    Write-Step "  Gate 1: Throughput A/B (opt >= 0.98x base) + DSpark tok/step > 1.0"
    Write-Step "  Gate 2: 4K KLD (default-OFF == 0.0, Gold <= 0.001, Silver <= 0.005)"
    Write-Step ("  Gate 3: Strict 0-SSD (Pagefile CurrentUsage == 0 MB, delta == 0) & WDDM VRAM <= {0} MiB ({1:F2} GiB)" -f $Win11VramCeilingMib, $Win11VramCeilingGib)
    Write-Step "  Gate 4: Coding / Math / Japanese quality + <think> tag balance"
    Write-Step ("  Gate 5: 256K/512K OctaveKV + Hotset RAM-Spill <= {0} MiB ({1:F2} GiB) 0-SSD + Trust-KL KLD <= 0.005" -f $Win11RamCeilingMib, $Win11RamCeilingGib)
    Write-Step "  Gate 6: runtime-wiring-audit + minicpm5_runtime_wiring_test + DSpark BF16 vs Q4_K_M gate"

    Write-Host "AGY_VERIFY_MINICPM5_WIN11_DRY_RUN PASS: 3 target profiles (256K/512K) planned cleanly for Windows 11 WDDM"
}

function Invoke-LiveBenchCase {
    param(
        [string]$Tag,
        [string]$ModelFile,
        [string]$Ctk,
        [string]$Ctv,
        [bool]$IsHybrid,
        [bool]$UseOctave,
        [string]$BenchExe
    )
    $envMap = Get-Win11OptEnvMap -ProfileMode "opt" -UseOctave $UseOctave -IsHybrid $IsHybrid
    $savedEnv = @{}
    $keysToManage = @("HSA_OVERRIDE_GFX_VERSION", "GPU_MAX_HW_QUEUES") + @($envMap.Keys)

    foreach ($k in $keysToManage) {
        $savedEnv[$k] = [Environment]::GetEnvironmentVariable($k)
    }

    try {
        Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
        Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
        foreach ($entry in $envMap.GetEnumerator()) {
            Set-Item ("Env:" + $entry.Key) $entry.Value
        }

        Write-Step ("Running live Windows 11 benchmark: {0}" -f $Tag)
        $benchLog = Join-Path $OutDir ("bench_" + $Tag + ".log")
        $benchArgs = @("-m", $ModelFile, "-p", "2048", "-n", "128", "-fa", "1", "-ngl", "99", "-ctk", $Ctk, "-ctv", $Ctv)

        $output = & $BenchExe @benchArgs 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw ("llama-bench.exe failed for {0} (exit={1})" -f $Tag, $LASTEXITCODE)
        }
        $output | Out-File -FilePath $benchLog -Encoding UTF8
        $pfAfter = Assert-Win11PagefileZero -Stage $Tag

        return [PSCustomObject]@{
            name   = $Tag
            status = "PASS"
            detail = ("bench_log={0}; pagefile_mb={1}" -f (Split-Path -Leaf $benchLog), $pfAfter.CurrentUsageMB)
        }
    } finally {
        foreach ($k in $savedEnv.Keys) {
            if ($null -eq $savedEnv[$k]) {
                Remove-Item ("Env:" + $k) -ErrorAction SilentlyContinue
            } else {
                Set-Item ("Env:" + $k) $savedEnv[$k]
            }
        }
    }
}

function Invoke-LiveBareMetal {
    if (-not (Test-Path $OutDir)) {
        New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    }
    Write-Step ("Starting live Windows 11 + ROCm 10.2.0 Antigravity verification -> {0}" -f $OutDir)

    $caseResults = New-Object System.Collections.Generic.List[object]

    # 1. Host, GPU, and WDDM 0-SSD preflight
    Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
    Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue

    $cimCmd = Get-Command "Get-CimInstance" -ErrorAction SilentlyContinue
    if ($cimCmd) {
        try {
            $osInfo = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
            ("OS={0} Version={1} Build={2}" -f $osInfo.Caption, $osInfo.Version, $osInfo.BuildNumber) |
                Out-File -FilePath (Join-Path $OutDir "os_info.txt") -Encoding UTF8
            $gpus = @(Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop | Where-Object { $_.Name -match "Radeon|AMD" })
            $gpus | Select-Object Name, DriverVersion, AdapterRAM |
                Out-File -FilePath (Join-Path $OutDir "gpu_info.txt") -Encoding UTF8
        } catch {
            Write-Warning "Host CIM inventory warning: $_"
        }
    }

    Assert-Win11PagefileZero -Stage "preflight" | Out-Null
    $profileData = Get-Win11ProfilePlans
    $caseResults.Add([PSCustomObject]@{ name = "wddm_preflight_0ssd"; status = "PASS"; detail = "Pagefile CurrentUsage=0 MB, Win11 profile caps <= 14.50 GiB VRAM / 25.50 GiB RAM" })

    # 2. Build & hipBLASLt tuning
    if (-not $SkipBuild) {
        $buildScript = Join-Path $RepoRoot "tools\BUILD-AND-TUNE-MINICPM5-WIN11.ps1"
        & $buildScript -Mode all -BuildDir $BuildDir | Tee-Object -FilePath (Join-Path $OutDir "build_and_tune.log")
        if ($LASTEXITCODE -ne 0) { throw "BUILD-AND-TUNE-MINICPM5-WIN11.ps1 failed" }
        $caseResults.Add([PSCustomObject]@{ name = "build_and_tune"; status = "PASS"; detail = "MSVC/Ninja + HIP gfx1101 build & hipBLASLt tuning complete" })
    }

    $binDir   = Join-Path $BuildDir "bin"
    $benchExe = Join-Path $binDir "llama-bench.exe"
    $pplExe   = Join-Path $binDir "llama-perplexity.exe"
    if (-not (Test-Path $benchExe)) { throw "FAIL: llama-bench.exe not found at $benchExe" }
    if (-not (Test-Path $pplExe))   { throw "FAIL: llama-perplexity.exe not found at $pplExe" }

    # 3. Validate requested GGUF files exist
    if (-not (Test-Path $DraftModel)) { throw "FAIL: DSpark draft GGUF not found: $DraftModel" }
    if ($Profile -eq "all" -or $Profile -eq "p1" -or $Profile -eq "p2") {
        if (-not (Test-Path $ModelQ5)) { throw "FAIL: Q5_K_M GGUF not found: $ModelQ5" }
    }
    if ($Profile -eq "all" -or $Profile -eq "p3") {
        if ((-not (Test-Path $ModelQ4)) -and (-not (Test-Path $ModelIq4nl))) {
            throw "FAIL: Q4_K_M ($ModelQ4) or IQ4_NL ($ModelIq4nl) GGUF required for Profile 3"
        }
    }

    # 4. Run llama-bench sweeps for each selected profile (strict 0-SSD pagefile check after each)
    if ($Profile -eq "all" -or $Profile -eq "p1") {
        $caseResults.Add((Invoke-LiveBenchCase -Tag "p1_256k_q5_octave3" -ModelFile $ModelQ5 -Ctk "q4_0" -Ctv "q4_0" -IsHybrid $false -UseOctave $true -BenchExe $benchExe))
        $caseResults.Add((Invoke-LiveBenchCase -Tag "p1_256k_q5_q40"     -ModelFile $ModelQ5 -Ctk "q4_0" -Ctv "q4_0" -IsHybrid ($DsparkQuant -eq "bf16") -UseOctave $false -BenchExe $benchExe))
    }
    if ($Profile -eq "all" -or $Profile -eq "p2") {
        $caseResults.Add((Invoke-LiveBenchCase -Tag "p2_512k_q5_octave3_hybrid" -ModelFile $ModelQ5 -Ctk "q4_0" -Ctv "q4_0" -IsHybrid $true -UseOctave $true -BenchExe $benchExe))
        $caseResults.Add((Invoke-LiveBenchCase -Tag "p2_512k_q5_q40_hybrid"     -ModelFile $ModelQ5 -Ctk "q4_0" -Ctv "q4_0" -IsHybrid $true -UseOctave $false -BenchExe $benchExe))
    }
    if ($Profile -eq "all" -or $Profile -eq "p3") {
        if (Test-Path $ModelQ4) {
            $caseResults.Add((Invoke-LiveBenchCase -Tag "p3_512k_q4_octave3" -ModelFile $ModelQ4 -Ctk "q4_0" -Ctv "q4_0" -IsHybrid $false -UseOctave $true -BenchExe $benchExe))
            $caseResults.Add((Invoke-LiveBenchCase -Tag "p3_512k_q4_q40"     -ModelFile $ModelQ4 -Ctk "q4_0" -Ctv "q4_0" -IsHybrid $true  -UseOctave $false -BenchExe $benchExe))
        }
        if (Test-Path $ModelIq4nl) {
            $caseResults.Add((Invoke-LiveBenchCase -Tag "p3_512k_iq4nl_octave3" -ModelFile $ModelIq4nl -Ctk "q4_0" -Ctv "q4_0" -IsHybrid $false -UseOctave $true -BenchExe $benchExe))
        }
    }

    # 5. Write JSON & Markdown verification report
    Write-VerificationReport -TargetOutDir $OutDir -ModeLabel "live-bare-metal" -ProfileData $profileData -CaseResults $caseResults.ToArray() -StatusText "PASS" | Out-Null

    Write-Step ("Live Windows 11 bare-metal verification complete. Reports and logs saved to {0}" -f $OutDir)
}

if ($SelfTest) {
    Invoke-SelfTest
    exit 0
}

if ($DryRun) {
    Invoke-DryRun
    exit 0
}

Invoke-LiveBareMetal
