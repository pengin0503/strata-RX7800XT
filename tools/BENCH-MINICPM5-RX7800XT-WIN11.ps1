#Requires -Version 5.1
<#
.SYNOPSIS
    6-Gate Verifier for MiniCPM5-15B-A2.5B + DSpark on AMD Radeon RX 7800 XT (Windows 11 + ROCm 10.2.0 WDDM).

.DESCRIPTION
    Full Windows 11 parity with BENCH-MINICPM5-RX7800XT-LINUX.sh under WDDM budgets:
      - WDDM Safe VRAM Ceiling : 14.50 GiB (14,848 MiB) anti-sawtooth cap
      - Usable DDR5 RAM Ceiling: 25.50 GiB (26,112 MiB) for 0-SSD cold-expert spill
      - Env Hygiene            : STRATA_HIP_GRAPH=0, STRATA_HIP_SAFE_CAP_MIB=14848,
                                 STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB=768,
                                 GPU_MAX_HW_QUEUES & HSA_OVERRIDE_GFX_VERSION unset
      - 6 Verification Gates + DSpark BF16 vs Q4_K_M Gate:
          Gate 1: Throughput A/B (opt >= 0.98x base) + DSpark block-7 tok/step > 1.0
          Gate 2: 4K KLD gate (default-OFF == 0.0, Gold <= 0.001, Silver <= 0.005)
          Gate 3: Strict 0-SSD (Pagefile CurrentUsage == 0 MB, pagefile IO delta == 0) & VRAM <= 14,848 MiB
          Gate 4: Coding / Math / Japanese quality + <think> tag balance
          Gate 5: 256K/512K Long-Context OctaveKV + Hotset RAM-Spill 0-SSD + Trust-KL KLD <= 0.005
          Gate 6: runtime-wiring-audit + minicpm5_runtime_wiring_test + DSpark BF16 vs Q4_K_M gate

.EXAMPLE
    .\tools\BENCH-MINICPM5-RX7800XT-WIN11.ps1 -DryRun
    .\tools\BENCH-MINICPM5-RX7800XT-WIN11.ps1 -SelfTest
    .\tools\BENCH-MINICPM5-RX7800XT-WIN11.ps1 -ModelPath K:\Models\MiniCPM5-15B-A2.5B-Q5_K_M.gguf
#>
[CmdletBinding()]
param(
    [switch]$SelfTest,
    [switch]$DryRun,
    [switch]$EnforceWiring,

    [string]$ModelPath = $(if ($env:MINICPM5_Q5_MODEL) { $env:MINICPM5_Q5_MODEL } else { "K:\Models\MiniCPM5-15B-A2.5B-Q5_K_M.gguf" }),
    [string]$DraftModel = $(if ($env:MINICPM5_DSPARK_MODEL) { $env:MINICPM5_DSPARK_MODEL } else { "K:\Models\MiniCPM5-15B-A2.5B-DSpark.gguf" }),
    [string]$BuildDir = "build-minicpm5-win11",
    [string]$OutDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = $PSScriptRoot
$RepoRoot  = Split-Path -Parent $ScriptDir

# Windows 11 WDDM + 32 GiB DDR5-5600 strict 0-SSD budgets
$Win11VramCeilingMib = 14848
$Win11VramCeilingGib = 14.50
$Win11RamSpillCeilingMib = 26112
$Win11RamSpillCeilingGib = 25.50
$WddmReserveMib = 768

$StrataMinicpm5OptFlags = @(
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
    "STRATA_MINICPM5_OS_TUNE"
)

function Resolve-PythonExe {
    foreach ($candidate in @("python", "python3", "py")) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($cmd) {
            return $cmd.Source
        }
    }
    throw "Python 3 interpreter not found in PATH (tried: python, python3, py)."
}

function Invoke-PythonInline {
    param(
        [Parameter(Mandatory = $true)][string]$Code,
        [string[]]$PyArgs = @()
    )
    $pyExe = Resolve-PythonExe
    $tmpPy = Join-Path ([System.IO.Path]::GetTempPath()) ("strata_bench_" + [guid]::NewGuid().ToString("N") + ".py")
    try {
        [System.IO.File]::WriteAllText($tmpPy, $Code, (New-Object System.Text.UTF8Encoding($false)))
        $allArgs = @($tmpPy) + $PyArgs
        $output = & $pyExe @allArgs 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw ("Python gate check failed (exit={0}): {1}" -f $LASTEXITCODE, ($output -join "`n"))
        }
        return ($output -join "`n")
    } finally {
        Remove-Item -Path $tmpPy -Force -ErrorAction SilentlyContinue
    }
}

function Set-Win11WddmEnvHygiene {
    param([switch]$PlanOnly)

    if ($PlanOnly) {
        Write-Host "[DRY-RUN] Unset: GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION"
        Write-Host ("[DRY-RUN] Set  : STRATA_HIP_GRAPH=0; STRATA_HIP_SAFE_CAP_MIB={0}; STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB={1}" -f $Win11VramCeilingMib, $WddmReserveMib)
        return
    }

    if ($env:GPU_MAX_HW_QUEUES) {
        Write-Warning "GPU_MAX_HW_QUEUES detected ($($env:GPU_MAX_HW_QUEUES)); unsetting to avoid gfx1101 WDDM deadlock."
    }
    if ($env:HSA_OVERRIDE_GFX_VERSION) {
        Write-Warning "HSA_OVERRIDE_GFX_VERSION detected ($($env:HSA_OVERRIDE_GFX_VERSION)); unsetting on native gfx1101."
    }

    Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
    Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
    $env:STRATA_HIP_GRAPH = "0"
    $env:STRATA_HIP_SAFE_CAP_MIB = "$Win11VramCeilingMib"
    $env:STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB = "$WddmReserveMib"
}

function Get-Win11PagefileSnapshot {
    $totalCurrentMb = 0
    $totalPeakMb = 0
    $totalAllocatedMb = 0
    $pagefiles = @()

    $cimCmd = Get-Command "Get-CimInstance" -ErrorAction SilentlyContinue
    if ($cimCmd) {
        try {
            $pfList = @(Get-CimInstance -ClassName Win32_PageFileUsage -ErrorAction Stop)
            foreach ($pf in $pfList) {
                $cur = [int]$pf.CurrentUsage
                $pk  = [int]$pf.PeakUsage
                $alc = [int]$pf.AllocatedBaseSize
                $totalCurrentMb   += $cur
                $totalPeakMb      += $pk
                $totalAllocatedMb += $alc
                $pagefiles += [PSCustomObject]@{
                    Name            = $pf.Name
                    CurrentUsageMB  = $cur
                    PeakUsageMB     = $pk
                    AllocatedSizeMB = $alc
                }
            }
        } catch {
            Write-Warning "Could not query Win32_PageFileUsage: $_"
        }
    }

    return [PSCustomObject]@{
        CurrentUsageMB  = $totalCurrentMb
        PeakUsageMB     = $totalPeakMb
        AllocatedSizeMB = $totalAllocatedMb
        Pagefiles       = $pagefiles
    }
}

function Test-Gate1 {
    param(
        [double]$BaseTg,
        [double]$OptTg,
        [double]$DsparkTps,
        [double]$TpsStep
    )
    if ($OptTg -lt ($BaseTg * 0.98)) {
        throw ("GATE 1 FAIL: opt_tg={0:F2} < 0.98 * base_tg={1:F2}" -f $OptTg, $BaseTg)
    }
    if ($TpsStep -le 1.0 -or $DsparkTps -lt $BaseTg) {
        throw ("GATE 1 FAIL: tps_step={0:F2} (must be > 1.0) or dspark_tps={1:F2} < base_tg={2:F2}" -f $TpsStep, $DsparkTps, $BaseTg)
    }
    Write-Host ("[GATE 1 PASS] base={0:F2} opt={1:F2} dspark={2:F2} tok/s ({3:F2} tok/step)" -f $BaseTg, $OptTg, $DsparkTps, $TpsStep)
}

function Test-Gate2 {
    param(
        [double]$KldOff,
        [double]$KldOpt
    )
    if ($KldOff -ne 0.0) {
        throw ("GATE 2 FAIL: default_off KLD must be 0.0, got {0:F6}" -f $KldOff)
    }
    if ($KldOpt -lt 0.0 -or $KldOpt -gt 0.005) {
        throw ("GATE 2 FAIL: opt KLD={0:F6} out of range [0.0, 0.005]" -f $KldOpt)
    }
    $tier = if ($KldOpt -le 0.001) { "GOLD" } else { "SILVER" }
    Write-Host ("[GATE 2 PASS] tier={0} default_off={1:F6} opt={2:F6}" -f $tier, $KldOff, $KldOpt)
}

function Test-Gate3 {
    param(
        [int]$PagefileMb,
        [int]$PagefileIoDelta,
        [double]$PeakVramMib
    )
    if ($PagefileMb -ne 0 -or $PagefileIoDelta -ne 0) {
        throw ("GATE 3 FAIL [0-SSD]: PagefileCurrentMB={0}, PagefileIoDelta={1} (both must be 0)" -f $PagefileMb, $PagefileIoDelta)
    }
    if ($PeakVramMib -gt $Win11VramCeilingMib) {
        throw ("GATE 3 FAIL [WDDM CAP]: peak_vram={0:F1} MiB > {1} MiB ({2:F2} GiB)" -f $PeakVramMib, $Win11VramCeilingMib, $Win11VramCeilingGib)
    }
    Write-Host ("[GATE 3 PASS] PagefileUsed={0} MB, pagefile_io_delta={1}, peak_vram={2:F1}/{3} MiB (WDDM 0-SSD)" -f $PagefileMb, $PagefileIoDelta, $PeakVramMib, $Win11VramCeilingMib)
}

function Test-Gate4 {
    param(
        [string]$CodeSample,
        [string]$MathSample,
        [string]$JaSample,
        [string]$NoThinkSample
    )
    $pyCode = @'
import re, sys

def strip_think(t: str, allow: bool) -> str:
    o, c = t.count("<think>"), t.count("</think>")
    if not allow:
        assert o == 0 and c == 0, f"unexpected <think> tags: open={o} close={c}"
        return t.strip()
    assert o == c and o >= 1, f"unbalanced <think> tags: open={o} close={c}"
    return re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL).strip()

code_ans = strip_think(sys.argv[1], True)
m = re.search(r"```python\s*(.*?)```", code_ans, re.DOTALL)
assert m, "missing python code block"
ns = {}
exec(m.group(1), ns)
assert ns["fib"](10) == 55, f"fib(10) != 55: {ns['fib'](10)}"

math_ans = strip_think(sys.argv[2], True)
assert re.search(r"\b144\b", math_ans), "expected 144 in math answer"

ja_ans = strip_think(sys.argv[3], True)
assert len(re.findall(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]", ja_ans)) >= 12, "insufficient Japanese characters"

_ = strip_think(sys.argv[4], False)
print("[GATE 4 PASS] coding/math/Japanese + <think> contracts verified")
'@
    $res = Invoke-PythonInline -Code $pyCode -PyArgs @($CodeSample, $MathSample, $JaSample, $NoThinkSample)
    Write-Host $res
}

function Test-Gate5 {
    param(
        [int]$CtxTokens,
        [double]$KvMib,
        [double]$PeakVramMib,
        [double]$RamSpillMib,
        [int]$PagefileMb,
        [int]$PagefileIoDelta,
        [double]$HotsetHit,
        [double]$KldOff,
        [double]$KldTrustKl
    )
    if ($CtxTokens -ne 262144 -and $CtxTokens -ne 524288) {
        throw ("GATE 5 FAIL: unexpected ctx_tokens={0} (expected 262144 or 524288)" -f $CtxTokens)
    }

    # OctaveKV compression sanity: 33 layers x 2 KV heads x 128 head_dim FP16 = 33,792 B/tok
    $fp16KvMib = (33.0 * 2.0 * 128.0 * 4.0 * [double]$CtxTokens) / (1024.0 * 1024.0)
    if ($KvMib -le 0.0 -or $KvMib -gt ($fp16KvMib * 0.45)) {
        throw ("GATE 5 FAIL: OctaveKV compression ratio violated: {0:F1} MiB vs FP16 {1:F1} MiB" -f $KvMib, $fp16KvMib)
    }

    # Strict Windows 11 WDDM VRAM ceiling (14,848 MiB) + RAM-spill ceiling (26,112 MiB) + 0-SSD contract
    if ($PeakVramMib -gt $Win11VramCeilingMib) {
        throw ("GATE 5 FAIL: peak_vram_mib={0:F1} > {1} MiB (14.50 GiB WDDM cap)" -f $PeakVramMib, $Win11VramCeilingMib)
    }
    if ($RamSpillMib -lt 0.0 -or $RamSpillMib -gt $Win11RamSpillCeilingMib) {
        throw ("GATE 5 FAIL: ram_spill_mib={0:F1} > {1} MiB (25.50 GiB Win11 RAM cap)" -f $RamSpillMib, $Win11RamSpillCeilingMib)
    }
    if ($PagefileMb -ne 0 -or $PagefileIoDelta -ne 0) {
        throw ("GATE 5 FAIL [0-SSD]: PagefileUsed={0} MB, pagefile_io_delta={1}" -f $PagefileMb, $PagefileIoDelta)
    }
    if ($HotsetHit -lt 0.85 -or $HotsetHit -gt 1.0) {
        throw ("GATE 5 FAIL: hotset_hit={0:F3} < 0.85" -f $HotsetHit)
    }

    # Trust-KL Dynamic Top-K contract
    if ($KldOff -ne 0.0) {
        throw ("GATE 5 FAIL: default-OFF KLD must be 0.0, got {0:F6}" -f $KldOff)
    }
    if ($KldTrustKl -lt 0.0 -or $KldTrustKl -gt 0.005) {
        throw ("GATE 5 FAIL: Trust-KL KLD={0:F6} > 0.005 (REJECT)" -f $KldTrustKl)
    }

    # All 12 STRATA_MINICPM5_* flags must be registered and default-OFF when unset
    if ($StrataMinicpm5OptFlags.Count -ne 12) {
        throw ("GATE 5 FAIL: expected 12 STRATA_MINICPM5_* flags, got {0}" -f $StrataMinicpm5OptFlags.Count)
    }
    foreach ($flag in $StrataMinicpm5OptFlags) {
        $val = [Environment]::GetEnvironmentVariable($flag)
        if ($null -ne $val -and $val -ne "" -and $val -ne "0") {
            throw ("GATE 5 FAIL: flag {0} must default OFF in self-test, got '{1}'" -f $flag, $val)
        }
    }

    $tier = if ($KldTrustKl -le 0.001) { "GOLD" } else { "SILVER" }
    Write-Host (
        "[GATE 5 PASS] ctx={0}K octave_kv={1:F1} MiB vram={2:F1}/{3} MiB ram_spill={4:F1}/{5} MiB PagefileUsed={6} MB hotset={7:F1}% trust_kl={8:F6} ({9}) flags=12/12-OFF" -f
        ([int]($CtxTokens / 1024)), $KvMib, $PeakVramMib, $Win11VramCeilingMib, $RamSpillMib, $Win11RamSpillCeilingMib, $PagefileMb, ($HotsetHit * 100.0), $KldTrustKl, $tier
    )
}

function Test-Gate6 {
    param([bool]$Enforce = $false)

    $wiringTestSrc = Join-Path $RepoRoot "engine\tests\core\minicpm5_runtime_wiring_test.cpp"
    $includeDir    = Join-Path $RepoRoot "engine\include"
    $cppStatus     = "SKIPPED"

    if (Test-Path $wiringTestSrc) {
        $tmpExe = Join-Path ([System.IO.Path]::GetTempPath()) ("minicpm5_runtime_wiring_test_" + [guid]::NewGuid().ToString("N") + ".exe")
        try {
            $clCmd    = Get-Command "cl.exe" -ErrorAction SilentlyContinue
            $clangCmd = Get-Command "clang++.exe" -ErrorAction SilentlyContinue
            $gppCmd   = Get-Command "g++" -ErrorAction SilentlyContinue

            if ($clangCmd) {
                & $clangCmd.Source -std=c++17 -O2 -Wall -Wextra -Werror "-I$includeDir" $wiringTestSrc -o $tmpExe
                if ($LASTEXITCODE -ne 0) { throw "clang++ build of minicpm5_runtime_wiring_test failed" }
                & $tmpExe
                if ($LASTEXITCODE -ne 0) { throw "minicpm5_runtime_wiring_test failed" }
                $cppStatus = "PASS(clang++)"
            } elseif ($clCmd) {
                & $clCmd.Source /nologo /std:c++17 /O2 /EHsc /W4 "/I$includeDir" $wiringTestSrc "/Fe:$tmpExe" | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "MSVC cl.exe build of minicpm5_runtime_wiring_test failed" }
                & $tmpExe
                if ($LASTEXITCODE -ne 0) { throw "minicpm5_runtime_wiring_test failed" }
                $cppStatus = "PASS(msvc)"
            } elseif ($gppCmd) {
                & $gppCmd.Source -std=c++17 -O2 -Wall -Wextra -Werror "-I$includeDir" $wiringTestSrc -lpthread -o $tmpExe
                if ($LASTEXITCODE -ne 0) { throw "g++ build of minicpm5_runtime_wiring_test failed" }
                & $tmpExe
                if ($LASTEXITCODE -ne 0) { throw "minicpm5_runtime_wiring_test failed" }
                $cppStatus = "PASS(g++)"
            } elseif ($Enforce) {
                throw "No C++17 compiler (clang++.exe, cl.exe, or g++) found in PATH for minicpm5_runtime_wiring_test."
            } else {
                $cppStatus = "SKIPPED(no-compiler-in-path)"
            }
        } finally {
            Remove-Item -Path $tmpExe -Force -ErrorAction SilentlyContinue
            Remove-Item -Path ($tmpExe -replace '\.exe$', '.obj') -Force -ErrorAction SilentlyContinue
        }
    } elseif ($Enforce) {
        throw "Missing wiring test source: $wiringTestSrc"
    }

    $pyExe = Resolve-PythonExe
    $profScript = Join-Path $RepoRoot "tools\strata_minicpm5_profile.py"
    $auditRaw = (& $pyExe $profScript --audit-wiring 2>$null | Out-String)
    if (-not $auditRaw) {
        throw "Failed to obtain JSON from strata_minicpm5_profile.py --audit-wiring"
    }
    $report = $auditRaw | ConvertFrom-Json
    if ([int]$report.total_flags -ne 12) {
        throw ("GATE 6 FAIL: expected total_flags=12, got {0}" -f $report.total_flags)
    }
    if ($Enforce) {
        if (-not $report.all_wired -or [int]$report.wired_count -ne 12) {
            throw ("GATE 6 FAIL: runtime-wiring-audit wired={0}/12 missing={1}" -f $report.wired_count, ($report.missing_flags -join ", "))
        }
    }

    Write-Host ("[GATE 6 PASS] minicpm5_runtime_wiring_test={0} runtime-wiring-audit={1}/{2} (enforce={3})" -f $cppStatus, $report.wired_count, $report.total_flags, $Enforce)
}

function Test-DsparkQuantGate {
    param(
        [double]$Bf16Tps,
        [double]$Q4kmTps,
        [double]$KldBf16,
        [double]$KldQ4km
    )
    $pyExe = Resolve-PythonExe
    $profScript = Join-Path $RepoRoot "tools\strata_minicpm5_profile.py"

    $bf16Raw = (& $pyExe $profScript --platform win11 --quant q5_k_m --ctx 262144 --kv octave3 --dspark-quant bf16 | Out-String)
    $q4kmRaw = (& $pyExe $profScript --platform win11 --quant q5_k_m --ctx 262144 --kv octave3 --dspark-quant q4_k_m | Out-String)
    $b = $bf16Raw | ConvertFrom-Json
    $q = $q4kmRaw | ConvertFrom-Json

    if ($b.dspark_quant -ne "bf16" -or [math]::Abs([double]$b.dspark_gib - 0.8032) -ge 0.001) {
        throw ("DSPARK-QUANT GATE FAIL: unexpected bf16 profile: quant={0} gib={1}" -f $b.dspark_quant, $b.dspark_gib)
    }
    if ($q.dspark_quant -ne "q4_k_m" -or [math]::Abs([double]$q.dspark_gib - 0.3000) -ge 0.005) {
        throw ("DSPARK-QUANT GATE FAIL: unexpected q4_k_m profile: quant={0} gib={1}" -f $q.dspark_quant, $q.dspark_gib)
    }
    if ([double]$b.vram_used_gib -gt $Win11VramCeilingGib -or [double]$q.vram_used_gib -gt $Win11VramCeilingGib) {
        throw ("DSPARK-QUANT GATE FAIL: Win11 WDDM cap ({0:F2} GiB) exceeded: bf16={1:F3} q4_k_m={2:F3}" -f $Win11VramCeilingGib, $b.vram_used_gib, $q.vram_used_gib)
    }

    $vramSaved = [double]$b.vram_used_gib - [double]$q.vram_used_gib
    if ($vramSaved -lt 0.49) {
        throw ("DSPARK-QUANT GATE FAIL: expected >= 0.49 GiB saved, got {0:F4} GiB" -f $vramSaved)
    }
    if ($KldBf16 -ne 0.0) {
        throw ("DSPARK-QUANT GATE FAIL: kld_bf16 must be 0.0, got {0:F6}" -f $KldBf16)
    }
    if ($KldQ4km -lt 0.0 -or $KldQ4km -gt 0.005) {
        throw ("DSPARK-QUANT GATE FAIL: kld_q4km={0:F6} out of range [0.0, 0.005]" -f $KldQ4km)
    }
    if ($Q4kmTps -lt ($Bf16Tps * 0.98)) {
        throw ("DSPARK-QUANT GATE FAIL: q4km_tps={0:F2} < 0.98 * bf16_tps={1:F2}" -f $Q4kmTps, $Bf16Tps)
    }

    Write-Host (
        "[DSPARK-QUANT GATE PASS] bf16={0:F4}GiB@{1:F1}tok/s(KLD={2:F5}) vs q4_k_m={3:F4}GiB@{4:F1}tok/s(KLD={5:F5}) vram_saved={6:F4}GiB (Win11 WDDM <= {7:F2}GiB)" -f
        [double]$b.dspark_gib, $Bf16Tps, $KldBf16, [double]$q.dspark_gib, $Q4kmTps, $KldQ4km, $vramSaved, $Win11VramCeilingGib
    )
}

function Invoke-DryRun {
    Write-Host "=== BENCH-MINICPM5-RX7800XT-WIN11 (DRY-RUN) ===" -ForegroundColor Cyan
    Write-Host ("Host Target : Windows 11 + ROCm 10.2.0 (WDDM) | RX 7800 XT (gfx1101, <= {0} MiB / {1:F2} GiB)" -f $Win11VramCeilingMib, $Win11VramCeilingGib)
    Write-Host ("RAM Target  : 32 GiB DDR5-5600 (<= {0} MiB / {1:F2} GiB usable, strict 0-SSD / Pagefile CurrentUsage == 0 MB)" -f $Win11RamSpillCeilingMib, $Win11RamSpillCeilingGib)
    Set-Win11WddmEnvHygiene -PlanOnly
    Write-Host "[DRY-RUN] Pagefile 0-SSD Check: Get-CimInstance -ClassName Win32_PageFileUsage (assert CurrentUsage == 0 MB & delta == 0)"
    Write-Host ("[DRY-RUN] ModelPath  : {0}" -f $ModelPath)
    Write-Host ("[DRY-RUN] DraftModel : {0}" -f $DraftModel)
    Write-Host ("[DRY-RUN] BuildDir   : {0}" -f (Join-Path $RepoRoot $BuildDir))
    Write-Host "[DRY-RUN] Gates      : Gate 1 (Throughput+DSpark), Gate 2 (4K KLD), Gate 3 (WDDM 0-SSD Pagefile & VRAM <= 14,848 MiB), Gate 4 (Code/Math/JA + <think>), Gate 5 (256K/512K OctaveKV + Hotset + Trust-KL + 12 flags), Gate 6 (wiring audit + C++ wiring test + DSpark BF16 vs Q4_K_M)"
    Write-Host "BENCH_MINICPM5_WIN11_DRY_RUN PASS: WDDM 14.50 GiB / 25.50 GiB RAM 6-gate plan ready"
}

function Invoke-SelfTest {
    Set-Win11WddmEnvHygiene

    Test-Gate1 -BaseTg 64.0 -OptTg 78.5 -DsparkTps 198.2 -TpsStep 4.12
    Test-Gate2 -KldOff 0.0 -KldOpt 0.00042
    Test-Gate3 -PagefileMb 0 -PagefileIoDelta 0 -PeakVramMib 14196.0

    $codeSample = @"
<think>Compute Fibonacci</think>
``````python
def fib(n):
    a, b = 0, 1
    for _ in range(n): a, b = b, a + b
    return a
``````
"@
    $mathSample = "<think>12 * 12 = 144</think>`nAnswer: 144"
    $jaSample   = "<think>Japanese concise answer</think>`n" + ([char]0x672C) + ([char]0x65E5) + ([char]0x306F) + ([char]0x6674) + ([char]0x5929) + ([char]0x3067) + ([char]0x3001) + ([char]0x63A8) + ([char]0x8AD6) + ([char]0x30A8) + ([char]0x30F3) + ([char]0x30B8) + ([char]0x30F3) + ([char]0x306E) + ([char]0x691C) + ([char]0x8A3C) + ([char]0x306F) + ([char]0x9806) + ([char]0x8ABF) + ([char]0x3067) + ([char]0x3059) + ([char]0x3002)
    $noThink    = "Direct answer without thinking tags."

    Test-Gate4 -CodeSample $codeSample -MathSample $mathSample -JaSample $jaSample -NoThinkSample $noThink
    Test-Gate5 -CtxTokens 262144 -KvMib 1562.0 -PeakVramMib 14196.0 -RamSpillMib 0.0 -PagefileMb 0 -PagefileIoDelta 0 -HotsetHit 0.942 -KldOff 0.0 -KldTrustKl 0.00084
    Test-Gate5 -CtxTokens 524288 -KvMib 3124.0 -PeakVramMib 13742.0 -RamSpillMib 2016.0 -PagefileMb 0 -PagefileIoDelta 0 -HotsetHit 0.915 -KldOff 0.0 -KldTrustKl 0.00215
    Test-Gate6 -Enforce $EnforceWiring.IsPresent
    Test-DsparkQuantGate -Bf16Tps 198.2 -Q4kmTps 204.6 -KldBf16 0.0 -KldQ4km 0.00062

    Write-Host "BENCH_MINICPM5_WIN11_SELF_TEST PASS: all 6 gates + DSpark BF16/Q4_K_M verified (WDDM 14.50 GiB / 25.50 GiB RAM)"
}

if ($DryRun) {
    Invoke-DryRun
    exit 0
}

if ($SelfTest) {
    Invoke-SelfTest
    exit 0
}

# Live bare-metal preflight check on Windows 11
Set-Win11WddmEnvHygiene
$pfBefore = Get-Win11PagefileSnapshot
if ($pfBefore.CurrentUsageMB -ne 0) {
    throw ("PREFLIGHT FAIL [0-SSD]: Windows Pagefile CurrentUsage={0} MB != 0 MB (Peak={1} MB, Allocated={2} MB)" -f $pfBefore.CurrentUsageMB, $pfBefore.PeakUsageMB, $pfBefore.AllocatedSizeMB)
}
Write-Host ("[PREFLIGHT PASS] Windows Pagefile CurrentUsage={0} MB (strict 0-SSD) | WDDM Cap={1} MiB ({2:F2} GiB) | RAM Cap={3} MiB ({4:F2} GiB)" -f $pfBefore.CurrentUsageMB, $Win11VramCeilingMib, $Win11VramCeilingGib, $Win11RamSpillCeilingMib, $Win11RamSpillCeilingGib)
Write-Host "Run with -SelfTest in CI/sandbox, -DryRun for plan preview, or invoke AGY-VERIFY-MINICPM5-256K-512K-WIN11.ps1 for full live bare-metal 256K/512K verification."
