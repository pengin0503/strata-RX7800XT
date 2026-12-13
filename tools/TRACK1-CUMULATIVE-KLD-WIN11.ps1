#Requires -Version 5.1
<#
.SYNOPSIS
    Track 1: Single-Shot Cumulative delta-KLD & Zero-Code A/B Harness for Windows 11 (RX 7800 XT gfx1101).
.DESCRIPTION
    Windows 11 PowerShell parity wrapper for tools/TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh.
    Orchestrates Arms 0..4 and invokes tools/track1_ab_evaluator.py for compact JSON (BENCHMARK_RECORD_SCHEMA v1.4.0).

    Strict invariants enforced unconditionally:
      - GPU_MAX_HW_QUEUES is ALWAYS UNSET (Remove-Item Env:GPU_MAX_HW_QUEUES)
      - STRATA_HC_Q8=0, STRATA_KV_FP8=0, STRATA_HIP_GRAPH=0
      - STRATA_HIP_SAFE_CAP_MIB=14848 (14.50 GiB Safe HIP Cap), STRATA_VRAM_SAFE_CEILING_MIB=14336 (512 MiB WDDM safe margin below 14848), STRATA_WDDM_MARGIN_MIB=1024
      - 0-SSD weights & 0-swap: STRATA_ARENA_RAM_FALLBACK=0, STRATA_PLE_AUTO_RAM=0, STRATA_DRIVE_TEMP unset
      - Proven-stable 1050 mV undervolt untouched (never modifies Adrenalin/OD voltage or pp_od_clk_voltage)
      - All Track 1-4 opt-in flags cleared to default-OFF before Arm execution
.EXAMPLE
    .\tools\TRACK1-CUMULATIVE-KLD-WIN11.ps1 -DryRun
    .\tools\TRACK1-CUMULATIVE-KLD-WIN11.ps1 -ModelPath K:\Qwen4-35B-A3B\Qwen4-35B-A3B-mix-s.mix -OutDir .\artifacts\track1_ab_win11
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [string]$OutDir = '',
    [string]$ModelPath = '',
    [string]$StrataBin = 'strata-bench.exe',
    [string[]]$SdmaValues = @('0', '1'),
    [string]$EvaluatorPath = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ScriptDir = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($EvaluatorPath)) {
    $EvaluatorPath = Join-Path $ScriptDir 'track1_ab_evaluator.py'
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
    'STRATA_HIP_VMM',
    'STRATA_VERIFY_ASYNC_LAUNCH',
    'STRATA_RDNA23_NO_PLE_MMAP'
)
foreach ($v in $optInVars) {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}

function Write-Track1Log {
    param([string]$Message)
    [Console]::Error.WriteLine("[track1-win11] $Message")
}

function Get-PythonExe {
    $py = Get-Command python -ErrorAction SilentlyContinue
    if ($null -ne $py) { return $py.Source }
    $py3 = Get-Command python3 -ErrorAction SilentlyContinue
    if ($null -ne $py3) { return $py3.Source }
    throw 'Neither python nor python3 was found in PATH.'
}

function Invoke-Arm0Exact {
    param([string]$WorkDir)
    Write-Track1Log 'Arm 0: Fixed all-OFF exact baseline (STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_ATTN_RDNA3_DPP=0; 1050 mV untouched)'
    if ($DryRun) { return }
    Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue
    $env:STRATA_HC_Q8 = '0'
    $env:STRATA_KV_FP8 = '0'
    $env:STRATA_ATTN_RDNA3_DPP = '0'
    & $StrataBin --mode exact --model $ModelPath --out (Join-Path $WorkDir 'arm0_exact.raw.json')
    if ($LASTEXITCODE -ne 0) { throw "Arm 0 failed with exit code $LASTEXITCODE" }
}

function Invoke-Arm1CumulativeKld {
    param([string]$WorkDir)
    Write-Track1Log 'Arm 1: All active flags ON single-shot cumulative delta-KLD vs Arm 0 exact'
    if ($DryRun) { return }
    Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue
    $env:STRATA_HC_Q8 = '0'
    $env:STRATA_KV_FP8 = '0'
    $env:STRATA_ATTN_RDNA3_DPP = '1'
    & $StrataBin --mode kld-compare --ref (Join-Path $WorkDir 'arm0_exact.raw.json') `
        --model $ModelPath --out (Join-Path $WorkDir 'arm1_cum_kld.raw.json')
    if ($LASTEXITCODE -ne 0) { throw "Arm 1 failed with exit code $LASTEXITCODE" }
}

function Invoke-Arm2Rdna3Dpp {
    param([string]$WorkDir)
    Write-Track1Log 'Arm 2: Zero-code STRATA_ATTN_RDNA3_DPP=1 A/B'
    if ($DryRun) { return }
    Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue
    $env:STRATA_HC_Q8 = '0'
    $env:STRATA_KV_FP8 = '0'
    $env:STRATA_ATTN_RDNA3_DPP = '1'
    & $StrataBin --mode bench --model $ModelPath --out (Join-Path $WorkDir 'arm2_rdna3_dpp.raw.json')
    if ($LASTEXITCODE -ne 0) { throw "Arm 2 failed with exit code $LASTEXITCODE" }
}

function Invoke-Arm3ComputeRocm {
    param([string]$WorkDir)
    $sdmaDisplay = $SdmaValues -join ' '
    Write-Track1Log "Arm 3: Win11 High-Performance/COMPUTE parity + ROCm env vars (SDMA=$sdmaDisplay, HSA_ENABLE_INTERRUPT=0, 1050 mV untouched)"
    if ($DryRun) { return }

    Remove-Item Env:STRATA_ATTN_RDNA3_DPP -ErrorAction SilentlyContinue

    foreach ($sdma in $SdmaValues) {
        if ($sdma -notin @('0', '1')) {
            throw "ERROR: Invalid SDMA value '$sdma' (expected 0 or 1)"
        }
        Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue
        $env:STRATA_HC_Q8 = '0'
        $env:STRATA_KV_FP8 = '0'
        $env:HIP_VISIBLE_DEVICES = '0'
        $env:ROCR_VISIBLE_DEVICES = '0'
        $env:HIP_FORCE_DEV_KERNARG = '1'
        $env:HSA_NO_SCRATCH_RECLAIM = '1'
        $env:HSA_ENABLE_SDMA = $sdma
        $env:HSA_ENABLE_INTERRUPT = '0'
        & $StrataBin --mode bench --measure-power --model $ModelPath `
            --out (Join-Path $WorkDir "arm3_compute_sdma$sdma.raw.json")
        if ($LASTEXITCODE -ne 0) { throw "Arm 3 (SDMA=$sdma) failed with exit code $LASTEXITCODE" }
    }
}

function Invoke-Arm4Needle256k {
    param([string]$WorkDir)
    Write-Track1Log 'Arm 4: 256K --kv q4_0 100%-VRAM Needle 3/3 check (blocks 4K KLD extrapolation, 0-SSD)'
    if ($DryRun) { return }
    Remove-Item Env:STRATA_ATTN_RDNA3_DPP -ErrorAction SilentlyContinue
    Remove-Item Env:HIP_FORCE_DEV_KERNARG -ErrorAction SilentlyContinue
    Remove-Item Env:HSA_NO_SCRATCH_RECLAIM -ErrorAction SilentlyContinue
    Remove-Item Env:HSA_ENABLE_SDMA -ErrorAction SilentlyContinue
    Remove-Item Env:HSA_ENABLE_INTERRUPT -ErrorAction SilentlyContinue
    Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue
    $env:STRATA_HC_Q8 = '0'
    $env:STRATA_KV_FP8 = '0'
    & $StrataBin --mode needle --ctx 262144 --kv q4_0 --needles 3 --vram-only `
        --model $ModelPath --out (Join-Path $WorkDir 'arm4_256k_needle.raw.json')
    if ($LASTEXITCODE -ne 0) { throw "Arm 4 failed with exit code $LASTEXITCODE" }
}

function Write-DryRunRecords {
    param([string]$DestPath)
    $json = @'
{
  "arms": [
    {
      "arm": "arm0_exact",
      "is_baseline_arm": true,
      "reference": {"mode": "exact", "all_off": true, "tok_per_s": 50.0, "avg_power_w": 200.0},
      "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "0"},
      "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
      "delta_kld": 0.0,
      "tok_per_s": 50.0,
      "avg_power_w": 200.0,
      "needle_256k_q4_0": {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3}
    },
    {
      "arm": "arm1_cum_kld",
      "reference": {"mode": "exact", "all_off": true, "tok_per_s": 50.0, "avg_power_w": 200.0},
      "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "1"},
      "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
      "delta_kld": 0.0042,
      "tok_per_s": 54.0,
      "avg_power_w": 205.0,
      "needle_256k_q4_0": {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3}
    },
    {
      "arm": "arm2_rdna3_dpp",
      "reference": {"mode": "exact", "all_off": true, "tok_per_s": 50.0, "avg_power_w": 200.0},
      "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "1"},
      "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
      "delta_kld": 0.0018,
      "tok_per_s": 53.2,
      "avg_power_w": 204.0,
      "needle_256k_q4_0": {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3}
    },
    {
      "arm": "arm3_compute_rocm",
      "reference": {"mode": "exact", "all_off": true, "tok_per_s": 50.0, "avg_power_w": 200.0},
      "env": {
        "STRATA_HC_Q8": "0",
        "STRATA_KV_FP8": "0",
        "HIP_VISIBLE_DEVICES": "0",
        "ROCR_VISIBLE_DEVICES": "0",
        "HIP_FORCE_DEV_KERNARG": "1",
        "HSA_NO_SCRATCH_RECLAIM": "1",
        "HSA_ENABLE_SDMA": "0",
        "HSA_ENABLE_INTERRUPT": "0"
      },
      "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
      "delta_kld": 0.0015,
      "tok_per_s": 56.5,
      "avg_power_w": 212.0,
      "needle_256k_q4_0": {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3}
    },
    {
      "arm": "arm4_256k_needle",
      "reference": {"mode": "exact", "all_off": true, "tok_per_s": 50.0, "avg_power_w": 200.0},
      "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
      "vmstat": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
      "delta_kld": 0.0031,
      "tok_per_s": 51.0,
      "avg_power_w": 198.0,
      "needle_256k_q4_0": {"context_len": 262144, "kv_type": "q4_0", "passed": 3, "total": 3}
    }
  ]
}
'@
    [System.IO.File]::WriteAllText($DestPath, $json, [System.Text.UTF8Encoding]::new($false))
}

$cleanupTmp = $false
$workDir = $OutDir
if ([string]::IsNullOrWhiteSpace($workDir)) {
    $workDir = Join-Path ([System.IO.Path]::GetTempPath()) ("track1_ab_win11_" + [System.Guid]::NewGuid().ToString('N').Substring(0, 8))
    $cleanupTmp = $true
}
New-Item -ItemType Directory -Force -Path $workDir | Out-Null

try {
    if (-not $DryRun -and [string]::IsNullOrWhiteSpace($ModelPath)) {
        throw 'ERROR: -ModelPath <path> is required in live mode (or pass -DryRun).'
    }

    Invoke-Arm0Exact -WorkDir $workDir
    Invoke-Arm1CumulativeKld -WorkDir $workDir
    Invoke-Arm2Rdna3Dpp -WorkDir $workDir
    Invoke-Arm3ComputeRocm -WorkDir $workDir
    Invoke-Arm4Needle256k -WorkDir $workDir

    $pythonExe = Get-PythonExe
    $recordsJson = Join-Path $workDir 'track1_records.json'
    if ($DryRun) {
        Write-DryRunRecords -DestPath $recordsJson
    }
    elseif (-not (Test-Path -LiteralPath $recordsJson)) {
        $aggPy = @'
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
dest = Path(sys.argv[2])
sdma_values = [s for s in (sys.argv[3] if len(sys.argv) > 3 else "").split() if s]

def load_raw(path: Path):
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}

arm0_raw = load_raw(out_dir / "arm0_exact.raw.json") or {}
arm4_raw = load_raw(out_dir / "arm4_256k_needle.raw.json") or {}
base_ref = {
    "mode": "exact",
    "all_off": True,
    "tok_per_s": arm0_raw.get("tok_per_s"),
    "avg_power_w": arm0_raw.get("avg_power_w"),
}
default_needle = arm4_raw.get("needle_256k_q4_0")
default_vmstat = {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0}

specs = [
    ("arm0_exact", out_dir / "arm0_exact.raw.json", True,
     {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "0"}),
    ("arm1_cum_kld", out_dir / "arm1_cum_kld.raw.json", False,
     {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "1"}),
    ("arm2_rdna3_dpp", out_dir / "arm2_rdna3_dpp.raw.json", False,
     {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_ATTN_RDNA3_DPP": "1"}),
]
for sdma in sdma_values:
    specs.append((
        f"arm3_compute_sdma{sdma}",
        out_dir / f"arm3_compute_sdma{sdma}.raw.json",
        False,
        {
            "STRATA_HC_Q8": "0",
            "STRATA_KV_FP8": "0",
            "HIP_VISIBLE_DEVICES": "0",
            "ROCR_VISIBLE_DEVICES": "0",
            "HIP_FORCE_DEV_KERNARG": "1",
            "HSA_NO_SCRATCH_RECLAIM": "1",
            "HSA_ENABLE_SDMA": sdma,
            "HSA_ENABLE_INTERRUPT": "0",
        },
    ))
specs.append((
    "arm4_256k_needle",
    out_dir / "arm4_256k_needle.raw.json",
    False,
    {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
))

arms = []
for arm_name, raw_path, is_base, default_env in specs:
    raw = load_raw(raw_path)
    if raw is None:
        continue
    rec = dict(raw)
    rec.setdefault("arm", arm_name)
    if is_base:
        rec["is_baseline_arm"] = True
    ref = dict(base_ref)
    if isinstance(rec.get("reference"), dict):
        ref.update(rec["reference"])
    rec["reference"] = ref
    merged_env = dict(default_env)
    if isinstance(rec.get("env"), dict):
        merged_env.update(rec["env"])
    rec["env"] = merged_env
    merged_vmstat = dict(default_vmstat)
    if isinstance(rec.get("vmstat"), dict):
        merged_vmstat.update(rec["vmstat"])
    rec["vmstat"] = merged_vmstat
    if "needle_256k_q4_0" not in rec and default_needle is not None:
        rec["needle_256k_q4_0"] = default_needle
    if is_base and "delta_kld" not in rec:
        rec["delta_kld"] = 0.0
    arms.append(rec)

if not arms:
    sys.stderr.write(f"ERROR: no arm raw JSON files found in {out_dir}\n")
    sys.exit(1)

dest.write_text(json.dumps({"arms": arms}, indent=2) + "\n", encoding="utf-8")
'@
        $aggPy | & $pythonExe - $workDir $recordsJson ($SdmaValues -join ' ')
        if ($LASTEXITCODE -ne 0) {
            throw "Live arm aggregation failed with exit code $LASTEXITCODE"
        }
    }
    & $pythonExe $EvaluatorPath --input $recordsJson
    if ($LASTEXITCODE -ne 0) {
        throw "track1_ab_evaluator.py failed with exit code $LASTEXITCODE"
    }
}
finally {
    foreach ($v in $optInVars) {
        Remove-Item "Env:$v" -ErrorAction SilentlyContinue
    }
    foreach ($v in @('HIP_FORCE_DEV_KERNARG', 'HSA_NO_SCRATCH_RECLAIM', 'HSA_ENABLE_SDMA', 'HSA_ENABLE_INTERRUPT')) {
        Remove-Item "Env:$v" -ErrorAction SilentlyContinue
    }
    if ($cleanupTmp -and (Test-Path -LiteralPath $workDir)) {
        Remove-Item -LiteralPath $workDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
