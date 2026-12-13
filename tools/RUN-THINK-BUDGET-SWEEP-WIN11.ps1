#!/usr/bin/env pwsh
param(
    [int]$Port = 8095,
    [int]$Repeats = 3,
    [string]$Model = 'qwen4-35b-a3b',
    [string]$Arms = '',
    [string]$OutDir = ''
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')

if (-not $OutDir) {
    $Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $OutDir = Join-Path $RepoRoot "bench-results\think-budget-sweep\$Stamp"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Win11 WDDM invariants
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
$env:STRATA_HIP_GRAPH = '0'
$env:STRATA_HIP_SAFE_CAP_MIB = '14848'

$Endpoint = "http://127.0.0.1:$Port/v1/chat/completions"

$ArgsList = @(
    (Join-Path $RepoRoot 'tools\think_budget_sweep.py'),
    '--endpoint', $Endpoint,
    '--model', $Model,
    '--repeats', "$Repeats",
    '--out-dir', $OutDir
)
if ($Arms) {
    $ArgsList += @('--arms', $Arms)
}

Write-Host "[RUN-THINK-BUDGET-SWEEP-WIN11] Endpoint: $Endpoint | Repeats: $Repeats | OutDir: $OutDir"
python @ArgsList
