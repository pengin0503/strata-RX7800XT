#Requires -Version 5.1
<#
.SYNOPSIS
    Windows 11 + ROCm 10.2.0 RX 7800 XT (14,848 MiB WDDM anti-sawtooth cap)
    MiniCPM5-15B-A2.5B + DSpark launcher with 8 presets and all 12 opt-in STRATA_MINICPM5_* flags.

.DESCRIPTION
    Supports 8 presets (-Preset):
      - q5-256k-vram    : 256K ctx, Q5_K_M, q4_0 KV, DSpark block-7
      - q5-256k-octave  : 256K ctx, Q5_K_M, octave3 KV, 100% VRAM (13.864 GiB) + DSpark block-7
      - q5-512k-hybrid  : 512K ctx, Q5_K_M, octave3 KV, 0-SSD RAM-hybrid (<2 GiB spill) + DSpark block-5
      - q4-512k-vram    : 512K ctx, Q4_K_M, octave3 KV, 100% VRAM (13.658 GiB) + DSpark block-7
      - iq4nl-512k-vram : 512K ctx, IQ4_NL, octave3 KV, 100% VRAM (13.658 GiB) + DSpark block-7
      - coding-agent    : 256K ctx, Q5_K_M, octave3 KV, temp=0.6, 100% VRAM + DSpark block-7
      - ja-chat         : 256K ctx, Q5_K_M, octave3 KV, temp=0.7, 100% VRAM + DSpark block-7
      - baseline        : 128K ctx, Q5_K_M, f16 KV, temp=0.0, all 12 STRATA_MINICPM5_* flags=0

.EXAMPLE
    .\tools\SERVE-MINICPM5-RX7800XT-WIN11.ps1 -Preset q5-256k-octave -DryRun
    .\tools\SERVE-MINICPM5-RX7800XT-WIN11.ps1 -Preset iq4nl-512k-vram -DsparkQuant q4_k_m -EnableOpt -EnableQwen4Ports -DryRun
    .\tools\SERVE-MINICPM5-RX7800XT-WIN11.ps1 -Quant q5_k_m -Ctx 262144 -Kv octave3 -DryRun
#>
[CmdletBinding()]
param(
    [ValidateSet("q5-256k-vram","q5-256k-octave","q5-512k-hybrid","q4-512k-vram","iq4nl-512k-vram","coding-agent","ja-chat","baseline")]
    [string]$Preset = "q5-256k-octave",

    [ValidateSet("q5_k_m","q4_k_m","iq4_nl","q4_k_s","iq4_xs","q4_k_l","q5_k_s","q6_k_s","q6_k","q8_0")]
    [string]$Quant = "q5_k_m",

    [ValidateSet(131072,262144,524288)]
    [int]$Ctx = 262144,

    [ValidateSet("octave3","q4_0","k8v4","q8_0","f16")]
    [string]$Kv = "octave3",

    [ValidateSet("bf16","q4_k_m")]
    [string]$DsparkQuant = "bf16",

    [string]$ModelPath = "",
    [string]$DraftModel = "",
    [int]$DsparkBlock = 0,
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8080,
    [string]$ServerBin = $(if ($env:LLAMA_SERVER_BIN) { $env:LLAMA_SERVER_BIN } else { "llama-server.exe" }),

    [switch]$NoDspark,
    [switch]$EnableOpt,
    [switch]$EnableQwen4Ports,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Prof = Join-Path $RepoRoot "tools\strata_minicpm5_profile.py"
$WddmSafeCapMib = 14848
$WddmSafeCapGib = 14.50

# Preset defaults (overridden by explicit -Quant / -Ctx / -Kv / -DsparkBlock)
$PresetTable = @{
    "q5-256k-vram"    = @{ Quant = "q5_k_m"; Ctx = 262144; Kv = "q4_0";    DsparkBlock = 7; Temp = "0.7" }
    "q5-256k-octave"  = @{ Quant = "q5_k_m"; Ctx = 262144; Kv = "octave3"; DsparkBlock = 7; Temp = "0.7" }
    "q5-512k-hybrid"  = @{ Quant = "q5_k_m"; Ctx = 524288; Kv = "octave3"; DsparkBlock = 5; Temp = "0.7" }
    "q4-512k-vram"    = @{ Quant = "q4_k_m"; Ctx = 524288; Kv = "octave3"; DsparkBlock = 7; Temp = "0.7" }
    "iq4nl-512k-vram" = @{ Quant = "iq4_nl"; Ctx = 524288; Kv = "octave3"; DsparkBlock = 7; Temp = "0.7" }
    "coding-agent"    = @{ Quant = "q5_k_m"; Ctx = 262144; Kv = "octave3"; DsparkBlock = 7; Temp = "0.6" }
    "ja-chat"         = @{ Quant = "q5_k_m"; Ctx = 262144; Kv = "octave3"; DsparkBlock = 7; Temp = "0.7" }
    "baseline"        = @{ Quant = "q5_k_m"; Ctx = 131072; Kv = "f16";     DsparkBlock = 0; Temp = "0.0" }
}

$P = $PresetTable[$Preset]
$EffectiveQuant = if ($PSBoundParameters.ContainsKey("Quant")) { $Quant } else { $P.Quant }
$EffectiveCtx   = if ($PSBoundParameters.ContainsKey("Ctx"))   { $Ctx }   else { $P.Ctx }
$EffectiveKv    = if ($PSBoundParameters.ContainsKey("Kv"))    { $Kv }    else { $P.Kv }
$EffectiveTemp  = $P.Temp

$UseDspark = (-not $NoDspark) -and ($Preset -ne "baseline")

$PyArgs = @($Prof, "--platform", "win11", "--quant", $EffectiveQuant, "--ctx", "$EffectiveCtx", "--kv", $EffectiveKv)
if (-not $UseDspark) { $PyArgs += "--no-dspark" }

$Plan = (python3 @PyArgs 2>$null | Out-String)
if (-not $Plan) { $Plan = (python @PyArgs | Out-String) }
$PlanObj = $Plan | ConvertFrom-Json
$Res = $PlanObj.expert_residency

# 14,848 MiB WDDM anti-sawtooth guard
if ([double]$PlanObj.safe_vram_cap_gib -gt $WddmSafeCapGib) {
    throw "WDDM cap violation: safe_vram_cap_gib=$($PlanObj.safe_vram_cap_gib) > $WddmSafeCapGib GiB ($WddmSafeCapMib MiB)."
}
if ([double]$PlanObj.vram_used_gib -gt $WddmSafeCapGib) {
    throw "14,848 MiB WDDM anti-sawtooth guard tripped: vram_used_gib=$($PlanObj.vram_used_gib) > $WddmSafeCapGib GiB."
}
if (-not $PlanObj.zero_ssd_ok) {
    throw "Strict 0-SSD invariant violated."
}

$EffectiveBlock = if ($DsparkBlock -gt 0) { $DsparkBlock } elseif ($P.DsparkBlock -gt 0) { $P.DsparkBlock } else { [int]$PlanObj.dspark_block_size }
$EffectiveModel = if ($ModelPath) { $ModelPath } else { $PlanObj.filename }
$DefaultDraftName = if ($DsparkQuant -eq "q4_k_m") { "MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf" } else { "MiniCPM5-15B-A2.5B-DSpark.gguf" }
$EffectiveDraft = if ($DraftModel) { $DraftModel } else { $DefaultDraftName }

$KvPair = switch ($EffectiveKv) {
    "f16"     { @{ ctk = "f16";  ctv = "f16" } }
    "q8_0"    { @{ ctk = "q8_0"; ctv = "q8_0" } }
    "k8v4"    { @{ ctk = "q8_0"; ctv = "q4_0" } }
    "q4_0"    { @{ ctk = "q4_0"; ctv = "q4_0" } }
    "octave3" { @{ ctk = "q4_0"; ctv = "q4_0" } }
}

# Build environment map (always unset HSA_OVERRIDE_GFX_VERSION & GPU_MAX_HW_QUEUES)
$EnvClear = @("HSA_OVERRIDE_GFX_VERSION", "GPU_MAX_HW_QUEUES")
$EnvSet = [ordered]@{}

if ($Preset -eq "baseline") {
    $EnvSet["ROCBLAS_USE_HIPBLASLT"] = "0"
    # Explicitly disable all 12 STRATA_MINICPM5_* flags (strict Delta-KLD = 0.0 reference)
    $All12Flags = @(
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
    foreach ($f in $All12Flags) { $EnvSet[$f] = "0" }
} else {
    $EnvSet["ROCBLAS_USE_HIPBLASLT"] = "1"
    $EnvSet["STRATA_HIP_SAFE_CAP_MIB"] = "$WddmSafeCapMib"
    $EnvSet["STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB"] = "768"
    $EnvSet["STRATA_HIP_GRAPH"] = "0"

    if ($EffectiveKv -eq "octave3") {
        $EnvSet["STRATA_MINICPM5_OCTAVE_KV"] = "1"
    }
    if ($PlanObj.mode -eq "MOE_HYBRID_ZERO_SSD") {
        $EnvSet["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    }
    if ($EnableOpt) {
        $EnvSet["STRATA_MINICPM5_RDNA3_FA"]       = "1"
        $EnvSet["STRATA_MINICPM5_MOE_RDNA3"]      = "1"
        $EnvSet["STRATA_MINICPM5_DUAL_STREAM"]    = "1"
        $EnvSet["STRATA_MINICPM5_NT_MALL"]        = "1"
        $EnvSet["STRATA_MINICPM5_PREFETCH_ROUTE"] = "1"
        $EnvSet["STRATA_MINICPM5_DSPARK"]         = "1"
    }
    if ($EnableQwen4Ports) {
        $EnvSet["STRATA_MINICPM5_OCTAVE_KV"]        = "1"
        $EnvSet["STRATA_MINICPM5_HOTSET_REBALANCE"] = "1"
        $EnvSet["STRATA_MINICPM5_ZEN5_COLD_EXPERT"] = "1"
        $EnvSet["STRATA_MINICPM5_TRUSTKL_TOPK"]     = "1"
        $EnvSet["STRATA_MINICPM5_MONOMOE"]          = "1"
        $EnvSet["STRATA_MINICPM5_OS_TUNE"]          = "1"
    }
}

$ServerArgs = @(
    "-m", $EffectiveModel,
    "--host", $BindHost, "--port", "$Port",
    "-c", "$EffectiveCtx", "-np", "1", "-b", "2048", "-ub", "512",
    "-ngl", "99", "-fa", "on", "--jinja", "--no-mmap",
    "-ctk", $KvPair.ctk, "-ctv", $KvPair.ctv,
    "--temp", $EffectiveTemp, "--top-p", "0.95", "--min-p", "0"
)
if ($PlanObj.mode -eq "MOE_HYBRID_ZERO_SSD") {
    $ServerArgs += "--fit", "off"
}
if ($UseDspark) {
    $ServerArgs += @(
        "-md", $EffectiveDraft,
        "--spec-type", "draft-dspark",
        "--spec-draft-n-max", "$EffectiveBlock",
        "--n-gpu-layers-draft", "99",
        "--spec-draft-type-k", $KvPair.ctk,
        "--spec-draft-type-v", $KvPair.ctv
    )
}

Write-Host "[MiniCPM5 Win11] Preset: $Preset | $($EffectiveModel) | Ctx: $EffectiveCtx | KV: $EffectiveKv ($($KvPair.ctk)/$($KvPair.ctv)) | DSpark: $DsparkQuant (block=$EffectiveBlock)"
Write-Host "[MiniCPM5 Win11] WDDM Guard: $($PlanObj.vram_used_gib) / $WddmSafeCapGib GiB ($WddmSafeCapMib MiB) | RAM: $($PlanObj.ram_used_gib) GiB | Experts VRAM/RAM: $($Res.hot_experts_vram)/$($Res.cold_experts_ram) | 0-SSD: $($PlanObj.zero_ssd_ok)"

if ($DryRun) {
    $envStr = ($EnvSet.GetEnumerator() | ForEach-Object { "`$env:$($_.Key)='$($_.Value)'" }) -join "; "
    Write-Host "[DRY-RUN] Clear: $($EnvClear -join ', ')"
    Write-Host "[DRY-RUN] Env  : $envStr"
    Write-Host "[DRY-RUN] Cmd  : & $ServerBin $($ServerArgs -join ' ')"
    exit 0
}

foreach ($k in $EnvClear) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
foreach ($kvp in $EnvSet.GetEnumerator()) { Set-Item "Env:$($kvp.Key)" $kvp.Value }

& $ServerBin @ServerArgs
