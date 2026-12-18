#Requires -Version 5.1
<#
.SYNOPSIS
    Downloads MiniCPM5-15B-A2.5B GGUF + DSpark speculative draft GGUF for Windows 11 RX 7800 XT.

.DESCRIPTION
    Downloads from Hugging Face with exact byte-size / minimum-size verification:
      - Target: bartowski/MiniCPM5-15B-A2.5B-GGUF (default: q5_k_m, 11,634,537,760 B / 10.8355 GiB)
      - Draft : openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF (default: bf16, 862,445,472 B / 0.8032 GiB;
                optional -DsparkQuant q4_k_m)
    Supports -DryRun, -VerifyOnly, and -Force.

.EXAMPLE
    .\tools\DOWNLOAD-MINICPM5-STACK-WIN11.ps1 -DryRun
    .\tools\DOWNLOAD-MINICPM5-STACK-WIN11.ps1 -Quant q5_k_m -DsparkQuant bf16
    .\tools\DOWNLOAD-MINICPM5-STACK-WIN11.ps1 -Quant iq4_nl -DsparkQuant q4_k_m -DestDir D:\Models\MiniCPM5
#>
[CmdletBinding()]
param(
    [ValidateSet("q5_k_m","q4_k_m","iq4_nl","q4_k_s","iq4_xs","q4_k_l","q5_k_s","q6_k_s","q6_k","q8_0")]
    [string]$Quant = "q5_k_m",

    [ValidateSet("bf16","q4_k_m")]
    [string]$DsparkQuant = "bf16",

    [string]$DestDir = $(if ($env:MINICPM5_MODEL_DIR) { $env:MINICPM5_MODEL_DIR } else { ".\models\minicpm5" }),
    [switch]$SkipDspark,
    [switch]$VerifyOnly,
    [switch]$Force,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$TargetSpecs = @{
    "q5_k_m" = @{ Repo = "bartowski/MiniCPM5-15B-A2.5B-GGUF"; File = "MiniCPM5-15B-A2.5B-Q5_K_M.gguf"; ExactBytes = [int64]11634537760; MinBytes = [int64]11634537760 }
    "q4_k_m" = @{ Repo = "bartowski/MiniCPM5-15B-A2.5B-GGUF"; File = "MiniCPM5-15B-A2.5B-Q4_K_M.gguf"; ExactBytes = [int64]9775936800;  MinBytes = [int64]9775936800 }
    "iq4_nl" = @{ Repo = "bartowski/MiniCPM5-15B-A2.5B-GGUF"; File = "MiniCPM5-15B-A2.5B-IQ4_NL.gguf"; ExactBytes = [int64]9775936800;  MinBytes = [int64]9775936800 }
    "q4_k_s" = @{ Repo = "bartowski/MiniCPM5-15B-A2.5B-GGUF"; File = "MiniCPM5-15B-A2.5B-Q4_K_S.gguf"; ExactBytes = [int64]0;           MinBytes = [int64]8800000000 }
    "iq4_xs" = @{ Repo = "bartowski/MiniCPM5-15B-A2.5B-GGUF"; File = "MiniCPM5-15B-A2.5B-IQ4_XS.gguf"; ExactBytes = [int64]0;           MinBytes = [int64]8200000000 }
    "q4_k_l" = @{ Repo = "bartowski/MiniCPM5-15B-A2.5B-GGUF"; File = "MiniCPM5-15B-A2.5B-Q4_K_L.gguf"; ExactBytes = [int64]0;           MinBytes = [int64]10200000000 }
    "q5_k_s" = @{ Repo = "bartowski/MiniCPM5-15B-A2.5B-GGUF"; File = "MiniCPM5-15B-A2.5B-Q5_K_S.gguf"; ExactBytes = [int64]10875630880; MinBytes = [int64]10875630880 }
    "q6_k_s" = @{ Repo = "bartowski/MiniCPM5-15B-A2.5B-GGUF"; File = "MiniCPM5-15B-A2.5B-Q6_K_S.gguf"; ExactBytes = [int64]12721124640; MinBytes = [int64]12721124640 }
    "q6_k"   = @{ Repo = "bartowski/MiniCPM5-15B-A2.5B-GGUF"; File = "MiniCPM5-15B-A2.5B-Q6_K.gguf";   ExactBytes = [int64]13330609440; MinBytes = [int64]13330609440 }
    "q8_0"   = @{ Repo = "bartowski/MiniCPM5-15B-A2.5B-GGUF"; File = "MiniCPM5-15B-A2.5B-Q8_0.gguf";   ExactBytes = [int64]15971710240; MinBytes = [int64]15971710240 }
}

$DsparkSpecs = @{
    "bf16"   = @{ Repo = "openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF"; File = "MiniCPM5-15B-A2.5B-DSpark.gguf";        ExactBytes = [int64]862445472; MinBytes = [int64]862445472 }
    "q4_k_m" = @{ Repo = "openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF"; File = "MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf"; ExactBytes = [int64]0;         MinBytes = [int64]350000000 }
}

function Test-ModelSize([string]$Path, [hashtable]$Spec) {
    if (-not (Test-Path $Path)) { return $false }
    $actual = [int64](Get-Item $Path).Length
    if ($Spec.ExactBytes -gt 0) {
        if ($actual -ne $Spec.ExactBytes) {
            Write-Warning ("Size mismatch for {0}: actual={1} B, expected={2} B" -f $Path, $actual, $Spec.ExactBytes)
            return $false
        }
        return $true
    }
    if ($actual -lt $Spec.MinBytes) {
        Write-Warning ("File too small for {0}: actual={1} B, min_expected={2} B" -f $Path, $actual, $Spec.MinBytes)
        return $false
    }
    return $true
}

function Invoke-HfDownload([string]$Repo, [string]$FileName, [string]$OutDir, [hashtable]$Spec) {
    $destPath = Join-Path $OutDir $FileName
    $url = "https://huggingface.co/$Repo/resolve/main/$FileName"

    if (-not $Force -and (Test-ModelSize -Path $destPath -Spec $Spec)) {
        $gib = [math]::Round((Get-Item $destPath).Length / 1GB, 4)
        Write-Host ("[OK] Already present & size-verified: {0} ({1} GiB)" -f $destPath, $gib) -ForegroundColor Green
        return
    }

    if ($VerifyOnly) {
        throw "Verification failed or file missing: $destPath"
    }

    if ($DryRun) {
        $expectedLabel = if ($Spec.ExactBytes -gt 0) { "$($Spec.ExactBytes) B" } else { ">= $($Spec.MinBytes) B" }
        Write-Host ("[DRY-RUN] Download {0} -> {1} (expected: {2})" -f $url, $destPath, $expectedLabel)
        return
    }

    if (-not (Test-Path $OutDir)) {
        New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    }

    $hfCli = Get-Command "hf.exe" -ErrorAction SilentlyContinue
    if (-not $hfCli) { $hfCli = Get-Command "huggingface-cli.exe" -ErrorAction SilentlyContinue }
    if (-not $hfCli) { $hfCli = Get-Command "hf" -ErrorAction SilentlyContinue }
    if (-not $hfCli) { $hfCli = Get-Command "huggingface-cli" -ErrorAction SilentlyContinue }

    if ($hfCli) {
        Write-Host ("[Download] Using {0} for {1}/{2} ..." -f $hfCli.Name, $Repo, $FileName) -ForegroundColor Cyan
        & $hfCli.Source download $Repo $FileName --local-dir $OutDir
        if ($LASTEXITCODE -ne 0) { throw "HF CLI download failed with exit code $LASTEXITCODE" }
    } elseif (Get-Command "curl.exe" -ErrorAction SilentlyContinue) {
        Write-Host ("[Download] Using curl.exe for {0} ..." -f $url) -ForegroundColor Cyan
        & curl.exe -L -C - --fail --retry 3 -o $destPath $url
        if ($LASTEXITCODE -ne 0) { throw "curl.exe download failed with exit code $LASTEXITCODE" }
    } else {
        Write-Host ("[Download] Using Invoke-WebRequest for {0} ..." -f $url) -ForegroundColor Cyan
        Invoke-WebRequest -Uri $url -OutFile $destPath -UseBasicParsing
    }

    if (-not (Test-ModelSize -Path $destPath -Spec $Spec)) {
        throw "Downloaded file failed size verification: $destPath"
    }
    $actualGib = [math]::Round((Get-Item $destPath).Length / 1GB, 4)
    Write-Host ("[OK] Downloaded & size-verified: {0} ({1} GiB)" -f $destPath, $actualGib) -ForegroundColor Green
}

$tSpec = $TargetSpecs[$Quant]
Write-Host ("=== MiniCPM5-15B-A2.5B + DSpark Win11 Downloader (14,848 MiB WDDM target) ===") -ForegroundColor Cyan
Write-Host ("  Target : {0} / {1}" -f $tSpec.Repo, $tSpec.File)
if (-not $SkipDspark) {
    $dSpec = $DsparkSpecs[$DsparkQuant]
    Write-Host ("  DSpark : {0} / {1} (quant={2})" -f $dSpec.Repo, $dSpec.File, $DsparkQuant)
}
Write-Host ("  Dest   : {0}" -f $DestDir)

Invoke-HfDownload -Repo $tSpec.Repo -FileName $tSpec.File -OutDir $DestDir -Spec $tSpec
if (-not $SkipDspark) {
    $dSpec = $DsparkSpecs[$DsparkQuant]
    Invoke-HfDownload -Repo $dSpec.Repo -FileName $dSpec.File -OutDir $DestDir -Spec $dSpec
}
