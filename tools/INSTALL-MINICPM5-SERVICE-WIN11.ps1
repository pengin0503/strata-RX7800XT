#Requires -Version 5.1
<#
.SYNOPSIS
    Windows 11 Task Scheduler service manager for MiniCPM5-15B-A2.5B + DSpark
    on AMD Radeon RX 7800 XT (gfx1101, 14,848 MiB WDDM anti-sawtooth cap).

.DESCRIPTION
    Full Windows 11 equivalent of tools/INSTALL-MINICPM5-SERVICE-LINUX.sh.
    Manages a Windows Scheduled Task wrapping tools/SERVE-MINICPM5-RX7800XT-WIN11.ps1 with:
      - -Action install | uninstall | status | start | stop
      - Native gfx1101 policy (HSA_OVERRIDE_GFX_VERSION & GPU_MAX_HW_QUEUES unset)
      - 14,848 MiB (14.50 GiB) WDDM anti-sawtooth VRAM guard & strict 0-SSD contract
      - Automatic restart on failure (up to 3 retries, 1-minute interval, no execution time limit)
      - Optional -RunHighest for SeLockMemoryPrivilege (2 MiB Win32 large pages)

.EXAMPLE
    .\tools\INSTALL-MINICPM5-SERVICE-WIN11.ps1 -Action install -Preset q5-256k-octave -ModelPath "K:\Strata\models\MiniCPM5-15B-A2.5B-Q5_K_M.gguf" -EnableOpt -EnableQwen4Ports -StartNow
    .\tools\INSTALL-MINICPM5-SERVICE-WIN11.ps1 -Action status
    .\tools\INSTALL-MINICPM5-SERVICE-WIN11.ps1 -Action start
    .\tools\INSTALL-MINICPM5-SERVICE-WIN11.ps1 -Action stop
    .\tools\INSTALL-MINICPM5-SERVICE-WIN11.ps1 -Action uninstall
    .\tools\INSTALL-MINICPM5-SERVICE-WIN11.ps1 -Action install -DryRun
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("install", "uninstall", "status", "start", "stop")]
    [string]$Action = "status",

    [string]$TaskName = "Strata-MiniCPM5-RX7800XT",

    [ValidateSet("q5-256k-vram", "q5-256k-octave", "q5-512k-hybrid", "q4-512k-vram", "iq4nl-512k-vram", "coding-agent", "ja-chat", "baseline")]
    [string]$Preset = "q5-256k-octave",

    [string]$ModelPath = "",

    [string]$DraftModel = "",

    [ValidateSet("bf16", "q4_k_m")]
    [string]$DsparkQuant = "bf16",

    [ValidateSet(0, 131072, 262144, 524288)]
    [int]$Ctx = 0,

    [ValidateSet("", "octave3", "q4_0", "k8v4", "q8_0", "f16")]
    [string]$Kv = "",

    [string]$BindHost = "127.0.0.1",

    [int]$Port = 8080,

    [string]$ServerBin = $(if ($env:LLAMA_SERVER_BIN) { $env:LLAMA_SERVER_BIN } else { "llama-server.exe" }),

    [switch]$NoDspark,
    [switch]$EnableOpt,
    [switch]$EnableQwen4Ports,
    [switch]$RunHighest,
    [switch]$StartNow,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot    = Split-Path -Parent $PSScriptRoot
$ServeScript = Join-Path $PSScriptRoot "SERVE-MINICPM5-RX7800XT-WIN11.ps1"

function Format-QuotedArg {
    param([string]$Value)
    if ($Value -match '[\s"]') {
        return '"' + ($Value -replace '"', '\"') + '"'
    }
    return $Value
}

function Build-ServeArgumentString {
    param([string]$EffectiveModelPath)

    $argsList = @(
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-WindowStyle", "Hidden",
        "-File", (Format-QuotedArg $ServeScript),
        "-Preset", $Preset,
        "-ModelPath", (Format-QuotedArg $EffectiveModelPath),
        "-DsparkQuant", $DsparkQuant,
        "-BindHost", $BindHost,
        "-Port", "$Port",
        "-ServerBin", (Format-QuotedArg $ServerBin)
    )

    if (-not [string]::IsNullOrWhiteSpace($DraftModel)) {
        $argsList += @("-DraftModel", (Format-QuotedArg $DraftModel))
    }
    if ($Ctx -gt 0) {
        $argsList += @("-Ctx", "$Ctx")
    }
    if (-not [string]::IsNullOrWhiteSpace($Kv)) {
        $argsList += @("-Kv", $Kv)
    }
    if ($NoDspark)         { $argsList += "-NoDspark" }
    if ($EnableOpt)        { $argsList += "-EnableOpt" }
    if ($EnableQwen4Ports) { $argsList += "-EnableQwen4Ports" }

    return ($argsList -join " ")
}

function Get-ExistingTask {
    return Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
}

switch ($Action) {
    "install" {
        $effectiveModel = $ModelPath
        if ([string]::IsNullOrWhiteSpace($effectiveModel)) {
            if ($DryRun) {
                $effectiveModel = Join-Path $RepoRoot "models\minicpm5\MiniCPM5-15B-A2.5B-Q5_K_M.gguf"
            } else {
                Write-Error "Error: -ModelPath is required for -Action install (or pass -DryRun to preview)."
                exit 2
            }
        }

        if (-not $DryRun -and -not (Test-Path $ServeScript)) {
            Write-Error "Error: launcher script not found: $ServeScript"
            exit 2
        }

        $argString = Build-ServeArgumentString -EffectiveModelPath $effectiveModel
        $runLevel  = if ($RunHighest) { "Highest" } else { "Limited" }
        $userId    = if ($env:USERDOMAIN) { "$env:USERDOMAIN\$env:USERNAME" } else { $env:USERNAME }

        Write-Host "=== Strata MiniCPM5 Windows 11 Scheduled Task ($TaskName) ===" -ForegroundColor Cyan
        Write-Host "  WorkingDir : $RepoRoot"
        Write-Host "  Execute    : powershell.exe"
        Write-Host "  Arguments  : $argString"
        Write-Host "  Trigger    : AtLogOn ($userId)"
        Write-Host "  RunLevel   : $runLevel (use -RunHighest for SeLockMemoryPrivilege 2 MiB large pages)"
        Write-Host "  Guardrails : 14,848 MiB WDDM anti-sawtooth cap | strict 0-SSD | native gfx1101 (no HSA_OVERRIDE_GFX_VERSION / GPU_MAX_HW_QUEUES)"
        Write-Host ""

        if ($DryRun) {
            Write-Host "[dry-run] Would register Scheduled Task '$TaskName' via Register-ScheduledTask -Force"
            if ($StartNow) {
                Write-Host "[dry-run] Would start Scheduled Task '$TaskName' via Start-ScheduledTask"
            }
            exit 0
        }

        $taskAction    = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $argString -WorkingDirectory $RepoRoot
        $taskTrigger   = New-ScheduledTaskTrigger -AtLogOn -User $userId
        $taskPrincipal = New-ScheduledTaskPrincipal -UserId $userId -LogonType Interactive -RunLevel $runLevel
        $taskSettings  = New-ScheduledTaskSettingsSet `
            -AllowStartIfOnBatteries `
            -DontStopIfGoingOnBatteries `
            -StartWhenAvailable `
            -RestartCount 3 `
            -RestartInterval (New-TimeSpan -Minutes 1) `
            -ExecutionTimeLimit (New-TimeSpan -Days 0) `
            -MultipleInstances IgnoreNew

        $desc = "Strata MiniCPM5-15B-A2.5B + DSpark Inference Server (RX 7800 XT gfx1101, 14,848 MiB WDDM cap, strict 0-SSD)"
        Register-ScheduledTask `
            -TaskName $TaskName `
            -Action $taskAction `
            -Trigger $taskTrigger `
            -Principal $taskPrincipal `
            -Settings $taskSettings `
            -Description $desc `
            -Force | Out-Null

        Write-Host "[OK] Registered Scheduled Task '$TaskName'." -ForegroundColor Green

        if ($StartNow) {
            Start-ScheduledTask -TaskName $TaskName
            Write-Host "[OK] Started Scheduled Task '$TaskName'." -ForegroundColor Green
        } else {
            Write-Host "Tip: run '.\tools\INSTALL-MINICPM5-SERVICE-WIN11.ps1 -Action start -TaskName $TaskName' to start immediately."
        }
    }

    "uninstall" {
        if ($DryRun) {
            Write-Host "[dry-run] Would stop and unregister Scheduled Task '$TaskName'."
            exit 0
        }

        $task = Get-ExistingTask
        if ($null -eq $task) {
            Write-Host "[INFO] Scheduled Task '$TaskName' is not installed." -ForegroundColor Yellow
            exit 0
        }

        if ($task.State -eq "Running") {
            Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
            Write-Host "[OK] Stopped running task '$TaskName'."
        }
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "[OK] Unregistered Scheduled Task '$TaskName'." -ForegroundColor Green
    }

    "status" {
        if ($DryRun) {
            Write-Host "[dry-run] Would query Get-ScheduledTask / Get-ScheduledTaskInfo for '$TaskName' and check TCP ${BindHost}:${Port}."
            exit 0
        }

        $task = Get-ExistingTask
        if ($null -eq $task) {
            Write-Host "[INFO] Scheduled Task '$TaskName' is NOT installed." -ForegroundColor Yellow
            exit 1
        }

        $info = Get-ScheduledTaskInfo -TaskName $TaskName
        $tcpOpen = $false
        try {
            $client = New-Object System.Net.Sockets.TcpClient
            $async = $client.BeginConnect($BindHost, $Port, $null, $null)
            if ($async.AsyncWaitHandle.WaitOne(500, $false)) {
                $client.EndConnect($async)
                $tcpOpen = $true
            }
            $client.Close()
        } catch { }

        Write-Host "=== Strata MiniCPM5 Service Status ($TaskName) ===" -ForegroundColor Cyan
        Write-Host "  Task State      : $($task.State)"
        Write-Host "  Last Run Time   : $($info.LastRunTime)"
        Write-Host "  Last Result     : $($info.LastTaskResult)"
        Write-Host "  Next Run Time   : $($info.NextRunTime)"
        Write-Host "  Endpoint        : http://${BindHost}:${Port} ($(if ($tcpOpen) { 'LISTENING' } else { 'NOT LISTENING' }))"
    }

    "start" {
        if ($DryRun) {
            Write-Host "[dry-run] Would run Start-ScheduledTask -TaskName '$TaskName'."
            exit 0
        }

        $task = Get-ExistingTask
        if ($null -eq $task) {
            Write-Error "Error: Scheduled Task '$TaskName' is not installed. Run with -Action install first."
            exit 1
        }
        Start-ScheduledTask -TaskName $TaskName
        Write-Host "[OK] Started Scheduled Task '$TaskName'." -ForegroundColor Green
    }

    "stop" {
        if ($DryRun) {
            Write-Host "[dry-run] Would run Stop-ScheduledTask -TaskName '$TaskName' and terminate llama-server listening on port $Port."
            exit 0
        }

        $task = Get-ExistingTask
        if ($null -eq $task) {
            Write-Host "[INFO] Scheduled Task '$TaskName' is not installed." -ForegroundColor Yellow
            exit 0
        }

        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        Write-Host "[OK] Sent stop signal to Scheduled Task '$TaskName'."

        # Stop any child llama-server process bound to the configured port
        try {
            $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
            foreach ($c in $conns) {
                $proc = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue
                if ($null -ne $proc -and $proc.ProcessName -match "llama-server") {
                    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
                    Write-Host "[OK] Terminated $($proc.ProcessName) (PID=$($proc.Id)) on port $Port."
                }
            }
        } catch { }
    }
}
