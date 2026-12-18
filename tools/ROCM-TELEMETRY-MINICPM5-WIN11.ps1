#Requires -Version 5.1
<#
.SYNOPSIS
    Live hardware & 0-SSD telemetry watcher for MiniCPM5-15B-A2.5B + DSpark
    on AMD Radeon RX 7800 XT (gfx1101, 16 GB VRAM, 14,848 MiB / 14.50 GiB WDDM cap,
    auto-skipping Ryzen iGPU) + Ryzen 7 9700X + 32 GB DDR5 on Windows 11.

.DESCRIPTION
    Full Windows 11 parity with tools/ROCM-TELEMETRY-MINICPM5-LINUX.sh using
    Windows Performance Counters (Get-Counter) and CIM/WMI:
      - Dedicated & Shared VRAM (\GPU Adapter Memory(*)\Dedicated Usage, \Shared Usage)
        auto-selecting the discrete RX 7800 XT (gfx1101, PCI\VEN_1002&DEV_747E) and skipping Ryzen iGPU
      - System RAM used / total (Win32_OperatingSystem / \Memory\Available MBytes)
      - Pagefile usage & paging activity (\Paging File(_Total)\% Usage, Win32_PageFileUsage, \Memory\Pages Output/sec)
      - Strict 0-SSD & WDDM budget alerts:
          * Dedicated VRAM > 14.50 GiB (14,848 MiB)
          * System RAM     > 25.50 GiB (26,112 MiB)
          * Pagefile usage > 0 MiB (or Pages Output/sec > 0)
          * Shared VRAM    > 64 MiB (WDDM shared-GPU-memory paging trigger)
      - GPU utilization (\GPU Engine(*)\Utilization Percentage) + optional rocm-smi/amd-smi clocks/temp/power
      - Active STRATA_MINICPM5_* flags count (out of 12)

.EXAMPLE
    .\tools\ROCM-TELEMETRY-MINICPM5-WIN11.ps1 -Format table -Interval 1
    .\tools\ROCM-TELEMETRY-MINICPM5-WIN11.ps1 -Format jsonl -Duration 30
    .\tools\ROCM-TELEMETRY-MINICPM5-WIN11.ps1 -Format csv -Once
    .\tools\ROCM-TELEMETRY-MINICPM5-WIN11.ps1 -DryRun
#>
[CmdletBinding()]
param(
    [ValidateSet("table", "jsonl", "csv")]
    [string]$Format = "table",

    [double]$Interval = 1.0,

    [double]$Duration = 0.0,

    [switch]$Once,

    [switch]$DryRun,

    [int]$VramCapMib = 14848,

    [int]$RamCapMib = 26112,

    [int]$SharedVramAlertMib = 64
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($Interval -le 0) {
    Write-Error "Error: -Interval must be > 0"
    exit 2
}
if ($Duration -lt 0) {
    Write-Error "Error: -Duration must be >= 0"
    exit 2
}

# In -DryRun without explicit -Duration, emit a single sample and exit cleanly.
if ($DryRun -and $Duration -eq 0) {
    $Once = $true
}

$VramCapGib = [math]::Round($VramCapMib / 1024.0, 2)
$RamCapGib  = [math]::Round($RamCapMib / 1024.0, 2)

$StrataMinicpm5Flags = @(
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

$CsvFields = @(
    "timestamp",
    "dry_run",
    "gpu_name",
    "gpu_arch",
    "gpu_luid",
    "vram_dedicated_mib",
    "vram_shared_mib",
    "vram_cap_mib",
    "vram_total_mib",
    "ram_used_mib",
    "ram_cap_mib",
    "mem_total_mib",
    "pagefile_used_mib",
    "pagefile_usage_pct",
    "pages_output_per_sec",
    "zero_ssd_ok",
    "vram_alert",
    "ram_alert",
    "pagefile_alert",
    "shared_paging_alert",
    "alert_reason",
    "gpu_util_pct",
    "sclk_mhz",
    "mclk_mhz",
    "temp_edge_c",
    "temp_junction_c",
    "power_w",
    "active_flags_count",
    "total_flags"
)

function Get-ActiveFlagsCount {
    $active = 0
    foreach ($flag in $StrataMinicpm5Flags) {
        $val = [Environment]::GetEnvironmentVariable($flag)
        if (-not [string]::IsNullOrEmpty($val) -and ($val -notin @("0", "false", "False", "FALSE", "off", "OFF"))) {
            $active++
        }
    }
    return $active
}

function Find-Rx7800XtAdapter {
    <#
    .SYNOPSIS
        Locate discrete AMD RX 7800 XT (gfx1101 / PCI\VEN_1002&DEV_747E),
        explicitly skipping Ryzen 7 9700X integrated GPU (<= 4 GiB VRAM).
    #>
    $candidates = @()
    try {
        $controllers = Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop
        foreach ($vc in $controllers) {
            $pnp = [string]$vc.PNPDeviceID
            $name = [string]$vc.Name
            if ($pnp -notmatch "VEN_1002" -and $name -notmatch "AMD|Radeon") {
                continue
            }
            $vramBytes = [int64]0
            if ($null -ne $vc.AdapterRAM -and [int64]$vc.AdapterRAM -gt 0) {
                $vramBytes = [int64]$vc.AdapterRAM
            }
            # Win32_VideoController.AdapterRAM is uint32 (caps at 4 GiB); read 64-bit qwMemorySize from registry if available
            try {
                $regBase = "HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
                $subKeys = Get-ChildItem -Path $regBase -ErrorAction SilentlyContinue | Where-Object { $_.PSChildName -match '^\d{4}$' }
                foreach ($sk in $subKeys) {
                    $props = Get-ItemProperty -Path $sk.PSPath -ErrorAction SilentlyContinue
                    if ($null -ne $props -and $props.DriverDesc -eq $name -and $null -ne $props.'HardwareInformation.qwMemorySize') {
                        $qw = [int64]$props.'HardwareInformation.qwMemorySize'
                        if ($qw -gt $vramBytes) { $vramBytes = $qw }
                    }
                }
            } catch { }

            $is7800xt = ($pnp -match "DEV_747E") -or ($name -match "7800\s*XT")
            # Skip Ryzen iGPU (typically <= 4 GiB VRAM and not RX 7800 XT)
            if (-not $is7800xt -and $vramBytes -lt (8L * 1024L * 1024L * 1024L)) {
                continue
            }
            $score = if ($is7800xt) { 2 } else { 1 }
            $vramTotalMib = if ($vramBytes -ge (8L * 1024L * 1024L * 1024L)) {
                [int][math]::Floor($vramBytes / (1024.0 * 1024.0))
            } else {
                16368
            }
            $candidates += [pscustomobject]@{
                Score        = $score
                VramTotalMib = $vramTotalMib
                Name         = $name
                Arch         = if ($is7800xt) { "gfx1101" } else { "amdgpu-dgpu" }
                PnpId        = $pnp
            }
        }
    } catch {
        return $null
    }

    if ($candidates.Count -eq 0) {
        return $null
    }
    return ($candidates | Sort-Object -Property @{Expression = "Score"; Descending = $true}, @{Expression = "VramTotalMib"; Descending = $true} | Select-Object -First 1)
}

function Read-GpuPerfCounters {
    $result = [ordered]@{
        luid               = "none"
        vram_dedicated_mib = $null
        vram_shared_mib    = $null
        gpu_util_pct       = $null
    }

    try {
        $counterPaths = @(
            "\GPU Adapter Memory(*)\Dedicated Usage",
            "\GPU Adapter Memory(*)\Shared Usage"
        )
        $samples = (Get-Counter -Counter $counterPaths -ErrorAction Stop).CounterSamples

        $byLuid = @{}
        foreach ($s in $samples) {
            $inst = $s.InstanceName
            if (-not $byLuid.ContainsKey($inst)) {
                $byLuid[$inst] = @{ ded = 0.0; shr = 0.0 }
            }
            if ($s.Path -like "*\dedicated usage") {
                $byLuid[$inst].ded = [double]$s.CookedValue
            } elseif ($s.Path -like "*\shared usage") {
                $byLuid[$inst].shr = [double]$s.CookedValue
            }
        }

        if ($byLuid.Count -gt 0) {
            # Select the discrete GPU instance (highest dedicated VRAM usage; skips idle/small Ryzen iGPU)
            $bestKey = $null
            $bestDed = -1.0
            foreach ($k in $byLuid.Keys) {
                if ($byLuid[$k].ded -gt $bestDed) {
                    $bestDed = $byLuid[$k].ded
                    $bestKey = $k
                }
            }
            if ($null -ne $bestKey) {
                $result.luid               = $bestKey
                $result.vram_dedicated_mib = [int][math]::Round($byLuid[$bestKey].ded / (1024.0 * 1024.0))
                $result.vram_shared_mib    = [int][math]::Round($byLuid[$bestKey].shr / (1024.0 * 1024.0))
            }
        }
    } catch { }

    try {
        $engSamples = (Get-Counter -Counter "\GPU Engine(*)\Utilization Percentage" -ErrorAction Stop).CounterSamples
        $engineSums = @{}
        $targetLuidPrefix = $null
        if ($result.luid -match '^(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)') {
            $targetLuidPrefix = $Matches[1].ToLowerInvariant()
        }
        foreach ($s in $engSamples) {
            $inst = $s.InstanceName.ToLowerInvariant()
            if ($null -ne $targetLuidPrefix -and $inst -notlike "*$targetLuidPrefix*") {
                continue
            }
            if ($inst -match 'eng_(\d+)_engtype_(.+)$') {
                $ekey = "eng_$($Matches[1])_$($Matches[2])"
                if (-not $engineSums.ContainsKey($ekey)) { $engineSums[$ekey] = 0.0 }
                $engineSums[$ekey] += [double]$s.CookedValue
            }
        }
        if ($engineSums.Count -gt 0) {
            $maxUtil = ($engineSums.Values | Measure-Object -Maximum).Maximum
            $result.gpu_util_pct = [math]::Round([math]::Min(100.0, [double]$maxUtil), 1)
        }
    } catch { }

    return $result
}

function Read-SystemRamAndPagefile {
    $memTotalMib = 0
    $ramUsedMib = 0
    $pfUsedMib = 0
    $pfPct = 0.0
    $pagesOutPerSec = 0.0

    try {
        $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
        $totalKb = [double]$os.TotalVisibleMemorySize
        $freeKb  = [double]$os.FreePhysicalMemory
        $memTotalMib = [int][math]::Floor($totalKb / 1024.0)
        $ramUsedMib  = [int][math]::Max(0, [math]::Floor(($totalKb - $freeKb) / 1024.0))
    } catch { }

    try {
        $pfInstances = Get-CimInstance -ClassName Win32_PageFileUsage -ErrorAction Stop
        $sumUsed = 0
        foreach ($pf in $pfInstances) {
            if ($null -ne $pf.CurrentUsage) {
                $sumUsed += [int]$pf.CurrentUsage
            }
        }
        $pfUsedMib = $sumUsed
    } catch { }

    try {
        $pfCounters = (Get-Counter -Counter @(
            "\Paging File(_Total)\% Usage",
            "\Memory\Pages Output/sec"
        ) -ErrorAction Stop).CounterSamples
        foreach ($s in $pfCounters) {
            if ($s.Path -like "*\% usage") {
                $pfPct = [math]::Round([double]$s.CookedValue, 2)
            } elseif ($s.Path -like "*\pages output/sec") {
                $pagesOutPerSec = [math]::Round([double]$s.CookedValue, 1)
            }
        }
    } catch { }

    return [ordered]@{
        mem_total_mib        = $memTotalMib
        ram_used_mib         = $ramUsedMib
        pagefile_used_mib    = $pfUsedMib
        pagefile_usage_pct   = $pfPct
        pages_output_per_sec = $pagesOutPerSec
    }
}

function Read-OptionalAmdSmi {
    $out = [ordered]@{
        sclk_mhz        = $null
        mclk_mhz        = $null
        temp_edge_c     = $null
        temp_junction_c = $null
        power_w         = $null
    }
    $amdSmi = Get-Command "amd-smi" -ErrorAction SilentlyContinue
    if ($null -ne $amdSmi) {
        try {
            $raw = & $amdSmi.Source metric --json 2>$null | Out-String
            if ($raw) {
                $parsed = $raw | ConvertFrom-Json
                $entry = if ($parsed -is [System.Array]) { $parsed[0] } else { $parsed }
                if ($null -ne $entry.clock.gfx_0.clk)       { $out.sclk_mhz        = [int]$entry.clock.gfx_0.clk }
                if ($null -ne $entry.clock.mem_0.clk)       { $out.mclk_mhz        = [int]$entry.clock.mem_0.clk }
                if ($null -ne $entry.temperature.edge)      { $out.temp_edge_c     = [math]::Round([double]$entry.temperature.edge, 1) }
                if ($null -ne $entry.temperature.hotspot)   { $out.temp_junction_c = [math]::Round([double]$entry.temperature.hotspot, 1) }
                if ($null -ne $entry.power.socket_power)    { $out.power_w         = [math]::Round([double]$entry.power.socket_power, 1) }
            }
        } catch { }
    }
    return $out
}

function Collect-Sample {
    param($GpuAdapter)

    $ts = (Get-Date).ToString("yyyy-MM-ddTHH:mm:sszzz")
    $activeFlags = Get-ActiveFlagsCount

    if ($DryRun) {
        $vramDed = 14196   # 13.864 GiB (Profile 1C: Q5_K_M + DSpark + 256K OctaveKV 3-bit, 100% VRAM)
        $vramShr = 12
        $ramUsed = 11264   # 11.00 GiB DDR5
        $pfUsed  = 0
        $pfPct   = 0.0
        $pgOut   = 0.0
        $vramAlert = $vramDed -gt $VramCapMib
        $ramAlert  = $ramUsed -gt $RamCapMib
        $pfAlert   = ($pfUsed -gt 0) -or ($pgOut -gt 0)
        $shrAlert  = $vramShr -gt $SharedVramAlertMib
        $reasons = @()
        if ($vramAlert) { $reasons += "VRAM>${VramCapGib}GiB" }
        if ($ramAlert)  { $reasons += "RAM>${RamCapGib}GiB" }
        if ($pfAlert)   { $reasons += "PAGEFILE>0" }
        if ($shrAlert)  { $reasons += "SHARED_VRAM>${SharedVramAlertMib}MiB" }
        return [ordered]@{
            timestamp            = $ts
            dry_run              = $true
            gpu_name             = "AMD Radeon RX 7800 XT"
            gpu_arch             = "gfx1101"
            gpu_luid             = "luid_0x00000000_0x0001747e_phys_0"
            vram_dedicated_mib   = $vramDed
            vram_shared_mib      = $vramShr
            vram_cap_mib         = $VramCapMib
            vram_total_mib       = 16368
            ram_used_mib         = $ramUsed
            ram_cap_mib          = $RamCapMib
            mem_total_mib        = 32016
            pagefile_used_mib    = $pfUsed
            pagefile_usage_pct   = $pfPct
            pages_output_per_sec = $pgOut
            zero_ssd_ok          = (-not $vramAlert) -and (-not $ramAlert) -and (-not $pfAlert)
            vram_alert           = $vramAlert
            ram_alert            = $ramAlert
            pagefile_alert       = $pfAlert
            shared_paging_alert  = $shrAlert
            alert_reason         = if ($reasons.Count -eq 0) { "NONE" } else { $reasons -join ";" }
            gpu_util_pct         = 94.2
            sclk_mhz             = 2124
            mclk_mhz             = 1218
            temp_edge_c          = 59.0
            temp_junction_c      = 71.0
            power_w              = 188.0
            active_flags_count   = $activeFlags
            total_flags          = $StrataMinicpm5Flags.Count
        }
    }

    $mem = Read-SystemRamAndPagefile
    $gpuPerf = Read-GpuPerfCounters
    $smi = Read-OptionalAmdSmi

    $vramDed = $gpuPerf.vram_dedicated_mib
    $vramShr = $gpuPerf.vram_shared_mib

    $vramAlert = ($null -ne $vramDed) -and ($vramDed -gt $VramCapMib)
    $ramAlert  = ($mem.ram_used_mib -gt $RamCapMib)
    $pfAlert   = ($mem.pagefile_used_mib -gt 0) -or ($mem.pages_output_per_sec -gt 0)
    $shrAlert  = ($null -ne $vramShr) -and ($vramShr -gt $SharedVramAlertMib)

    $reasons = @()
    if ($vramAlert) { $reasons += "VRAM>${VramCapGib}GiB" }
    if ($ramAlert)  { $reasons += "RAM>${RamCapGib}GiB" }
    if ($pfAlert)   { $reasons += "PAGEFILE>0" }
    if ($shrAlert)  { $reasons += "SHARED_VRAM>${SharedVramAlertMib}MiB" }

    return [ordered]@{
        timestamp            = $ts
        dry_run              = $false
        gpu_name             = if ($null -ne $GpuAdapter) { $GpuAdapter.Name } else { "none" }
        gpu_arch             = if ($null -ne $GpuAdapter) { $GpuAdapter.Arch } else { "unavailable" }
        gpu_luid             = $gpuPerf.luid
        vram_dedicated_mib   = $vramDed
        vram_shared_mib      = $vramShr
        vram_cap_mib         = $VramCapMib
        vram_total_mib       = if ($null -ne $GpuAdapter) { $GpuAdapter.VramTotalMib } else { $null }
        ram_used_mib         = $mem.ram_used_mib
        ram_cap_mib          = $RamCapMib
        mem_total_mib        = $mem.mem_total_mib
        pagefile_used_mib    = $mem.pagefile_used_mib
        pagefile_usage_pct   = $mem.pagefile_usage_pct
        pages_output_per_sec = $mem.pages_output_per_sec
        zero_ssd_ok          = (-not $vramAlert) -and (-not $ramAlert) -and (-not $pfAlert)
        vram_alert           = $vramAlert
        ram_alert            = $ramAlert
        pagefile_alert       = $pfAlert
        shared_paging_alert  = $shrAlert
        alert_reason         = if ($reasons.Count -eq 0) { "NONE" } else { $reasons -join ";" }
        gpu_util_pct         = $gpuPerf.gpu_util_pct
        sclk_mhz             = $smi.sclk_mhz
        mclk_mhz             = $smi.mclk_mhz
        temp_edge_c          = $smi.temp_edge_c
        temp_junction_c      = $smi.temp_junction_c
        power_w              = $smi.power_w
        active_flags_count   = $activeFlags
        total_flags          = $StrataMinicpm5Flags.Count
    }
}

function Format-Val {
    param($Value, [string]$Suffix = "")
    if ($null -eq $Value) { return "N/A" }
    return "$Value$Suffix"
}

function Write-TableHeader {
    $hdr = "{0,-25} | {1,-11} | {2,-13} | {3,-9} | {4,-13} | {5,-8} | {6,-5} | {7,-6} | {8,-5} | {9}" -f `
        "TIMESTAMP", "GPU", "DED_VRAM(MiB)", "SHR(MiB)", "RAM(MiB)", "PF(MiB)", "0-SSD", "UTIL%", "FLAGS", "ALERT"
    Write-Output $hdr
    Write-Output ("-" * 132)
}

function Write-Sample {
    param($Sample, [bool]$First)

    if ($Format -eq "jsonl") {
        Write-Output ($Sample | ConvertTo-Json -Compress)
        return
    }

    if ($Format -eq "csv") {
        if ($First) {
            Write-Output ($CsvFields -join ",")
        }
        $cells = foreach ($k in $CsvFields) {
            $v = $Sample[$k]
            if ($null -eq $v) { "" }
            elseif ($v -is [bool]) { if ($v) { "true" } else { "false" } }
            else { "$v" -replace ",", ";" }
        }
        Write-Output ($cells -join ",")
        return
    }

    if ($First) {
        Write-TableHeader
    }
    $gpuStr  = "$($Sample.gpu_arch)"
    $vramStr = "$(Format-Val $Sample.vram_dedicated_mib)/$($Sample.vram_cap_mib)"
    $shrStr  = Format-Val $Sample.vram_shared_mib
    $ramStr  = "$($Sample.ram_used_mib)/$($Sample.ram_cap_mib)"
    $pfStr   = "$($Sample.pagefile_used_mib)"
    $zStr    = if ($Sample.zero_ssd_ok) { "OK" } else { "ALERT" }
    $uStr    = Format-Val $Sample.gpu_util_pct "%"
    $fStr    = "$($Sample.active_flags_count)/$($Sample.total_flags)"
    $aStr    = $Sample.alert_reason

    $line = "{0,-25} | {1,-11} | {2,-13} | {3,-9} | {4,-13} | {5,-8} | {6,-5} | {7,-6} | {8,-5} | {9}" -f `
        $Sample.timestamp, $gpuStr, $vramStr, $shrStr, $ramStr, $pfStr, $zStr, $uStr, $fStr, $aStr

    if (-not $Sample.zero_ssd_ok) {
        Write-Host $line -ForegroundColor Red
    } elseif ($Sample.shared_paging_alert) {
        Write-Host $line -ForegroundColor Yellow
    } else {
        Write-Output $line
    }
}

$gpuAdapter = if ($DryRun) { $null } else { Find-Rx7800XtAdapter }
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$firstRow = $true

while ($true) {
    $sample = Collect-Sample -GpuAdapter $gpuAdapter
    Write-Sample -Sample $sample -First $firstRow
    $firstRow = $false

    if ($Once) {
        break
    }
    $elapsed = $sw.Elapsed.TotalSeconds
    if ($Duration -gt 0 -and $elapsed -ge $Duration) {
        break
    }
    $sleepSec = $Interval
    if ($Duration -gt 0) {
        $sleepSec = [math]::Min($Interval, [math]::Max(0.0, $Duration - $elapsed))
    }
    if ($sleepSec -gt 0) {
        Start-Sleep -Milliseconds ([int][math]::Ceiling($sleepSec * 1000.0))
    }
}
