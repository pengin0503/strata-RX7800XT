/**
 * Windows graphics cards that nvidia-smi does not cover (AMD, Intel): their size and their load.
 *  - size: the DirectX adapter list in the registry (HKLM\SOFTWARE\Microsoft\DirectX) has a 64-bit DedicatedVideoMemory and the adapter
 *    LUID. Win32_VideoController.AdapterRAM is 32 bits and reads 0 or 4 GB for a 16 GB card (#3727, #3836).
 *  - load and memory in use: the Windows GPU performance counters (the ones Task Manager shows), read by one long-lived PowerShell and
 *    matched to the card by LUID.
 *  - temperature: the display driver's own D3DKMT adapter performance data (gdi32.dll, no vendor library, no administrator), asked for the
 *    same LUID. An AMD 7900 XTX gave the same value as ADLX at idle and under load (noctrex, #3727); the card answers in tenths of a degree.
 *    A driver that does not answer leaves the temperature "not available". Power, fan and the PCIe link stay "not available": D3DKMT gave
 *    0 for power and for the PCIe rate on that card.
 */
import { createPowerShellLoop, endWithHost, untrackWithHost } from './windows-poll.mjs';
import { utf8Script } from './powershell-utf8.mjs';

const GIB = 1024 ** 3;
const NON_ALNUM_RE = /[^a-z0-9]/g;
const VIRTUAL_RE = /virtual|remote|indirect|mirror|basic render|meta |parsec|displaylink|idd/i;
const AMD_RE = /amd|radeon/i;
const INTEL_RE = /intel/i;
const RX_7800_XT_RE = /\brx\s*7800\s*xt\b|\bgfx1101\b/i;
const GPU_COUNTER_RE = /^G\s+(luid_0x[0-9a-f]+_0x[0-9a-f]+)\s+(\d+(?:\.\d+)?)\s+(\d+)(?:\s+(-?\d+))?\s*$/i;

/** Stock RX 7800 XT (gfx1101) Windows 11 safe HIP VRAM allocation cap (14848 MiB = 14.5 GiB). */
export const RX_7800_XT_SAFE_HIP_CAP_MIB = 14848;
export const RX_7800_XT_SAFE_HIP_CAP_GB = RX_7800_XT_SAFE_HIP_CAP_MIB / 1024;
/** Ubuntu Linux ROCm RX 7800 XT (gfx1101) safe HIP VRAM caps (15360 MiB display, 15872 MiB headless). */
export const RX_7800_XT_LINUX_DISPLAY_SAFE_HIP_CAP_MIB = 15360;
export const RX_7800_XT_LINUX_HEADLESS_SAFE_HIP_CAP_MIB = 15872;

export const DX_ADAPTERS_SCRIPT = utf8Script(
  "Get-ChildItem HKLM:\\SOFTWARE\\Microsoft\\DirectX | ForEach-Object { $p = Get-ItemProperty $_.PSPath; " +
  "if ($p.Description -and $null -ne $p.AdapterLuid) { [pscustomobject]@{ Description = [string]$p.Description; VendorId = [string]$p.VendorId; " +
  "Luid = [string]$p.AdapterLuid; Dedicated = [string]$p.DedicatedVideoMemory; Software = [string]$p.SoftwareAdapter } } } | ConvertTo-Json -Compress");

/** True when a GPU name or descriptor identifies an AMD Radeon RX 7800 XT (gfx1101). */
export function isRx7800Xt(nameOrDevice) {
  if (!nameOrDevice) return false;
  if (typeof nameOrDevice === 'string') return RX_7800_XT_RE.test(nameOrDevice);
  return RX_7800_XT_RE.test(String(nameOrDevice.name ?? '')) || RX_7800_XT_RE.test(String(nameOrDevice.arch ?? ''));
}

/**
 * Resolve the RX 7800 XT (gfx1101) safe HIP VRAM cap in MiB.
 * Preserves the 14848 MiB Windows 11 default when platform is omitted or 'win32',
 * and returns 15872 MiB (headless) or 15360 MiB (display) when platform === 'linux'.
 */
export function rx7800xtSafeHipCapMib({ platform, displayAttachedOnDgpu, env } = {}) {
  if (String(platform ?? '').trim().toLowerCase() !== 'linux') {
    return RX_7800_XT_SAFE_HIP_CAP_MIB;
  }
  if (typeof displayAttachedOnDgpu === 'boolean') {
    return displayAttachedOnDgpu
      ? RX_7800_XT_LINUX_DISPLAY_SAFE_HIP_CAP_MIB
      : RX_7800_XT_LINUX_HEADLESS_SAFE_HIP_CAP_MIB;
  }
  const safeEnv = env && typeof env === 'object' ? env : {};
  const dgpuDisplay = String(safeEnv.STRATA_DGPU_DISPLAY ?? '').trim().toLowerCase();
  if (dgpuDisplay === '1' || dgpuDisplay === 'true' || dgpuDisplay === 'yes' || dgpuDisplay === 'on') {
    return RX_7800_XT_LINUX_DISPLAY_SAFE_HIP_CAP_MIB;
  }
  if (dgpuDisplay === '0' || dgpuDisplay === 'false' || dgpuDisplay === 'no' || dgpuDisplay === 'off') {
    return RX_7800_XT_LINUX_HEADLESS_SAFE_HIP_CAP_MIB;
  }
  const hasDisplay = Boolean(
    (safeEnv.DISPLAY !== undefined && safeEnv.DISPLAY !== null && String(safeEnv.DISPLAY).trim() !== '') ||
    (safeEnv.WAYLAND_DISPLAY !== undefined && safeEnv.WAYLAND_DISPLAY !== null && String(safeEnv.WAYLAND_DISPLAY).trim() !== ''),
  );
  return hasDisplay
    ? RX_7800_XT_LINUX_DISPLAY_SAFE_HIP_CAP_MIB
    : RX_7800_XT_LINUX_HEADLESS_SAFE_HIP_CAP_MIB;
}

/**
 * Compute VRAM headroom relative to the RX 7800 XT (gfx1101) safe HIP cap.
 * Defaults to 14848 MiB for Windows callers; when platform === 'linux', uses 15872 MiB (headless) / 15360 MiB (display).
 * Returns null-valued usage fields when vramUsedGb is unavailable instead of inventing 0.
 */
export function safeHipCapHeadroom(vramUsedGb, { capMib, platform, displayAttachedOnDgpu, env } = {}) {
  const defaultCapMib = rx7800xtSafeHipCapMib({ platform, displayAttachedOnDgpu, env });
  const safeCapMib = typeof capMib === 'number' && Number.isFinite(capMib) && capMib >= 0 ? capMib : defaultCapMib;
  const capGb = Math.round((safeCapMib / 1024) * 100) / 100;
  if (typeof vramUsedGb !== 'number' || !Number.isFinite(vramUsedGb) || vramUsedGb < 0) {
    return { capMib: safeCapMib, capGb, usedMib: null, headroomMib: null, headroomGb: null, utilizationPct: null, overCap: false };
  }
  const usedMib = Math.round(vramUsedGb * 1024);
  const headroomMib = safeCapMib - usedMib;
  return {
    capMib: safeCapMib,
    capGb,
    usedMib,
    headroomMib,
    headroomGb: Math.round((headroomMib / 1024) * 100) / 100,
    utilizationPct: safeCapMib > 0 ? Math.round((usedMib / safeCapMib) * 1000) / 10 : null,
    overCap: usedMib > safeCapMib,
  };
}

export const rx7800xtHeadroom = safeHipCapHeadroom;

/** luid_0x<high>_0x<low> in the spelling of the performance counters, from the registry's 64-bit number. */
export function luidName(value) {
  if (value === null || value === undefined) return null;
  const raw = String(value).trim();
  if (!raw) return null;
  try {
    const n = BigInt.asUintN(64, BigInt(raw));
    const hi = (n >> 32n).toString(16).padStart(8, '0');
    const lo = (n & 0xffffffffn).toString(16).padStart(8, '0');
    return `luid_0x${hi}_0x${lo}`;
  } catch { return null; }
}

/** The adapters the DirectX registry lists: [{ description, vendorId, luid, bytes, software }]. Never throws. */
export function parseDxAdapters(raw) {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw), rows = Array.isArray(parsed) ? parsed : [parsed];
    const out = [];
    for (const r of rows) {
      if (!r?.Description) continue;
      const sw = String(r.Software);
      const rawVendorId = Number(r.VendorId);
      const rawBytes = Number(r.Dedicated);
      out.push({
        description: String(r.Description),
        vendorId: Number.isFinite(rawVendorId) && rawVendorId > 0 ? rawVendorId : 0,
        luid: luidName(r.Luid),
        bytes: Number.isFinite(rawBytes) && rawBytes > 0 ? rawBytes : 0,
        software: sw === '1' || sw.toLowerCase() === 'true',
      });
    }
    return out;
  } catch { return []; }
}

const norm = text => String(text ?? '').toLowerCase().replace(NON_ALNUM_RE, '');

/**
 * Win32_VideoController rows + the DirectX adapter list -> the cards this app can show. A card keeps the size from the registry;
 * a display driver for a virtual monitor (no size, no known maker) is not a graphics card and is dropped.
 */
export function windowsOtherGpus(videoRows, dx) {
  const byName = new Map();
  for (const a of dx ?? []) {
    if (a.software) continue;
    const key = norm(a.description);
    let bucket = byName.get(key);
    if (!bucket) { bucket = []; byName.set(key, bucket); }
    bucket.push(a);
  }
  const out = [];
  for (const row of videoRows ?? []) {
    if (!row?.Name) continue;
    const bucket = byName.get(norm(row.Name));
    const match = bucket?.length ? bucket.shift() : null;
    const vendor = AMD_RE.test(row.Name) ? 'amd' : INTEL_RE.test(row.Name) ? 'intel' : 'unknown';
    const vramGb = match?.bytes ? Math.round((match.bytes / GIB) * 10) / 10 : 0;
    if (vendor === 'unknown' && (!vramGb || VIRTUAL_RE.test(row.Name))) continue;
    out.push({ id: String(row.PNPDeviceID), vendor, name: row.Name, vramGb, luid: match?.luid ?? null });
  }
  return out;
}

/** The temperature D3DKMT reports in tenths of a degree -> whole degrees, or null when the driver gave nothing believable. */
export function d3dkmtTemperatureC(deci) {
  const c = Number(deci) / 10;
  return Number.isFinite(c) && c > 0 && c <= 150 ? Math.round(c) : null;
}

/** One counter line: "G <luid> <load percent> <dedicated bytes in use> [<temperature in tenths of a degree>]". */
export function parseGpuCounterLine(line) {
  const m = GPU_COUNTER_RE.exec(String(line));
  if (!m) return null;
  const load = Number(m[2]);
  const memBytes = Number(m[3]);
  return {
    luid: m[1].toLowerCase(),
    utilizationPct: Number.isFinite(load) ? (load < 0 ? 0 : load > 100 ? 100 : load) : 0,
    memoryUsedGb: Number.isFinite(memBytes) && memBytes >= 0 ? memBytes / GIB : 0,
    temperatureC: d3dkmtTemperatureC(m[4]),
  };
}

/** The C# that asks D3DKMT (KMTQAITYPE_ADAPTERPERFDATA = 62, 64-byte D3DKMT_ADAPTER_PERFDATA, Temperature at byte 56) for one LUID; -1 = no answer. */
export const GPU_TEMP_CSHARP = 'using System;using System.Runtime.InteropServices;public static class StrataGpuTemp{[StructLayout(LayoutKind.Sequential)]struct Q{public uint L;public int H;public uint A;}[StructLayout(LayoutKind.Sequential)]struct Info{public uint A;public int T;public IntPtr P;public uint S;}[DllImport("gdi32.dll")]static extern int D3DKMTOpenAdapterFromLuid(ref Q q);[DllImport("gdi32.dll")]static extern int D3DKMTCloseAdapter(ref uint a);[DllImport("gdi32.dll")]static extern int D3DKMTQueryAdapterInfo(ref Info i);public static int Read(int high,uint low){Q q=new Q();q.L=low;q.H=high;if(D3DKMTOpenAdapterFromLuid(ref q)!=0)return -1;IntPtr buf=Marshal.AllocHGlobal(64);try{for(int k=0;k<64;k++)Marshal.WriteByte(buf,k,0);Info i=new Info();i.A=q.A;i.T=62;i.P=buf;i.S=64;if(D3DKMTQueryAdapterInfo(ref i)!=0)return -1;return Marshal.ReadInt32(buf,56);}finally{Marshal.FreeHGlobal(buf);uint a=q.A;D3DKMTCloseAdapter(ref a);}}}';

export function createWindowsGpuReader({ spawnFn, intervalSec = 4, maxStarts = 3, now = Date.now } = {}) {
  const safeIntervalSec = typeof intervalSec === 'number' && Number.isFinite(intervalSec) && intervalSec > 0 ? Math.max(1, Math.round(intervalSec)) : 4;
  const readings = new Map();
  const staleMs = 6 * safeIntervalSec * 1000;
  const script = utf8Script(
    `$t=$false;try{Add-Type -TypeDefinition '${GPU_TEMP_CSHARP}';$t=$true}catch{};` +
    `while($true){` +
    `$e=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine);$m=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory);` +
    `$u=@{};foreach($r in $e){if($r.Name -match '(luid_0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)_phys_\\d+_eng_\\d+_engtype_(\\w+)'){$k=$matches[1].ToLower()+'|'+$matches[2];$u[$k]=[double]$u[$k]+[double]$r.UtilizationPercentage}};` +
    `$b=@{};foreach($k in $u.Keys){$l=$k.Split('|')[0];if(-not $b.ContainsKey($l) -or $u[$k] -gt $b[$l]){$b[$l]=$u[$k]}};` +
    `foreach($r in $m){if($r.Name -match '(luid_0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)'){$l=$matches[1].ToLower();$d=-1;if($t){try{$p=$l.Split('_');$d=[StrataGpuTemp]::Read([Convert]::ToInt32($p[1].Substring(2),16),[Convert]::ToUInt32($p[2].Substring(2),16))}catch{}};[Console]::Out.WriteLine('G '+$l+' '+[math]::Round([double]$b[$l],0)+' '+$r.DedicatedUsage+' '+$d)}};` +
    `[Console]::Out.Flush();Start-Sleep -Seconds ${safeIntervalSec}}`);
  const loop = createPowerShellLoop({ script, spawnFn, maxStarts, onLine: line => {
    const parsed = parseGpuCounterLine(line);
    if (!parsed) return false;
    parsed.at = now();
    readings.set(parsed.luid, parsed);
    return true;
  } });
  return {
    read(luid) {
      loop.start();
      const r = readings.get(String(luid ?? '').toLowerCase());
      return r && now() - r.at < staleMs ? r : null;
    },
    stop() { readings.clear(); loop.stop(); },
  };
}

let shared = null;
/** The card's load and memory in use from the Windows counters; null when there is no reading. */
export function windowsGpuReading(luid) {
  if (process.platform !== 'win32' || !luid) return null;
  shared ??= endWithHost(createWindowsGpuReader());
  return shared.read(luid);
}

/** Ends the Windows GPU-counter PowerShell loop when the Monitor has been idle. */
export function stopWindowsGpu() {
  if (shared) {
    shared.stop();
    untrackWithHost(shared);
    shared = null;
  }
}
