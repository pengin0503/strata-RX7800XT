// Single-Flight WDDM / ROCm+CUDA VRAM Mutual-Exclusion Supervisor (Default OFF)
// Hardware target: Windows 11 / Ubuntu 24.04.5 LTS + RX 7800 XT (16 GB VRAM / 15,408 MiB WDDM budget / 14,848 MiB Safe HIP Cap)
//                  + optional secondary NVIDIA RTX 3060 (12 GB VRAM / 11,264 MiB Safe CUDA Cap) + 32 GB DDR5
// Invariants:
//   - Gated behind STRATA_WDDM_VRAM_SUPERVISOR=1 (default OFF -> zero overhead, zero child helpers)
//   - Win32 Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) prevents orphaned GPU workers on host crash
//   - 2-sample RX 7800 XT quiescence gate (<=512 MiB dedicated & <=128 MiB shared)
//   - Qwen4-only PLaMo 3 Translate 2B sidecar auto-stop whenever switching to Gemma 4 / non-Qwen4

import { spawn, spawnSync } from 'node:child_process';
import { readdirSync, readFileSync, unlinkSync } from 'node:fs';

const MIB = 1024 * 1024;
const SUBPROCESS_TIMEOUT_MS = 5000;
const SUBPROCESS_MAX_BUFFER = 4 * 1024 * 1024;

const QWEN4_RE = /qwen4/i;
const GEMMA4_RE = /gemma[-_ ]?4/i;
const DRM_CARD_RE = /^card\d+$/;
const WIN32_VRAM_QUERY_PS = '$m = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | Select-Object Name,DedicatedUsage,SharedUsage | ConvertTo-Json -Compress; Write-Output $m';

export const RX7800XT_TOTAL_VRAM_MIB = 16384;
export const RX7800XT_WDDM_BUDGET_MIB = 15408;
export const RX7800XT_SAFE_HIP_CAP_MIB = 14848;
export const RTX3060_TOTAL_VRAM_MIB = 12288;
export const RTX3060_SAFE_CUDA_CAP_MIB = 11264;

export const JOB_BRIDGE_CS = `
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class StrataJobBridge {
  [StructLayout(LayoutKind.Sequential)] struct JOBOBJECT_BASIC_LIMIT_INFORMATION {
    public long PerProcessUserTimeLimit, PerJobUserTimeLimit;
    public uint LimitFlags; public UIntPtr MinimumWorkingSetSize, MaximumWorkingSetSize;
    public uint ActiveProcessLimit; public UIntPtr Affinity; public uint PriorityClass, SchedulingClass;
  }
  [StructLayout(LayoutKind.Sequential)] struct IO_COUNTERS {
    public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount, ReadTransferCount, WriteTransferCount, OtherTransferCount;
  }
  [StructLayout(LayoutKind.Sequential)] struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
    public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
    public IO_COUNTERS IoInfo;
    public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemoryUsed, PeakJobMemoryUsed;
  }
  [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)] static extern IntPtr CreateJobObjectW(IntPtr lpAttr, string lpName);
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool SetInformationJobObject(IntPtr hJob, int infoClass, ref JOBOBJECT_EXTENDED_LIMIT_INFORMATION info, uint len);
  [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProc);
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool TerminateJobObject(IntPtr hJob, uint exitCode);
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool CloseHandle(IntPtr h);
  static readonly Dictionary<string, IntPtr> Jobs = new Dictionary<string, IntPtr>();
  public static bool Assign(string slot, uint pid) {
    Terminate(slot);
    IntPtr hJob = CreateJobObjectW(IntPtr.Zero, null);
    if (hJob == IntPtr.Zero) return false;
    var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
    info.BasicLimitInformation.LimitFlags = 0x00002000u; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (!SetInformationJobObject(hJob, 9, ref info, (uint)Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION)))) { CloseHandle(hJob); return false; }
    IntPtr hProc = OpenProcess(0x0101u, false, pid); // PROCESS_SET_QUOTA | PROCESS_TERMINATE
    if (hProc == IntPtr.Zero) { CloseHandle(hJob); return false; }
    bool ok = AssignProcessToJobObject(hJob, hProc);
    CloseHandle(hProc);
    if (!ok) { CloseHandle(hJob); return false; }
    Jobs[slot] = hJob;
    return true;
  }
  public static bool Terminate(string slot) {
    if (!Jobs.TryGetValue(slot, out IntPtr hJob)) return false;
    Jobs.Remove(slot);
    TerminateJobObject(hJob, 1u);
    CloseHandle(hJob);
    return true;
  }
  public static void TerminateAll() {
    foreach (var k in new List<string>(Jobs.Keys)) Terminate(k);
  }
}`;

let cachedJobBridgePs = null;
function getJobBridgePs() {
  if (cachedJobBridgePs === null) {
    cachedJobBridgePs = [
      'Add-Type -TypeDefinition @\'',
      JOB_BRIDGE_CS,
      '\'@',
      'while (($line = [Console]::In.ReadLine()) -ne $null) {',
      '  $parts = $line.Split(" ")',
      '  if ($parts[0] -eq "ASSIGN" -and $parts.Length -ge 3) { [void][StrataJobBridge]::Assign($parts[1], [uint32]$parts[2]) }',
      '  elseif ($parts[0] -eq "TERMINATE" -and $parts.Length -ge 2) { [void][StrataJobBridge]::Terminate($parts[1]) }',
      '  elseif ($parts[0] -eq "CLOSE") { [StrataJobBridge]::TerminateAll(); break }',
      '}',
      '[StrataJobBridge]::TerminateAll()',
    ].join('\n');
  }
  return cachedJobBridgePs;
}

function parseStrictNonNegative(value) {
  if (value === null || value === undefined || value === '' || typeof value === 'boolean' || typeof value === 'symbol') {
    return null;
  }
  const num = Number(value);
  return Number.isFinite(num) && num >= 0 ? num : null;
}

function sanitizeNonNegative(value, fallback = 0) {
  return parseStrictNonNegative(value) ?? fallback;
}

function roundTwoDecimals(value) {
  if (!Number.isFinite(value)) return 0;
  const rounded = Math.round(value * 100) / 100;
  return Object.is(rounded, -0) ? 0 : rounded;
}

export function computeVramHeadroom({
  dedicatedMiB = 0,
  sharedMiB = 0,
  safeCapMiB = RX7800XT_SAFE_HIP_CAP_MIB,
  wddmBudgetMiB = RX7800XT_WDDM_BUDGET_MIB,
  secondaryDedicatedMiB = null,
  secondarySafeCapMiB = RTX3060_SAFE_CUDA_CAP_MIB,
} = {}) {
  const cap = sanitizeNonNegative(safeCapMiB, RX7800XT_SAFE_HIP_CAP_MIB) || RX7800XT_SAFE_HIP_CAP_MIB;
  const budget = sanitizeNonNegative(wddmBudgetMiB, RX7800XT_WDDM_BUDGET_MIB) || RX7800XT_WDDM_BUDGET_MIB;
  const dedicated = roundTwoDecimals(sanitizeNonNegative(dedicatedMiB, 0));
  const shared = roundTwoDecimals(sanitizeNonNegative(sharedMiB, 0));
  const headroomMiB = roundTwoDecimals(Math.max(0, cap - dedicated));
  const utilizationPct = cap > 0 ? roundTwoDecimals(Math.min(100, (dedicated / cap) * 100)) : 0;

  const result = {
    safeCapMiB: cap,
    wddmBudgetMiB: budget,
    dedicatedMiB: dedicated,
    sharedMiB: shared,
    headroomMiB,
    utilizationPct,
    withinSafeCap: dedicated <= cap,
  };

  if (secondaryDedicatedMiB !== null && secondaryDedicatedMiB !== undefined) {
    const secCap = sanitizeNonNegative(secondarySafeCapMiB, RTX3060_SAFE_CUDA_CAP_MIB) || RTX3060_SAFE_CUDA_CAP_MIB;
    const secDed = roundTwoDecimals(sanitizeNonNegative(secondaryDedicatedMiB, 0));
    result.secondary = {
      safeCapMiB: secCap,
      dedicatedMiB: secDed,
      headroomMiB: roundTwoDecimals(Math.max(0, secCap - secDed)),
      utilizationPct: secCap > 0 ? roundTwoDecimals(Math.min(100, (secDed / secCap) * 100)) : 0,
      withinSafeCap: secDed <= secCap,
    };
  }

  return result;
}

function targetMatches(re, { model, config, arch } = {}) {
  const fields = [model, arch, config?.arch, config?.family, config?.model_name];
  let joined = '';
  let count = 0;
  for (let i = 0; i < fields.length; i++) {
    const f = fields[i];
    if (!f) continue;
    const s = String(f);
    if (re.test(s)) return true;
    joined = count === 0 ? s : `${joined} ${s}`;
    count += 1;
  }
  return count > 1 && re.test(joined);
}

export function isQwen4Target(target) {
  return targetMatches(QWEN4_RE, target);
}

export function isGemma4Target(target) {
  return targetMatches(GEMMA4_RE, target);
}

let cachedLinuxDrmCard = null;

function discoverLinuxDrmPrimaryCard() {
  try {
    const entries = readdirSync('/sys/class/drm');
    let best = null;
    for (let i = 0; i < entries.length; i++) {
      const card = entries[i];
      if (!DRM_CARD_RE.test(card)) continue;
      const dev = `/sys/class/drm/${card}/device`;
      try {
        const vendor = readFileSync(`${dev}/vendor`, 'utf8').trim().toLowerCase();
        if (vendor !== '0x1002') continue;
        const devId = readFileSync(`${dev}/device`, 'utf8').trim().toLowerCase();
        const totalBytes = Number(readFileSync(`${dev}/mem_info_vram_total`, 'utf8').trim());
        if (!Number.isFinite(totalBytes) || totalBytes <= 4 * 1024 * MIB) continue; // skip iGPU (<= 4 GiB)
        const usedPath = `${dev}/mem_info_vram_used`;
        const usedBytes = Number(readFileSync(usedPath, 'utf8').trim());
        if (!Number.isFinite(usedBytes) || usedBytes < 0) continue;
        const candidate = {
          luid: `${card}:${devId}`,
          usedPath,
          usedBytes,
          totalMiB: totalBytes / MIB,
          isRx7800Xt: devId === '0x747e',
        };
        if (!best || (candidate.isRx7800Xt && !best.isRx7800Xt) || candidate.totalMiB > best.totalMiB) {
          best = candidate;
        }
      } catch { /* card lacks sysfs vram counters */ }
    }
    return best;
  } catch { /* /sys/class/drm unavailable */ }
  return null;
}

function sampleLinuxDrmPrimaryVram() {
  if (cachedLinuxDrmCard !== null) {
    try {
      const usedBytes = Number(readFileSync(cachedLinuxDrmCard.usedPath, 'utf8').trim());
      if (Number.isFinite(usedBytes) && usedBytes >= 0) {
        return { luid: cachedLinuxDrmCard.luid, dedicatedMiB: usedBytes / MIB, sharedMiB: 0 };
      }
    } catch {
      cachedLinuxDrmCard = null;
    }
  }
  const discovered = discoverLinuxDrmPrimaryCard();
  if (!discovered) return null;
  cachedLinuxDrmCard = { luid: discovered.luid, usedPath: discovered.usedPath };
  return { luid: discovered.luid, dedicatedMiB: discovered.usedBytes / MIB, sharedMiB: 0 };
}

function sampleSecondaryNvidiaVram(spawnSyncFn) {
  try {
    const res = spawnSyncFn(
      'nvidia-smi',
      ['--query-gpu=name,memory.used,memory.total', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', windowsHide: true, timeout: SUBPROCESS_TIMEOUT_MS, maxBuffer: SUBPROCESS_MAX_BUFFER },
    );
    if (res?.error || (typeof res?.status === 'number' && res.status !== 0)) return null;
    const out = String(res?.stdout ?? '');
    let firstLine = '';
    let start = 0;
    while (start < out.length) {
      let end = out.indexOf('\n', start);
      if (end === -1) end = out.length;
      const line = out.slice(start, end).trim();
      if (line) {
        firstLine = line;
        break;
      }
      start = end + 1;
    }
    if (!firstLine) return null;
    const c1 = firstLine.indexOf(',');
    if (c1 === -1) return null;
    const c2 = firstLine.indexOf(',', c1 + 1);
    const name = firstLine.slice(0, c1).trim();
    const usedStr = (c2 === -1 ? firstLine.slice(c1 + 1) : firstLine.slice(c1 + 1, c2)).trim();
    const totalStr = c2 === -1 ? '' : firstLine.slice(c2 + 1).trim();
    const usedMiB = parseStrictNonNegative(usedStr);
    if (usedMiB === null) return null;
    const totalMiB = parseStrictNonNegative(totalStr);
    return {
      name: name || 'NVIDIA GPU',
      dedicatedMiB: usedMiB,
      totalMiB: totalMiB ?? RTX3060_TOTAL_VRAM_MIB,
    };
  } catch {
    return null;
  }
}

export function createWddmVramSupervisor({
  env = process.env,
  platform = process.platform,
  fetcher = typeof fetch === 'function' ? fetch : null,
  spawnFn = spawn,
  spawnSyncFn = spawnSync,
  sampleVramFn = null,
  sleepFn = ms => new Promise(r => setTimeout(r, ms)),
  nowFn = () => Date.now(),
} = {}) {
  const safeEnv = env && typeof env === 'object' ? env : {};
  const enabled = safeEnv.STRATA_WDDM_VRAM_SUPERVISOR === '1';
  const safeCapMiB = sanitizeNonNegative(safeEnv.STRATA_WDDM_SAFE_HIP_CAP_MIB ?? RX7800XT_SAFE_HIP_CAP_MIB, RX7800XT_SAFE_HIP_CAP_MIB) || RX7800XT_SAFE_HIP_CAP_MIB;
  const adapterMatch = String(safeEnv.STRATA_WDDM_ADAPTER_MATCH ?? 'RX 7800 XT');

  if (!enabled) {
    const emptyHeadroom = computeVramHeadroom({ dedicatedMiB: 0, sharedMiB: 0, safeCapMiB });
    return {
      enabled: false,
      safeCapMiB,
      withSingleFlight: async (_owner, fn) => fn(),
      attachEnginePid: async () => false,
      attachPlamo3Pid: async () => false,
      terminateEngineSlot: async () => false,
      stopPlamo3: async () => ({ stopped: false, reason: 'disabled' }),
      waitForVramQuiescence: async () => ({
        quiescent: true,
        skipped: true,
        headroom: { ...emptyHeadroom },
      }),
      getHeadroom: (sample = {}) => computeVramHeadroom({ ...sample, safeCapMiB }),
      status: () => ({
        enabled: false,
        safeCapMiB,
        wddmBudgetMiB: RX7800XT_WDDM_BUDGET_MIB,
        adapterMatch,
        headroom: { ...emptyHeadroom },
      }),
      shutdown: async () => {},
    };
  }

  const secondarySafeCapMiB = sanitizeNonNegative(safeEnv.STRATA_SECONDARY_CUDA_CAP_MIB ?? RTX3060_SAFE_CUDA_CAP_MIB, RTX3060_SAFE_CUDA_CAP_MIB) || RTX3060_SAFE_CUDA_CAP_MIB;
  const dedicatedMaxMiB = sanitizeNonNegative(safeEnv.STRATA_WDDM_DEDICATED_MAX_MIB ?? 512, 512);
  const sharedMaxMiB = sanitizeNonNegative(safeEnv.STRATA_WDDM_SHARED_MAX_MIB ?? 128, 128);
  const requiredSamples = Math.max(1, Math.floor(sanitizeNonNegative(safeEnv.STRATA_WDDM_QUIESCE_SAMPLES ?? 2, 2)));
  const intervalMs = Math.max(10, Math.floor(sanitizeNonNegative(safeEnv.STRATA_WDDM_QUIESCE_INTERVAL_MS ?? 500, 500)));
  const timeoutMs = Math.max(100, Math.floor(sanitizeNonNegative(safeEnv.STRATA_WDDM_QUIESCE_TIMEOUT_MS ?? 15000, 15000)));
  const plamoStopUrl = safeEnv.STRATA_PLAMO3_STOP_URL ? String(safeEnv.STRATA_PLAMO3_STOP_URL) : '';
  const plamoPidFile = safeEnv.STRATA_PLAMO3_PID_FILE ? String(safeEnv.STRATA_PLAMO3_PID_FILE) : '';

  let chain = Promise.resolve();
  let activeOwner = null;
  let lastQuiescence = null;
  let lastSample = null;
  let lastError = null;
  let lastPlamoStop = null;
  const attachedSlots = new Map();
  let jobBridge = null;

  function safeNow() {
    try {
      const ts = Number(nowFn());
      return Number.isFinite(ts) ? ts : Date.now();
    } catch {
      return Date.now();
    }
  }

  const SAFE_SLOT_RE = /^[A-Za-z0-9._-]{1,64}$/;

  function killPid(pid) {
    if (!Number.isInteger(pid) || pid <= 1) return false;
    if (platform === 'win32') {
      try {
        spawnSyncFn('taskkill', ['/PID', String(pid), '/T', '/F'], {
          stdio: 'ignore',
          windowsHide: true,
          timeout: SUBPROCESS_TIMEOUT_MS,
        });
      } catch {}
      return true;
    }
    if (pid !== process.pid) {
      try {
        process.kill(pid, 'SIGTERM');
        return true;
      } catch {
        return false;
      }
    }
    return false;
  }

  function ensureJobBridge() {
    if (platform !== 'win32') return null;
    if (jobBridge && !jobBridge.killed && jobBridge.exitCode == null) return jobBridge;
    try {
      const proc = spawnFn('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', getJobBridgePs()], {
        stdio: ['pipe', 'ignore', 'ignore'],
        windowsHide: true,
      });
      proc?.on?.('error', (err) => {
        lastError = err instanceof Error ? err.message : String(err);
        if (jobBridge === proc) jobBridge = null;
      });
      proc?.on?.('exit', () => {
        if (jobBridge === proc) jobBridge = null;
      });
      jobBridge = proc;
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
      jobBridge = null;
    }
    return jobBridge;
  }

  function withSingleFlight(owner, fn) {
    const run = async () => {
      activeOwner = owner;
      try {
        return await fn();
      } finally {
        activeOwner = null;
      }
    };
    const next = chain.then(run, run);
    chain = next.catch(() => {});
    return next;
  }

  async function attachPid(slot, pid) {
    if (typeof slot !== 'string' || !SAFE_SLOT_RE.test(slot)) return false;
    if (!Number.isInteger(pid) || pid <= 1) return false;
    attachedSlots.set(slot, pid);
    const bridge = ensureJobBridge();
    if (bridge?.stdin?.writable) {
      try {
        bridge.stdin.write(`ASSIGN ${slot} ${pid}\n`);
        return true;
      } catch (err) {
        lastError = err instanceof Error ? err.message : String(err);
      }
    }
    return false;
  }

  async function terminateSlot(slot) {
    if (typeof slot !== 'string' || !SAFE_SLOT_RE.test(slot)) return false;
    const pid = attachedSlots.get(slot);
    attachedSlots.delete(slot);
    if (jobBridge?.stdin?.writable) {
      try {
        jobBridge.stdin.write(`TERMINATE ${slot}\n`);
      } catch {}
    }
    if (Number.isInteger(pid) && pid > 1) {
      killPid(pid);
      return true;
    }
    return false;
  }

  async function stopPlamo3(reason, meta = {}) {
    let stopped = false;
    if (plamoStopUrl && fetcher) {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 2000);
      t.unref?.();
      try {
        await fetcher(plamoStopUrl, { method: 'POST', signal: ctrl.signal });
        stopped = true;
      } catch {} finally {
        clearTimeout(t);
      }
    }
    if (await terminateSlot('plamo3')) stopped = true;
    if (plamoPidFile) {
      try {
        const pid = Number(readFileSync(plamoPidFile, 'utf8').trim());
        if (Number.isInteger(pid) && pid > 1 && killPid(pid)) {
          stopped = true;
        }
        unlinkSync(plamoPidFile);
      } catch {}
    }
    lastPlamoStop = { stopped, reason, meta, at: safeNow() };
    return lastPlamoStop;
  }

  async function defaultSampleVram() {
    if (platform === 'linux') {
      const amdSample = sampleLinuxDrmPrimaryVram();
      const secondary = sampleSecondaryNvidiaVram(spawnSyncFn);
      if (amdSample) {
        return secondary
          ? { ...amdSample, secondaryDedicatedMiB: secondary.dedicatedMiB, secondaryName: secondary.name }
          : amdSample;
      }
      if (secondary) {
        return { luid: secondary.name, dedicatedMiB: secondary.dedicatedMiB, sharedMiB: 0 };
      }
      return { luid: 'linux-no-gpu-counter', dedicatedMiB: 0, sharedMiB: 0 };
    }
    if (platform !== 'win32') return { luid: 'non-win32', dedicatedMiB: 0, sharedMiB: 0 };
    try {
      const res = spawnSyncFn('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', WIN32_VRAM_QUERY_PS], {
        encoding: 'utf8',
        windowsHide: true,
        timeout: SUBPROCESS_TIMEOUT_MS,
        maxBuffer: SUBPROCESS_MAX_BUFFER,
      });
      if (res?.error || (typeof res?.status === 'number' && res.status !== 0)) {
        const msg = res?.error?.message ?? `powershell_exit_${res?.status ?? 'unknown'}`;
        lastError = msg;
        return { luid: 'unavailable', dedicatedMiB: 0, sharedMiB: 0, error: msg };
      }
      const raw = JSON.parse((res?.stdout || '[]').trim() || '[]');
      const list = (Array.isArray(raw) ? raw : raw && typeof raw === 'object' ? [raw] : []).filter((r) => r && typeof r === 'object');
      const picked = list.find(r => String(r.Name ?? '').includes(adapterMatch)) ?? list[0] ?? {};
      return {
        luid: String(picked.Name ?? 'unknown'),
        dedicatedMiB: sanitizeNonNegative(picked.DedicatedUsage ?? 0) / MIB,
        sharedMiB: sanitizeNonNegative(picked.SharedUsage ?? 0) / MIB,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      lastError = msg;
      return { luid: 'unavailable', dedicatedMiB: 0, sharedMiB: 0, error: msg };
    }
  }

  function getHeadroom(sample) {
    const src = sample ?? lastSample ?? lastQuiescence ?? {};
    return computeVramHeadroom({
      dedicatedMiB: src.dedicatedMiB ?? 0,
      sharedMiB: src.sharedMiB ?? 0,
      safeCapMiB,
      ...(src.secondaryDedicatedMiB !== undefined ? { secondaryDedicatedMiB: src.secondaryDedicatedMiB, secondarySafeCapMiB } : {}),
    });
  }

  async function waitForVramQuiescence({ reason = 'pre-load', targetModel = '' } = {}) {
    const start = safeNow();
    const sampler = sampleVramFn ?? defaultSampleVram;
    let streak = 0;
    let last = { luid: 'unknown', dedicatedMiB: Infinity, sharedMiB: Infinity };

    while (true) {
      try {
        const sampled = await sampler({ adapterMatch, reason, targetModel });
        const parsedDedicated = parseStrictNonNegative(sampled?.dedicatedMiB);
        const parsedShared = parseStrictNonNegative(sampled?.sharedMiB);
        last = {
          luid: String(sampled?.luid ?? 'unknown'),
          dedicatedMiB: parsedDedicated !== null ? parsedDedicated : Infinity,
          sharedMiB: parsedShared !== null ? parsedShared : Infinity,
          ...(sampled?.secondaryDedicatedMiB !== undefined ? { secondaryDedicatedMiB: parseStrictNonNegative(sampled.secondaryDedicatedMiB) ?? 0 } : {}),
          ...(sampled?.error ? { error: sampled.error } : {}),
        };
        lastSample = last;
      } catch (err) {
        lastError = err instanceof Error ? err.message : String(err);
        last = { luid: 'sampler-error', dedicatedMiB: Infinity, sharedMiB: Infinity, error: lastError };
        streak = 0;
      }

      if (last.dedicatedMiB <= dedicatedMaxMiB && last.sharedMiB <= sharedMaxMiB) {
        streak += 1;
        if (streak >= requiredSamples) {
          lastQuiescence = {
            ...last,
            samples: streak,
            quiescent: true,
            reason,
            targetModel,
            headroom: computeVramHeadroom({
              dedicatedMiB: last.dedicatedMiB,
              sharedMiB: last.sharedMiB,
              safeCapMiB,
              ...(last.secondaryDedicatedMiB !== undefined ? { secondaryDedicatedMiB: last.secondaryDedicatedMiB, secondarySafeCapMiB } : {}),
            }),
          };
          return lastQuiescence;
        }
      } else {
        streak = 0;
      }
      if (safeNow() - start >= timeoutMs) {
        const dedicatedStr = Number.isFinite(last.dedicatedMiB) ? last.dedicatedMiB.toFixed(1) : 'NaN';
        const sharedStr = Number.isFinite(last.sharedMiB) ? last.sharedMiB.toFixed(1) : 'NaN';
        throw new Error(
          `WDDM_VRAM_NOT_QUIESCENT: ${last.luid} dedicated=${dedicatedStr} MiB (max ${dedicatedMaxMiB}), ` +
          `shared=${sharedStr} MiB (max ${sharedMaxMiB})`
        );
      }
      await sleepFn(intervalMs);
    }
  }

  async function shutdown() {
    try { await stopPlamo3('host-shutdown'); } catch {}
    for (const slot of [...attachedSlots.keys()]) {
      try { await terminateSlot(slot); } catch {}
    }
    if (jobBridge?.stdin?.writable) {
      try { jobBridge.stdin.write('CLOSE\n'); jobBridge.stdin.end(); } catch {}
    }
    jobBridge = null;
  }

  return {
    enabled: true,
    safeCapMiB,
    withSingleFlight,
    attachEnginePid: (slot, pid) => attachPid(slot, pid),
    attachPlamo3Pid: pid => attachPid('plamo3', pid),
    terminateEngineSlot: slot => terminateSlot(slot),
    stopPlamo3,
    waitForVramQuiescence,
    getHeadroom,
    status: () => ({
      enabled: true,
      safeCapMiB,
      wddmBudgetMiB: RX7800XT_WDDM_BUDGET_MIB,
      activeOwner,
      thresholds: { dedicatedMaxMiB, sharedMaxMiB, requiredSamples, intervalMs, timeoutMs, adapterMatch },
      attachedSlots: [...attachedSlots.keys()],
      headroom: getHeadroom(),
      lastQuiescence,
      lastPlamoStop,
      lastError,
    }),
    shutdown,
  };
}
