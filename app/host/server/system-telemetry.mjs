/** Host counters. CPU sockets are measured only when their logical CPU IDs are known. */
import os from 'node:os';
import { spawn } from 'node:child_process';
import { createPowerShellLoop, endWithHost, untrackWithHost } from './windows-poll.mjs';
import { readFile, readdir } from 'node:fs/promises';
import { availableMemoryGb } from './hardware.mjs';
import { probe } from './util.mjs';

export function cpuUtilization(previous, current, ids) {
  if (!Array.isArray(previous) || !Array.isArray(current) || !Array.isArray(ids) || !ids.length) return null;
  let total = 0, idle = 0;
  for (const id of ids) {
    const before = previous[id]?.times, after = current[id]?.times;
    if (!before || !after) return null;
    const elapsed = Object.values(after).reduce((n, v) => n + v, 0) - Object.values(before).reduce((n, v) => n + v, 0);
    const idleDelta = after.idle - before.idle;
    if (!Number.isFinite(elapsed) || elapsed < 0 || !Number.isFinite(idleDelta) || idleDelta < 0) return null;
    total += elapsed;
    idle += idleDelta;
  }
  return Number.isFinite(total) && total > 0 ? Math.round(Math.max(0, Math.min(100, 100 * (1 - idle / total)))) : null;
}

export function diskRate(previous, current, time) {
  const elapsed = previous ? ((current?.at ?? time) - (previous.counters?.at ?? previous.time)) / 1000 : 0;
  if (!Number.isFinite(elapsed) || elapsed <= 0 || !current || !previous?.counters) return { readMbs: null, writeMbs: null };
  const read = current.read - previous.counters.read;
  const write = current.write - previous.counters.write;
  const readMbs = Number.isFinite(read) && read >= 0 ? read / 1024 ** 2 / elapsed : null;
  const writeMbs = Number.isFinite(write) && write >= 0 ? write / 1024 ** 2 / elapsed : null;
  return {
    readMbs: Number.isFinite(readMbs) ? readMbs : null,
    writeMbs: Number.isFinite(writeMbs) ? writeMbs : null,
  };
}

export function parseLinuxDiskCounters(raw, devices) {
  if (typeof raw !== 'string' || !Array.isArray(devices) || !devices.length) return null;
  const deviceSet = new Set(devices);
  let read = 0, write = 0, found = false;
  for (const line of raw.trim().split('\n')) {
    const fields = line.trim().split(/\s+/);
    if (!deviceSet.has(fields[2]) || fields.length < 14) continue;
    const reads = Number(fields[5]), writes = Number(fields[9]);
    if (!Number.isFinite(reads) || reads < 0 || !Number.isFinite(writes) || writes < 0) continue;
    read += reads * 512;
    write += writes * 512;
    found = true;
  }
  return found ? { read, write } : null;
}

export function parseMacDiskCounters(raw) {
  if (typeof raw !== 'string') return null;
  const reads = [...raw.matchAll(/"Bytes \(Read\)"\s*=\s*(\d+)/g)];
  const writes = [...raw.matchAll(/"Bytes \(Write\)"\s*=\s*(\d+)/g)];
  return reads.length && writes.length
    ? { read: reads.reduce((n, m) => n + Number(m[1]), 0), write: writes.reduce((n, m) => n + Number(m[1]), 0) }
    : null;
}

export function parseWindowsDiskLine(line) {
  const m = /^\s*(\d+)\s+(\d+)\s*$/.exec(String(line));
  return m ? { read: Number(m[1]), write: Number(m[2]) } : null;
}

/** The disk counters, read by one long-lived PowerShell (windows-poll.mjs; #3939). */
export function createWindowsDiskReader({ spawnFn = spawn, intervalSec = 4, maxStarts = 3, now = Date.now } = {}) {
  const safeInterval = Number.isFinite(intervalSec) && intervalSec > 0 ? intervalSec : 4;
  let latest = null;
  const script = `while($true){$d=Get-CimInstance Win32_PerfRawData_PerfDisk_PhysicalDisk -Filter "Name='_Total'";if($d){[Console]::Out.WriteLine(([string]$d.DiskReadBytesPersec)+' '+([string]$d.DiskWriteBytesPersec));[Console]::Out.Flush()};Start-Sleep -Seconds ${safeInterval}}`;
  const loop = createPowerShellLoop({
    script,
    spawnFn,
    maxStarts,
    onLine: line => {
      const parsed = parseWindowsDiskLine(line);
      if (parsed) latest = { ...parsed, at: now() };
      return !!parsed;
    },
  });
  return {
    read() { loop.start(); return latest && now() - latest.at < 5 * safeInterval * 1000 ? latest : null; },
    stop() { loop.stop(); },
    get starts() { return loop.starts; },
  };
}

let windowsReader = null;
function windowsDisks() {
  windowsReader ??= endWithHost(createWindowsDiskReader());
  return windowsReader.read();
}

/** Ends the Windows disk-counter PowerShell loop when the Monitor has been idle. */
export function stopSystemTelemetry() {
  if (windowsReader) {
    windowsReader.stop();
    untrackWithHost(windowsReader);
    windowsReader = null;
  }
}

async function disks({ windowsPoll = true } = {}) {
  try {
    if (process.platform === 'linux') {
      const [raw, devices] = await Promise.all([readFile('/proc/diskstats', 'utf8'), readdir('/sys/block')]);
      return parseLinuxDiskCounters(raw, devices.filter(d => !/^(loop|ram|dm-|md|zram)/.test(d)));
    }
    if (process.platform === 'darwin') return parseMacDiskCounters(await probe('ioreg', ['-r', '-c', 'IOBlockStorageDriver', '-l'], 1500));
    if (process.platform === 'win32') {
      if (!windowsPoll) return null;
      return windowsDisks();
    }
  } catch { /* An unsupported counter stays unavailable. */ }
  return null;
}

export function createSystemSampler() {
  let previousCpu = null, previousDisk = null, lastRate = { readMbs: null, writeMbs: null };
  return async (processors, { windowsPoll = true } = {}) => {
    const current = os.cpus(), time = Date.now();
    const cpuLoad = cpuUtilization(previousCpu, current, current.map((_, i) => i));
    const procList = Array.isArray(processors) ? processors : [];
    const cpus = procList.map(p => ({ id: p.id, utilizationPct: cpuUtilization(previousCpu, current, p.logicalIds ?? (procList.length === 1 ? current.map((_, i) => i) : [])) }));
    previousCpu = current;
    const [available, counters] = await Promise.all([
      Promise.resolve(availableMemoryGb(process.platform)).catch(() => null),
      disks({ windowsPoll }),
    ]);
    let rate = lastRate;
    if (!(counters && counters.at !== undefined && previousDisk?.counters?.at === counters.at)) {
      rate = diskRate(previousDisk, counters, time);
      previousDisk = { time, counters };
      lastRate = rate;
    }
    const total = os.totalmem() / 1024 ** 3;
    const free = Number.isFinite(available) && available >= 0 ? available : os.freemem() / 1024 ** 3;
    return {
      cpuLoad,
      cpus,
      ramUsedGb: Math.max(0, Math.min(total, total - free)),
      ramTotalGb: total,
      diskReadGbs: Number.isFinite(rate.readMbs) ? rate.readMbs / 1024 : null,
      diskWriteMbs: Number.isFinite(rate.writeMbs) ? rate.writeMbs : null,
    };
  };
}
