// End a program this host started together with everything that program started (#4529 #4570).
//
// Windows: `taskkill /T` walks the tree. Linux and macOS have no such call, and signalling the child alone leaves its own children running (they are
// re-parented to init). A child started with `detached: ownGroup()` leads a process group of its own, so a signal to the negative pid reaches the
// whole group and nothing else: the group is the ownership record, no other process (a same-named one included) is ever signalled by name.
import { spawnSync } from 'node:child_process';
import { readdirSync, readFileSync } from 'node:fs';

/** The spawn option that makes a child lead its own process group on Linux and macOS (Windows needs none: taskkill /T). */
export const ownGroup = () => process.platform !== 'win32';

const validPid = pid => Number.isInteger(pid) && pid > 1;
const isDeadLinuxState = state => state === 'Z' || state === 'X' || state === 'x';

function linuxStat(pid) {
  try {
    const raw = readFileSync(`/proc/${pid}/stat`, 'utf8');
    const close = raw.lastIndexOf(')');
    if (close < 0) return null;
    const tail = raw.slice(close + 2).split(' ');
    const pgrp = Number(tail[2]);
    if (!Number.isInteger(pgrp)) return null;
    return { state: tail[0] ?? '', pgrp };
  } catch {
    return null;
  }
}

function processAlive(pid) {
  if (!validPid(pid)) return false;
  try { process.kill(pid, 0); } catch (error) { return error?.code === 'EPERM'; }
  if (process.platform === 'linux') {
    const info = linuxStat(pid);
    return !!info && !isDeadLinuxState(info.state);
  }
  return true;
}

/** Whether the group the child leads still has a live (non-zombie) member. */
export function groupAlive(child) {
  if (process.platform === 'win32' || !validPid(child?.pid)) return false;
  try { process.kill(-child.pid, 0); } catch (error) { return error?.code === 'EPERM'; }
  if (process.platform === 'linux') {
    let entries;
    try { entries = readdirSync('/proc'); } catch { return true; }
    for (const name of entries) {
      if (!/^\d+$/.test(name)) continue;
      const info = linuxStat(name);
      if (info && info.pgrp === child.pid && !isDeadLinuxState(info.state)) return true;
    }
    return false;
  }
  return true;
}

/**
 * Signal the child's whole tree once. A child that does not lead its own group (it was not started with ownGroup()) is signalled alone, which is what
 * every caller did before.
 */
export function endTree(child, signal = 'SIGTERM') {
  if (!child || !validPid(child.pid)) return;
  try {
    if (process.platform === 'win32') {
      const res = spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore', timeout: 10000 });
      if (res?.error && typeof child.kill === 'function') {
        try { child.kill(); } catch { /* already gone */ }
      }
      return;
    }
    try { process.kill(-child.pid, signal); return; } catch { /* no such group: it did not lead one, or it is gone */ }
    // A child that never started has no pid. On macOS, kill() on it right after a failed spawn signals the caller's own process group (pid 0), so
    // it is left alone: there is nothing to end.
    if (typeof child.kill === 'function') child.kill(signal);
    else process.kill(child.pid, signal);
  } catch { /* already gone */ }
}

/** SIGTERM to the tree, then SIGKILL to whatever of its group (or non-group child) is still there after `graceMs`. Returns the timer so a caller may clear it. */
export function endTreeThenKill(child, graceMs = 2000) {
  endTree(child, 'SIGTERM');
  if (process.platform === 'win32' || !validPid(child?.pid)) return null;
  const safeGraceMs = Number.isFinite(graceMs) && graceMs >= 0 ? Math.min(graceMs, 60_000) : 2000;
  let onExit = null;
  const timer = setTimeout(() => {
    if (onExit && typeof child.off === 'function') child.off('exit', onExit);
    const groupStillUp = groupAlive(child);
    if (groupStillUp) {
      try { process.kill(-child.pid, 'SIGKILL'); } catch { /* already gone */ }
      return;
    }
    if (child.exitCode === null && child.signalCode === null && processAlive(child.pid)) {
      endTree(child, 'SIGKILL');
    }
  }, safeGraceMs);
  if (typeof child.once === 'function') {
    onExit = () => {
      if (!groupAlive(child)) clearTimeout(timer);
    };
    child.once('exit', onExit);
  }
  timer.unref?.();
  return timer;
}
