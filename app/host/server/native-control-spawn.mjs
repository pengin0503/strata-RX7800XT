/** Process spawning, Linux ROCm/HIP env propagation, MCP JSON-RPC transport, and update/component execution for native-control. */
import { existsSync, readFileSync, writeFileSync, renameSync, rmSync } from 'node:fs';
import { join, resolve, sep, delimiter } from 'node:path';
import { createServer } from 'node:net';
import { StringDecoder } from 'node:string_decoder';
import { installerEnvironment, UPDATE_LOCK_HELD } from './control-runtime.mjs';
import { withoutParallel, FALLBACK_NOTE } from './native-parallel.mjs';
import { saferStart } from './native-resources.mjs';
import { plainError, PHASE_TEXT, UPDATE_WAITING_FOR_LOCK, APP_UPDATER_NOT_READY, APP_CHECK_FAILED, CONTROL_UPDATED } from './update-messages.mjs';
import { engineRefusal } from './engine-version.mjs';
import { detectOsRuntimeProfile, forbiddenPresentEnvKeys } from './rx7800xt/os-runtime-profile.mjs';
import { VRAM_CAP_KEYS, explicitVramCapMiB } from './rx7800xt/vram-budget.mjs';
import { loadOptinFlags } from './rx7800xt/optin-control.mjs';
import { applyRx7800xtLinuxOptimizations } from './rx7800xt/linux-spawn-optimizer.mjs';

const MAX_MCP_BUFFER_BYTES = 16 * 1024 * 1024;
const STARTUP_WAIT_EXPIRED_RE = /startup_wait_expired|runtime operation wait expired/i;
const ACCESS_DENIED_RE = /PermissionError|access is denied|EACCES/i;
const OFFICIAL_STRATA_REMOTE_RE = /^https:\/\/github\.com\/Niko1221\/Strata(?:\.git)?\s*$/;
const CUDA_ENV_KEYS = ['CUDA_HOME', 'CUDA_PATH'];
const FORBIDDEN_SPAWN_ENV_KEYS = forbiddenPresentEnvKeys();

export function sleep(ms) {
  return new Promise(resolve => {
    const t = setTimeout(resolve, ms);
    t.unref?.();
  });
}

export function safeReadJson(path, fallback = {}) {
  try {
    const raw = readFileSync(path, 'utf8');
    const parsed = JSON.parse(raw.charCodeAt(0) === 0xFEFF ? raw.slice(1) : raw);
    if (parsed === null && fallback !== null) return fallback;
    if (Array.isArray(fallback) && !Array.isArray(parsed)) return fallback;
    if (fallback && typeof fallback === 'object' && !Array.isArray(fallback) && (!parsed || typeof parsed !== 'object' || Array.isArray(parsed))) {
      return fallback;
    }
    return parsed;
  } catch {
    return fallback;
  }
}

const CAP_KEYS_SET = new Set(VRAM_CAP_KEYS);

export function linuxRocmCapEnv(env, useProfileDefault) {
  const explicit = explicitVramCapMiB(env);
  if (explicit === null && !useProfileDefault) return {};
  const profile = detectOsRuntimeProfile({ platform: 'linux', env });
  const cap = String(Math.min(profile.vramCapMiB, explicit ?? Infinity));
  return { STRATA_VRAM_CAP_MIB: cap, STRATA_HIP_SAFE_CAP_MIB: cap };
}

/** Verified RX 7800 XT (gfx1101) Linux ROCm 10.2 optimization defaults (applied only when unset). */
export const LINUX_ROCM_RX7800XT_DEFAULTS = Object.freeze({
  HIP_FORCE_DEV_KERNARG: '1',
  HSA_NO_SCRATCH_RECLAIM: '1',
  ...linuxRocmCapEnv({}, true),
  STRATA_HIP_GRAPH: '1',
  STRATA_HIP_VMM: '0',
  STRATA_HC_Q8: '0',
  STRATA_KV_FP8: '0',
  STRATA_HIPBLASLT_TABLE: 'on',
  STRATA_HIPBLASLT_WORKSPACE_GROWTH: '1',
  STRATA_PREFILL_CPU_SHARE: '0',
  STRATA_ARENA_RAM_FALLBACK: '0',
  STRATA_SSD_KEEPALIVE: '0',
  // Verified ΔKLD=0.0 Wave S/T/U/X/AA gfx1101 speed flags
  STRATA_WMMA_SPLITK_HINTS: '1',
  STRATA_IQ3S_MT1: '1',
  STRATA_PF_KQ_OCC: '1',
  STRATA_DP4A_K_USE_DSY: '1',
  STRATA_Q8_WAVE: '1',
  STRATA_SCORES_DX_NQ16: '1',
  STRATA_QSA_PATTN_W32: '1',
  STRATA_QSA_DECODE_PERMLANE: '1',
  STRATA_RDNA3_WMMA_SWIZZLE: '1',
  STRATA_Q4_BF16_ROUTER: '1',
  STRATA_Q4_ELASTIC_MTP: '1',
  STRATA_Q4_HC_WAVE32_FUSE: '1',
  STRATA_Q4_MIXERS_WAVE32: '1',
  STRATA_Q4_MTP_WAVE32: '1',
  STRATA_Q4_PF_I8: '1',
  STRATA_MIX_PF_ASYNC_PLE: '1',
  STRATA_SYSFS_VRAM_ACCOUNTING: '1',
  STRATA_EXPERT_CACHE_PER_LAYER: '1',
  STRATA_ATTN_RDNA3_DPP: '0',
  STRATA_GDN_VGPR_VERIFY: '0',
});

const LINUX_ROCM_NON_CAP_DEFAULTS = Object.freeze(
  Object.entries(LINUX_ROCM_RX7800XT_DEFAULTS).filter(([key]) => !CAP_KEYS_SET.has(key)),
);

const DIR_EXISTS_TTL_MS = 30_000;
const DIR_EXISTS_CACHE = new Map();

function cachedDirExists(dir) {
  const now = Date.now();
  const hit = DIR_EXISTS_CACHE.get(dir);
  if (hit && now - hit.at < DIR_EXISTS_TTL_MS) return hit.ok;
  let ok = false;
  try { ok = existsSync(dir); } catch { ok = false; }
  if (DIR_EXISTS_CACHE.size >= 64) DIR_EXISTS_CACHE.delete(DIR_EXISTS_CACHE.keys().next().value);
  DIR_EXISTS_CACHE.set(dir, { at: now, ok });
  return ok;
}

/** Propagate ROCm/HIP and optional CUDA library/binary paths plus verified RX 7800 XT ROCm defaults on Linux launches without clobbering user env. */
export function linuxRocmEnv(baseEnv, { backend = null } = {}) {
  if (process.platform !== 'linux' || !baseEnv || typeof baseEnv !== 'object') return baseEnv;
  const next = { ...baseEnv };
  // Hard invariant (AGENTS.md, #7682 0-SSD guard): STRATA_DRIVE_TEMP must stay unset on every
  // launch path, including a hand-edited run config's "env". Strip all all-OS forbidden present
  // variables from the runtime profile SSOT so diagnostics and spawn cannot drift apart.
  for (let i = 0; i < FORBIDDEN_SPAWN_ENV_KEYS.length; i++) delete next[FORBIDDEN_SPAWN_ENV_KEYS[i]];
  if (baseEnv.STRATA_RX7800XT_AUTO_OPT !== '0') {
    for (let i = 0; i < LINUX_ROCM_NON_CAP_DEFAULTS.length; i++) {
      const pair = LINUX_ROCM_NON_CAP_DEFAULTS[i];
      if (next[pair[0]] === undefined) next[pair[0]] = pair[1];
    }
    // Enforce STRATA_KV_FP8=0 (unless STRATA_ALLOW_UNSAFE_FP8_KV='1') and
    // STRATA_NO_ARENA_THP='1', STRATA_HC_Q8='0', STRATA_HIP_VMM='0'.
    const forced = applyRx7800xtLinuxOptimizations({ args: [], env: next });
    Object.assign(next, forced.env);
    // Generic control processes may later launch CUDA or CPU. Only a known
    // HIP server gets the implicit cap here; Terminal also checks its backend.
    const capEnv = linuxRocmCapEnv(baseEnv, backend === 'hip');
    if (capEnv.STRATA_VRAM_CAP_MIB !== undefined) {
      next.STRATA_VRAM_CAP_MIB = capEnv.STRATA_VRAM_CAP_MIB;
      next.STRATA_HIP_SAFE_CAP_MIB = capEnv.STRATA_HIP_SAFE_CAP_MIB;
    }
    const optinFile = typeof baseEnv.STRATA_RX7800XT_OPTIN_FILE === 'string' && baseEnv.STRATA_RX7800XT_OPTIN_FILE.trim()
      ? baseEnv.STRATA_RX7800XT_OPTIN_FILE.trim()
      : undefined;
    const optinFlags = loadOptinFlags(optinFile);
    for (const key in optinFlags) {
      if (!Object.prototype.hasOwnProperty.call(optinFlags, key)) continue;
      const value = optinFlags[key];
      if ((value === '0' || value === '1') && next[key] === undefined) next[key] = value;
    }
  }
  let rocm = typeof next.ROCM_PATH === 'string' && next.ROCM_PATH.trim() ? next.ROCM_PATH.trim() : '';
  if (!rocm && cachedDirExists('/opt/rocm/core-10.2')) rocm = '/opt/rocm/core-10.2';
  if (!rocm && cachedDirExists('/opt/rocm')) rocm = '/opt/rocm';
  let cuda0 = null;
  let cudaExtra = null;
  for (let i = 0; i < CUDA_ENV_KEYS.length; i++) {
    const raw = next[CUDA_ENV_KEYS[i]];
    const val = typeof raw === 'string' ? raw.trim() : '';
    if (!val) continue;
    if (cuda0 === null) cuda0 = val;
    else if (val !== cuda0) {
      if (cudaExtra === null) cudaExtra = [val];
      else if (!cudaExtra.includes(val)) cudaExtra.push(val);
    }
  }
  if (cuda0 !== '/usr/local/cuda' && !(cudaExtra && cudaExtra.includes('/usr/local/cuda')) && cachedDirExists('/usr/local/cuda')) {
    if (cuda0 === null) cuda0 = '/usr/local/cuda';
    else {
      if (cudaExtra === null) cudaExtra = ['/usr/local/cuda'];
      else cudaExtra.push('/usr/local/cuda');
    }
  }
  if (rocm || cuda0 !== null) {
    let ldSet = null;
    let pathSet = null;
    const ensureList = (key, dir) => {
      if (!cachedDirExists(dir)) return;
      let set = key === 'PATH' ? pathSet : ldSet;
      if (!set) {
        const current = typeof next[key] === 'string' ? next[key] : '';
        set = new Set();
        if (current) {
          const parts = current.split(delimiter);
          for (let i = 0; i < parts.length; i++) if (parts[i]) set.add(parts[i]);
        }
        if (key === 'PATH') pathSet = set;
        else ldSet = set;
      }
      if (set.has(dir)) return;
      set.add(dir);
      const current = typeof next[key] === 'string' ? next[key] : '';
      next[key] = current ? `${dir}${delimiter}${current}` : dir;
    };
    if (rocm) {
      ensureList('LD_LIBRARY_PATH', join(rocm, 'lib64'));
      ensureList('LD_LIBRARY_PATH', join(rocm, 'lib'));
      ensureList('PATH', join(rocm, 'bin'));
    }
    if (cuda0 !== null) {
      ensureList('LD_LIBRARY_PATH', join(cuda0, 'lib64'));
      ensureList('LD_LIBRARY_PATH', join(cuda0, 'lib'));
      ensureList('PATH', join(cuda0, 'bin'));
    }
    if (cudaExtra !== null) {
      for (let i = 0; i < cudaExtra.length; i++) {
        const cuda = cudaExtra[i];
        ensureList('LD_LIBRARY_PATH', join(cuda, 'lib64'));
        ensureList('LD_LIBRARY_PATH', join(cuda, 'lib'));
        ensureList('PATH', join(cuda, 'bin'));
      }
    }
  }
  return next;
}

export function terminateProcess(proc, signal = 'SIGTERM') {
  if (!proc) return;
  if (process.platform !== 'win32' && Number.isInteger(proc.pid) && proc.pid > 1) {
    try { process.kill(-proc.pid, signal); return; } catch { /* group gone or not detached */ }
  }
  try { proc.kill?.(signal); } catch { /* already exited */ }
}

export async function stopProcessGracefully(proc) {
  if (!proc || proc.exitCode != null || proc.signalCode != null) return;
  await new Promise(resolve => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      proc.off?.('exit', finish);
      proc.off?.('close', finish);
      proc.off?.('error', finish);
      resolve();
    };
    const timeout = setTimeout(() => {
      terminateProcess(proc, 'SIGKILL');
      finish();
    }, 8000);
    timeout.unref?.();
    proc.once?.('exit', finish);
    proc.once?.('close', finish);
    proc.once?.('error', finish);
    terminateProcess(proc, 'SIGTERM');
  });
}

const MAX_STREAM_LINE_BUFFER = 64 * 1024;

export function attachStreamLines(stream, onLines) {
  if (!stream || typeof stream.on !== 'function') return;
  const decoder = new StringDecoder('utf8');
  let pending = '';
  let flushed = false;
  const flush = () => {
    if (flushed) return;
    flushed = true;
    const tail = (pending + decoder.end()).slice(-MAX_STREAM_LINE_BUFFER).trim();
    pending = '';
    if (tail) onLines([tail], tail);
  };
  stream.on('data', chunk => {
    const text = typeof chunk === 'string' ? chunk : decoder.write(chunk);
    if (!text) return;
    // Cap a single long line, not the whole chunk: a busy engine can batch
    // many complete startup or progress records into one read.
    pending += text;
    const lines = [];
    let start = 0, idx;
    while ((idx = pending.indexOf('\n', start)) >= 0) {
      const end = pending[idx - 1] === '\r' ? idx - 1 : idx;
      if (end > start) lines.push(pending.slice(Math.max(start, end - MAX_STREAM_LINE_BUFFER), end));
      start = idx + 1;
    }
    pending = pending.slice(Math.max(start, pending.length - MAX_STREAM_LINE_BUFFER));
    if (lines.length) onLines(lines, text);
  });
  stream.once?.('end', flush);
  stream.once?.('close', flush);
}

export function executeCommand(spawnProcess, append, cmd, args, cwd, { timeoutMs = 60000 } = {}) {
  const effectiveTimeoutMs = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : 60000;
  return new Promise((resolveRun, reject) => {
    let output = '', settled = false, killed = false, killFallback = null;
    const clearKillFallback = () => {
      if (killFallback) { clearTimeout(killFallback); killFallback = null; }
    };
    const done = (fn, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(alarm);
      fn(value);
    };
    const proc = spawnProcess(cmd, args, {
      cwd,
      detached: process.platform !== 'win32',
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    const abortProc = (reason) => {
      if (killed) return;
      killed = true;
      terminateProcess(proc, 'SIGTERM');
      if (proc.exitCode == null && proc.signalCode == null) {
        killFallback = setTimeout(() => {
          killFallback = null;
          if (proc.exitCode == null && proc.signalCode == null) terminateProcess(proc, 'SIGKILL');
        }, 2000);
        killFallback.unref?.();
      }
      if (reason) done(reject, new Error(reason));
    };
    const alarm = setTimeout(() => abortProc(`Command timed out after ${effectiveTimeoutMs}ms: ${cmd}`), effectiveTimeoutMs);
    alarm.unref?.();
    proc.stdout?.on('data', c => {
      if (killed) return;
      const chunk = Buffer.isBuffer(c) ? c.toString('utf8') : String(c ?? '');
      if (output.length < 100000) output += chunk.slice(0, 100000 - output.length);
      if (output.length >= 100000) abortProc(null);
    });
    proc.stderr?.on('data', c => {
      const chunk = Buffer.isBuffer(c) ? c.toString('utf8') : String(c ?? '');
      if (chunk) append('update', chunk.slice(0, 4096));
    });
    proc.once?.('close', clearKillFallback);
    proc.on('error', err => { clearKillFallback(); done(reject, err); });
    proc.on('exit', code => { clearKillFallback(); done(code === 0 ? resolveRun : reject, code === 0 ? output : new Error('Git could not update this installation. Open diagnostics.')); });
  });
}

export function spawnProgramProcess(spawnProcess, job, append, emit, command, args, cwd, doneSummary) {
  return new Promise((resolveRun, reject) => {
    let settled = false;
    const done = (fn, value) => {
      if (settled) return;
      settled = true;
      delete job.process;
      fn(value);
    };
    // Maintenance/setup scripts (e.g. setup.py --update) must NOT receive inference engine CLI flags.
    const env = linuxRocmEnv({ ...process.env, PYTHONUNBUFFERED: '1', PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' });
    const proc = spawnProcess(command, args, {
      cwd, windowsHide: true, detached: process.platform !== 'win32',
      stdio: ['ignore', 'pipe', 'pipe'], env,
    });
    job.process = proc;
    for (const stream of [proc.stdout, proc.stderr]) {
      attachStreamLines(stream, (lines, raw) => {
        lines.forEach(line => append(job.id, line));
        job.summary = raw.trim().slice(-500) || job.summary;
        emit();
      });
    }
    proc.on('error', err => done(reject, err));
    proc.on('exit', code => {
      if (code === 0) done(resolveRun, doneSummary !== undefined ? { summary: doneSummary } : undefined);
      else done(reject, new Error(`Operation stopped (exit ${code}). Open diagnostics for details.`));
    });
  });
}

export async function freePort(requested, modelPort, instances) {
  const configured = modelPort().port;
  const base = Number(requested ?? configured ?? 18500);
  if (!Number.isInteger(base) || base < 1024 || base > 65535) throw new Error('Choose a port from 1024 to 65535.');
  const allow8080 = Number(requested) === 8080 || configured === 8080;
  let singlePort = null;
  let usedPorts = null;
  if (instances.size === 1) {
    singlePort = instances.values().next().value?.port ?? null;
  } else if (instances.size > 1) {
    usedPorts = new Set();
    for (const inst of instances.values()) usedPorts.add(inst.port);
  }
  for (let port = base; port <= Math.min(65535, base + 20); port++) {
    if (!allow8080 && port === 8080) continue;
    if (usedPorts ? usedPorts.has(port) : (singlePort !== null && port === singlePort)) {
      if (requested) throw new Error('This private engine port is already in use. Choose another model server port in Settings → General, or stop the other program.');
      continue;
    }
    const available = await new Promise(resolveProbe => {
      const probe = createServer();
      probe.unref?.();
      probe.once('error', () => resolveProbe(false));
      probe.listen(port, '127.0.0.1', () => probe.close(() => resolveProbe(true)));
    });
    if (available) return port;
    if (requested) throw new Error('This private engine port is already in use. Choose another model server port in Settings → General, or stop the other program.');
  }
  throw new Error('No free private engine port was found. Choose another model server port in Settings → General.');
}

function parseToolResult(result) {
  if (!result || typeof result !== 'object') return {};
  let value = result.structuredContent;
  if (!value) {
    const text = result.content?.find(c => c?.type === 'text')?.text;
    try {
      const parsed = JSON.parse(text);
      value = parsed && typeof parsed === 'object' ? parsed : { summary: text };
    } catch {
      value = { summary: text };
    }
  }
  return value && typeof value === 'object' ? value : {};
}

export function createMcpClient({
  packaged, control, spawnProcess, mcpIdleMs,
  repo, python, modelPort, currentModelsFolder,
  jobs, isClosing, append, setSnapshotError, updateLog,
}) {
  let child = null, seq = 0, buffer = '', definitions = [], definitionNames = new Set(), connecting = null, installStart = null, mcpIdleTimer = null;
  const pending = new Map();

  function clearMcpIdle() {
    if (mcpIdleTimer) { clearTimeout(mcpIdleTimer); mcpIdleTimer = null; }
  }

  function hasRunningInstall() {
    if (installStart) return true;
    for (const j of jobs.values()) {
      if (j.kind === 'install' && j.state === 'running') return true;
    }
    return false;
  }

  function touchMcpIdle() {
    clearMcpIdle();
    if (!child || isClosing() || !(mcpIdleMs > 0)) return;
    mcpIdleTimer = setTimeout(() => {
      mcpIdleTimer = null;
      if (pending.size === 0 && !connecting && !hasRunningInstall()) disconnect();
      else if (child && !isClosing()) touchMcpIdle();
    }, mcpIdleMs);
    mcpIdleTimer.unref?.();
  }

  function send(method, params, timeout = 30000) {
    const effectiveTimeout = Number.isFinite(timeout) && timeout > 0 ? timeout : 30000;
    clearMcpIdle();
    return new Promise((resolveSend, reject) => {
      const proc = child;
      if (!proc || !proc.stdin || proc.stdin.destroyed || proc.stdin.writableEnded) {
        reject(new Error('Native control connection closed.'));
        return;
      }
      const id = ++seq;
      const alarm = setTimeout(() => {
        pending.delete(id);
        touchMcpIdle();
        reject(new Error('The native engine did not respond in time. Check engine logs.'));
      }, effectiveTimeout);
      alarm.unref?.();
      pending.set(id, { resolve: resolveSend, reject, alarm });
      try {
        proc.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n');
      } catch (error) {
        clearTimeout(alarm);
        pending.delete(id);
        touchMcpIdle();
        reject(error instanceof Error ? error : new Error('Native control connection closed.'));
      }
    });
  }

  function disconnect() {
    clearMcpIdle();
    const proc = child;
    child = null;
    definitions = [];
    definitionNames = new Set();
    buffer = '';
    for (const p of pending.values()) {
      clearTimeout(p.alarm);
      p.reject(new Error('Native control connection closed.'));
    }
    pending.clear();
    if (proc) {
      try { proc.stdin?.end?.(); } catch { /* ignore */ }
      terminateProcess(proc, 'SIGTERM');
      if (proc.exitCode == null && proc.signalCode == null) {
        const killTimer = setTimeout(() => {
          if (proc.exitCode == null && proc.signalCode == null) terminateProcess(proc, 'SIGKILL');
        }, 3000);
        killTimer.unref?.();
        const clearKill = () => clearTimeout(killTimer);
        proc.once?.('exit', clearKill);
        proc.once?.('close', clearKill);
        proc.once?.('error', clearKill);
      }
    }
  }

  async function connect() {
    if (isClosing()) throw new Error('The host is shutting down.');
    if (child && definitions.length) { touchMcpIdle(); return; }
    if (!connecting) connecting = startClient().finally(() => { connecting = null; });
    return connecting;
  }

  async function startClient() {
    const folder = repo();
    buffer = '';
    const py0 = packaged ? { command: control.control.python, args: [] } : python();
    const script = packaged ? join(control.control.dir, 'tools/strata_mcp.py') : join(folder, 'tools/strata_mcp.py');
    const configuredPort = modelPort().port;
    const portEnv = { ...(configuredPort ? { STRATA_MODEL_PORT: String(configuredPort) } : {}), ...(configuredPort !== 8080 ? { STRATA_NO_DEFAULT_PORT: '1' } : {}) };
    const modelsDir = currentModelsFolder();
    const modelsEnv = modelsDir ? { STRATA_MODELS_DIR: modelsDir } : {};
    const baseEnv = packaged
      ? installerEnvironment(control.control, { installDir: folder, modelPort: configuredPort })
      : { ...process.env, PYTHONUNBUFFERED: '1', PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', ...portEnv };
    const client = child = spawnProcess(
      py0.command,
      [...py0.args, script, ...(packaged ? ['--root', folder, '--src', control.control.dir] : [])],
      { cwd: packaged ? control.control.dir : folder, detached: process.platform !== 'win32', windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'], env: linuxRocmEnv({ ...baseEnv, ...modelsEnv }) },
    );
    const stdoutDecoder = new StringDecoder('utf8');
    client.stdin?.on?.('error', () => { /* handle EPIPE cleanly via exit/pending rejection */ });
    client.stdout?.on('data', chunk => {
      if (child !== client) return;
      buffer += typeof chunk === 'string' ? chunk : Buffer.isBuffer(chunk) ? stdoutDecoder.write(chunk) : String(chunk ?? '');
      if (buffer.length > MAX_MCP_BUFFER_BYTES) {
        buffer = buffer.slice(-65536);
        append('control', 'MCP stdout buffer exceeded limit; truncated malformed output.');
      }
      const lastNl = buffer.lastIndexOf('\n');
      if (lastNl < 0) return;
      const chunkText = buffer.slice(0, lastNl);
      buffer = buffer.slice(lastNl + 1);
      let start = 0, end;
      while (start <= chunkText.length) {
        end = chunkText.indexOf('\n', start);
        const rawLine = end < 0 ? chunkText.slice(start) : chunkText.slice(start, end);
        start = end < 0 ? chunkText.length + 1 : end + 1;
        const line = rawLine.trim();
        if (!line) continue;
        let message;
        try { message = JSON.parse(line); } catch { continue; }
        if (!message || typeof message !== 'object') continue;
        const p = pending.get(message.id);
        if (p) {
          clearTimeout(p.alarm);
          pending.delete(message.id);
          if (pending.size === 0) touchMcpIdle();
          if (message.error) {
            const msg = typeof message.error === 'string' ? message.error : (message.error?.message ?? 'Native control request failed.');
            p.reject(new Error(msg));
          } else {
            p.resolve(message.result);
          }
        }
      }
    });
    client.stderr?.on('data', chunk => append('control', (Buffer.isBuffer(chunk) ? chunk.toString('utf8') : String(chunk ?? '')).slice(0, 4096)));
    client.on('error', error => {
      if (child === client) { setSnapshotError(error.message); disconnect(); }
    });
    client.on('exit', () => {
      if (child === client) {
        clearMcpIdle();
        child = null;
        definitions = [];
        definitionNames = new Set();
        for (const p of pending.values()) {
          clearTimeout(p.alarm);
          p.reject(new Error('Strata control stopped. Python 3.10 or newer is required.'));
        }
        pending.clear();
      }
    });
    try {
      await send('initialize', { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'Strata UI', version: '0.1.0' } });
      if (child !== client || !client.stdin || client.stdin.destroyed || client.stdin.writableEnded) {
        throw new Error('Native control connection closed.');
      }
      client.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n');
      const listed = await send('tools/list', {});
      definitions = Array.isArray(listed?.tools) ? listed.tools : [];
      definitionNames = new Set();
      for (let i = 0; i < definitions.length; i++) {
        const dName = definitions[i]?.name;
        if (typeof dName === 'string') definitionNames.add(dName);
      }
      touchMcpIdle();
    } catch (error) {
      if (child === client) disconnect();
      throw error;
    }
  }

  async function mcpCall(name, args = {}) {
    await connect();
    if (!definitionNames.has(name)) {
      throw new Error(`This Strata installation does not support ${name}. Update the installation first.`);
    }
    const result = await send('tools/call', { name, arguments: args }, 120000);
    const value = parseToolResult(result);
    if (result?.isError) throw new Error(value?.error ?? value?.summary ?? 'Native operation failed.');
    return value;
  }

  async function quitCall(name, args, timeout) {
    if (!child || !definitions.length) {
      if (connecting) await connecting;
      else await startClient();
    }
    const result = await send('tools/call', { name, arguments: args }, timeout);
    return parseToolResult(result);
  }

  async function stopInstallForQuit() {
    const starting = installStart;
    if (starting) await Promise.race([starting.catch(() => {}), sleep(20000)]);
    for (let attempt = 1; attempt <= 3; attempt++) {
      try { await quitCall('strata_install', { cancel: true }, 15000); }
      catch (error) { updateLog(`quit: stopping the model preparation did not answer (${String(error?.message ?? error).slice(0, 200)})`); }
      try {
        const answer = await quitCall('strata_install', {}, 10000);
        if (!answer.install?.running) {
          if (attempt > 1) updateLog('quit: the model preparation is stopped');
          return true;
        }
      } catch { /* not confirmed: ask again */ }
    }
    updateLog('quit: the model preparation could not be confirmed stopped; it continues in the background and can be stopped from Settings');
    return false;
  }

  return {
    connect, disconnect, clearMcpIdle, mcpCall, quitCall, stopInstallForQuit,
    hasMcpClient: () => child !== null,
    isBusy: () => pending.size > 0 || !!connecting,
    getInstallStart: () => installStart,
    setInstallStart: promise => { installStart = promise; },
  };
}

export async function startPackagedInstance({
  control, job, args, cfg, config, entry, instance, id, work, configPath,
  drafts, noSplit, sharedSentence, parallelChoice, initialParallelNote,
  startWaitFor, startWaitCeiling, humanStartError, modelArena, getHardware,
  instances, getDefaultId, setDefaultId, emit, append,
}) {
  let startWait = startWaitFor(config, entry, args.model);
  if (!noSplit && drafts?.split === true) startWait = Math.min(startWaitCeiling(), Math.max(startWait, 600));
  if (startWait + 60 > Math.max(900, Number(cfg.engine_ready_s) || 0)) cfg.engine_ready_s = startWait + 60;
  const used = new Set();
  for (const inst of instances.values()) used.add(inst.profile);
  let slot = 1;
  while (used.has('app-' + slot)) slot++;
  instance.profile = 'app-' + slot;
  instances.set(id, instance);
  if (!getDefaultId() || !args.multiple || args._wasDefault) setDefaultId(id);
  emit();

  const splitStart = async value => {
    if (noSplit || drafts?.split !== true || typeof control.splitEngine !== 'function') return value;
    const input = join(work, id + '.layer.json'), output = join(work, id + '.split.json');
    try {
      writeFileSync(input, JSON.stringify(value, null, 2), { mode: 0o600 });
      rmSync(output, { force: true });
      const answer = await control.splitEngine({ configPath: input, outPath: output });
      if (answer?.line) { instance.splitNote = answer.line; append(id, answer.line); }
      if (answer?.split === true && answer.written) {
        const parsedSplit = JSON.parse(readFileSync(output, 'utf8'));
        if (parsedSplit && typeof parsedSplit === 'object' && !Array.isArray(parsedSplit)) return parsedSplit;
      }
    } catch { /* the layer split config stands */ }
    finally { for (const f of [input, output]) { try { rmSync(f, { force: true }); } catch { /* best effort */ } } }
    return value;
  };
  const startWith = async (value, split = true) => {
    const run = split ? await splitStart(value) : value;
    writeFileSync(configPath, JSON.stringify(run, null, 2), { mode: 0o600 });
    return control.stop(instance.profile).catch(() => {})
      .then(() => control.saveProfile(instance.profile, configPath))
      .then(() => control.start(instance.profile, { waitSeconds: startWait }));
  };
  const safeErrorText = e => {
    let out = '';
    try { out = JSON.stringify(e?.output ?? ''); } catch { out = String(e?.output ?? ''); }
    return String(e?.message ?? e ?? '') + out;
  };
  const stillLoading = async e => {
    if (!STARTUP_WAIT_EXPIRED_RE.test(safeErrorText(e))) return false;
    if (!instance.profile || typeof control.status !== 'function' || job.state !== 'running') return false;
    try { const st = await control.status(instance.profile); return st?.state === 'starting' || st?.state === 'ready'; } catch { return false; }
  };

  let retried = null, adopted = false, parallelNote = initialParallelNote;
  let started = startWith(cfg);
  started.then(() => append(id, 'Strata Control reports the engine is ready.'), error => { append(id, error?.message ?? String(error)); });
  try {
    await started;
  } catch (firstError) {
    let error = firstError;
    const isAccess = e => ACCESS_DENIED_RE.test(safeErrorText(e));
    if (isAccess(error) && typeof control.repairAccess === 'function' && job.state === 'running') {
      await control.repairAccess();
      append(id, 'Strata repaired access to its own files; starting again.');
      try { await startWith(cfg); started = Promise.resolve(); error = null; } catch (again) { error = again; }
    }
    if (error && await stillLoading(error)) { adopted = true; error = null; }
    if (error && sharedSentence && !isAccess(error)) {
      instance.status = 'error'; instance.error = sharedSentence; emit(); throw new Error(sharedSentence);
    }
    if (error) {
      const said = humanStartError(error);
      if (isAccess(error)) { instance.status = 'error'; instance.error = said; emit(); throw new Error(said); }
      const allowed = args.retrySafer !== false && job.state === 'running';
      const safer = allowed ? saferStart(cfg, getHardware(), modelArena(args.model), said) : null;
      const dropParallel = allowed && cfg.parallel > 1 && !parallelChoice?.explicit;
      if (!safer && !dropParallel) { instance.status = 'error'; instance.error = said; emit(); throw new Error(said); }
      let retryConfig = safer ? safer.config : cfg;
      if (dropParallel) retryConfig = withoutParallel(retryConfig);
      const words = safer ? safer.words : FALLBACK_NOTE;
      const detail = [safer?.detail, dropParallel ? 'one request at a time' : null].filter(Boolean).join('; ');
      retried = { words, detail };
      if (dropParallel) { instance.parallel = 1; if (!safer) parallelNote = FALLBACK_NOTE; }
      append(id, `The first start stopped (${said}). Starting once more: ${detail}`);
      job.summary = words; job.details = [said, `Second try: ${detail}`]; instance.notice = words; emit();
      delete instance.splitNote;
      try {
        await startWith(retryConfig, false);
        append(id, 'Strata Control reports the engine is ready (second try).');
      } catch (second) {
        if (await stillLoading(second)) adopted = true;
        else {
          const said2 = humanStartError(second);
          instance.status = 'error'; instance.error = said2; emit();
          throw new Error(instance.error);
        }
      }
    }
  }
  return { startWait, retried, adopted, parallelNote };
}

export function createUpdateRunner({
  directory, resumePath, packaged, control, appUpdater, appUpdaterDownload,
  COMPONENT_KINDS, NO_INSTALL, lockWaitMs, lockPollMs,
  spawnProcess, beforeUpdate, afterUpdate,
  instances, jobs, getDefaultId, setDefaultId, isClosing,
  getSnapshot, getState, emit, append, updateLog, thisAppVersion,
  repo, python, venvPython, record, previousEngine, externalRunning,
  dropFailedInstances, unload, refresh, invalidateDiskSpace, resetSourceCache,
  resetDflash2, resetLastRead, mcp, repairAllControlPaths, normalizeLoadArgs,
  operation, updateSummary,
}) {
  const RESUME_MAX_AGE_MS = 2 * 60 * 60 * 1000;
  const componentKindsSet = new Set(COMPONENT_KINDS);
  const appInstalledFor = new Set();
  let stoppedForUpdate = null;

  function captureResumeSnapshot() {
    if (instances.size === 0) return null;
    const list = [];
    for (const i of instances.values()) {
      if (i.status !== 'ready' && i.status !== 'loading') continue;
      const entry = i.loadArgs ?? normalizeLoadArgs({
        model: i.model,
        resourceProfile: i.resourceProfile ?? undefined,
        vision: i.vision ? 'yes' : 'no',
        gpus: i.gpus?.length ? i.gpus : undefined,
      }, i.port);
      if (entry) list.push(entry);
    }
    if (!list.length) return null;
    return { version: 1, createdAt: new Date().toISOString(), defaultModel: instances.get(getDefaultId())?.model ?? list[0].model, instances: list };
  }

  function writeUpdateResume() {
    const snap = captureResumeSnapshot();
    if (!snap) { try { rmSync(resumePath, { force: true }); } catch {} return null; }
    try {
      const temp = resumePath + '.tmp';
      writeFileSync(temp, JSON.stringify(snap, null, 2), { mode: 0o600 });
      renameSync(temp, resumePath);
      return snap;
    } catch { return snap; }
  }

  function consumeUpdateResume() {
    if (!existsSync(resumePath)) return null;
    const snap = safeReadJson(resumePath, null);
    try { rmSync(resumePath, { force: true }); } catch {}
    if (!snap || !Array.isArray(snap.instances) || !snap.instances.length) return null;
    const age = Date.now() - Date.parse(String(snap.createdAt ?? ''));
    if (!Number.isFinite(age) || age < 0 || age > RESUME_MAX_AGE_MS) return null;
    return snap;
  }

  async function reloadFromResumeSnapshot(snap) {
    if (!snap?.instances?.length) return;
    const snapshot = getSnapshot();
    const readyModels = new Set();
    for (const m of snapshot.installed?.models ?? []) {
      if (m?.ready && m.model) readyModels.add(m.model);
    }
    for (let idx = 0; idx < snap.instances.length; idx++) {
      const entry = snap.instances[idx];
      if (!entry?.model || isClosing()) break;
      if (!readyModels.has(entry.model) || engineRefusal(snapshot.catalog, entry.model, snapshot.engineInfo)) continue;
      try {
        const job = operation('load', { ...entry, multiple: idx > 0 });
        const deadline = Date.now() + 600000;
        while (Date.now() < deadline && !isClosing()) {
          const cur = jobs.get(job.id);
          if (!cur || cur.state !== 'running') break;
          await sleep(400);
        }
      } catch (error) {
        updateLog(`post-update model resume skipped ${entry.model}: ${String(error?.message ?? error).slice(0, 200)}`);
      }
    }
    if (snap.defaultModel) {
      let match = null;
      for (const i of instances.values()) {
        if (i.model === snap.defaultModel && i.status === 'ready') { match = i; break; }
      }
      if (match) { setDefaultId(match.id); emit(); }
    }
  }

  async function program(job, args) {
    if (job.kind !== 'update-strata') return programRun(job, args);
    if (args?.seamless === true) {
      let paused = false;
      const pauseAgentsOnce = async () => {
        if (paused) return;
        await beforeUpdate();
        paused = true;
        if (isClosing() || job.state !== 'running') throw new Error('The Strata update was cancelled.');
      };
      try { return await programRun(job, { ...args, pauseAgentsOnce }); }
      finally {
        if (appInstalledFor.delete(job.id)) updateLog('the app installer took over; agent work stays paused until the restart');
        else if (paused) { try { await afterUpdate(); } catch (error) { updateLog(`could not resume agent work after the update: ${String(error?.message ?? error).slice(0, 200)}`); } }
      }
    }
    try {
      await beforeUpdate();
      if (isClosing() || job.state !== 'running') throw new Error('The Strata update was cancelled.');
      return await programRun(job, args);
    } finally {
      if (appInstalledFor.delete(job.id)) updateLog('the app installer took over; agent work stays paused until the restart');
      else { try { await afterUpdate(); } catch (error) { updateLog(`could not resume agent work after the update: ${String(error?.message ?? error).slice(0, 200)}`); } }
    }
  }

  async function programRun(job, args) {
    if (packaged) return componentProgram(job, args);
    if (externalRunning().length) throw new Error('Stop the native server running outside this UI before changing engine files.');
    await dropFailedInstances();
    const snapshot = getSnapshot();
    if (job.kind === 'update-strata' && args?.seamless === true) {
      const folder = repo();
      const status = await executeCommand(spawnProcess, append, 'git', ['status', '--porcelain'], folder);
      if (status.trim()) throw new Error('This Strata checkout has local edits. Save or commit them before updating.');
      const remote = await executeCommand(spawnProcess, append, 'git', ['remote', 'get-url', 'origin'], folder);
      if (!OFFICIAL_STRATA_REMOTE_RE.test(remote)) throw new Error('The native installation must use the official Strata repository to update here.');
      job.step = 'downloading'; job.summary = 'Downloading update…'; emit();
      await executeCommand(spawnProcess, append, 'git', ['fetch', 'origin'], folder);
      job.step = 'applying'; job.summary = 'Pausing model and applying update…'; emit();
      const savedResume = writeUpdateResume();
      let unloaded = false;
      try {
        if (typeof args.pauseAgentsOnce === 'function') await args.pauseAgentsOnce();
        if (instances.size) { unloaded = true; for (const id of [...instances.keys()]) await unload(id, true); }
        await executeCommand(spawnProcess, append, 'git', ['pull', '--ff-only'], folder);
        const { command, args: prefix } = python();
        await spawnProgramProcess(spawnProcess, job, append, emit, command, [...prefix, join(folder, 'setup.py'), '--update'], folder);
        try { rmSync(resumePath, { force: true }); } catch {}
        resetLastRead(); await refresh(true).catch(() => {});
        if (savedResume) { job.summary = 'Reloading your model…'; emit(); await reloadFromResumeSnapshot(savedResume); }
        return { summary: 'Strata is updated.', result: { reloadWindow: true } };
      } catch (error) {
        try { rmSync(resumePath, { force: true }); } catch {}
        if (unloaded && savedResume) await reloadFromResumeSnapshot(savedResume).catch(() => {});
        throw error;
      }
    }
    if (instances.size) throw new Error('Unload native models before changing engine files.');
    const folder = repo();
    let { command, args: prefix } = python(), argv;
    if (job.kind === 'calibrate' || job.kind === 'tune') {
      if (!getState().capabilities.calibration) throw new Error('This installation calibrates NVIDIA GPUs only. Use the short benchmark on other devices.');
      const model = args.model ?? snapshot.installed?.models?.[0]?.model;
      const chosen = record(model);
      if (!chosen.entry.ready) throw new Error('Prepare this model before calibrating.');
      command = venvPython(folder); prefix = [];
      if (!existsSync(command)) throw new Error('Prepare the Python environment first.');
      argv = ['-c', 'import sys; from pathlib import Path; import setup; sys.exit(0 if setup.calibrate_config(Path(sys.argv[1])) else 1)', chosen.path];
    } else if (job.kind === 'rollback') {
      if (!previousEngine()) throw new Error('No saved previous engine is available.');
      argv = [join(folder, 'setup.py'), '--rollback-engine'];
    } else if (job.kind === 'update-engine') {
      if (!snapshot.installed?.models?.length) throw new Error('Prepare a model first. Its installer downloads the matching engine.');
      argv = [join(folder, 'setup.py'), '--update'];
    } else if (job.kind === 'update-strata') {
      const status = await executeCommand(spawnProcess, append, 'git', ['status', '--porcelain'], folder);
      if (status.trim()) throw new Error('This Strata checkout has local edits. Save or commit them before updating.');
      const remote = await executeCommand(spawnProcess, append, 'git', ['remote', 'get-url', 'origin'], folder);
      if (!OFFICIAL_STRATA_REMOTE_RE.test(remote)) throw new Error('The native installation must use the official Strata repository to update here.');
      await executeCommand(spawnProcess, append, 'git', ['pull', '--ff-only'], folder);
      argv = [join(folder, 'setup.py'), '--update'];
    } else {
      throw new Error('Unsupported native operation.');
    }
    const doneSummary = job.kind === 'calibrate' ? 'Calibration complete. Native settings were saved.' : 'Native installation updated.';
    return spawnProgramProcess(spawnProcess, job, append, emit, command, [...prefix, ...argv], folder, doneSummary);
  }

  async function componentProgram(job, args = {}) {
    if (!componentKindsSet.has(job.kind) || typeof control.update !== 'function') throw new Error(NO_INSTALL);
    repairAllControlPaths();
    await dropFailedInstances();
    if (instances.size && !(job.kind === 'update-engine' && args.stopModel === true) && !(job.kind === 'update-strata' && args.seamless === true)) {
      throw new Error('Unload native models before changing engine files.');
    }
    job.abort = new AbortController();
    const subject = job.kind === 'update-strata' ? 'Strata' : 'engine';
    try { return await withUpdateLock(job, () => componentSteps(job, subject, args)); }
    catch (error) {
      updateLog(`${job.kind} failed: ${String(error?.message ?? error).slice(0, 400)}`);
      throw error?.details !== undefined && error.message ? error : plainError(error, subject, args?.firstRun === true ? 'Continue' : undefined);
    }
  }

  async function withUpdateLock(job, run) {
    const until = Date.now() + lockWaitMs;
    for (;;) {
      try { return await run(); }
      catch (error) {
        const isBusy = error?.code === 'update_busy' || UPDATE_LOCK_HELD.test(String(error?.message ?? ''));
        if (!isBusy || Date.now() >= until || job.state !== 'running' || job.abort?.signal.aborted) throw error;
        job.summary = UPDATE_WAITING_FOR_LOCK; emit();
        await sleep(lockPollMs);
        if (job.state !== 'running') throw error;
      }
    }
  }

  async function firstRunControl(job, onEvent) {
    try { await control.update({ engine: false, control: true, onEvent, signal: job.abort.signal }); updateLog('first run: Control updated'); }
    catch (error) { updateLog(`first run: the Control update did not finish: ${String(error?.message ?? error).slice(0, 300)}`); return; }
    switchControl();
  }

  function switchControl() {
    try {
      if (instances.size || mcp.isBusy() || typeof control.reload !== 'function') return false;
      for (const j of jobs.values()) {
        if (j.state === 'running' && !componentKindsSet.has(j.kind)) return false;
      }
      const before = control.control.dir;
      if (!control.reload()) return false;
      mcp.disconnect(); resetSourceCache(); invalidateDiskSpace(); resetLastRead(); resetDflash2();
      updateLog(`now using Strata Control ${control.version ?? '?'} (${control.control.dir}, was ${before})`);
      return true;
    } catch (error) { updateLog(`Control switch skipped: ${String(error?.message ?? error).slice(0, 200)}`); return false; }
  }

  async function componentSteps(job, _subject, args = {}) {
    const onEvent = event => {
      if (event?.event === 'progress') { job.summary = `Downloading: ${event.percent}%`; job.result = { install: { step: job.summary, download: { file: event.label, percent: event.percent } } }; }
      else if (event?.event === 'phase' && PHASE_TEXT[event.phase]) job.summary = PHASE_TEXT[event.phase];
      else if (event?.event === 'waiting') job.summary = 'Waiting for the running model to stop…';
      emit();
    };
    updateLog(`${job.kind} started (app ${thisAppVersion() ?? 'unknown'})`);
    if (job.kind === 'install-engine-file') {
      if (typeof args.path !== 'string' || !args.path) throw new Error('Choose the engine file first.');
      let done;
      try { done = await control.installEngineFile(args.path, { onEvent, signal: job.abort.signal }); }
      finally {
        try {
          const own = resolve(directory, 'incoming-engine') + sep;
          if (resolve(args.path).startsWith(own)) rmSync(args.path, { force: true });
        } catch { /* leftover is harmless */ }
      }
      return { summary: updateSummary(done) === 'Everything is already up to date.' ? (done.results?.[0]?.note ?? 'Nothing was changed.') : updateSummary(done), result: done };
    }
    if (job.kind === 'rollback') {
      const done = await control.rollbackEngine();
      return { summary: 'The previous engine is back. Your models and settings are unchanged.', result: done };
    }
    if (job.kind === 'update-engine') {
      const gate = args.stopModel === true && instances.size ? updateGate(job) : null;
      try {
        const done = await control.update({ engine: true, control: false, force: true, stopModel: !!gate, onEvent: gate ? e => { onEvent(e); gate.event(e); } : onEvent, signal: job.abort.signal });
        gate?.finish(true);
        if (args.firstRun === true && args.withControl === true && !gate) await firstRunControl(job, onEvent);
        return { summary: updateSummary(done), result: done };
      } catch (error) {
        gate?.finish(false);
        if (gate?.refusal) throw Object.assign(new Error(gate.refusal), { details: `Running outside this app: ${gate.outside.join(', ')}` });
        throw error;
      }
    }
    if (job.kind === 'update-strata' && args.seamless === true) {
      job.step = 'downloading'; job.summary = 'Downloading update…'; emit();
      const notes = [];
      const engineWaiting = !!getSnapshot().engine?.updateAvailable?.engine;
      let verdict = { available: false }, checkProblem = null;
      if (appUpdater) {
        try { verdict = await appUpdater.check(); }
        catch (error) {
          if (job.abort.signal.aborted) throw error;
          const unavailable = error?.code === 'app-update-unavailable';
          checkProblem = unavailable ? 'the app updater is not available' : 'the check did not work';
          updateLog(`app check: ${checkProblem} (${String(error?.message ?? error).slice(0, 300)})`);
          if (unavailable && appUpdater.unavailable) notes.push(appUpdater.unavailable);
          else notes.push(unavailable ? APP_UPDATER_NOT_READY : APP_CHECK_FAILED);
        }
        if (!checkProblem) updateLog(`app check: ${verdict.available ? `version ${verdict.version} is available` : 'no newer app version'}`);
        if (verdict.available && typeof appUpdaterDownload === 'function') {
          await appUpdaterDownload({
            signal: job.abort.signal,
            onProgress: p => {
              const total = Number(p?.total);
              const downloaded = Number(p?.downloaded);
              if (Number.isFinite(total) && total > 0 && Number.isFinite(downloaded)) {
                const pct = Math.max(0, Math.min(100, Math.round(100 * downloaded / total)));
                job.summary = `Downloading update: ${pct}%`;
                job.result = { install: { step: job.summary, download: { file: 'Strata app', percent: pct } } };
                emit();
              }
            },
          });
        }
      }
      job.step = 'applying'; job.summary = 'Pausing model and applying update…'; emit();
      const savedResume = writeUpdateResume();
      let unloaded = false;
      try {
        if (typeof args.pauseAgentsOnce === 'function') await args.pauseAgentsOnce();
        if (instances.size) { unloaded = true; for (const id of [...instances.keys()]) await unload(id, true); }
        const done = await control.update({ engine: false, control: true, onEvent, signal: job.abort.signal });
        updateLog(`Control step finished (seamless): ${updateSummary(done)}`);
        const controlChanged = (done.results ?? []).some(x => x.status === 'updated');
        if (controlChanged || !notes.length) notes.unshift(updateSummary(done));
        if (engineWaiting) {
          const engDone = await control.update({ engine: true, control: false, force: true, onEvent, signal: job.abort.signal });
          done.results = [...(done.results ?? []), ...(engDone.results ?? [])];
        }
        switchControl();
        if (verdict.available && appUpdater) {
          job.appUpdateFrom = thisAppVersion(); job.appUpdateTo = verdict.version ?? null; emit();
          updateLog(`app update to ${verdict.version ?? '?'} applying; the installer will restart Strata`);
          const applyFn = typeof appUpdater.apply === 'function' ? appUpdater.apply : appUpdater.install;
          await applyFn({ signal: job.abort.signal, onProgress: p => { const total = Number(p?.total); const downloaded = Number(p?.downloaded); if (Number.isFinite(total) && total > 0 && Number.isFinite(downloaded)) { const pct = Math.max(0, Math.min(100, Math.round(100 * downloaded / total))); job.summary = `Applying update: ${pct}%`; emit(); } } });
          appInstalledFor.add(job.id);
          if (notes[0] === CONTROL_UPDATED) notes[0] = 'Strata is updated.';
          notes.push('The app update is installed. Strata will restart.');
          return { summary: notes.filter(Boolean).join(' '), result: done };
        }
        try { rmSync(resumePath, { force: true }); } catch {}
        resetLastRead(); await refresh(true).catch(() => {});
        if (savedResume && unloaded) { job.summary = 'Reloading your model…'; emit(); await reloadFromResumeSnapshot(savedResume); }
        if (!controlChanged && !engineWaiting && !verdict.available) return { summary: notes.filter(Boolean).join(' '), result: done };
        return { summary: updateSummary(done) === 'Everything is already up to date.' ? notes.filter(Boolean).join(' ') : updateSummary(done), result: { ...done, reloadWindow: true } };
      } catch (error) {
        if (!appInstalledFor.has(job.id)) {
          try { rmSync(resumePath, { force: true }); } catch {}
          if (unloaded && savedResume) await reloadFromResumeSnapshot(savedResume).catch(() => {});
        }
        throw error;
      }
    }
    const done = await control.update({ engine: false, control: true, onEvent, signal: job.abort.signal });
    updateLog(`Control step finished: ${updateSummary(done)}`);
    const notes = [updateSummary(done)];
    if (appUpdater) {
      job.summary = 'Looking for a new version of the app…'; emit();
      let verdict;
      const controlChanged = (done.results ?? []).some(x => x.status === 'updated');
      let checkProblem = null;
      try { verdict = await appUpdater.check(); }
      catch (error) {
        if (job.abort.signal.aborted) throw error;
        verdict = { available: false };
        const unavailable = error?.code === 'app-update-unavailable';
        checkProblem = unavailable ? 'the app updater is not available' : 'the check did not work';
        updateLog(`app check: ${checkProblem} (${String(error?.message ?? error).slice(0, 300)})`);
        if (unavailable && appUpdater.unavailable) notes.push(appUpdater.unavailable);
        else if (!controlChanged) { notes.length = 0; notes.push(unavailable ? APP_UPDATER_NOT_READY : APP_CHECK_FAILED); }
      }
      if (!checkProblem) updateLog(`app check: ${verdict.available ? `version ${verdict.version} is available` : 'no newer app version'}`);
      if (verdict.available) {
        job.appUpdateFrom = thisAppVersion(); job.appUpdateTo = verdict.version ?? null; emit();
        updateLog(`app update to ${verdict.version ?? '?'} starting; the installer will end this app`);
        await appUpdater.install({
          signal: job.abort.signal,
          onProgress: p => {
            const total = Number(p?.total);
            const downloaded = Number(p?.downloaded);
            if (Number.isFinite(total) && total > 0 && Number.isFinite(downloaded)) {
              const pct = Math.max(0, Math.min(100, Math.round(100 * downloaded / total)));
              job.summary = `Downloading the app update: ${pct}%`;
              job.result = { install: { step: job.summary, download: { file: 'Strata app', percent: pct } } };
              emit();
            }
          },
        });
        appInstalledFor.add(job.id);
        if (notes[0] === CONTROL_UPDATED) notes[0] = 'Strata is updated.';
        notes.push('The app update is installed. Strata will restart.');
      }
    }
    return { summary: notes.filter(Boolean).join(' '), result: done };
  }

  function updateGate(job) {
    const mine = new Map();
    for (const i of instances.values()) if (i.profile) mine.set(i.profile, i);
    const stopped = [];
    const gate = {
      refusal: null,
      event(e) {
        if (e?.event !== 'models') return;
        const models = Array.isArray(e.models) ? e.models : [];
        const label = m => mine.get(m.profile)?.label ?? m.name ?? 'The model';
        if (e.phase === 'consent') {
          const other = models.filter(m => !mine.has(m.profile));
          if (other.length) {
            gate.refusal = 'A model that was not started from this app is running, so nothing was changed. Stop it, then update the engine again.';
            gate.outside = other.map(label);
            job.abort.abort();
            return;
          }
          job.step = 'getting-ready'; job.models = models.map(label);
          job.summary = `Getting the new engine ready. ${job.models.join(' and ')} keeps running until it is ready.`;
        } else if (e.phase === 'stopping') {
          for (const m of models) { const i = mine.get(m.profile); if (i) i.status = 'unloading'; }
          job.step = 'stopping'; job.models = models.map(label);
          job.summary = `Stopping ${job.models.join(' and ')}. Answers in progress finish first.`;
        } else if (e.phase === 'stopped') {
          for (const m of models) {
            const i = mine.get(m.profile);
            if (i && instances.get(i.id) === i) {
              instances.delete(i.id);
              stopped.push(i);
              if (getDefaultId() === i.id) setDefaultId(instances.keys().next().value ?? null);
            }
          }
          job.step = 'stopped'; job.models = models.map(label);
          job.summary = `${job.models.join(' and ')} stopped. Updating the engine…`;
        }
        emit();
      },
      finish(updated) {
        stoppedForUpdate = stopped.length ? { updated, at: new Date().toISOString(), instances: stopped } : null;
        emit();
      },
    };
    return gate;
  }

  return {
    captureResumeSnapshot, writeUpdateResume, consumeUpdateResume, reloadFromResumeSnapshot,
    program, programRun, componentProgram, switchControl,
    getStoppedForUpdate: () => stoppedForUpdate,
    clearStoppedForUpdate: () => { stoppedForUpdate = null; },
    dismissRestart: () => { stoppedForUpdate = null; emit(); return getState(); },
  };
}
