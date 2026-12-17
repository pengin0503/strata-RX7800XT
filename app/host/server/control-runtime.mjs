/**
 * The App Host's bridge to Strata Control, the Python part of the product.
 *
 * In the installed app Control ships as a component next to the host (<install>/control): a pinned CPython with
 * hash-locked wheels, strata_control, strata_cli and the API server. The host never uses the user's Python, never runs
 * pip, git or a compiler, and never downloads anything to start a model: it asks Control, and Control starts the engine
 * under its owner runtime (loopback TCP + 256-bit token on Windows, a private socket elsewhere; a Job Object that ends
 * the server with its host; leases that stop a second owner).
 */
import { spawn, spawnSync } from 'node:child_process';
import { endTreeThenKill, ownGroup } from './process-tree.mjs';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { homedir } from 'node:os';

const HERE = dirname(fileURLToPath(import.meta.url));
const BOM_RE = /^\uFEFF/;
const SAFE_FOLDER_RE = /^[\w.+-]+$/;
const SAFE_PROFILE_RE = /^[\w.-]{1,64}$/;
const ALREADY_STOPPED_RE = /not running|no owner|stopped|absent|no managed/i;
const STRIPPED_CONTROL_ENV_KEYS = Object.freeze([
  'PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP', 'VIRTUAL_ENV',
  'STRATA_PYTHON', 'STRATA_NATIVE_PYTHON', 'STRATA_API_KEY',
]);
const NOOP = () => {};

const isPlainObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const safePositive = (v, fallback) => { const n = Number(v); return Number.isFinite(n) && n > 0 ? n : fallback; };
const safeNonNeg = (v, fallback) => { const n = Number(v); return Number.isFinite(n) && n >= 0 ? n : fallback; };

function readJsonObject(filePath) {
  try {
    const parsed = JSON.parse(readFileSync(filePath, 'utf8').replace(BOM_RE, ''));
    return isPlainObject(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

/** O(last-line) reverse scan equivalent to String(text ?? '').split(/\r?\n/).filter(Boolean).pop(). */
function lastNonEmptyLine(text) {
  const s = String(text ?? '');
  let end = s.length;
  while (end > 0) {
    let start = s.lastIndexOf('\n', end - 1) + 1;
    let lineEnd = end;
    if (lineEnd > start && s.charCodeAt(lineEnd - 1) === 13) lineEnd--;
    if (lineEnd > start) return s.slice(start, lineEnd);
    end = start - 1;
  }
  return '';
}

/** O(last-line) reverse scan equivalent to text.split(/\r?\n/).filter(l => l.startsWith('{')).pop(). */
function lastJsonObjectLine(text) {
  let end = text.length;
  while (end > 0) {
    const start = text.lastIndexOf('\n', end - 1) + 1;
    let lineEnd = end;
    if (lineEnd > start && text.charCodeAt(lineEnd - 1) === 13) lineEnd--;
    if (lineEnd > start && text.charCodeAt(start) === 123 /* '{' */) return text.slice(start, lineEnd);
    end = start - 1;
  }
  return null;
}

export function bundledPython(dir, platform = process.platform) {
  return platform === 'win32' ? join(dir, 'python', 'python.exe') : join(dir, 'python', 'bin', 'python3');
}

/** The per-user component folder, the same rule as strata_control/engine_component.py components_dir(). */
export function componentsDirectory({ env = process.env, platform = process.platform, home = homedir() } = {}) {
  if (env.STRATA_COMPONENTS_DIR) return env.STRATA_COMPONENTS_DIR;
  if (platform === 'win32') return join(env.LOCALAPPDATA || join(home, 'AppData', 'Local'), 'Strata', 'components');
  return join(env.XDG_DATA_HOME || join(home, '.local', 'share'), 'strata', 'components');
}

/**
 * A Control that the component updater installed (`strata update` writes `<components>/control/active.json` after the new
 * bundle ran once). Null when there is none.
 */
export function updatedControlDirectory({ env = process.env, platform = process.platform, components = null } = {}) {
  const base = components ?? componentsDirectory({ env, platform });
  const pointer = readJsonObject(join(base, 'control', 'active.json'));
  const folder = pointer?.folder;
  if (typeof folder !== 'string' || !SAFE_FOLDER_RE.test(folder) || folder === '.' || folder === '..' || folder.includes('..')) return null;
  return { dir: join(base, 'control', folder), version: typeof pointer.version === 'string' ? pointer.version : null };
}

const versionKey = value => String(value ?? '').split('.').map(part => Number.parseInt(part, 10) || 0);
function newer(a, b) {
  const len = Math.max(a.length, b.length);
  for (let i = 0; i < len; i++) {
    const av = a[i] ?? 0, bv = b[i] ?? 0;
    if (av !== bv) return av > bv;
  }
  return false;
}

/**
 * Is there a Control component to use? STRATA_CONTROL_DIR names one (the Tauri shell sets it to the bundled one), the
 * `control` folder beside `host` is the installed app's, and `<components>/control/active.json` is one the component
 * updater installed. Each must be whole; the newest version wins; a tie goes to the first in that order.
 */
export function findControl({ env = process.env, platform = process.platform, exists = existsSync, hostDir = resolve(HERE, '..'), components = null } = {}) {
  const updated = updatedControlDirectory({ env, platform, components });
  const rawCandidates = [{ dir: env.STRATA_CONTROL_DIR }, { dir: join(hostDir, '..', 'control') }];
  if (updated) rawCandidates.push(updated);
  const seenDirs = new Set();
  let best = null;
  for (const candidate of rawCandidates) {
    if (!candidate.dir) continue;
    const dir = resolve(candidate.dir);
    if (seenDirs.has(dir)) continue;
    seenDirs.add(dir);
    const python = bundledPython(dir, platform);
    const cli = join(dir, 'strata.py');
    if (!(exists(python) && exists(cli) && exists(join(dir, 'strata_control')))) continue;
    const bundle = readJsonObject(join(dir, 'BUNDLE.json'));
    const key = versionKey(bundle?.version ?? candidate.version);
    if (!best || newer(key, best.key)) best = { dir, python, cli, bundle, key };
  }
  if (!best) return null;
  const { key, ...control } = best;
  return control;
}

/**
 * The environment of the server the host starts from a source checkout (#3851): the key travels in the run configuration, so a
 * STRATA_API_KEY the host itself was started with is removed.
 */
export function sourceServerEnvironment(env = process.env) {
  const next = {
    STRATA_INKLING_SHARED_PREFIX: '1',
    STRATA_INK_KV_PRESIZE_MAX_CTX: '32768',
    ...env,
    PYTHONUNBUFFERED: '1',
    PYTHONUTF8: '1',
    PYTHONIOENCODING: 'utf-8',
  };
  delete next.STRATA_API_KEY;
  return next;
}

/** The environment Control runs in: nothing from the user's Python, and acquiring forbidden. */
export function controlEnvironment(control, { env = process.env, components = componentsDirectory({ env }), acquire = false } = {}) {
  const next = { ...env };
  for (let i = 0; i < STRIPPED_CONTROL_ENV_KEYS.length; i++) delete next[STRIPPED_CONTROL_ENV_KEYS[i]];
  const result = {
    STRATA_INKLING_SHARED_PREFIX: '1',
    STRATA_INK_KV_PRESIZE_MAX_CTX: '32768',
    ...next,
    PYTHONNOUSERSITE: '1', PYTHONUTF8: '1', PYTHONUNBUFFERED: '1', PYTHONIOENCODING: 'utf-8',
    STRATA_NO_ACQUIRE: '1', STRATA_COMPONENTS_DIR: components,
    ...(components ? { STRATA_SETTINGS_FILE: env.STRATA_SETTINGS_FILE || join(dirname(components), 'app-settings.json') } : {}),
    ...(control?.dir ? { STRATA_CONTROL_DIR: control.dir } : {}),
  };
  if (acquire) {
    delete result.STRATA_NO_ACQUIRE;
    result.STRATA_EXIT_WITH_PARENT = '1';
  }
  return result;
}

/**
 * The environment of the installer process (tools/strata_mcp.py): Control's, with acquiring still forbidden for the process
 * itself. Only the install job it starts when the user asks to download a model lifts that for its own children.
 */
export function installerEnvironment(control, { env = process.env, installDir, components = componentsDirectory({ env }), modelPort = null, probeDefaultPort = false } = {}) {
  const result = { ...controlEnvironment(control, { env, components }), STRATA_CONTROL_INSTALL: '1' };
  if (installDir) result.STRATA_INSTALL_DIR = installDir;
  if (Number.isInteger(modelPort) && modelPort >= 1024 && modelPort <= 65535) result.STRATA_MODEL_PORT = String(modelPort);
  if (!probeDefaultPort && modelPort !== 8080) result.STRATA_NO_DEFAULT_PORT = '1';
  return result;
}

export class ControlError extends Error {
  constructor(message, { code = 'control_failed', exitCode = null, output = null } = {}) {
    super(message);
    this.name = 'ControlError';
    this.code = code;
    this.exitCode = exitCode;
    this.output = output;
  }
}

const BOOT = {
  pictures: 'import os,sys;sys.path.insert(0,os.getcwd());from strata_control import pictures;sys.exit(pictures.main(sys.argv[1:]))',
};

/** Run one CLI command of Control (or, with `boot`, one of its modules). Resolves { code, json, text, stderr }; rejects only if it cannot start or times out. */
export function runCli(control, args, { env = process.env, timeoutMs = 60_000, spawnProcess = spawn, components, acquire = false, onLine = null, signal = null, boot = null, track = null } = {}) {
  return new Promise((resolveRun, reject) => {
    if (boot && !Object.hasOwn(BOOT, boot)) return reject(new ControlError(`Unknown Control module: ${boot}`, { code: 'control_invalid' }));
    const safeTimeoutMs = safePositive(timeoutMs, 60_000);
    const child = spawnProcess(control.python, boot ? ['-c', BOOT[boot], ...args] : [control.cli, ...args], {
      cwd: control.dir, windowsHide: true, detached: ownGroup(), stdio: ['ignore', 'pipe', 'pipe'],
      env: controlEnvironment(control, { env, acquire, ...(components ? { components } : {}) }),
    });
    if (track) { try { track(child); } catch { /* a tracker must not break a call */ } }
    const onAbort = () => endChild(child);
    if (signal) {
      if (signal.aborted) onAbort();
      else signal.addEventListener('abort', onAbort, { once: true });
    }
    let out = '', err = '', done = false, pending = '', outOverflow = false;
    const finish = (fn, value) => { if (done) return; done = true; clearTimeout(alarm); signal?.removeEventListener('abort', onAbort); fn(value); };
    const alarm = setTimeout(() => {
      endChild(child);
      finish(reject, new ControlError(`Strata Control did not answer within ${Math.round(safeTimeoutMs / 1000)} s (${args.slice(0, 2).join(' ')}).`, { code: 'control_timeout' }));
    }, safeTimeoutMs);
    alarm.unref?.();
    child.stdout.on('data', c => {
      if (!outOverflow) {
        out += c;
        if (out.length > 4_000_000) { outOverflow = true; endChild(child); }
      }
      if (onLine) { // JSON lines (--output jsonl): each complete line is one event
        pending += c;
        if (pending.length > 1_000_000) pending = pending.slice(-500_000);
        let start = 0, at;
        while ((at = pending.indexOf('\n', start)) >= 0) {
          const line = pending.slice(start, at).trim();
          start = at + 1;
          if (!line.startsWith('{')) continue;
          let ev;
          try { ev = JSON.parse(line); } catch { continue; }
          if (isPlainObject(ev)) { try { onLine(ev); } catch { /* callback must not break stream */ } }
        }
        if (start > 0) pending = pending.slice(start);
      }
    });
    child.stderr.on('data', c => { err += c; if (err.length > 200_000) err = err.slice(-100_000); });
    child.on('error', e => finish(reject, new ControlError(`Strata Control could not start: ${e.message}`, { code: 'control_missing' })));
    child.on('close', code => {
      let json = null;
      const text = out.trim();
      if (onLine) { // the last line is the result record
        const last = lastJsonObjectLine(text);
        if (last) { try { const parsed = JSON.parse(last); if (isPlainObject(parsed)) json = parsed; } catch { /* not JSON */ } }
      } else if (text) {
        const idx = text.indexOf('{');
        if (idx >= 0) { try { const parsed = JSON.parse(text.slice(idx)); if (isPlainObject(parsed)) json = parsed; } catch { /* not JSON */ } }
      }
      finish(resolveRun, { code, json, text, stderr: err.trim() });
    });
  });
}

/** Control's exit 7 means two things: an engine is serving, or another update holds the update lock (strata_control/updater.py update_lock). */
export const UPDATE_LOCK_HELD = /another update is already running/i;
const failure = (result, fallback) => {
  const message = result.json?.error?.message ?? result.json?.error ?? result.json?.notice ?? (lastNonEmptyLine(result?.stderr) || fallback);
  return new ControlError(message, { exitCode: result.code, output: result.json, ...(UPDATE_LOCK_HELD.test(String(message)) ? { code: 'update_busy' } : {}) });
};

/**
 * What a call to Control is called in the host log: its first two words and, when there is one, the profile it is about (`runtime stop (profile web-1)`).
 * Nothing else of the command line is written: paths, feed addresses and keys stay out of the log.
 */
export function controlCallName(args) {
  const head = args.slice(0, 2).map(String).join(' ');
  const at = args.indexOf('--profile');
  const profile = at >= 0 && typeof args[at + 1] === 'string' && SAFE_PROFILE_RE.test(args[at + 1]) ? args[at + 1] : null;
  return profile ? `${head} (profile ${profile})` : head;
}

/** End one Control program with what it started: Windows takes the tree (taskkill /T), elsewhere SIGTERM then SIGKILL after 2s. */
export function endChild(child) {
  if (!child) return;
  try {
    if (Number.isInteger(child.pid) && child.pid > 0) { endTreeThenKill(child, 2000); return; }
    if (process.platform === 'win32' && child.pid) { spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, timeout: 10_000 }); return; }
    child.kill('SIGTERM');
    const later = setTimeout(() => { try { if (child.exitCode == null && child.signalCode == null) child.kill('SIGKILL'); } catch { /* gone */ } }, 2000);
    later.unref?.();
  } catch { /* already gone */ }
}

/** Operations the app uses. `run` is injectable so the host's tests need no Python; `log` writes each call's start, end and duration. */
export function createControl({ control = findControl(), env = process.env, run = null, log = null, now = () => Date.now(), sleep = ms => new Promise(r => setTimeout(r, ms)), lockWaitMs = 30_000, lockPollMs = 1_000 } = {}) {
  if (!control) return null;
  const checksInFlight = new Map();
  let lastCheck = Promise.resolve();
  const children = new Set();
  const track = child => { children.add(child); child.once?.('close', () => children.delete(child)); child.once?.('error', () => children.delete(child)); };
  const base = run ?? ((args, options) => runCli(control, args, { env, track, ...options }));
  let numbered = 0;
  const call = !log ? base : async (args, options) => {
    const n = ++numbered, name = controlCallName(args), t0 = now();
    const secs = () => ((now() - t0) / 1000).toFixed(1);
    try { log(`control #${n} begin ${name}`); } catch { /* a log must not break a call */ }
    try {
      const result = await base(args, options);
      try { log(`control #${n} end ${name}: exit ${result?.code ?? '?'} after ${secs()} s`); } catch { /* as above */ }
      return result;
    } catch (error) {
      try { log(`control #${n} failed ${name}: ${error?.code ?? error?.name ?? 'error'} after ${secs()} s`); } catch { /* as above */ }
      throw error;
    }
  };
  const callOk = async (args, timeoutMs, fallback) => {
    const result = await call(args, { timeoutMs });
    if (result.json?.ok) return result.json;
    throw failure(result, fallback);
  };
  const feedArgs = feed => (feed ? ['--feed', feed] : []);
  const runModelsMove = async (modeArgs, { from = null, installDir = null, cancelFile = null, onEvent = null } = {}) => {
    const args = ['models', 'move', ...modeArgs, ...(from ? ['--from', from] : []), ...(installDir ? ['--install-dir', installDir] : []), ...(cancelFile ? ['--cancel-file', cancelFile] : []), '--output', 'jsonl'];
    const result = await call(args, { timeoutMs: 24 * 3600_000, onLine: onEvent ?? NOOP });
    if (result.json?.ok && result.json.event === 'result') return result.json;
    const error = result.json?.error;
    throw Object.assign(new ControlError(error?.message ?? (lastNonEmptyLine(result?.stderr) || 'The models could not be moved.'), { exitCode: result.code, output: result.json }), { code: error?.code ?? 'move_failed', details: error?.details ?? '' });
  };
  const safePollMs = safePositive(lockPollMs, 1_000);
  const safeWaitMs = safeNonNeg(lockWaitMs, 30_000);
  const maxLockRetries = Math.ceil(safeWaitMs / safePollMs);

  return {
    control,
    version: control.bundle?.version ?? null,
    async killChildren({ waitMs = 5000, end = endChild } = {}) {
      const running = [...children];
      for (const child of running) end(child);
      const gone = child => new Promise(res => { if (child.exitCode != null || child.signalCode != null) res(); else child.once('close', res); });
      let timer;
      const safeWait = safePositive(waitMs, 5000);
      await Promise.race([Promise.all(running.map(gone)), new Promise(res => { timer = setTimeout(res, safeWait); timer.unref?.(); })]);
      clearTimeout(timer);
      return running.length;
    },
    reload({ find = findControl } = {}) {
      const next = find({ env });
      if (!next || resolve(next.dir) === resolve(control.dir)) return false;
      control = next;
      this.control = next;
      this.version = next.bundle?.version ?? null;
      return true;
    },
    async updateCheck({ feed = env.STRATA_UPDATE_FEED ?? null, appVersion = env.STRATA_APP_VERSION ?? null } = {}) {
      const key = `${feed ?? ''}\0${appVersion ?? ''}`;
      const running = checksInFlight.get(key);
      if (running) return running;
      const args = ['update', '--check', '--output', 'json', ...feedArgs(feed), ...(appVersion ? ['--app-version', appVersion] : [])];
      const before = lastCheck;
      const attempt = (async () => {
        await before.catch(NOOP);
        for (let tries = 0; ; tries++) {
          try {
            const result = await call(args, { timeoutMs: 90_000, acquire: true });
            if (result.json?.ok) return result.json;
            throw failure(result, 'The update check failed.');
          } catch (error) {
            if (error?.code !== 'update_busy' || tries >= maxLockRetries) throw error;
            await sleep(safePollMs);
          }
        }
      })().finally(() => checksInFlight.delete(key));
      checksInFlight.set(key, attempt);
      lastCheck = attempt;
      return attempt;
    },
    async update({ feed = env.STRATA_UPDATE_FEED ?? null, engine = true, control: withControl = true, appVersion = env.STRATA_APP_VERSION ?? null, force = false, stopModel = false, onEvent = null, signal = null } = {}) {
      const args = ['update', '--output', 'jsonl', ...feedArgs(feed), ...(engine ? [] : ['--no-engine']), ...(withControl ? [] : ['--no-control']),
        ...(appVersion ? ['--app-version', appVersion] : []), ...(force ? ['--force'] : []), ...(stopModel ? ['--stop-model'] : [])];
      const result = await call(args, { timeoutMs: 3 * 3600_000, acquire: true, onLine: onEvent ?? NOOP, signal });
      if (result.json?.ok) return result.json;
      const failed = result.json?.results?.find?.(r => r.status === 'failed');
      if (failed) throw Object.assign(new ControlError(failed.error, { exitCode: failed.exit_code ?? result.code, output: result.json }), { code: result.code === 7 && !UPDATE_LOCK_HELD.test(failed.error ?? '') ? 'engine_serving' : result.code === 7 ? 'update_busy' : 'update_failed' });
      throw failure(result, 'The update failed.');
    },
    async installEngineFile(path, { onEvent = null, signal = null } = {}) {
      const result = await call(['components', 'install-file', path, '--output', 'jsonl'], { timeoutMs: 3600_000, onLine: onEvent ?? NOOP, signal });
      if (result.json?.ok) return { ok: true, results: [result.json] };
      throw failure(result, 'This file could not be installed.');
    },
    rollbackEngine: () => callOk(['components', 'rollback', '--output', 'json'], 120_000, 'The engine could not be rolled back.'),
    engines: () => callOk(['components', 'engines', '--output', 'json'], 60_000, 'The installed engines could not be read.'),
    useEngine: ({ family, folder }) => callOk(['components', 'use', folder, '--family', family, '--output', 'json'], 600_000, 'The engine could not be switched.'),
    removeEngine: ({ family, folder }) => callOk(['components', 'remove', folder, '--family', family, '--output', 'json'], 600_000, 'The engine could not be deleted.'),
    async engine({ backend = null } = {}) {
      const result = await call(['components', 'engine', '--output', 'json', ...(backend ? ['--backend', backend] : [])], { timeoutMs: 30_000 });
      if (result.json) return result.json; // exit 5 still carries the report and the notice
      throw failure(result, 'The engine check failed.');
    },
    async installedModels({ installDir = null } = {}) {
      const result = await call(['models', 'list', '--installed', ...(installDir ? ['--install-dir', installDir] : []), '--output', 'json'], { timeoutMs: 60_000 });
      if (result.code !== 0 || !result.json) throw failure(result, 'The installed models could not be read.');
      return result.json;
    },
    async importPlan(path) {
      const result = await call(['models', 'import', path, '--plan', '--output', 'json'], { timeoutMs: 120_000 });
      if (result.json && result.code === 0) return result.json.plan ?? result.json;
      if (result.json?.plan && Array.isArray(result.json.plan.issues)) return result.json.plan;
      throw failure(result, 'The files could not be checked.');
    },
    async planModelsMove(from, to) {
      const result = await call(['models', 'move', to, ...(from ? ['--from', from] : []), '--plan', '--output', 'json'], { timeoutMs: 120_000 });
      if (result.json?.plan) return result.json.plan;
      throw failure(result, 'The folder could not be checked.');
    },
    moveModels: (from, to, opts = {}) => runModelsMove([to], { ...opts, from }),
    async interruptedModelsMove(dataFolder) {
      const result = await callOk(['models', 'move', '--status', ...(dataFolder ? ['--from', dataFolder] : []), '--output', 'json'], 30_000, 'The models folder could not be checked.');
      return result.interrupted ?? null;
    },
    resumeModelsMove: (dataFolder, opts = {}) => runModelsMove(['--resume'], { ...opts, from: dataFolder }),
    async leaveModelsMove(dataFolder, { installDir = null } = {}) {
      const result = await call(['models', 'move', '--leave', ...(dataFolder ? ['--from', dataFolder] : []), ...(installDir ? ['--install-dir', installDir] : []), '--output', 'json'], { timeoutMs: 24 * 3600_000 });
      if (result.json?.ok) return result.json;
      throw Object.assign(failure(result, 'The partial copies could not be removed.'), { code: result.json?.error?.code ?? 'leave_failed', details: result.json?.error?.details ?? '' });
    },
    draftingPlan: ({ configPath = null, mode = null, family = null, model = null, dataDir = null, noSplit = false, unloading = false } = {}) => callOk(
      ['drafting', 'plan', ...(configPath ? ['--config', configPath] : []), ...(mode ? ['--mode', mode] : []), ...(family ? ['--family', family] : []), ...(model && !configPath ? ['--model', model] : []), ...(dataDir ? ['--data-dir', dataDir] : []), ...(noSplit ? ['--no-split'] : []), ...(unloading ? ['--engines-unloading'] : []), '--output', 'json'],
      30_000, 'The drafter could not be checked.',
    ),
    async draftingFetch({ configPath, mode = null, noSplit = false, unloading = false, throttle = false, onEvent = null, signal = null } = {}) {
      const args = ['drafting', 'fetch', '--config', configPath, ...(mode ? ['--mode', mode] : []), ...(noSplit ? ['--no-split'] : []), ...(unloading ? ['--engines-unloading'] : []), '--if-needed', ...(throttle ? ['--throttle'] : []), '--output', 'jsonl'];
      const result = await call(args, { timeoutMs: 3 * 3600_000, acquire: true, onLine: onEvent ?? NOOP, signal });
      if (result.json?.ok) return result.json;
      throw Object.assign(new ControlError(result.json?.error?.message ?? (lastNonEmptyLine(result?.stderr) || 'The DFlash2 drafter could not be downloaded.'), { exitCode: result.code, output: result.json }), { code: 'drafting_failed' });
    },
    splitEngine: ({ configPath, outPath } = {}) => callOk(['split-engine', 'apply', '--config', configPath, '--out', outPath, '--output', 'json'], 60_000, 'The all-cards split engine could not be checked.'),
    async picturesFetch({ configPath, engineDir, vision = 'yes', dataDir = null, family = null, hardware = null, onEvent = null, signal = null } = {}) {
      const args = ['fetch', '--config', configPath, '--engine-dir', engineDir, '--vision', vision, ...(dataDir ? ['--data-dir', dataDir] : []), ...(family ? ['--family', family] : []),
        ...(hardware?.vram_gb != null ? ['--vram-gb', String(hardware.vram_gb)] : []), ...(hardware?.make ? ['--make', String(hardware.make)] : []), ...(hardware?.arch != null ? ['--arch', String(hardware.arch)] : [])];
      const result = await call(args, { timeoutMs: 3 * 3600_000, acquire: true, boot: 'pictures', onLine: onEvent ?? NOOP, signal });
      if (result.json?.ok) return result.json;
      throw Object.assign(new ControlError(result.json?.error?.message ?? (lastNonEmptyLine(result?.stderr) || 'The picture files could not be downloaded.'), { exitCode: result.code, output: result.json }), { code: result.json?.error?.code ?? 'failed' });
    },
    async saveProfile(name, configPath) {
      const listed = await call(['profile', 'list', '--output', 'json'], { timeoutMs: 20_000 });
      const known = (listed.json?.profiles ?? []).some(p => p.id === name);
      const result = await call(known
        ? ['profile', 'use-config', name, '--from-config', configPath, '--output', 'json']
        : ['profile', 'create', name, '--from-config', configPath, '--output', 'json'], { timeoutMs: 30_000 });
      if (result.code !== 0) throw failure(result, 'The model profile could not be saved.');
      return result.json;
    },
    async start(name, { waitSeconds = 300, dieWithPid = process.pid, drainSeconds = 15 } = {}) {
      const safeWait = safePositive(waitSeconds, 300);
      const safeDrain = safeNonNeg(drainSeconds, 15);
      const result = await call(['runtime', 'start', '--profile', name, '--wait', String(safeWait), '--shutdown-timeout', String(safeDrain), ...(dieWithPid ? ['--die-with-pid', String(dieWithPid)] : []), '--output', 'json'], { timeoutMs: (safeWait + 60) * 1000 });
      if (result.code !== 0 || !result.json?.ok) throw failure(result, 'The engine did not start.');
      return result.json;
    },
    async repairAccess() {
      try {
        const result = await call(['repair-access', '--output', 'json'], { timeoutMs: 60_000 });
        return result.json ?? { ok: false, error: result.stderr };
      } catch (error) {
        return { ok: false, error: String(error?.message ?? error) };
      }
    },
    async cleanup() {
      const result = await call(['runtime', 'cleanup', '--output', 'json'], { timeoutMs: 120_000 });
      return result.json ?? { ok: false, error: result.stderr };
    },
    async status(name) {
      const result = await call(['runtime', 'status', '--profile', name, '--output', 'json'], { timeoutMs: 30_000 });
      return result.json ?? { ok: false, state: 'unknown', error: result.stderr };
    },
    async stop(name, { waitSeconds = 120 } = {}) {
      const safeWait = safePositive(waitSeconds, 120);
      const result = await call(['runtime', 'stop', '--profile', name, '--wait', String(safeWait), '--output', 'json'], { timeoutMs: (safeWait + 60) * 1000 });
      if (result.code !== 0 && !ALREADY_STOPPED_RE.test(JSON.stringify(result.json ?? result.stderr))) throw failure(result, 'The engine did not stop.');
      return result.json;
    },
  };
}
