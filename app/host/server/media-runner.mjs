/**
 * app/host/server/media-runner.mjs
 *
 * Real process runner for existing media backends (stable-diffusion.cpp
 * `sd-cli` for image/video, qwentts.cpp / llama.cpp Qwen3-TTS for speech).
 * No binary is bundled and no process is spawned unless the caller explicitly
 * creates this runner AND Strata's default-OFF media gates are enabled
 * (`STRATA_MEDIA_STUDIO=1` + `STRATA_MEDIA_RUNNER=real`).
 *
 * All I/O is injectable (`exists`, `spawn`, `env`) so discovery, progress
 * streaming, cancellation and plain-language error mapping are fully covered
 * by offline tests without spawning a process, binding a socket or running GPU.
 * Target platform: Ubuntu 24.04 / RX 7800 XT (Linux-only).
 *
 * GPU NOT RUN; no performance claims.
 */

import { backendEnvironment } from './rx7800xt/os-runtime-profile.mjs';
import { spawn as defaultSpawn } from 'node:child_process';
import { existsSync as defaultExists } from 'node:fs';
import path from 'node:path';

export const BACKEND_ENV = Object.freeze({
  sdcpp: Object.freeze(['STRATA_SDCPP_BIN', 'SDCPP_BIN', 'SD_CLI_BIN']),
  qwentts: Object.freeze(['STRATA_QWENTTS_BIN', 'QWENTTS_BIN', 'QWENTTS_CLI_BIN']),
});

export const BACKEND_BIN_NAMES = Object.freeze({
  sdcpp: Object.freeze(['sd-cli', 'sd', 'stable-diffusion-cli']),
  qwentts: Object.freeze(['qwentts-cli', 'qwentts', 'llama-cli']),
});

const DEFAULT_SEARCH_DIRS = Object.freeze([
  '/usr/local/bin',
  '/usr/bin',
  '/opt/stable-diffusion.cpp/build/bin',
  '/opt/qwentts/build/bin',
]);

const OOM_RE = /out of memory|bad_alloc|hipErrorOutOfMemory|cudaErrorMemoryAllocation|VK_ERROR_OUT_OF_DEVICE_MEMORY|not enough memory|alloc(?:ation)? failed|oom/i;
const MODEL_RE = /failed to load model|could not (?:load|open) (?:the )?model|invalid (?:gguf|model|tensor)|unsupported model|no such file or directory.*(?:gguf|model|weights)|checksum|sha256 mismatch/i;
const GPU_RE = /vk_error|vulkan|hiperror|hip_|rocm|cudaerror|failed to (?:initialize|create|find).*(?:gpu|device|vulkan|hip|cuda)|no (?:vulkan|rocm|cuda) device/i;
const OPTION_RE = /unknown (?:option|argument)|unrecogni[sz]ed|invalid argument|usage:|bad option/i;
const OUTPUT_RE = /(?:saved to|wrote|output(?: file)?|writing)\s*[:=]?\s*(\S+\.(?:png|jpg|jpeg|webp|wav|mp3|flac|mp4|mkv|avi))\b/i;
const MAX_DIAGNOSTIC = 220;

function cleanLine(line) {
  return String(line ?? '').replace(/[\x00-\x08\x0b\x0c\x0e-\x1f]/g, ' ').trim().slice(0, MAX_DIAGNOSTIC);
}

function candidateDirs({ env, home, binDirs }) {
  const dirs = [];
  const add = d => { if (d && !dirs.includes(d)) dirs.push(d); };
  for (const d of binDirs ?? []) add(d);
  if (env.STRATA_MEDIA_BIN_DIR) add(env.STRATA_MEDIA_BIN_DIR);
  if (home) add(path.join(home, '.local', 'bin'));
  for (const d of DEFAULT_SEARCH_DIRS) add(d);
  return dirs;
}

/**
 * Discover a backend binary from an explicit configured path, then env vars,
 * then common install directories. Returns plain-language diagnostics; never
 * launches anything and never fabricates a path that does not exist.
 */
export function discoverBackend(backend, {
  env = process.env,
  exists = p => {
    try { return p ? defaultExists(p) : false; } catch { return false; }
  },
  home = env.HOME,
  binDirs = [],
  explicitPath = null,
} = {}) {
  const envNames = BACKEND_ENV[backend];
  if (!envNames) return { ok: false, backend, reason: `Unknown media backend "${backend}".` };
  const names = BACKEND_BIN_NAMES[backend];
  const tried = [];

  const check = (candidate, source) => {
    if (!candidate) return null;
    tried.push(candidate);
    try { if (exists(candidate)) return { ok: true, backend, path: candidate, source }; }
    catch { /* a failing stat is treated as "not present" */ }
    return null;
  };

  if (explicitPath) {
    const hit = check(explicitPath, 'configured');
    if (hit) return hit;
    return {
      ok: false,
      backend,
      reason: `Configured ${backend} executable not found at ${explicitPath}. Fix ${envNames[0]} or remove the override.`,
    };
  }
  for (const name of envNames) {
    const hit = check(env[name], `env:${name}`);
    if (hit) return hit;
  }
  for (const dir of candidateDirs({ env, home, binDirs })) {
    for (const name of names) {
      const hit = check(path.join(dir, name), 'discovered');
      if (hit) return hit;
    }
  }
  return {
    ok: false,
    backend,
    tried: tried.length,
    reason: `${backend} backend executable not found. Build/install it or set ${envNames[0]} to the built binary path.`,
  };
}

/** Map spawn/exit failures to plain language suitable for the media GUI. */
export function mapMediaError({
  code,
  signal,
  tail = [],
  backend = 'media',
  path: binPath = '',
  cancelled = false,
} = {}) {
  const text = tail.map(cleanLine).filter(Boolean).join('\n');
  const last = tail.map(cleanLine).filter(Boolean).slice(-1)[0] ?? '';
  const envHint = BACKEND_ENV[backend]?.[0] ?? 'STRATA_SDCPP_BIN / STRATA_QWENTTS_BIN';

  let message;
  if (cancelled || signal === 'SIGTERM' || signal === 'SIGINT' || signal === 'SIGKILL') {
    message = 'Media job cancelled.';
  } else if (code === 'ENOENT') {
    message = `Backend executable not found${binPath ? ` at ${binPath}` : ''}. Build ${backend} or set ${envHint}.`;
  } else if (code === 'EACCES' || code === 'EPERM') {
    message = `Backend executable${binPath ? ` at ${binPath}` : ''} is not runnable (permission denied). Check file permissions.`;
  } else if (OOM_RE.test(text)) {
    message = 'Ran out of GPU or host memory. Unload the chat model or choose a smaller quantization; OS swap must stay at 0 B.';
  } else if (MODEL_RE.test(text)) {
    message = 'Model file could not be loaded. Check the GGUF path, download completeness and SHA.';
  } else if (GPU_RE.test(text)) {
    message = 'GPU backend could not initialize or ran out of VRAM. Check ROCm/Vulkan setup and unload the chat model first.';
  } else if (OPTION_RE.test(text)) {
    message = `Backend rejected a command-line option: ${last || 'check backend version and model support.'}`;
  } else if (code !== 0 && code !== undefined) {
    message = `Media backend exited with code ${code}${last ? `: ${last}` : '.'}`;
  } else {
    message = `Media backend stopped unexpectedly${last ? `: ${last}` : '.'}`;
  }
  const err = new Error(message);
  err.plain = true;
  err.backend = backend;
  if (code !== undefined) err.code = code;
  if (signal !== undefined) err.signal = signal;
  err.tail = tail.slice(-16);
  return err;
}

/**
 * Create a real backend runner. `spawn` is injected for offline tests; in the
 * host it defaults to node:child_process.spawn. The runner never binds a
 * socket, downloads anything or touches the GPU itself.
 */
export function createRealMediaRunner({
  env = process.env,
  exists,
  spawn = defaultSpawn,
  home = env.HOME,
  binDirs = [],
  binPaths = {},
  killGraceMs = 3000,
  maxTailLines = 40,
  onLine = () => {},
} = {}) {
  const children = new Map();

  const discover = backend => discoverBackend(backend, {
    env, exists, home, binDirs, explicitPath: binPaths?.[backend] ?? null,
  });

  function cancel(id, token) {
    const entry = children.get(id);
    if (token) token.cancelled = true;
    if (!entry || !entry.child || entry.child.exitCode !== null || entry.child.signalCode !== null) {
      return { ok: !!entry, signalled: false };
    }
    try { entry.child.kill('SIGTERM'); } catch { /* process already gone */ }
    entry.killTimer = setTimeout(() => {
      try { if (entry.child.exitCode === null && entry.child.signalCode === null) entry.child.kill('SIGKILL'); }
      catch { /* process already gone */ }
    }, killGraceMs);
    entry.killTimer.unref?.();
    return { ok: true, signalled: true };
  }

  async function run({ id, backend, args = [], request = {}, token = { cancelled: false }, onProgress = () => {} } = {}) {
    if (token.cancelled) throw mapMediaError({ backend, cancelled: true });
    const found = discover(backend);
    if (!found.ok) throw new Error(found.reason);

    // Never pass STRATA_DRIVE_TEMP to a backend: SSD spill must remain 0 B.
    const childEnv = backendEnvironment(env);

    return await new Promise((resolve, reject) => {
      let child;
      try {
        child = spawn(found.path, args, {
          stdio: ['ignore', 'pipe', 'pipe'],
          windowsHide: true,
          env: childEnv,
        });
      } catch (err) {
        reject(mapMediaError({ code: err?.code, backend, path: found.path }));
        return;
      }
      const tail = [];
      let output = request.outPath ?? null;
      let settled = false;
      const buffers = { stdout: '', stderr: '' };
      const entry = { child, killTimer: null };
      children.set(id, entry);

      const finish = (err, result) => {
        if (settled) return;
        settled = true;
        children.delete(id);
        if (entry.killTimer) clearTimeout(entry.killTimer);
        if (err) reject(err); else resolve(result);
      };

      const handleLine = (line, stream) => {
        const text = String(line).replace(/\r$/, '');
        tail.push(text);
        if (tail.length > maxTailLines) tail.shift();
        if (!output) {
          const m = OUTPUT_RE.exec(text);
          if (m) output = m[1];
        }
        try { onLine(text, stream, { id, backend }); } catch { /* observer failure must not kill job */ }
        try { onProgress(text); } catch { /* observer failure must not kill job */ }
      };

      const feed = (stream, chunk) => {
        buffers[stream] += String(chunk);
        let idx;
        while ((idx = buffers[stream].indexOf('\n')) !== -1) {
          const line = buffers[stream].slice(0, idx);
          buffers[stream] = buffers[stream].slice(idx + 1);
          handleLine(line, stream);
        }
      };

      child.stdout?.on('data', chunk => feed('stdout', chunk));
      child.stderr?.on('data', chunk => feed('stderr', chunk));
      child.on('error', err => finish(mapMediaError({
        code: err?.code, backend, path: found.path, tail, cancelled: token.cancelled,
      })));
      child.on('close', (code, signal) => {
        for (const stream of ['stdout', 'stderr']) {
          if (buffers[stream]) handleLine(buffers[stream], stream);
          buffers[stream] = '';
        }
        if (token.cancelled || signal === 'SIGTERM' || signal === 'SIGINT') {
          finish(mapMediaError({ signal, tail, backend, path: found.path, cancelled: true }));
        } else if (code === 0) {
          finish(null, {
            output, exitCode: 0, signal: signal ?? null,
            backend, path: found.path, tail,
          });
        } else {
          const err = mapMediaError({ code, signal, tail, backend, path: found.path });
          err.exitCode = code;
          finish(err);
        }
      });
    });
  }

  return {
    isReal: true,
    discover,
    run,
    cancel,
    snapshot: () => ({
      activeIds: [...children.keys()],
      binaries: {
        sdcpp: discover('sdcpp'),
        qwentts: discover('qwentts'),
      },
    }),
  };
}
