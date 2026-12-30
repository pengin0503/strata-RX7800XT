/**
 * Loopback-only Zero-CLI Background Job Runner for pengin0503/strata-RX7800XT
 * (Ubuntu 24.04.5 LTS + ROCm 10.2 + RX 7800 XT 16 GB).
 *
 * Pure Node ESM, zero external npm dependencies.
 * Spawns ONLY allowlisted job commands with `shell: false` and enforced RX 7800 XT
 * safety/performance environment variables (`STRATA_KV_FP8=0`,
 * `STRATA_NO_ARENA_THP=1`, `STRATA_RX7800XT_AUTO_OPT=1`).
 */
import { spawn as nodeSpawn } from 'node:child_process';
import crypto from 'node:crypto';
import path from 'node:path';
import { StringDecoder } from 'node:string_decoder';

export const ZERO_CLI_JOB_TYPES = Object.freeze([
  'lora_merge',
  'super_lora_build',
  'super_lora_verify',
  'super_lora_autotune',
  'apply_patch_gz',
  'rebuild_app',
  'quick_bench',
]);

const JOB_TYPE_SET = new Set(ZERO_CLI_JOB_TYPES);

const ENFORCED_RX7800XT_ENV = Object.freeze({
  STRATA_KV_FP8: '0',
  STRATA_NO_ARENA_THP: '1',
  STRATA_RX7800XT_AUTO_OPT: '1',
});

const ALLOWED_LORA_MERGE_METHODS = new Set([
  'additive',
  'ties',
  'dare',
  'orthogonal',
  'knots',
]);

const ALLOWED_LORA_OUT_DTYPES = new Set(['f16', 'q8_0']);

const ALLOWED_OS_PROFILES = new Set([
  'windows_11_wddm',
  'ubuntu_2404_display',
  'ubuntu_2404_headless',
]);

const ALLOWED_LORA_STACK_PRESETS = new Set([
  'ja_fix_plus_omp_v3',
  'ja_lite_omp_antislop',
  'ja_fix_omp_swiftfly_stem',
  'ja_fix_omp_coding_max',
  'ja_fix_omp_all_alpha',
  'ja_heretic_v3_omp_antislop',
  'ja_cyber_coding_uncensored',
  'ja_atomic_uncensored_repair',
  'all_in_one_super_lora',
]);

const ALLOWED_REBUILD_TARGETS = new Set(['build', 'typecheck', 'check']);

// Reject shell metacharacters, quotes, wildcards, control chars, and NUL bytes.
const SHELL_META_RE = /[;&|`$(){}<>\r\n\0'"!*?~]/;

// Constant Python script for `.patch.gz` apply (user path is passed only via sys.argv).
const APPLY_PATCH_GZ_PY = [
  'import gzip, subprocess, sys',
  'patch_path, strip, check_only = sys.argv[1], sys.argv[2], sys.argv[3] == "1"',
  'cmd = ["git", "apply", f"-p{strip}"]',
  'if check_only: cmd.append("--check")',
  'with gzip.open(patch_path, "rb") as fh:',
  '    data = fh.read()',
  'res = subprocess.run(cmd, input=data, capture_output=True)',
  'sys.stdout.buffer.write(res.stdout)',
  'sys.stderr.buffer.write(res.stderr)',
  'raise SystemExit(res.returncode)',
].join('\n');

const PROGRESS_PERCENT_RE = /\b(\d{1,3}(?:\.\d+)?)\s*%/;
const PROGRESS_STEP_RE = /\b(\d+)\s*\/\s*(\d+)\b/;

function makeValidationError(message, code = 'INVALID_JOB_PARAMS') {
  const err = new RangeError(message);
  err.code = code;
  return err;
}

function assertNoShellMeta(value, fieldName) {
  if (typeof value !== 'string') {
    throw makeValidationError(`${fieldName} must be a string`);
  }
  const trimmed = value.trim();
  if (!trimmed) {
    throw makeValidationError(`${fieldName} must be a non-empty string`);
  }
  if (SHELL_META_RE.test(trimmed)) {
    throw makeValidationError(`${fieldName} contains disallowed shell metacharacters`);
  }
  if (trimmed.startsWith('-')) {
    throw makeValidationError(`${fieldName} must not start with '-'`);
  }
  return trimmed;
}

function assertSafeWorkspacePath(rawPath, workspaceRoot, fieldName) {
  const cleaned = assertNoShellMeta(rawPath, fieldName);
  // Reject explicit parent-directory traversal segments even before resolving.
  if (cleaned.split(/[\\/]+/).includes('..')) {
    throw makeValidationError(`${fieldName} must not contain path traversal segments ('..')`, 'PATH_TRAVERSAL');
  }
  const rootResolved = path.resolve(workspaceRoot);
  const targetResolved = path.resolve(rootResolved, cleaned);
  if (targetResolved !== rootResolved && !targetResolved.startsWith(rootResolved + path.sep)) {
    throw makeValidationError(`${fieldName} escapes workspaceRoot`, 'PATH_TRAVERSAL');
  }
  return { raw: cleaned, resolved: targetResolved };
}

function assertAllowedEnum(value, allowedSet, fieldName, fallback) {
  const cleaned = value === undefined || value === null || value === ''
    ? fallback
    : String(value).trim();
  if (!allowedSet.has(cleaned)) {
    throw makeValidationError(
      `Unsupported ${fieldName} '${value}' (expected one of: ${Array.from(allowedSet).join(', ')})`
    );
  }
  return cleaned;
}

function assertFiniteNumber(value, fieldName, { min = -Infinity, max = Infinity, minExclusive = false, integer = false } = {}) {
  if (typeof value === 'boolean' || value === null || value === undefined || value === '') {
    throw makeValidationError(`${fieldName} must be a valid number`);
  }
  const n = Number(value);
  if (!Number.isFinite(n)) {
    throw makeValidationError(`${fieldName} must be a finite number, got: ${value}`);
  }
  if (integer && !Number.isInteger(n)) {
    throw makeValidationError(`${fieldName} must be an integer, got: ${value}`);
  }
  if (minExclusive ? n <= min : n < min) {
    throw makeValidationError(`${fieldName} must be ${minExclusive ? '>' : '>='} ${min}, got: ${n}`);
  }
  if (n > max) {
    throw makeValidationError(`${fieldName} must be <= ${max}, got: ${n}`);
  }
  return integer ? n : Number(n.toFixed(4));
}

function assertPlainParams(params) {
  if (params === undefined || params === null) return {};
  if (typeof params !== 'object' || Array.isArray(params)) {
    throw makeValidationError('params must be a plain object');
  }
  return params;
}

function buildEnvOverrides() {
  return { ...ENFORCED_RX7800XT_ENV };
}

/**
 * Strictly validate an allowlisted Zero-CLI job type and its parameters,
 * returning a safe `spawn(..., { shell: false })` command specification.
 */
export function buildJobCommandSpec(jobType, params = {}, { workspaceRoot = process.cwd() } = {}) {
  if (typeof jobType !== 'string' || !JOB_TYPE_SET.has(jobType)) {
    throw makeValidationError(
      `Unknown jobType '${jobType}' (allowed: ${ZERO_CLI_JOB_TYPES.join(', ')})`,
      'UNKNOWN_JOB_TYPE'
    );
  }
  const root = path.resolve(assertNoShellMeta(String(workspaceRoot), 'workspaceRoot'));
  const p = assertPlainParams(params);
  const envOverrides = buildEnvOverrides();

  switch (jobType) {
    case 'lora_merge': {
      const rawLoras = Array.isArray(p.loras) ? p.loras : [];
      const active = [];
      for (const item of rawLoras) {
        if (!item || typeof item !== 'object') continue;
        if (item.enabled === false) continue;
        if (typeof item.path !== 'string' || !item.path.trim()) continue;
        const safeLoraPath = assertSafeWorkspacePath(item.path, root, 'loras[].path');
        const scale = assertFiniteNumber(item.scale ?? 1.0, 'loras[].scale', { min: 0, minExclusive: true, max: 4 });
        active.push({ path: safeLoraPath.raw, scale });
      }
      if (active.length < 2) {
        throw makeValidationError(`lora_merge requires at least 2 active LoRAs, got ${active.length}`);
      }
      const method = assertAllowedEnum(
        p.method !== undefined ? String(p.method).trim().toLowerCase() : undefined,
        ALLOWED_LORA_MERGE_METHODS,
        'method',
        'orthogonal'
      );
      const outDtype = assertAllowedEnum(
        p.outDtype !== undefined ? String(p.outDtype).trim().toLowerCase() : undefined,
        ALLOWED_LORA_OUT_DTYPES,
        'outDtype',
        'f16'
      );
      const outPath = p.outPath !== undefined && p.outPath !== null && String(p.outPath).trim() !== ''
        ? assertSafeWorkspacePath(String(p.outPath), root, 'outPath').raw
        : 'merged_lora.gguf';

      const args = [
        'scripts/mix_lora_merge.py',
        'merge',
        ...active.map((item) => `${item.path}@${item.scale}`),
        '-o',
        outPath,
        '--method',
        method,
        '--out-dtype',
        outDtype,
      ];
      if (p.svdEnergy !== undefined && p.svdEnergy !== null && p.svdEnergy !== '') {
        const svdEnergy = assertFiniteNumber(p.svdEnergy, 'svdEnergy', { min: 0, minExclusive: true, max: 1 });
        args.push('--svd-energy', String(svdEnergy));
      }
      return {
        command: 'python3',
        args,
        cwd: root,
        labelJa: 'LoRA マージ',
        envOverrides,
      };
    }

    case 'super_lora_build': {
      const presetId = assertAllowedEnum(p.presetId, ALLOWED_LORA_STACK_PRESETS, 'presetId', 'all_in_one_super_lora');
      const method = assertAllowedEnum(
        p.method !== undefined ? String(p.method).trim().toLowerCase() : undefined,
        ALLOWED_LORA_MERGE_METHODS,
        'method',
        'knots'
      );
      const normCapRatio = p.normCapRatio !== undefined
        ? assertFiniteNumber(p.normCapRatio, 'normCapRatio', { min: 0, minExclusive: true, max: 10 })
        : 1.35;
      const sparseLayerBoost = p.sparseLayerBoost !== undefined
        ? assertFiniteNumber(p.sparseLayerBoost, 'sparseLayerBoost', { min: 0, minExclusive: true, max: 10 })
        : 1.15;
      const svdEnergy = p.svdEnergy !== undefined
        ? assertFiniteNumber(p.svdEnergy, 'svdEnergy', { min: 0, minExclusive: true, max: 1 })
        : 0.99;
      const outDtype = assertAllowedEnum(
        p.outDtype !== undefined ? String(p.outDtype).trim().toLowerCase() : undefined,
        ALLOWED_LORA_OUT_DTYPES,
        'outDtype',
        'q8_0'
      );
      const q8RefineIters = p.q8RefineIters !== undefined
        ? assertFiniteNumber(p.q8RefineIters, 'q8RefineIters', { min: 0, max: 20, integer: true })
        : 2;
      const pruneThreshold = p.pruneThreshold !== undefined
        ? assertFiniteNumber(p.pruneThreshold, 'pruneThreshold', { min: 0, max: 1 })
        : 1e-4;

      const args = [
        'scripts/mix_lora_tool.py',
        'build-super-lora',
        '--preset',
        presetId,
        '--method',
        method,
        '--norm-cap-ratio',
        String(normCapRatio),
        '--sparse-layer-boost',
        String(sparseLayerBoost),
        '--svd-energy',
        String(svdEnergy),
        '--out-dtype',
        outDtype,
      ];
      if (outDtype === 'q8_0') {
        args.push('--q8-refine-iters', String(q8RefineIters));
      }
      args.push('--prune-threshold', String(pruneThreshold));

      if (p.rankBudgetMib !== undefined && p.rankBudgetMib !== null && p.rankBudgetMib !== '') {
        const rankBudgetMib = assertFiniteNumber(p.rankBudgetMib, 'rankBudgetMib', { min: 0, minExclusive: true, max: 16384 });
        args.push('--rank-budget-mib', String(rankBudgetMib));
      }
      const rawOutPath = p.outputPath !== undefined ? p.outputPath : p.outPath;
      if (rawOutPath !== undefined && rawOutPath !== null && String(rawOutPath).trim() !== '') {
        const safeOut = assertSafeWorkspacePath(String(rawOutPath), root, 'outputPath');
        args.push('-o', safeOut.raw);
      }

      return {
        command: 'python3',
        args,
        cwd: root,
        labelJa: 'Super-LoRA ビルド',
        envOverrides,
      };
    }

    case 'super_lora_verify': {
      const merged = assertSafeWorkspacePath(p.mergedPath, root, 'mergedPath');
      const osProfile = assertAllowedEnum(p.osProfile, ALLOWED_OS_PROFILES, 'osProfile', 'ubuntu_2404_display');
      return {
        command: 'python3',
        args: [
          'scripts/mix_lora_tool.py',
          'verify-super-lora',
          merged.raw,
          '--os-profile',
          osProfile,
        ],
        cwd: root,
        labelJa: 'Super-LoRA 検証',
        envOverrides,
      };
    }

    case 'super_lora_autotune': {
      const presetId = assertAllowedEnum(p.presetId, ALLOWED_LORA_STACK_PRESETS, 'presetId', 'all_in_one_super_lora');
      const osProfile = assertAllowedEnum(p.osProfile, ALLOWED_OS_PROFILES, 'osProfile', 'ubuntu_2404_display');
      return {
        command: 'python3',
        args: [
          'scripts/bench_mix_lora.py',
          '--auto-tune-super-lora',
          '--preset',
          presetId,
          '--os-profile',
          osProfile,
        ],
        cwd: root,
        labelJa: 'Super-LoRA 自動チューニング',
        envOverrides,
      };
    }

    case 'apply_patch_gz': {
      const patch = assertSafeWorkspacePath(p.patchPath, root, 'patchPath');
      if (!patch.raw.endsWith('.patch.gz')) {
        throw makeValidationError("patchPath must end with '.patch.gz'");
      }
      const strip = p.strip !== undefined
        ? assertFiniteNumber(p.strip, 'strip', { min: 0, max: 5, integer: true })
        : 1;
      const checkOnly = p.checkOnly === true;
      return {
        command: 'python3',
        args: ['-c', APPLY_PATCH_GZ_PY, patch.resolved, String(strip), checkOnly ? '1' : '0'],
        cwd: root,
        labelJa: checkOnly ? 'パッチ適用チェック（.patch.gz）' : 'パッチ適用（.patch.gz）',
        envOverrides,
      };
    }

    case 'rebuild_app': {
      const target = assertAllowedEnum(p.target, ALLOWED_REBUILD_TARGETS, 'target', 'build');
      return {
        command: 'npm',
        args: ['run', target],
        cwd: path.join(root, 'app', 'host'),
        labelJa: 'デスクトップアプリ再ビルド',
        envOverrides,
      };
    }

    case 'quick_bench': {
      const presetId = assertAllowedEnum(p.presetId, ALLOWED_LORA_STACK_PRESETS, 'presetId', 'all_in_one_super_lora');
      const osProfile = assertAllowedEnum(p.osProfile, ALLOWED_OS_PROFILES, 'osProfile', 'ubuntu_2404_display');
      const runs = p.runs !== undefined
        ? assertFiniteNumber(p.runs, 'runs', { min: 1, max: 10, integer: true })
        : 3;
      return {
        command: 'python3',
        args: [
          'scripts/bench_mix_lora.py',
          '--preset',
          presetId,
          '--os-profile',
          osProfile,
          '--runs',
          String(runs),
        ],
        cwd: root,
        labelJa: 'クイックベンチマーク',
        envOverrides,
      };
    }
  }
}

function extractProgressHint(line) {
  if (typeof line !== 'string' || !line) return null;
  const pct = PROGRESS_PERCENT_RE.exec(line);
  if (pct) {
    const val = Number(pct[1]);
    if (Number.isFinite(val) && val >= 0 && val <= 100) {
      return `${pct[1]}%`;
    }
  }
  const step = PROGRESS_STEP_RE.exec(line);
  if (step) {
    const cur = Number(step[1]);
    const total = Number(step[2]);
    if (total > 0 && cur >= 0 && cur <= total) {
      return `${cur}/${total}`;
    }
  }
  return null;
}

function toSnapshot(job) {
  return {
    id: job.id,
    type: job.type,
    labelJa: job.labelJa,
    status: job.status,
    startedAt: job.startedAt,
    finishedAt: job.finishedAt,
    exitCode: job.exitCode,
    progressHint: job.progressHint,
    logs: [...job.logs],
    summaryJa: job.summaryJa,
  };
}

/**
 * Create a Zero-CLI background job runner with bounded log ring buffer
 * and bounded job history.
 */
export function createZeroCliJobRunner({
  workspaceRoot = process.cwd(),
  spawnImpl = nodeSpawn,
  maxLogLines = 300,
  maxHistory = 20,
} = {}) {
  if (typeof spawnImpl !== 'function') {
    throw new TypeError('spawnImpl must be a function');
  }
  const logCap = Math.max(1, Math.floor(Number(maxLogLines) || 300));
  const historyCap = Math.max(1, Math.floor(Number(maxHistory) || 20));

  /** @type {Array<object>} newest-first */
  const jobs = [];
  const jobsById = new Map();
  const activeProcs = new Map();
  const streamHandlersById = new Map();

  function appendLogLine(job, rawLine) {
    const line = String(rawLine);
    if (!line) return;
    if (job.logs.length >= logCap) {
      job.logs.splice(0, job.logs.length - logCap + 1);
    }
    job.logs.push(line);
    // A canceled job's displayed progress must stay at its last running value;
    // a child that keeps writing after SIGTERM must not show new percentages.
    if (job.status === 'running') {
      const hint = extractProgressHint(line);
      if (hint) {
        job.progressHint = hint;
      }
    }
  }

  function createStreamLineHandler(job) {
    let remainder = '';
    const decoder = new StringDecoder('utf8');
    return {
      push(chunk) {
        // Decode with a streaming UTF-8 decoder so a multi-byte Japanese character
        // split across two data chunks is assembled instead of becoming U+FFFD.
        let text;
        if (typeof chunk === 'string') {
          // A pending partial UTF-8 byte sequence cannot be completed by a string
          // chunk; drop decoder.end()'s replacement character instead of showing
          // U+FFFD in the GUI job log.
          text = remainder + decoder.end().replace(/\uFFFD$/, '') + chunk;
        } else {
          const bytes = Buffer.isBuffer(chunk)
            ? chunk
            : ArrayBuffer.isView(chunk)
              ? Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength)
              : Buffer.from(String(chunk ?? ''), 'utf8');
          text = remainder + decoder.write(bytes);
        }
        const parts = text.split(/\r?\n/);
        remainder = parts.pop() ?? '';
        for (const line of parts) {
          if (line.length > 0) appendLogLine(job, line);
        }
      },
      flush() {
        // A truncated multi-byte sequence at stream end (e.g. a killed child)
        // yields U+FFFD from decoder.end(); drop it instead of adding a
        // replacement-character line to the GUI job log.
        remainder += decoder.end().replace(/\uFFFD$/, '');
        if (remainder.length > 0) {
          appendLogLine(job, remainder);
          remainder = '';
        }
      },
    };
  }

  function pruneHistory() {
    while (jobs.length > historyCap) {
      // Remove the oldest finished job first so active jobs remain visible
      // and cancellable even when more than historyCap jobs run concurrently.
      let removeIdx = -1;
      for (let i = jobs.length - 1; i >= 0; i--) {
        if (jobs[i].status !== 'running') {
          removeIdx = i;
          break;
        }
      }
      if (removeIdx === -1) return;
      const [removed] = jobs.splice(removeIdx, 1);
      if (removed) {
        jobsById.delete(removed.id);
      }
    }
  }

  function startJob(jobType, params = {}) {
    const spec = buildJobCommandSpec(jobType, params, { workspaceRoot });
    const id = `job-${crypto.randomUUID().slice(0, 8)}`;
    const startedAt = new Date().toISOString();

    const job = {
      id,
      type: jobType,
      labelJa: spec.labelJa,
      status: 'running',
      startedAt,
      finishedAt: null,
      exitCode: null,
      progressHint: null,
      logs: [],
      summaryJa: `${spec.labelJa}を実行中…`,
    };

    jobs.unshift(job);
    jobsById.set(id, job);

    // A synchronous spawn failure (missing binary, EACCES, bad cwd) must still
    // produce a visible failed job snapshot instead of escaping as a 500 error.
    let child;
    try {
      child = spawnImpl(spec.command, spec.args, {
        cwd: spec.cwd,
        shell: false,
        detached: process.platform !== 'win32',
        stdio: ['ignore', 'pipe', 'pipe'],
        env: { ...process.env, ...spec.envOverrides },
      });
      if (!child) {
        throw new Error('spawn returned no child process');
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      appendLogLine(job, `[error] ${msg}`);
      job.status = 'failed';
      job.exitCode = null;
      job.finishedAt = new Date().toISOString();
      job.summaryJa = `${spec.labelJa}の起動に失敗しました: ${msg}`;
      pruneHistory();
      return toSnapshot(job);
    }

    activeProcs.set(id, child);
    pruneHistory();

    const stdoutHandler = createStreamLineHandler(job);
    const stderrHandler = createStreamLineHandler(job);
    streamHandlersById.set(id, [stdoutHandler, stderrHandler]);

    child?.stdout?.on?.('data', (chunk) => stdoutHandler.push(chunk));
    child?.stderr?.on?.('data', (chunk) => stderrHandler.push(chunk));

    let finalized = false;
    const finalize = (nextStatus, code, summaryJa) => {
      if (finalized) return;
      finalized = true;
      stdoutHandler.flush();
      stderrHandler.flush();
      activeProcs.delete(id);
      streamHandlersById.delete(id);
      if (job.status === 'canceled') {
        if (job.exitCode === null && typeof code === 'number') {
          job.exitCode = code;
        }
        return;
      }
      job.status = nextStatus;
      job.exitCode = typeof code === 'number' ? code : null;
      job.finishedAt = new Date().toISOString();
      job.summaryJa = summaryJa;
    };

    child?.once?.('error', (err) => {
      const msg = err instanceof Error ? err.message : String(err);
      appendLogLine(job, `[error] ${msg}`);
      finalize('failed', null, `${spec.labelJa}の起動に失敗しました: ${msg}`);
    });

    child?.once?.('close', (code) => {
      if (code === 0) {
        finalize('succeeded', 0, `${spec.labelJa}が完了しました`);
      } else {
        finalize('failed', typeof code === 'number' ? code : null, `${spec.labelJa}が失敗しました（exit=${code ?? 'unknown'}）`);
      }
    });

    return toSnapshot(job);
  }

  function listJobs() {
    return jobs.map(toSnapshot);
  }

  function getJob(id) {
    if (typeof id !== 'string' || !id) return null;
    const job = jobsById.get(id);
    return job ? toSnapshot(job) : null;
  }

  function cancelJob(id) {
    if (typeof id !== 'string' || !id) return null;
    const job = jobsById.get(id);
    if (!job) return null;
    if (job.status === 'running') {
      const proc = activeProcs.get(id);
      // A child that already exited (possibly via a signal) is only waiting for
      // 'close'; never signal its process group or mark a finished job canceled.
      if (proc && (proc.exitCode != null || proc.signalCode != null)) return toSnapshot(job);
      job.status = 'canceled';
      job.finishedAt = new Date().toISOString();
      job.summaryJa = `${job.labelJa}はキャンセルされました`;
      // Emit any buffered partial line right away: if the child ignores SIGTERM
      // (or keeps stdio open), its last diagnostic would otherwise never appear
      // in the GUI job log.
      const handlers = streamHandlersById.get(id);
      if (handlers) {
        for (const handler of handlers) handler.flush();
      }
      activeProcs.delete(id);
      if (proc && typeof proc.kill === 'function') {
        const killGroup = (sig) => {
          if (process.platform !== 'win32' && Number.isInteger(proc.pid) && proc.pid > 0) {
            try { process.kill(-proc.pid, sig); return; } catch {}
          }
          try { proc.kill(sig); } catch {}
        };
        killGroup('SIGTERM');
        const forceTimer = setTimeout(() => {
          if (proc.exitCode == null && proc.signalCode == null) killGroup('SIGKILL');
        }, 3000);
        forceTimer.unref?.();
        proc.once?.('exit', () => clearTimeout(forceTimer));
      }
    }
    return toSnapshot(job);
  }

  return {
    startJob,
    listJobs,
    getJob,
    cancelJob,
  };
}
