/**
 * Time-skip, from the App Host.
 *
 * Strata Control owns the job: checkpointing, isolated candidates, the checks and the decision all
 * live in `strata_control/time_skip.py` and are driven through the `strata timeskip` CLI. This
 * module is only the bridge — it starts that command, streams its output, and reads back the durable
 * `run.json` the job writes.
 *
 * Two rules it must not break:
 *
 *   1. **It never decides anything.** Whether a candidate was kept is the job's answer, read from
 *      disk. This module does not compute a status, a score or a progress fraction.
 *   2. **It never reports progress it does not have.** The job's phases are coarse and a check can
 *      take minutes with nothing to say, so the stream carries what the command actually printed and
 *      the UI shows a phase, not a percentage.
 *
 * A run is a job, not a request: it outlives the HTTP call that started it. The endpoint returns the
 * run id immediately and the client follows it with `/api/timeskip/status`.
 */
import { spawn } from 'node:child_process';
import { endTreeThenKill, ownGroup } from './process-tree.mjs';
import { existsSync, readFileSync, readdirSync, realpathSync, rmSync, statSync } from 'node:fs';
import { isAbsolute, join, relative, resolve } from 'node:path';
import { timeSkipDir } from './platform-paths.mjs';

const RUN_ID_RE = /^[0-9a-f]{8,64}$/;
const TERMINAL = new Set(['completed', 'cancelled', 'failed', 'interrupted']);
const SKIP_DIRS = new Set(['.git', '.strata', '__pycache__', 'node_modules']);
const MAX_TEXT_BYTES = 200_000;
const MAX_SAME_BYTES = 64 * 1024 * 1024;
const MAX_LISTED = 60;
const MAX_WITH_TEXT = 12;
const MAX_CLI_STDOUT_CHARS = 2 * 1024 * 1024;
const MAX_CLI_STDERR_CHARS = 256 * 1024;
const MAX_STOPPED_IDS = 500;
const DEFAULT_TIMEOUT_MS = 30 * 60 * 1000;
const REVISION_MSG_PREFIX = [
  'You are improving a copy of the user\'s work. The current folder is that copy: the original is safe and you cannot see it.',
  'Rules:',
  '1. Work only inside the current folder. Never read or write outside it.',
  '2. Make the change the user asked for by creating or editing files here. If the folder is empty, create the file(s) the request needs.',
  '3. Do not delete the user\'s files unless the request says to.',
  '4. Do not run long programs or start servers.',
  '5. When you are done, answer in one or two plain sentences: what you changed.',
  '',
  'The request:',
  '',
].join('\n');

/** Where runs are recorded. Mirrors the CLI's own default resolution. */
function stateDir(env = process.env) {
  return timeSkipDir(env);
}

function readRun(root, id) {
  const file = join(root, id, 'run.json');
  try {
    const parsed = JSON.parse(readFileSync(file, 'utf8'));
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : null;
  } catch {
    // A partially written record is not a run: the job writes atomically, so a parse failure means
    // something else touched the file. Report it as missing rather than as an empty run.
    return null;
  }
}

function listRuns(root) {
  if (!root) return [];
  let entries;
  try { entries = readdirSync(root, { withFileTypes: true }); } catch { return []; }
  const out = [];
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const run = readRun(root, entry.name);
    if (run) out.push(summarise(run));
  }
  return out.sort((a, b) => (Number(b.startedAt) || 0) - (Number(a.startedAt) || 0));
}

function mapChecks(list) {
  if (!Array.isArray(list) || !list.length) return [];
  const out = [];
  for (let i = 0; i < list.length; i++) {
    const c = list[i];
    if (c && typeof c === 'object') out.push({ id: c.id, outcome: c.outcome, kind: c.kind });
  }
  return out;
}

/**
 * The projection the UI consumes.
 *
 * Everything here is copied from the job's own record. `decision` and `needsUserReview` are the
 * job's answers; `phase` is its current state. There is deliberately no derived `percent`.
 */
function summarise(run) {
  const attempts = [];
  if (Array.isArray(run.attempts)) {
    for (let i = 0; i < run.attempts.length; i++) {
      const a = run.attempts[i];
      if (!a || typeof a !== 'object') continue;
      attempts.push({
        index: a.index,
        decision: a.decision ?? null,
        reason: a.reason ?? '',
        checks: mapChecks(a.checks),
      });
    }
  }
  const checkpoints = [];
  if (Array.isArray(run.checkpoints)) {
    for (let i = 0; i < run.checkpoints.length; i++) {
      const c = run.checkpoints[i];
      if (!c || typeof c !== 'object') continue;
      checkpoints.push({
        id: c.id,
        label: c.label,
        digest: c.digest,
        checks: mapChecks(c.checks),
      });
    }
  }
  return {
    id: run.id,
    phase: run.state,
    workspace: run.workspace,
    prompt: run.prompt,
    startedAt: run.started_at ?? null,
    finishedAt: run.finished_at ?? null,
    attempts,
    checkpoints,
    selectedCheckpoint: run.selected_checkpoint ?? null,
    decision: run.decision ?? null,
    // `unknown` checks must survive to the UI as unknown; a caller that renders this as a failure
    // or as a pass is the bug this field exists to prevent.
    needsUserReview: Boolean(run.decision?.needs_user_review),
    error: run.error ?? null,
  };
}

/** Every file under a folder, collected into a Set as relative forward-slash paths. */
function walkFilesSet(root) {
  const out = new Set();
  if (!root || !existsSync(root)) return out;
  let count = 0;
  const walk = (dir, relPrefix) => {
    let entries;
    try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return; }
    for (const entry of entries) {
      if (count > 5000) return;
      const full = join(dir, entry.name);
      if (entry.isDirectory()) {
        if (!SKIP_DIRS.has(entry.name)) {
          walk(full, relPrefix ? `${relPrefix}/${entry.name}` : entry.name);
        }
      } else if (entry.isFile()) {
        count += 1;
        out.add(relPrefix ? `${relPrefix}/${entry.name}` : entry.name);
      }
    }
  };
  walk(root, '');
  return out;
}

function readText(path) {
  try {
    if (statSync(path).size > MAX_TEXT_BYTES) return { big: true };
    const buffer = readFileSync(path);
    if (buffer.subarray(0, 4096).includes(0)) return { binary: true, buffer };
    return { text: buffer.toString('utf8') };
  } catch { return { missing: true }; }
}

/** Whether two files hold the same bytes (a big file that did not change must not be listed as changed). Files over 64 MB are treated as changed. */
function sameBytes(a, b) {
  try {
    const sa = statSync(a), sb = statSync(b);
    if (sa.size !== sb.size) return false;
    if (sa.size > MAX_SAME_BYTES) return false;
    if (sa.size === 0) return true;
    return readFileSync(a).equals(readFileSync(b));
  } catch { return false; }
}

function lastNonEmptyLine(text) {
  const trimmed = String(text ?? '').trim();
  if (!trimmed) return '';
  const nl = trimmed.lastIndexOf('\n');
  return nl >= 0 ? trimmed.slice(nl + 1) : trimmed;
}

/** What the assistant is told for one revision attempt. It works on a copy, so it is told to stay in it and to say what it did. */
export function timeskipRevisionMessage(request) {
  return REVISION_MSG_PREFIX + String(request).trim();
}

/**
 * Forget a trial the host drove: its entry, its model choice, and the chat's pointer to it, but only while that pointer is still this trial.
 * A chat can start a second trial before the first ends; the first one's end used to remove the chat's pointer to the second, so the chat's
 * Stop went to the assistant and the running trial went on (#4611).
 * @param {{trials: Map<string, {chatId?: string|null}>, trialByChat: Map<string, string>, choices?: Map<string, unknown>}} maps
 */
export function forgetTrial(maps, id) {
  if (!maps || !maps.trials) return;
  const { trials, trialByChat, choices } = maps;
  const trial = trials.get(id);
  trials.delete(id);
  choices?.delete(id);
  if (trial?.chatId && trialByChat.get(trial.chatId) === id) trialByChat.delete(trial.chatId);
}

/** End a process and everything it started (the job, the Python it runs, the revision command and its Node). */
function killTree(child) {
  endTreeThenKill(child);          // Windows: taskkill /T. Linux and macOS: the job leads its own process group (startDetached), so the group is ended (#4529 #4570)
}

/** How big a folder is, stopping early once it is clearly too big to copy for a trial. */
export function measureFolder(root, { maxFiles = 3000, maxBytes = 300 * 1024 * 1024 } = {}) {
  let files = 0, bytes = 0, tooBig = false;
  const walk = dir => {
    if (tooBig) return;
    let entries;
    try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return; }
    for (const entry of entries) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) { if (!SKIP_DIRS.has(entry.name)) walk(full); }
      else if (entry.isFile()) {
        files += 1;
        try { bytes += statSync(full).size; } catch { /* ignore */ }
        if (files > maxFiles || bytes > maxBytes) { tooBig = true; return; }
      }
      if (tooBig) return;
    }
  };
  walk(root);
  return { files, bytes, tooBig };
}

/**
 * What a run changed, file by file: the saved original against the revision, for the Compare view.
 * Reads the folders the job itself kept; it decides nothing.
 */
/** Pictures the Compare view shows side by side (read as bytes through /api/timeskip/file, never as text). */
export const IMAGE_TYPES = { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', gif: 'image/gif', webp: 'image/webp', svg: 'image/svg+xml', bmp: 'image/bmp' };
const MAX_IMAGE_BYTES = 12 * 1024 * 1024;
export const imageTypeOf = path => {
  const s = String(path);
  const dot = s.lastIndexOf('.');
  const ext = (dot >= 0 ? s.slice(dot + 1) : s).toLowerCase();
  return Object.hasOwn(IMAGE_TYPES, ext) ? IMAGE_TYPES[ext] : null;
};

/** The two folders a run compares: the saved original and the revision (or the last attempt when the checks kept nothing). */
export function runRoots(record) {
  const checkpoints = Array.isArray(record?.checkpoints) ? record.checkpoints : [];
  let baseline;
  let selected;
  const selectedId = record?.selected_checkpoint;
  for (let i = 0; i < checkpoints.length; i++) {
    const c = checkpoints[i];
    if (!baseline && c?.label === 'baseline') baseline = c;
    if (!selected && c?.id === selectedId) selected = c;
  }
  const attempts = Array.isArray(record?.attempts) ? record.attempts : [];
  const last = attempts[attempts.length - 1] ?? null;
  const useAttempt = !selected || selected.id === baseline?.id;
  return { baseRoot: baseline?.path ?? null, updatedRoot: (useAttempt ? last?.path : selected?.path) ?? null, useAttempt, last };
}

/** The absolute path of one picture of a run, for one side, or null: not a picture, not inside the run's folder, missing or too big. */
export function runImagePath(record, relPath, version) {
  const rel = String(relPath ?? '');
  if (!rel || rel.includes('\0') || !imageTypeOf(rel)) return null;
  const { baseRoot, updatedRoot } = runRoots(record);
  const root = version === 'original' ? baseRoot : version === 'updated' ? updatedRoot : null;
  if (!root) return null;
  const full = resolve(root, ...rel.split('/'));
  const inside = relative(resolve(root), full);
  if (!inside || inside.startsWith('..') || isAbsolute(inside)) return null;
  try {
    const realRoot = realpathSync(root);
    const realFull = realpathSync(full);
    const realInside = relative(realRoot, realFull);
    if (!realInside || realInside.startsWith('..') || isAbsolute(realInside)) return null;
    const st = statSync(realFull);
    return st.isFile() && st.size <= MAX_IMAGE_BYTES ? realFull : null;
  } catch { return null; }
}

/**
 * Files that are the program's own housekeeping, not the person's work: a browser profile, a cache folder, a tool's hidden folder. They are
 * still listed when they changed (never hidden from the person), but last, and without their contents, so the comparison opens on the work
 * that was asked for and not on a cache file.
 */
const NOISE_DIR = /^(?:\.[^.]|__pycache__$|node_modules$|cache$|gpucache$|code cache$|crashpad$|shadercache$)/i;
export const isNoisePath = path => {
  const s = String(path);
  let start = 0;
  let slash = s.indexOf('/');
  while (slash !== -1) {
    if (NOISE_DIR.test(s.slice(start, slash))) return true;
    start = slash + 1;
    slash = s.indexOf('/', start);
  }
  return false;
};
const NOISE_LISTED = 5;

/** Order in the Compare view: the page or document that was made first, other readable work next, pictures, then everything else, then housekeeping. */
function rankOf(entry) {
  if (entry.noise) return 4;
  if (entry.unreadable) return 3;
  const s = String(entry.path);
  const dot = s.lastIndexOf('.');
  const ext = (dot >= 0 ? s.slice(dot + 1) : s).toLowerCase();
  if (ext === 'html' || ext === 'htm') return 0;
  if (entry.image) return 2;
  return 1;
}

export function diffRun(record) {
  // A kept checkpoint is the revision; when nothing was kept (the checks could not decide) the person looks at the last attempt.
  const { baseRoot, updatedRoot, useAttempt, last } = runRoots(record);
  if (!baseRoot || !updatedRoot) return { files: [], applyAttempt: null, more: 0 };
  const baseSet = walkFilesSet(baseRoot);
  const updatedSet = walkFilesSet(updatedRoot);
  const merged = new Set(baseSet);
  for (const p of updatedSet) merged.add(p);
  const paths = [...merged].sort();
  const found = [];
  let allNoise = true;
  for (let i = 0; i < paths.length; i++) {
    const path = paths[i];
    const inA = baseSet.has(path);
    const inB = updatedSet.has(path);
    const pathA = join(baseRoot, path);
    const pathB = join(updatedRoot, path);
    const noise = isNoisePath(path);
    // Housekeeping is compared as bytes only (never read as text): a browser profile can hold thousands of files.
    if (noise) {
      const differs = !inA || !inB || !sameBytes(pathA, pathB);
      if (differs) {
        const entry = { path, status: !inA ? 'added' : !inB ? 'removed' : 'changed', unreadable: true, noise: true, _rank: 4 };
        found.push(entry);
      }
      continue;
    }
    if (imageTypeOf(path)) {
      // A picture is compared as bytes and shown from the file itself, never read as text.
      const differs = !inA || !inB || !sameBytes(pathA, pathB);
      if (!differs) continue;
      const entry = { path, status: !inA ? 'added' : !inB ? 'removed' : 'changed', image: true };
      entry._rank = rankOf(entry);
      found.push(entry);
      allNoise = false;
      continue;
    }
    const a = inA ? readText(pathA) : { missing: true };
    const b = inB ? readText(pathB) : { missing: true };
    const status = a.missing ? 'added' : b.missing ? 'removed' : null;
    if (!status && a.text !== undefined && a.text === b.text) continue;
    // A file too big to read as text is the same file when its bytes are the same: it must not show up as a change.
    if (!status && (a.big || b.big) && sameBytes(pathA, pathB)) continue;
    if (!status && !a.text && !b.text && !a.big && !b.big) {
      // Both binary: compare already-read buffers without re-reading from disk.
      if (a.buffer && b.buffer ? a.buffer.equals(b.buffer) : sameBytes(pathA, pathB)) continue;
    }
    const entry = { path, status: status ?? 'changed' };
    const textual = (a.text !== undefined || a.missing) && (b.text !== undefined || b.missing);
    if (textual) entry._text = { original: a.text ?? '', updated: b.text ?? '' };
    else entry.unreadable = true;
    entry._rank = rankOf(entry);
    found.push(entry);
    allNoise = false;
  }
  // Only housekeeping changed (a cache, a browser profile): the assistant changed nothing the person asked about.
  if (found.length && allNoise) return { files: [], applyAttempt: useAttempt ? (last?.index ?? null) : null, more: 0, housekeeping: found.length };
  found.sort((x, y) => x._rank - y._rank || (x.path < y.path ? -1 : x.path > y.path ? 1 : 0));
  const files = [];
  let withText = 0, more = 0, noiseListed = 0;
  for (let i = 0; i < found.length; i++) {
    const entry = found[i];
    if (entry.noise && noiseListed >= NOISE_LISTED) { more += 1; continue; }
    if (files.length >= MAX_LISTED) { more += 1; continue; }
    if (entry.noise) noiseListed += 1;
    const { _text, _rank, ...rest } = entry;
    void _rank;
    if (_text) { if (withText < MAX_WITH_TEXT) { rest.original = _text.original; rest.updated = _text.updated; withText += 1; } else rest.unreadable = true; }
    files.push(rest);
  }
  return { files, applyAttempt: useAttempt ? (last?.index ?? null) : null, more };
}

/**
 * Run one `strata timeskip …` command and collect its result.
 *
 * The command is given a bounded time. A Time-skip run can legitimately take many minutes (each
 * attempt is an agent turn), so the default bound is generous, and exceeding it is reported as a
 * timeout rather than as success.
 */
export function createTimeSkip({ repoRoot, python, pythonArgs = [], timeoutMs = DEFAULT_TIMEOUT_MS, env = process.env } = {}) {
  const cli = join(repoRoot, 'strata.py');
  const safeTimeoutMs = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : DEFAULT_TIMEOUT_MS;

  /** Runs this host started and is still driving. A run that is not terminal and not in here died with its host. */
  const live = new Map();
  /** id -> promise that settles when the job's process has ended. */
  const endedOf = new Map();
  /** Runs the person stopped: their folders are deleted, so the answer to "what became of it" is kept here (until the host restarts). */
  const stopped = new Set();
  const withLive = summary => (summary && !TERMINAL.has(summary.phase) && !live.has(summary.id) ? { ...summary, phase: 'interrupted' } : summary);

  function appendBoundedTail(current, chunk, maxChars) {
    const next = current + chunk;
    return next.length > maxChars ? next.slice(next.length - maxChars) : next;
  }

  function runCli(args, { signal } = {}) {
    if (signal?.aborted) {
      return Promise.resolve({ ok: false, code: null, error: 'the Time-skip command was cancelled' });
    }
    return new Promise((resolve) => {
      let settled = false;
      const finish = (result) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        signal?.removeEventListener?.('abort', onAbort);
        resolve(result);
      };
      const root = stateDir(env);
      const child = spawn(python, [...pythonArgs, cli, ...args, '--output', 'json'], {
        cwd: repoRoot,
        windowsHide: true,
        detached: ownGroup(),
        env: { ...env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', STRATA_TIMESKIP_DIR: root },
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      let stdout = '';
      let stderr = '';
      let timedOut = false;
      const timer = setTimeout(() => {
        timedOut = true;
        killTree(child);
      }, safeTimeoutMs);
      timer.unref?.();
      const onAbort = () => {
        killTree(child);
      };
      signal?.addEventListener?.('abort', onAbort, { once: true });

      child.stdout.on('data', (b) => {
        stdout = appendBoundedTail(stdout, b.toString(), MAX_CLI_STDOUT_CHARS);
      });
      child.stderr.on('data', (b) => {
        stderr = appendBoundedTail(stderr, b.toString(), MAX_CLI_STDERR_CHARS);
      });
      child.on('error', (e) => {
        finish({ ok: false, code: null, error: `could not start the Time-skip command: ${e.message}` });
      });
      child.on('close', (code) => {
        if (timedOut) {
          finish({ ok: false, code, error: `the Time-skip command did not finish within ${Math.round(safeTimeoutMs / 1000)}s` });
          return;
        }
        // The CLI's machine envelope is one JSON object on stdout; anything else is a defect worth
        // surfacing rather than guessing at.
        let parsed = null;
        try {
          parsed = JSON.parse(lastNonEmptyLine(stdout));
        } catch {
          parsed = null;
        }
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          finish({ ok: false, code, error: stderr.trim() || stdout.trim() || `the command exited ${code} with no JSON` });
          return;
        }
        finish({ ok: Boolean(parsed.ok), code, envelope: parsed, stderr: stderr.trim() });
      });
    });
  }

  return {
    stateDir: () => stateDir(env),

    /** Every recorded run, newest first. */
    list: () => listRuns(stateDir(env)).map(withLive),

    /** One run's durable record, or null. */
    status: (id) => {
      if (!RUN_ID_RE.test(String(id ?? ''))) return null;
      if (stopped.has(id)) return { id, phase: 'cancelled', workspace: null, prompt: null, startedAt: null, finishedAt: null, attempts: [], checkpoints: [], selectedCheckpoint: null, decision: null, needsUserReview: false, error: null };
      const run = readRun(stateDir(env), id);
      return run ? withLive(summarise(run)) : null;
    },

    /** The changed files of a run (saved original against the revision), for the Compare view. */
    files: id => {
      if (!RUN_ID_RE.test(String(id ?? ''))) return null;
      const run = readRun(stateDir(env), id);
      return run ? diffRun(run) : null;
    },

    /** One picture of a run (original or updated), for the Compare view: { path, type } or null. */
    image: (id, relPath, version) => {
      if (!RUN_ID_RE.test(String(id ?? ''))) return null;
      const run = readRun(stateDir(env), id);
      const full = run ? runImagePath(run, relPath, version) : null;
      return full ? { path: full, type: imageTypeOf(relPath) } : null;
    },

    /** Settles when the job's process has ended (immediately for a run this host is not driving). */
    whenEnded: id => endedOf.get(id) ?? Promise.resolve(),

    /**
     * Stop a run and clean up after it: the job and everything it started are ended (the whole process tree), and the run's folder, which
     * holds the copies of the person's files, is deleted. The person's own files were never touched by the run. Afterwards the run reads as
     * cancelled. Returns false for an id that is not a run.
     */
    async stop(id) {
      if (!RUN_ID_RE.test(String(id ?? ''))) return false;
      const folder = join(stateDir(env), id);
      if (!live.has(id) && !existsSync(folder) && !stopped.has(id)) return false;
      if (stopped.size >= MAX_STOPPED_IDS) {
        const oldest = stopped.values().next().value;
        if (oldest !== undefined) stopped.delete(oldest);
      }
      stopped.add(id);
      const child = live.get(id);
      if (child) killTree(child);
      let waitTimer = null;
      try {
        await Promise.race([
          endedOf.get(id) ?? Promise.resolve(),
          new Promise(r => { waitTimer = setTimeout(r, 8000); waitTimer.unref?.(); }),
        ]);
      } finally {
        if (waitTimer !== null) clearTimeout(waitTimer);
      }
      for (let i = 0; i < 6 && existsSync(folder); i++) {
        try { rmSync(folder, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { await new Promise(r => setTimeout(r, 400)); }
      }
      return true;
    },


    /**
     * Start a run. Returns as soon as the job has been *accepted*; the caller follows the run id.
     *
     * Note the deliberate absence of a `reviseCommand` argument: a revision is performed by the
     * Harness through `integrations/harness/revise_once.py`, and letting an HTTP caller supply an
     * arbitrary shell command would hand a remote caller command execution. The path is configured,
     * not requested.
     */
    async start({ workspace, prompt, attempts = 2, reviseCommand = null, signal } = {}) {
      if (!workspace || typeof workspace !== 'string') {
        return { ok: false, code: 2, error: 'workspace is required' };
      }
      if (!prompt || typeof prompt !== 'string') {
        return { ok: false, code: 2, error: 'prompt is required' };
      }
      const args = ['timeskip', 'run', '--workspace', workspace, '--prompt', prompt,
        '--attempts', String(Math.max(0, Math.min(10, Number(attempts) || 0)))];
      if (reviseCommand) args.push('--revise-command', reviseCommand);
      const result = await runCli(args, { signal });
      if (!result.ok) return { ok: false, code: result.code ?? 6, error: result.error ?? result.stderr };
      const run = result.envelope?.run;
      return run ? { ok: true, run: summarise(run) } : { ok: false, code: 6, error: 'the job reported success but wrote no run record' };
    },

    /**
     * Start a run and return as soon as its record exists; the job goes on without the caller waiting.
     * The caller follows the run id with `status`. A command that ends before any record appears is an error, in the command's words.
     */
    async startDetached({ workspace, prompt, attempts = 1, reviseCommand = null, extraEnv = {} } = {}) {
      if (!workspace || typeof workspace !== 'string') return { ok: false, code: 2, error: 'workspace is required' };
      if (!prompt || typeof prompt !== 'string') return { ok: false, code: 2, error: 'prompt is required' };
      const root = stateDir(env);
      const before = new Set(existsSync(root) ? readdirSync(root) : []);
      const args = ['timeskip', 'run', '--workspace', workspace, '--prompt', prompt,
        '--attempts', String(Math.max(0, Math.min(10, Number(attempts) || 0))), '--output', 'json'];
      if (reviseCommand) args.push('--revise-command', reviseCommand);
      const child = spawn(python, [...pythonArgs, cli, ...args], {
        cwd: repoRoot, windowsHide: true, detached: ownGroup(), env: { ...env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', ...extraEnv, STRATA_TIMESKIP_DIR: root }, stdio: ['ignore', 'pipe', 'pipe'],
      });
      let out = '', err = '', closed = null, capturing = true;
      child.stdout.on('data', b => { if (capturing) out = appendBoundedTail(out, b.toString(), MAX_CLI_STDERR_CHARS); });
      child.stderr.on('data', b => { if (capturing) err = appendBoundedTail(err, b.toString(), MAX_CLI_STDERR_CHARS); });
      const ended = new Promise(resolve => {
        child.on('error', e => { closed = { code: null, error: `could not start the Time-skip command: ${e.message}` }; resolve(); });
        child.on('close', code => { closed = { code }; resolve(); });
      });
      const deadline = Date.now() + 20_000;
      let id = null;
      while (!id && Date.now() < deadline) {
        if (existsSync(root)) {
          let names = [];
          try { names = readdirSync(root); } catch { names = []; }
          for (const name of names) {
            if (before.has(name)) continue;
            const run = readRun(root, name);
            if (run && run.prompt === prompt) { id = name; break; }
          }
        }
        if (id || closed) break;
        await new Promise(r => setTimeout(r, 100));
      }
      capturing = false;
      if (!id) {
        if (!closed) { killTree(child); return { ok: false, code: 6, error: 'the Time-skip job did not start in time' }; }
        let message = closed.error ?? '';
        try { const parsed = JSON.parse(lastNonEmptyLine(out)); message = message || parsed?.error?.message || parsed?.error || ''; } catch { /* not JSON */ }
        return { ok: false, code: closed.code ?? 6, error: String(message || err.trim() || out.trim() || 'the Time-skip command ended without a run').slice(0, 600) };
      }
      out = '';
      err = '';
      live.set(id, child);
      endedOf.set(id, ended);
      // Both maps are keyed by the run id and nothing waits on them once the job has ended: `stop` took the promise
      // before it settled (afterwards `?? Promise.resolve()` answers at once), so the ended run leaves both. The
      // run's own record on disk is what stays, and `list` reads that.
      void ended.then(() => { live.delete(id); endedOf.delete(id); });
      const started = readRun(root, id);
      return started ? { ok: true, run: withLive(summarise(started)) } : { ok: false, code: 6, error: 'the Time-skip run record disappeared' };
    },

    /** Apply the retained result, or preview it. Refuses when the destination changed. */
    async apply({ id, workspace = null, dryRun = false, restore = false, attempt = null, signal } = {}) {
      if (!RUN_ID_RE.test(String(id ?? ''))) {
        return { ok: false, code: 2, error: 'a run id is required' };
      }
      const args = ['timeskip', 'apply', id];
      if (workspace) args.push('--workspace', workspace);
      if (dryRun) args.push('--dry-run');
      if (restore) args.push('--restore');
      if (attempt !== null && attempt !== undefined) args.push('--attempt', String(Math.max(1, Math.floor(Number(attempt)) || 1)));
      const result = await runCli(args, { signal });
      if (!result.ok) {
        // Exit 6 is the documented "refused / uncertain" code, which is how a concurrent user edit
        // arrives here. It is a normal outcome, not an internal error.
        return { ok: false, code: result.code ?? 6, conflict: result.code === 6,
                 error: result.error ?? result.stderr };
      }
      return { ok: true, apply: result.envelope?.apply ?? result.envelope?.restore ?? null };
    },
  };
}
