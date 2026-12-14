/**
 * The app's side of the auto-tuner. The tuner itself is Strata Control's (`strata tune auto`, `strata presets`): the same code and the
 * same preset store the Terminal uses, so tuning in one place covers the other. This module only runs those commands, follows the
 * status file the tuner rewrites at every step, and turns the answer into the sentence the app shows. It measures nothing itself.
 */
import { randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import { StringDecoder } from 'node:string_decoder';
import { endTreeThenKill, ownGroup } from './process-tree.mjs';
import { mkdirSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';

const MODES = new Set(['quick', 'thorough']);
const USES = new Set(['chat', 'coding']);
const PRESET_ID_RE = /^[0-9a-f]{8,32}$/;
const UNDO_ID_RE = /^[0-9a-zA-Z_][0-9a-zA-Z_-]{0,63}$/;
const MAX_STDOUT_CHARS = 2_000_000;
const TRIM_STDOUT_CHARS = 1_000_000;
const MAX_STDERR_CHARS = 100_000;
const TRIM_STDERR_CHARS = 50_000;

function parseJsonOutput(raw) {
  const text = raw.trim();
  if (!text) return null;
  const start = text.indexOf('{');
  if (start < 0) return null;
  try { const p = JSON.parse(text.slice(start)); return p && typeof p === 'object' && !Array.isArray(p) ? p : null; } catch { return null; }
}

function lastErrorLine(stderr, fallback) {
  const lines = stderr.split(/\r?\n/);
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].trim();
    if (line) return line;
  }
  return fallback;
}

function collectStreams(child) {
  const state = { out: '', err: '' };
  const collect = (stream, key, limit, keep) => {
    if (!stream) return;
    const decoder = new StringDecoder('utf8');
    const append = text => {
      state[key] += text;
      if (state[key].length > limit) state[key] = state[key].slice(-keep);
    };
    stream.on('data', c => append(typeof c === 'string' ? c : decoder.write(c)));
    child.once('close', () => append(decoder.end()));
  };
  collect(child.stdout, 'out', MAX_STDOUT_CHARS, TRIM_STDOUT_CHARS);
  collect(child.stderr, 'err', MAX_STDERR_CHARS, TRIM_STDERR_CHARS);
  return state;
}

/** The one sentence a finished tune is reported with (plain words; the numbers are the tuner's own). */
export function resultSentence(result) {
  if (!result) return 'The tune did not finish.';
  const name = result.preset?.name;
  if (result.code === 'busy_pc') return 'Your PC was busy, so the measurements were not reliable. Nothing was changed. Try again when it is quiet.';
  if (result.outcome === 'improved') {
    const rawGain = Number(result.gain_pct);
    const gain = Number.isFinite(rawGain) ? Math.max(0, Math.round(rawGain)) : 0;
    return `+${gain}% faster answers${name ? `, saved as '${name}'` : ''}`;
  }
  if (result.outcome === 'default_confirmed') return `Your current settings are already the fastest we found${name ? `. Saved as '${name}' so it is not tuned again` : ''}`;
  return result.message || 'Nothing was changed.';
}

export function createAutoTune({ launcher, workDir, spawnProcess = spawn, pollMs = 1500 }) {
  mkdirSync(workDir, { recursive: true });
  const safePollMs = Number.isFinite(pollMs) && pollMs > 0 ? pollMs : 1500;

  const spawnStrata = args => {
    const l = launcher();
    return spawnProcess(l.command, [...(l.prefix ?? []), ...args], { cwd: l.cwd, windowsHide: true, detached: ownGroup(), stdio: ['ignore', 'pipe', 'pipe'], env: l.env });
  };

  /** Run one CLI command and read its JSON. Rejects only when the command cannot start or times out. */
  function run(args, { timeoutMs = 60_000 } = {}) {
    const safeTimeoutMs = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : 60_000;
    return new Promise((resolve, reject) => {
      const child = spawnStrata(args);
      const streams = collectStreams(child);
      let done = false;
      const finish = (fn, v) => { if (done) return; done = true; clearTimeout(alarm); fn(v); };
      const alarm = setTimeout(() => {
        if (Number.isInteger(child?.pid) && child.pid > 0) endTreeThenKill(child, 2000);
        else { try { child.kill('SIGTERM'); } catch { /* gone */ } }
        finish(reject, new Error('Strata did not answer in time.'));
      }, safeTimeoutMs);
      alarm.unref?.();
      child.on('error', e => finish(reject, new Error(`Strata could not start: ${e.message}`)));
      child.on('close', code => {
        finish(resolve, { code, json: parseJsonOutput(streams.out), text: streams.out.trim(), stderr: streams.err.trim() });
      });
    });
  }

  const runJson = async (args, timeoutMs, fallback) => {
    const r = await run([...args, '--output', 'json'], { timeoutMs });
    if (r.json?.ok === false) throw new Error(r.json.error?.message ?? fallback);
    if (r.code !== 0 || !r.json) throw new Error(lastErrorLine(r.stderr, fallback));
    return r.json;
  };

  return {
    run,
    /** Which saved tuning these choices start with, and whether it is still valid (reads only). */
    status(configPath) { return runJson(['presets', 'status', configPath], 45_000, 'The saved tuning could not be read.'); },
    /** What a start will really run: the saved tuning's values on top of the configuration (Expert mode shows these). */
    effective(configPath) { return runJson(['presets', 'effective', configPath], 45_000, 'The tuned values could not be read.'); },
    /** Switch the saved tuning off for these choices (kept, can be switched on again with apply). */
    off(configPath) { return runJson(['presets', 'off', configPath], 45_000, 'The saved tuning could not be switched off.'); },
    list() { return runJson(['presets', 'list'], 30_000, 'The saved tunings could not be read.'); },
    async action(kind, id, extra = {}) {
      const idStr = String(id ?? '');
      if (kind === 'undo' ? !UNDO_ID_RE.test(idStr) : !PRESET_ID_RE.test(idStr)) throw new Error('Choose a saved tuning.');
      const args = {
        apply: ['presets', 'apply', idStr], delete: ['presets', 'delete', idStr], undo: ['presets', 'undo', idStr],
        rename: ['presets', 'rename', idStr, String(extra.name ?? '').slice(0, 80)],
      }[kind];
      if (!args) throw new Error('Choose a supported action.');
      return runJson(args, 30_000, 'That did not work.');
    },
    /** Undo by configuration: back to the tuning that was active before (or the standard settings). */
    undoFor(configPath) { return runJson(['presets', 'undo', 'x', '--config', configPath], 45_000, 'There is nothing to undo.'); },

    /**
     * The long jobs: `tune auto` and `presets recheck`. `job` is a native-control job: `job.process` lets Stop end it,
     * `job.progress` carries what the status file says (stage, minutes left, runs done) and `job.summary` the sentence.
     */
    async start(job, kind, opts, { onProgress = () => {} } = {}) {
      const tag = String(job.id ?? '').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 8) || randomUUID().slice(0, 8);
      const statusFile = join(workDir, `tune-${tag}.status.json`);
      const work = join(workDir, `tune-${tag}`);
      rmSync(statusFile, { force: true });
      let args;
      if (kind === 'recheck') {
        if (!opts.presetId) throw new Error('Choose a saved tuning to check.');
        args = ['presets', 'recheck', opts.presetId, opts.configPath, '--output', 'json', '--status-file', statusFile, '--work-dir', work];
      } else {
        const mode = MODES.has(opts.mode) ? opts.mode : 'quick';
        const use = USES.has(opts.use) ? opts.use : 'chat';
        args = ['tune', 'auto', opts.configPath, '--mode', mode, '--use', use, '--output', 'json', '--status-file', statusFile, '--work-dir', work, '--goal', opts.goal === 'room' ? 'room' : 'speed'];
        const leaveRam = Number(opts.leaveRam);
        if (Number.isFinite(leaveRam) && leaveRam > 0) args.push('--leave-ram', String(Math.max(0, Math.min(50, Math.round(leaveRam)))));
        if (opts.allowSmallDifferences) args.push('--allow-small-differences');
        // For headless checks on a PC where another engine runs: do not wait for it (the tuner would sit in its quiet check).
        if (process.env.STRATA_TUNE_NO_QUIET_CHECK === '1') args.push('--no-quiet-check');
        if (opts.name) args.push('--name', String(opts.name).slice(0, 80));
      }
      const child = spawnStrata(args);
      job.process = child;
      const streams = collectStreams(child);
      let lastStatusRaw = '';
      const poll = () => {
        try {
          const raw = readFileSync(statusFile, 'utf8');
          if (raw === lastStatusRaw) return;
          lastStatusRaw = raw;
          const p = JSON.parse(raw);
          if (p && typeof p === 'object' && !Array.isArray(p) && p.state !== 'done') {
            job.progress = {
              stage: p.stage, text: p.text ?? null, minutesLeft: p.minutes_left ?? null,
              runsDone: p.runs_done ?? 0, runsPlanned: p.runs_planned ?? 0, elapsedS: p.elapsed_s ?? 0,
              step: p.message ?? '', speeds: Array.isArray(p.speeds) ? p.speeds : [],
            };
            onProgress(job.progress);
          }
        } catch { /* not written yet */ }
      };
      const timer = setInterval(poll, safePollMs);
      timer.unref?.();
      try {
        const code = await new Promise((resolve, reject) => { child.on('error', reject); child.on('close', resolve); });
        if (job.state && job.state !== 'running') return null;      // stopped by the user
        const json = parseJsonOutput(streams.out);
        if (!json) throw new Error(lastErrorLine(streams.err, `The tune stopped (exit ${code}).`));
        if (json.ok === false) throw new Error(json.error?.message ?? 'The tune failed.');
        const result = json.result ?? json;
        // tune_commands.py returns 6 for both a failed baseline and an
        // inconclusive run. Only the latter is a valid no-change result.
        const inconclusive = kind !== 'recheck' && code === 6 && result.outcome === 'inconclusive';
        if (code !== 0 && !inconclusive) {
          throw new Error(result.message || lastErrorLine(streams.err, `The tune stopped (exit ${code}).`));
        }
        if (kind === 'recheck') return { summary: json.verdict === 'keep' ? 'Still as fast as when it was saved.' : (json.reason ?? 'Checked.'), ...json };
        return { summary: resultSentence(result), ...result };
      } finally {
        clearInterval(timer);
        job.process = null;
        rmSync(statusFile, { force: true });
        try { rmSync(work, { recursive: true, force: true }); } catch { /* keep logs if busy */ }
      }
    },
  };
}

export async function withTuneConfig(directory, cfg, useConfig) {
  const dir = join(directory, 'native-tune');
  mkdirSync(dir, { recursive: true });
  const path = join(dir, `config-${randomUUID()}.json`);
  const { api_key, port, ...rest } = cfg;            // the key and port belong to a running instance, not to the choices
  writeFileSync(path, JSON.stringify(rest, null, 2), { mode: 0o600, flag: 'wx' });
  try { return await useConfig(path); }
  finally { rmSync(path, { force: true }); }
}
