import { execFile, spawn } from 'node:child_process';
import { promisify } from 'node:util';
import { existsSync, lstatSync, readdirSync, rmSync } from 'node:fs';
import { mkdir, mkdtemp, realpath, rm, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, extname, isAbsolute, join, relative, resolve } from 'node:path';
import { externalEnvironment } from './external-env.mjs';

const execFileAsync = promisify(execFile);
const MAX_PREVIEW_BYTES = 20 * 1024 * 1024;
const WINDOWS_RESERVED_NAME = /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i;

const run = (command, args) => {
  const env = externalEnvironment();   // xdg-open and the apps it starts: the environment the AppImage was started from
  if (command === 'xdg-open') {
    return new Promise((res, rej) => {
      let child;
      try { child = spawn(command, args, { detached: true, stdio: 'ignore', env }); } catch (e) { return rej(e); }
      let done = false;
      const finish = (fn, v) => { if (done) return; done = true; clearTimeout(timer); fn(v); };
      const timer = setTimeout(() => { try { child.unref?.(); } catch {} finish(res); }, 400);
      timer.unref?.();
      child.once('error', e => finish(rej, e));
      child.once('exit', code => code === 0 ? finish(res) : finish(rej, new Error(`xdg-open exited with code ${code}`)));
    });
  }
  return execFileAsync(command, args, { env, timeout: 15000, windowsHide: true });
};

const extensions = new Set(['.md', '.txt', '.pdf', '.html', '.htm', '.png', '.jpg', '.jpeg', '.webp', '.gif', '.svg', '.csv', '.ts', '.tsx', '.js', '.jsx', '.py', '.json', '.css', '.rs', '.go', '.sh', '.mp4', '.webm']);
/** A request this opener will not carry out (a scheme other than http(s), a file outside the previews): a 400 with its reason, not a server error. */
const refused = message => Object.assign(new Error(message), { status: 400 });

export async function openArtifact(body, { examplesDir, previewsDir, platform = process.platform, launch = run }) {
  if (!body || typeof body !== 'object' || !['open', 'reveal'].includes(body.action)) {
    throw refused('Choose Open or Show in file explorer.');
  }
  if (typeof body.url === 'string') {
    // #4721: a web address goes to the person's default browser (the app window drops window.open: WebView2 has no new-window handler). http and https only, no shell.
    if (body.action !== 'open') throw refused('A web address can only be opened.');
    if (body.url.includes('\0')) throw refused('This is not a web address.');
    let address;
    try { address = new URL(body.url); } catch { throw refused('This is not a web address.'); }
    if (!['http:', 'https:'].includes(address.protocol) || body.url.length > 4096) throw refused('Only http and https addresses can be opened.');
    if (platform === 'darwin') await launch('open', [address.href]);
    else if (platform === 'win32') await launch('rundll32.exe', ['url.dll,FileProtocolHandler', address.href]);
    else await launch('xdg-open', [address.href]);
    return { ok: true };
  }
  let file;
  if (typeof body.path === 'string') {
    // Only public example assets can be addressed by path. Never accept host paths.
    if (!examplesDir || !body.path.startsWith('/examples/') || body.path.includes('\0')) {
      throw refused('This file is not a local preview.');
    }
    const rel = body.path.slice('/examples/'.length);
    if (!rel || rel.startsWith('/') || rel.includes('\\') || rel.split('/').includes('..')) {
      throw refused('This file is not a local preview.');
    }
    let base;
    try {
      base = await realpath(examplesDir);
      file = await realpath(resolve(base, rel));
    } catch {
      throw refused('This file is not a local preview.');
    }
    const relReal = relative(base, file);
    if (!relReal || relReal.startsWith('..') || isAbsolute(relReal) || !(await stat(file)).isFile()) {
      throw refused('This file is not a local preview.');
    }
  } else {
    let name = basename(String(body.name ?? 'document.txt')).replace(/[^\w. -]/g, '_').replace(/^\.+/, '').slice(0, 120) || 'document.txt';
    if (WINDOWS_RESERVED_NAME.test(name)) name = `_${name}`;
    if (!extensions.has(extname(name).toLowerCase())) throw refused('This file type cannot be opened from a preview.');
    if (typeof body.content !== 'string' && typeof body.base64 !== 'string') throw refused('No file content was supplied.');
    if (typeof body.base64 === 'string') {
      if (body.base64.length > Math.ceil(MAX_PREVIEW_BYTES * 4 / 3) + 64) throw refused('Choose a file smaller than 20 MB.');
    } else if (Buffer.byteLength(body.content, 'utf8') > MAX_PREVIEW_BYTES) {
      throw refused('Choose a file smaller than 20 MB.');
    }
    const bytes = typeof body.base64 === 'string' ? Buffer.from(body.base64, 'base64') : Buffer.from(body.content, 'utf8');
    if (bytes.length > MAX_PREVIEW_BYTES) throw refused('Choose a file smaller than 20 MB.');
    await mkdir(previewsDir, { recursive: true });
    const folder = await mkdtemp(join(previewsDir, 'preview-'));
    file = join(folder, name);
    try {
      await writeFile(file, bytes, { flag: 'wx', mode: 0o600 });
    } catch (err) {
      await rm(folder, { recursive: true, force: true }).catch(() => {});
      throw err;
    }
  }
  if (!extensions.has(extname(file).toLowerCase())) throw refused('This file type cannot be opened from a preview.');
  if (platform === 'darwin') await launch('open', body.action === 'reveal' ? ['-R', file] : [file]);
  else if (platform === 'win32') await launch('explorer.exe', body.action === 'reveal' ? [`/select,${file}`] : [file]);
  else await launch('xdg-open', [body.action === 'reveal' ? dirname(file) : file]);
  return { ok: true };
}

function sweepDir(dir, maxAgeMs, { now = Date.now, prefix = '' } = {}) {
  if (!dir || !Number.isFinite(maxAgeMs) || maxAgeMs < 0 || !existsSync(dir)) return 0;
  try { if (!lstatSync(dir).isDirectory()) return 0; } catch { return 0; }
  const cutoff = now() - maxAgeMs;
  let removed = 0;
  let entries;
  try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return 0; }
  for (const entry of entries) {
    if (prefix && !entry.name.startsWith(prefix)) continue;
    const full = join(dir, entry.name);
    try {
      const st = lstatSync(full);
      if (st.mtimeMs <= cutoff) {
        rmSync(full, st.isSymbolicLink() ? { force: true } : { recursive: true, force: true });
        removed++;
      }
    } catch { /* ignore race */ }
  }
  return removed;
}

/** Delete temporary preview folders in `previewsDir` older than `maxAgeMs` (default 24h). */
export function sweepPreviews(previewsDir, maxAgeMs = 24 * 3600_000, { now = Date.now } = {}) {
  return sweepDir(previewsDir, maxAgeMs, { now, prefix: 'preview-' });
}

/** Delete abandoned incoming engine upload files in `incomingDir` older than `maxAgeMs` (default 6h). */
export function sweepIncomingEngines(incomingDir, maxAgeMs = 6 * 3600_000, { now = Date.now } = {}) {
  return sweepDir(incomingDir, maxAgeMs, { now });
}
