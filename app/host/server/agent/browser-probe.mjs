/**
 * Finds a browser already installed on this computer (Chrome, then Edge, then Chromium) for the assistant's browser tool, so nothing
 * big has to be downloaded. Returns the program's path and the name the screen shows.
 */
import { accessSync, constants, existsSync, readdirSync, statSync } from 'node:fs';
import { isAbsolute, join } from 'node:path';
import { spawnSync } from 'node:child_process';

/** @returns {Array<{name: string, path: string}>} candidate programs for a platform, best first */
export function browserCandidates(platform = process.platform, env = process.env) {
  const e = env && typeof env === 'object' ? env : {};
  if (platform === 'win32') {
    const roots = [...new Set([
      e.PROGRAMFILES || e.ProgramFiles,
      e['PROGRAMFILES(X86)'] || e['ProgramFiles(x86)'],
      e.LOCALAPPDATA || e.LocalAppData,
    ].filter(Boolean))];
    const at = rel => roots.map(r => join(r, rel));
    return [
      ...at('Google\\Chrome\\Application\\chrome.exe').map(path => ({ name: 'Google Chrome', path })),
      ...at('Microsoft\\Edge\\Application\\msedge.exe').map(path => ({ name: 'Microsoft Edge', path })),
      ...at('Chromium\\Application\\chrome.exe').map(path => ({ name: 'Chromium', path })),
    ];
  }
  if (platform === 'darwin') {
    return [
      { name: 'Google Chrome', path: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' },
      { name: 'Microsoft Edge', path: '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge' },
      { name: 'Chromium', path: '/Applications/Chromium.app/Contents/MacOS/Chromium' },
    ];
  }
  return [
    ...['/usr/bin/google-chrome', '/usr/bin/google-chrome-stable', '/opt/google/chrome/chrome'].map(path => ({ name: 'Google Chrome', path })),
    ...['/usr/bin/microsoft-edge', '/usr/bin/microsoft-edge-stable', '/opt/microsoft/msedge/msedge'].map(path => ({ name: 'Microsoft Edge', path })),
    ...['/usr/bin/chromium', '/usr/bin/chromium-browser', '/snap/bin/chromium'].map(path => ({ name: 'Chromium', path })),
  ];
}

const BROWSER_CACHE_TTL_MS = 60_000;
const browserCache = new Map();

export function clearBrowserCache() {
  browserCache.clear();
}

/** @returns {{found: boolean, name: string|null, path: string|null}} */
export function findBrowser({ platform = process.platform, env = process.env, exists = existsSync, whichImpl = spawnSync, cache = exists === existsSync, now = Date.now } = {}) {
  const e = env && typeof env === 'object' ? env : {};
  // A pinned executable is an explicit choice. Never launch a different browser
  // when the pin is broken. Check it on each probe so replacing/installing it
  // takes effect without waiting for the automatic discovery cache.
  if (e.STRATA_BROWSER_PATH) {
    const path = e.STRATA_BROWSER_PATH;
    try {
      if (isAbsolute(path) && statSync(path).isFile()) {
        accessSync(path, constants.X_OK);
        return { found: true, name: 'Configured browser', path };
      }
    } catch { /* inaccessible or missing */ }
    return { found: false, name: null, path: null };
  }
  const cacheKey = cache
    ? `${platform}|${e.PROGRAMFILES ?? e.ProgramFiles ?? ''}|${e['PROGRAMFILES(X86)'] ?? e['ProgramFiles(x86)'] ?? ''}|${e.LOCALAPPDATA ?? e.LocalAppData ?? ''}|${e.PATH ?? ''}`
    : null;
  if (cacheKey) {
    const cached = browserCache.get(cacheKey);
    if (cached && now() - cached.at < BROWSER_CACHE_TTL_MS) return { ...cached.value };
  }
  const safeExists = p => { try { return Boolean(exists(p)); } catch { return false; } };
  const hit = browserCandidates(platform, e).find(c => safeExists(c.path));
  let result = hit ? { found: true, name: hit.name, path: hit.path } : null;
  if (!result && platform === 'linux' && typeof whichImpl === 'function') {
    for (const [name, bin] of [['Google Chrome', 'google-chrome'], ['Microsoft Edge', 'microsoft-edge'], ['Chromium', 'chromium']]) {
      let r;
      try {
        r = whichImpl('which', [bin], {
          encoding: 'utf8',
          timeout: 5000,
          killSignal: 'SIGKILL',
          stdio: ['ignore', 'pipe', 'ignore'],
          maxBuffer: 64 * 1024,
          windowsHide: true,
        });
      } catch {
        continue;
      }
      const out = typeof r?.stdout === 'string' ? r.stdout.split(/\r?\n/)[0].trim() : '';
      if (!r?.error && r?.status === 0 && out) {
        result = { found: true, name, path: out };
        break;
      }
    }
  }
  result ??= { found: false, name: null, path: null };
  if (cacheKey) {
    browserCache.set(cacheKey, { at: now(), value: result });
    if (browserCache.size > 8) browserCache.delete(browserCache.keys().next().value);
  }
  return { ...result };
}

/**
 * The browser tool server (Playwright's MCP, MIT/Apache) inside the agent component. The installer ships it next to the Harness; a source
 * checkout of the Harness keeps it under node_modules/.pnpm. Returns the file to run with Node, or null.
 */
export function findPlaywrightMcp(harnessDir, { exists = existsSync, list = readdirSync } = {}) {
  if (typeof harnessDir !== 'string' || !harnessDir) return null;
  const direct = join(harnessDir, 'node_modules', '@playwright', 'mcp', 'cli.js');
  if (exists(direct)) return direct;
  try {
    const store = join(harnessDir, 'node_modules', '.pnpm');
    const entries = list(store);
    const hit = Array.isArray(entries) ? entries.filter(n => /^@playwright\+mcp@/.test(n)).sort().at(-1) : null;
    const nested = hit ? join(store, hit, 'node_modules', '@playwright', 'mcp', 'cli.js') : null;
    return nested && exists(nested) ? nested : null;
  } catch { return null; }
}
