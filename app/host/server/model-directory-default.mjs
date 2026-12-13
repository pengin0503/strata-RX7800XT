import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { posix, win32 } from 'node:path';
import { utf8Script } from './powershell-utf8.mjs';

const defaultWindowsDocuments = () => execFileSync(
  'powershell.exe',
  ['-NoProfile', '-NonInteractive', '-Command', utf8Script("[Environment]::GetFolderPath('MyDocuments')")],
  { encoding: 'utf8', timeout: 5000, killSignal: 'SIGKILL', windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] }
).trim();

/** Resolve the user's Documents folder without evaluating shell configuration. */
export function defaultModelDirectory({ platform = process.platform, home = homedir(), env = process.env, read = readFileSync, windowsDocuments = defaultWindowsDocuments } = {}) {
  const path = platform === 'win32' ? win32 : posix;
  const safeEnv = env && typeof env === 'object' ? env : {};
  const override = typeof safeEnv.STRATA_MODELS_DIR === 'string' ? safeEnv.STRATA_MODELS_DIR.trim() : '';
  if (override) return path.resolve(override);
  return path.join(documentsFolder({ platform, home, env: safeEnv, read, windowsDocuments }), 'Strata', 'Models');
}

/** The user's Documents folder as this system names it (Linux: XDG_DOCUMENTS_DIR, so "Dokumente" on a German desktop), else <home>/Documents. */
export function documentsFolder({ platform = process.platform, home = homedir(), env = process.env, read = readFileSync, windowsDocuments = defaultWindowsDocuments } = {}) {
  const path = platform === 'win32' ? win32 : posix;
  const safeEnv = env && typeof env === 'object' ? env : {};
  let documents = typeof safeEnv.STRATA_DOCUMENTS_DIR === 'string' ? safeEnv.STRATA_DOCUMENTS_DIR.trim() : '';
  if (!documents && platform === 'win32') {
    try {
      const resolved = windowsDocuments();
      if (typeof resolved === 'string') documents = resolved.trim();
    } catch {}
  }
  if (!documents && platform === 'linux') {
    let value = typeof safeEnv.XDG_DOCUMENTS_DIR === 'string' ? safeEnv.XDG_DOCUMENTS_DIR : '';
    if (!value) {
      try {
        value = read(path.join(safeEnv.XDG_CONFIG_HOME || path.join(home, '.config'), 'user-dirs.dirs'), 'utf8').match(/^\s*XDG_DOCUMENTS_DIR="([^"\n]+)"/m)?.[1] ?? '';
      } catch {}
    }
    if (value) {
      const expanded = value.replace(/\$\{HOME\}|\$HOME(?=\/|$)/g, () => home);
      if (!/[`$\0\r\n]/.test(expanded) && path.isAbsolute(expanded)) documents = expanded;
    }
  }
  if (!documents || !path.isAbsolute(documents)) documents = path.join(home, 'Documents');
  return documents;
}

/**
 * Where the default chat workspace goes, best place first (#3749). The models folder is <Documents>/Strata/Models with Documents as the system names it, and the
 * workspace is "next to it": on a German Linux desktop the models were in Dokumente/Strata and the workspace in Documents/Strata. On Linux the system's
 * Documents folder comes first; every other system keeps <home>/Documents (a Windows Documents folder moved to OneDrive would move the default workspace of
 * people who already use it).
 */
export function workspaceBases(user, { platform = process.platform, env = process.env, read = readFileSync, exists = existsSync } = {}) {
  const path = platform === 'win32' ? win32 : posix;
  const old = [path.join(user, 'Documents'), user];
  if (platform !== 'linux') return old;
  const system = documentsFolder({ platform, home: user, env, read });
  const safeExists = p => { try { return Boolean(exists(p)); } catch { return false; } };
  // A workspace already made in <home>/Documents (every earlier version) is kept while the system's folder has none: its chats and files stay where they are.
  if (!safeExists(path.join(system, 'Strata', 'Workspace')) && safeExists(path.join(old[0], 'Strata', 'Workspace'))) return old;
  return [system, ...old.filter(p => p !== system)];
}
