/** Owner-only files. POSIX: mode 0600. Windows: a protected ACL naming only the current user (NTFS has no mode bits). */
import { chmodSync, lstatSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { win32 } from 'node:path';

// Name the Windows tools by path: Git for Windows puts a different whoami first on PATH.
const system32 = name => win32.join(process.env.SystemRoot || process.env.SYSTEMROOT || process.env.windir || 'C:\\Windows', 'System32', name);

function assertSafePath(path) {
  if (typeof path !== 'string' || !path || path.includes('\0')) {
    throw new TypeError('Invalid file path.');
  }
}

let userSid = null;
/** The current user's SID, read once with whoami (language independent). */
export function currentUserSid() {
  if (userSid) return userSid;
  const out = execFileSync(system32('whoami.exe'), ['/user', '/fo', 'csv', '/nh'], {
    encoding: 'utf8', timeout: 10000, killSignal: 'SIGKILL', windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'],
  });
  const match = /S-1-\d+(?:-\d+)+/.exec(out);
  if (!match) throw new Error('Could not read the current Windows user.');
  return (userSid = match[0]);
}

export function makePrivate(path, { platform = process.platform } = {}) {
  assertSafePath(path);
  if (platform !== 'win32') {
    if (lstatSync(path).isSymbolicLink()) throw new Error('Refusing to change permissions on a symbolic link.');
    chmodSync(path, 0o600);
    return;
  }
  const sid = currentUserSid();
  // Grant first, then drop every inherited entry, so the file is never left without an owner entry.
  execFileSync(system32('icacls.exe'), [path, '/grant:r', `*${sid}:F`, '/inheritance:r'],
    { stdio: 'ignore', timeout: 15000, killSignal: 'SIGKILL', windowsHide: true });
  // The owner too, so a file an elevated run made is not left owned by Administrators (needs the right to; best effort).
  try {
    execFileSync(system32('icacls.exe'), [path, '/setowner', `*${sid}`],
      { stdio: 'ignore', timeout: 15000, killSignal: 'SIGKILL', windowsHide: true });
  } catch { /* the explicit entry above already opens it to the user */ }
}

/**
 * Owner-only folder. POSIX: mode 0700. Windows: a protected ACL naming only the current user that the files made inside inherit,
 * so a file written later (a chat saved every second) is private without a tool run per write.
 */
export function makePrivateDir(path, { platform = process.platform } = {}) {
  assertSafePath(path);
  if (platform !== 'win32') {
    const stat = lstatSync(path);
    if (stat.isSymbolicLink() || !stat.isDirectory()) throw new Error('Refusing to change permissions on a non-directory or symbolic link.');
    chmodSync(path, 0o700);
    return;
  }
  const sid = currentUserSid();
  execFileSync(system32('icacls.exe'), [path, '/grant:r', `*${sid}:(OI)(CI)F`, '/inheritance:r'],
    { stdio: 'ignore', timeout: 15000, killSignal: 'SIGKILL', windowsHide: true });
}
