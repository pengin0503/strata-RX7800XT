/** Open a file in the person's text editor (not the program a .json happens to belong to: that can be a browser). */
import { execFile } from 'node:child_process';
import { launch } from './chat-files.mjs';
import { externalEnvironment } from './external-env.mjs';

const SAFE_DESKTOP_ENTRY = /^[A-Za-z0-9_][\w.+-]{0,200}\.desktop$/;

const firstLine = value => String(value ?? '').split(/\r?\n/)[0].trim();

/** The command that opens `file` as text on this system, or null when only the file's own program is known. */
export async function textEditorCommand(file, { platform = process.platform, ask = askSystem } = {}) {
  if (typeof file !== 'string' || !file || file.includes('\0')) return null;
  if (platform === 'win32') return ['notepad.exe', [file]];
  if (platform === 'darwin') return ['open', ['-t', file]];
  // Linux: the program the system opens plain text with (gedit, kate, mousepad, ...), through its desktop entry.
  const entry = firstLine(await ask('xdg-mime', ['query', 'default', 'text/plain']));
  if (SAFE_DESKTOP_ENTRY.test(entry) && !entry.includes('..')) {
    const gtk = firstLine(await ask('sh', ['-c', 'command -v gtk-launch']));
    if (gtk) return [gtk, [entry, file]];
    const gio = firstLine(await ask('sh', ['-c', 'command -v gio']));
    if (gio) {
      const dirs = ['/usr/share/applications', '/usr/local/share/applications'];
      const xdgData = process.env.XDG_DATA_HOME;
      if (xdgData) dirs.push(`${xdgData.replace(/\/+$/, '')}/applications`);
      const home = process.env.HOME;
      if (home) dirs.push(`${home.replace(/\/+$/, '')}/.local/share/applications`);
      for (const dir of dirs) {
        const path = `${dir}/${entry}`;
        if ((await ask('test', ['-f', path], true)) === 'yes') return [gio, ['launch', path, file]];
      }
    }
  }
  return null;
}

function askSystem(command, args, yesNo = false) {
  return new Promise(resolve => {
    try {
      execFile(command, args, { timeout: 3000, maxBuffer: 64 * 1024, env: externalEnvironment() }, (error, stdout) =>
        resolve(yesNo ? (error ? 'no' : 'yes') : (error ? '' : String(stdout ?? ''))));
    } catch {
      resolve(yesNo ? 'no' : '');
    }
  });
}

/** Start the editor and return at once. Falls back to the file's own program (xdg-open) when no text editor is known. */
export async function openTextFile(file, { platform = process.platform, ask, recorder = null } = {}) {
  if (typeof file !== 'string' || !file || file.includes('\0')) throw new Error('Invalid file path.');
  const found = await textEditorCommand(file, { platform, ask });
  const [command, args] = found ?? ['xdg-open', [file]];
  launch(command, args, { recorder });
  return { command, args };
}
