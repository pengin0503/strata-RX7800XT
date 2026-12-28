import { appendFileSync, statSync, renameSync } from 'node:fs';
import { join } from 'node:path';

export function modelLoadLog(dataDir, event, path, error) {
  if (!dataDir) return;
  const file = join(dataDir, 'model-load.log');
  try {
    if (statSync(file, { throwIfNoEntry: false })?.size >= 512 * 1024) renameSync(file, file + '.1');
    const detail = String(error?.message ?? error ?? '').slice(-16384);
    const entry = { time: new Date().toISOString(), event, path, detail };
    appendFileSync(file, JSON.stringify(entry) + '\n', { mode: 0o600 });
  } catch (e) {
    console.warn('Cannot write model-load.log', e.message);
  }
}
