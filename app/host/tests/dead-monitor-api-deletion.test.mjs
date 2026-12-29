import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const MONITOR = new URL('../server/monitor.mjs', import.meta.url);

test('zero-consumer legacy Monitor API exports are deleted', async () => {
  const src = await readFile(MONITOR, 'utf8');
  for (const dead of ['resetContext', 'setExpertCache', 'beginLoading', 'currentOutputTps']) {
    assert.doesNotMatch(src, new RegExp(`\\bexport (?:async )?function ${dead}\\b`), `${dead} must not be exported`);
  }
});

test('the active Monitor API remains intact', async () => {
  const src = await readFile(MONITOR, 'utf8');
  for (const live of ['setContext', 'setContextMax', 'setRecordedContext', 'setModel',
    'beginReading', 'progressReading', 'beginGenerating', 'progressOutput', 'beginThinking',
    'queueWaiting', 'watchDrives', 'snapshot']) {
    assert.match(src, new RegExp(`\\bexport (?:async )?function ${live}\\b`), `${live} is still used`);
  }
});
