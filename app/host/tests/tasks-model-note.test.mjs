// Tasks screen: `canRun` still gates "Run now" to a locally loaded model, while the inline model banner is omitted on Board and Schedule.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const tasks = readFileSync(new URL('../src/screens/Tasks.tsx', import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const LINE = 'Tasks run on a model loaded on this computer. Load one in Models.';

test('canRun still checks for a locally loaded model while omitting the inline banner on Tasks', () => {
  assert.ok(!tasks.includes(LINE), 'inline model warning banner removed from Board and Schedule');
  assert.ok(tasks.includes("const nativeReady = useNative(n => !!n?.instances?.some(i => i.status === 'ready'));"));
  assert.ok(tasks.includes('const canRun = !!loaded || nativeReady;'), 'canRun is still the local-model question (a task cannot run on an API model)');
});
