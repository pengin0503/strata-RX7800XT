// #5960: a picture pasted or dropped while an answer is being written was thrown away without a word.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { transform } from 'esbuild';

const src = name => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const load = async name => {
  const { code } = await transform(src(name), { loader: 'ts', format: 'esm' });
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
};
const TITLE = 'Picture not added', BODY = 'Strata is still busy with this chat. Add the picture again when it is done.';

test('what came in decides what the notice says', async () => {
  const { busyDropKind } = await load('lib/busy-drop.ts');
  assert.equal(busyDropKind([{ type: 'image/png' }]), 'picture');
  assert.equal(busyDropKind([{ type: 'text/plain' }, { type: 'image/jpeg' }]), 'picture');
  assert.equal(busyDropKind([{ type: 'text/plain' }]), 'file');
  assert.equal(busyDropKind([{ type: '' }]), 'file');
  assert.equal(busyDropKind([]), null);
  assert.equal(busyDropKind(undefined), null);
});

test('the composer says so when it cannot take a drop, and still takes it when idle', () => {
  const c = src('components/ComposerControls.tsx');
  assert.match(c, /import \{ busyDropKind \} from '\.\.\/lib\/busy-drop';/);
  assert.match(c, /if \(!streaming && !reading\) \{ void addFilesLatest\.current\(incoming\); return; \}/);
  assert.ok(c.includes(`pushToast('warn', tr('${TITLE}'), tr('${BODY}'))`));
  assert.doesNotMatch(c, /const dropped = \(e: Event\) => \{ if \(!streaming && !reading\) void/);
});
