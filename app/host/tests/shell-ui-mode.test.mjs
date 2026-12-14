// #5072 / #4721: a link in an answer opened nothing in the Windows and macOS app. The page hands a link to the host only when the host
// says it runs in the app window (src/lib/open-external.ts); otherwise it calls window.open, which the app window ignores. The Linux shell
// (supervisor.rs) sets STRATA_UI_MODE for its host; the Windows/macOS start (main.rs start_host) did not, so /api/app/mode answered
// mode: null there (the reporter's live check on 0.2.13).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createAppUi } from '../server/app-ui.mjs';
import { build } from 'esbuild';

const read = p => readFileSync(fileURLToPath(new URL(p, import.meta.url)), 'utf8').replace(/\r\n/g, '\n');

function fn(source, name) {
  const at = source.indexOf(`fn ${name}(`);
  assert.ok(at >= 0, `fn ${name} in main.rs`);
  const next = source.indexOf('\nfn ', at + 1), nextCfg = source.indexOf('\n#[cfg', at + 1);
  return source.slice(at, Math.min(...[next, nextCfg].filter(i => i > 0)));
}

test('the Windows and macOS app tells the host it shows the page in the app window', () => {
  const start = fn(read('../../desktop/src-tauri/src/main.rs'), 'start_host');
  assert.match(start, /let mut cmd = host_command\(/);
  assert.match(start, /cmd\.env\("STRATA_UI_MODE", "window"\)/, 'start_host sets the mode the page reads at /api/app/mode');
});

test('the Linux shell still sets the mode it starts in', () => {
  assert.match(read('../../desktop/src-tauri/src/supervisor.rs'), /cmd\.env\("STRATA_UI_MODE", mode\)/);
});

test('in window mode the page sends links to the host; with no mode it has nothing to hand them to', async () => {
  const windowMode = createAppUi({ env: { STRATA_UI_MODE: 'window' }, createUpdater: () => null }).state();
  const noMode = createAppUi({ env: {}, createUpdater: () => null }).state();
  assert.equal(windowMode.mode, 'window');
  assert.equal(noMode.mode, null);
  const out = await build({
    entryPoints: [fileURLToPath(new URL('../src/lib/open-external.ts', import.meta.url))],
    bundle: true, write: false, platform: 'node', format: 'esm',
  });
  const { openExternal } = await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].contents).toString('base64')}`);
  const calls = [];
  const deps = {
    post: async (path, body) => calls.push([path, body]),
    open: url => calls.push(['browser', url]),
  };
  await openExternal(' https://example.test ', { ...deps, known: () => windowMode });
  await openExternal(' https://example.test ', { ...deps, known: () => noMode });
  assert.deepEqual(calls, [
    ['/api/artifacts/open', { action: 'open', url: 'https://example.test/' }],
    ['browser', 'https://example.test/'],
  ]);
});
