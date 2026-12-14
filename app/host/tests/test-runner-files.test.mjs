// The host test runner (scripts/test.mjs) hands every tests/*.test.mjs to `node --test` on one command line. With absolute paths that line grew with the length of
// the checkout's own path: 337 files in a worktree with a long name were 34,272 characters against Windows' 32,767, and the spawn failed with ENAMETOOLONG.
import test from 'node:test';
import assert from 'node:assert/strict';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { spawnSync } from 'node:child_process';

const runnerSource = new URL('../scripts/test.mjs', import.meta.url);

test('the runner passes the test files relative to the host folder, in sorted order', () => {
  const source = readFileSync(runnerSource, 'utf8').replace(/\r\n/g, '\n');
  assert.ok(source.includes(".sort().map(name=>`tests/${name}`);"), 'relative names');
  assert.doesNotMatch(source, /resolve\(root,'tests',name\)/, 'no absolute names');
  assert.match(source, /\{cwd:root,stdio:'inherit',env\}/, 'node runs in the host folder, where the relative names resolve');
});

test('a suite in a folder with a long path runs: relative names still fit when absolute names exceed the Windows command-line limit', t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-suite-long-'));
  const parent = realpathSync(tmpdir());
  t.after(() => {
    assert.equal(dirname(realpathSync(dir)), parent, 'remove only the owned scratch directory');
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
  });
  const suite = join(dir, 'a-checkout-with-a-rather-long-name-'.repeat(2) + 'x');
  const scripts = join(suite, 'scripts'), tests = join(suite, 'tests');
  mkdirSync(scripts, { recursive: true }); mkdirSync(tests);
  copyFileSync(runnerSource, join(scripts, 'test.mjs'));
  // Keep each individual path short enough for Windows even with a deeper TEMP path.
  const padding = Math.max(1, 220 - join(tests, 't000-.test.mjs').length);
  const names = Array.from({ length: 160 }, (_, i) => `t${String(i).padStart(3, '0')}-${'x'.repeat(padding)}.test.mjs`);
  for (const name of names) writeFileSync(join(tests, name), "import test from 'node:test'; test('ok', () => {});\n");
  const absolute = names.reduce((n, name) => n + join(tests, name).length + 1, 0);
  const relative = names.reduce((n, name) => n + `tests/${name}`.length + 1, 0);
  assert.ok(absolute > 32_767, `the old arguments alone occupy ${absolute} characters`);
  assert.ok(relative < 25_000, `the new arguments leave room for the executable and flags: ${relative}`);
  const temp = join(dir, 'tmp'); mkdirSync(temp);
  const env = { ...process.env, TEMP: temp, TMP: temp, TMPDIR: temp };
  delete env.NODE_TEST_CONTEXT;                                     // an independent runner, not another worker of this node:test run
  const result = spawnSync(process.execPath, [join(scripts, 'test.mjs')], { env, encoding: 'utf8', windowsHide: true, timeout: 120_000 });
  assert.equal(result.error, undefined, result.error?.message);
  assert.equal(result.status, 0, result.stdout + result.stderr);
  assert.match(result.stdout, new RegExp(`(?:^|\\n)\\W*pass ${names.length}\\s*(?:\\n|$)`), 'all fixture files ran');
});
