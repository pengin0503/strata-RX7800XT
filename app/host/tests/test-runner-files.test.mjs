// Exercise the real runner in a long checkout, with a fake owner profile that must not be inherited.
import test from 'node:test';
import assert from 'node:assert/strict';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { spawnSync } from 'node:child_process';

const runnerSource = new URL('../scripts/test.mjs', import.meta.url);

test('the runner starts a long-path suite with sorted relative arguments and an isolated home', t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-suite-long-'));
  const parent = realpathSync(tmpdir());
  t.after(() => {
    assert.equal(dirname(realpathSync(dir)), parent, 'remove only the owned scratch directory');
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
  });
  const suite = join(dir, 'a-checkout-with-a-rather-long-name-'.repeat(2) + 'x');
  const scripts = join(suite, 'scripts'), tests = join(suite, 'tests');
  mkdirSync(scripts, { recursive: true }); mkdirSync(tests);
  const runner = join(scripts, 'test.mjs');
  copyFileSync(runnerSource, runner);
  const owner = join(dir, 'owner');
  const personalSkill = join(owner, '.agents', 'skills', 'personal', 'SKILL.md');
  const personalState = join(owner, '.strata', 'data', 'state.json');
  mkdirSync(dirname(personalSkill), { recursive: true });
  mkdirSync(dirname(personalState), { recursive: true });
  writeFileSync(personalSkill, 'Personal skill fixture; never part of the test profile.');
  writeFileSync(personalState, '{"personalFixture":true}');
  const sibling = join(dir, 'observe-runner.cjs'), capture = join(dir, 'spawn.json');
  // A recorder around the real spawn in this fixture's runner only. The runner and all workers still execute.
  writeFileSync(sibling, `
const fs = require('node:fs');
const cp = require('node:child_process');
const { syncBuiltinESMExports } = require('node:module');
if (process.argv[1] === ${JSON.stringify(runner)}) {
  const readdirSync = fs.readdirSync;
  fs.readdirSync = (path, ...options) => {
    const files = readdirSync.call(fs, path, ...options);
    // Give the runner the same files in reverse order independent of filesystem enumeration.
    return path === ${JSON.stringify(tests)} ? [...files].sort().reverse() : files;
  };
  const spawn = cp.spawn;
  cp.spawn = (cmd, args, opts) => {
    fs.writeFileSync(${JSON.stringify(capture)}, JSON.stringify({ cmd, args, cwd: opts.cwd, stdio: opts.stdio, home: opts.env.HOME }));
    return Reflect.apply(spawn, cp, [cmd, args, opts]);
  };
  syncBuiltinESMExports();
}
`);
  const probe = `
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
test('owner profile never reaches the child', () => {
  assert.notEqual(homedir(), ${JSON.stringify(owner)}, 'Harness must not discover skills in the owner home');
  assert.equal(process.env.HOME, homedir());
  assert.equal(process.env.USERPROFILE, homedir());
  assert.equal(process.env.STRATA_HOME, homedir(), 'the host data root must use the same scratch home');
  assert.equal(existsSync(join(homedir(), '.agents', 'skills', 'personal', 'SKILL.md')), false);
  assert.equal(existsSync(join(process.env.STRATA_HOME, 'data', 'state.json')), false);
  mkdirSync(process.env.STRATA_HOME, { recursive: true });
  writeFileSync(join(process.env.STRATA_HOME, 'child-write'), 'scratch only');
  console.log('HOME_PROBE_EXECUTED');
});
`;
  // Keep each individual path short enough for Windows even with a long TEMP path.
  const padding = Math.max(1, 220 - join(tests, 't000-.test.mjs').length);
  const names = Array.from({ length: 160 }, (_, i) => `t${String(i).padStart(3, '0')}-${'x'.repeat(padding)}.test.mjs`);
  for (const name of [...names].reverse()) writeFileSync(join(tests, name),
    name === names[0] ? probe : "import test from 'node:test'; test('ok', () => {});\n");
  const absolute = names.reduce((n, name) => n + join(tests, name).length + 1, 0);
  const args = names.map(name => `tests/${name}`);
  const relative = args.reduce((n, arg) => n + arg.length + 1, 0);
  assert.ok(absolute > 32_767, `the old arguments alone occupy ${absolute} characters`);
  assert.ok(relative < 25_000, `the new arguments leave room for the executable and flags: ${relative}`);
  const temp = join(dir, 'tmp'); mkdirSync(temp);
  const env = { ...process.env, HOME: owner, USERPROFILE: owner, STRATA_HOME: join(owner, '.strata'),
    TEMP: temp, TMP: temp, TMPDIR: temp,
    // Forward slashes avoid escapes in Windows' NODE_OPTIONS parser. Quotes protect a TEMP path with spaces.
    NODE_OPTIONS: `${process.env.NODE_OPTIONS ?? ''} --require "${sibling.replaceAll('\\', '/')}"`.trim() };
  delete env.NODE_TEST_CONTEXT;
  const result = spawnSync(process.execPath, [runner], { env, encoding: 'utf8', windowsHide: true, timeout: 120_000 });
  assert.equal(result.error, undefined, result.error?.message);
  assert.equal(result.status, 0, result.stdout + result.stderr);
  assert.match(result.stdout, new RegExp(`(?:^|\\n)\\W*pass ${names.length}\\s*(?:\\n|$)`), 'all fixture files ran');
  assert.match(result.stdout, /HOME_PROBE_EXECUTED/, 'the child profile probe actually ran');
  const seen = JSON.parse(readFileSync(capture, 'utf8'));
  assert.deepEqual(seen.args.filter(arg => arg.endsWith('.test.mjs')), args, 'actual node spawn has sorted relative arguments');
  assert.equal(seen.cwd, suite, 'relative arguments resolve by running from the host folder');
  assert.equal(seen.stdio, 'inherit');
  assert.equal(existsSync(join(seen.home, 'child-write')), true);
  assert.equal(existsSync(join(owner, 'child-write')), false);
  assert.equal(existsSync(join(owner, '.strata', 'child-write')), false);
  assert.equal(readFileSync(personalSkill, 'utf8'), 'Personal skill fixture; never part of the test profile.');
  assert.equal(readFileSync(personalState, 'utf8'), '{"personalFixture":true}');
});
