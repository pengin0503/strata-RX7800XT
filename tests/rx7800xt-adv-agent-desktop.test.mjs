import test, { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync, chmodSync, realpathSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  parseAmdSmiJson,
  parseRocmSmiJson,
} from '../app/host/server/rx7800xt/linux-rocm-telemetry.mjs';
import { GatewayClient } from '../app/host/server/agent/gateway-client.mjs';
import { isReadOnlyShell, maskQuotes } from '../app/host/server/agent/plugins/strata-gate.mjs';
import { classifyCommandRisk, createSecurityGate } from '../app/host/server/rx7800xt/security/sandbox.mjs';
import { planPortableBackup } from '../app/host/server/rx7800xt/backup-power.mjs';
import { StrataSnapPromotionFilter } from '../app/host/server/rx7800xt/radix-prefix-cache.mjs';
import { createBridgeControls } from '../app/host/server/agent/agent-bridge-controls.mjs';

// --- Agent & desktop Round 1 adversarial tests ---

const REPO_ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));

function runNodeScriptWithStdin(scriptRelPath, stdinPayloads, { env = {}, timeoutMs = 5000 } = {}) {
  return new Promise((resolvePromise, rejectPromise) => {
    const scriptPath = join(REPO_ROOT, scriptRelPath);
    const child = spawn(process.execPath, [scriptPath], {
      cwd: REPO_ROOT,
      env: { ...process.env, ...env },
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    const stdoutChunks = [];
    const stderrChunks = [];
    const timer = setTimeout(() => {
      child.kill('SIGKILL');
      rejectPromise(new Error(`Timeout waiting for ${scriptRelPath}`));
    }, timeoutMs);
    timer.unref?.();

    child.stdout.on('data', chunk => stdoutChunks.push(chunk));
    child.stderr.on('data', chunk => stderrChunks.push(chunk));
    child.on('error', err => {
      clearTimeout(timer);
      rejectPromise(err);
    });
    child.on('close', (code, signal) => {
      clearTimeout(timer);
      resolvePromise({
        code,
        signal,
        stdout: Buffer.concat(stdoutChunks).toString('utf8'),
        stderr: Buffer.concat(stderrChunks).toString('utf8'),
      });
    });

    for (const payload of stdinPayloads) {
      child.stdin.write(payload);
    }
    child.stdin.end();
  });
}

// ---------------------------------------------------------------------------
// 1. linux-rocm-telemetry.mjs: resilient JSON parsing + zero raw NUL bytes
// ---------------------------------------------------------------------------

test('linux-rocm-telemetry: parseAmdSmiJson ignores leading [WARNING] and trailing [INFO] bracketed logs', () => {
  const noisyObject = [
    '[WARNING] amd-smi: falling back to legacy metrics table',
    JSON.stringify({
      gpu_data: [
        {
          gpu: 0,
          bus: '0000:03:00.0',
          temperature: { edge: { value: 58 }, hotspot: { value: 71 }, mem: { value: 64 } },
          power: { socket_power: { value: 185.5 } },
          usage: { gfx_activity: { value: 92 } },
          mem_usage: { used_vram: { value: 10240, unit: 'MB' }, total_vram: { value: 16384, unit: 'MB' } },
        },
      ],
    }),
    '[INFO] amd-smi exited cleanly [code=0]',
  ].join('\n');

  const parsedObj = parseAmdSmiJson(noisyObject);
  assert.ok(parsedObj, 'should parse object JSON despite leading/trailing bracketed logs');
  assert.equal(parsedObj.edgeTempC, 58);
  assert.equal(parsedObj.junctionTempC, 71);
  assert.equal(parsedObj.tMemC, 64);
  assert.equal(parsedObj.powerW, 185.5);
  assert.equal(parsedObj.gpuBusyPercent, 92);

  const noisyArray = [
    '[WARN] drm subsystem note [non-fatal]',
    JSON.stringify([
      {
        gpu: 0,
        bus: '0000:03:00.0',
        market_name: 'AMD Radeon RX 7800 XT',
        temperature: { edge: { value: 51 }, hotspot: { value: 63 } },
        power: { socket_power: { value: 140 } },
      },
    ]),
    '[INFO] done [ok]',
  ].join('\n');

  const parsedArr = parseAmdSmiJson(noisyArray);
  assert.ok(parsedArr, 'should parse array JSON despite leading/trailing bracketed logs');
  assert.equal(parsedArr.edgeTempC, 51);
  assert.equal(parsedArr.junctionTempC, 63);
  assert.equal(parsedArr.powerW, 140);
});

test('linux-rocm-telemetry: parseRocmSmiJson ignores leading [WARNING] lines before JSON object', () => {
  const noisyRocm = [
    '[WARNING] rocm-smi is deprecated; consider amd-smi',
    JSON.stringify({
      card0: {
        'PCI Bus': '0000:03:00.0',
        'Card Series': 'AMD Radeon RX 7800 XT',
        'VRAM Total Memory (B)': String(16 * 1024 * 1024 * 1024),
        'Temperature (Sensor edge) (C)': '55.0',
        'Temperature (Sensor junction) (C)': '69.0',
        'Average Graphics Package Power (W)': '175.0',
        'GPU use (%)': '88',
      },
    }),
    '[DEBUG] finished [0]',
  ].join('\n');

  const parsed = parseRocmSmiJson(noisyRocm);
  assert.ok(parsed, 'should parse rocm-smi JSON despite bracketed warnings');
  assert.equal(parsed.edgeTempC, 55);
  assert.equal(parsed.junctionTempC, 69);
  assert.equal(parsed.powerW, 175);
  assert.equal(parsed.gpuBusyPercent, 88);
});

test('linux-rocm-telemetry: source file contains zero raw NUL bytes', () => {
  const raw = readFileSync(join(REPO_ROOT, 'app/host/server/rx7800xt/linux-rocm-telemetry.mjs'));
  assert.equal(raw.includes(0x00), false, 'linux-rocm-telemetry.mjs must not contain raw NUL bytes');
});

// ---------------------------------------------------------------------------
// 2. gateway-client.mjs: no infinite reconnect loop / duplicate onError + close race
// ---------------------------------------------------------------------------

test('gateway-client: failed reconnect emits onError once per stream and does not re-arm reconnect loop', async () => {
  const origWebSocket = globalThis.WebSocket;
  const instances = [];

  class MockWebSocket {
    constructor(url) {
      this.url = url;
      this.readyState = 0; // CONNECTING
      this.sent = [];
      this.onopen = null;
      this.onmessage = null;
      this.onerror = null;
      this.onclose = null;
      instances.push(this);

      if (instances.length === 1) {
        // First socket opens, then drops cleanly shortly after.
        queueMicrotask(() => {
          this.readyState = 1;
          this.onopen?.();
        });
      } else {
        // Reconnect attempt fails immediately (closes before opening).
        queueMicrotask(() => {
          this.readyState = 3;
          this.onclose?.();
        });
      }
    }
    send(data) { this.sent.push(data); }
    close() {
      if (this.readyState === 3) return;
      this.readyState = 3;
      this.onclose?.();
    }
  }

  globalThis.WebSocket = MockWebSocket;
  try {
    const client = new GatewayClient({ baseUrl: 'http://127.0.0.1:9999', token: 'tok' });
    const errors = [];
    client.openStream('session/follow', { id: '1' }, {
      onItem: () => {},
      onEnd: () => {},
      onError: err => errors.push(err),
    });

    // Wait for first socket to open.
    await new Promise(r => setTimeout(r, 30));
    assert.equal(instances.length, 1);
    assert.equal(instances[0].readyState, 1);

    // Drop the first socket to trigger the 500ms reconnect timer.
    instances[0].readyState = 3;
    instances[0].onclose?.();

    // Wait past one reconnect cycle (500ms) AND a potential second rogue cycle (another 650ms).
    await new Promise(r => setTimeout(r, 1250));

    assert.equal(instances.length, 2, 'must attempt exactly one reconnect and not loop infinitely');
    assert.equal(errors.length, 1, 'must invoke onError exactly once when reconnect fails');
    assert.equal(errors[0].code, 'gateway/socket');
    client.close();
  } finally {
    globalThis.WebSocket = origWebSocket;
  }
});

test('gateway-client: close() during CONNECTING prevents stale onopen from emitting open state', async () => {
  const origWebSocket = globalThis.WebSocket;
  let capturedWs = null;
  let closeCalled = false;

  class DeferredOpenWebSocket {
    constructor() {
      this.readyState = 0;
      capturedWs = this;
    }
    send() {}
    close() { closeCalled = true; this.readyState = 3; }
  }

  globalThis.WebSocket = DeferredOpenWebSocket;
  try {
    const states = [];
    const client = new GatewayClient({
      baseUrl: 'http://127.0.0.1:9999',
      token: 'tok',
      onState: s => states.push(s),
    });
    const errors = [];
    client.openStream('session/follow', {}, { onError: e => errors.push(e) });

    // Close client while socket is still CONNECTING, then simulate late onopen firing.
    client.close();
    capturedWs.readyState = 1;
    capturedWs.onopen?.();
    await new Promise(r => setTimeout(r, 20));

    assert.equal(states.includes('open'), false, 'closed client must never emit open state');
    assert.equal(closeCalled, true, 'late-opening socket must be closed');
    assert.equal(errors.length, 1);
  } finally {
    globalThis.WebSocket = origWebSocket;
  }
});

// ---------------------------------------------------------------------------
// 3. strata-memory-mcp.mjs: LF-only framing, trailing whitespace, header/body bounds
// ---------------------------------------------------------------------------

test('strata-memory-mcp: accepts LF-only Content-Length framing with trailing whitespace and exits cleanly', async () => {
  const msg = JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} });
  const framed = `Content-Length: ${Buffer.byteLength(msg, 'utf8')}   \n\n${msg}`;
  const res = await runNodeScriptWithStdin('app/host/server/agent/strata-memory-mcp.mjs', [framed]);
  assert.equal(res.code, 0, `expected exit 0, got ${res.code}; stderr=${res.stderr}`);
  assert.match(res.stdout, /Content-Length:\s*\d+\r\n\r\n/);
  const bodyIdx = res.stdout.indexOf('\r\n\r\n');
  assert.ok(bodyIdx > 0);
  const reply = JSON.parse(res.stdout.slice(bodyIdx + 4));
  assert.equal(reply.id, 1);
  assert.equal(reply.result.serverInfo.name, 'strata-memory');
});

test('strata-memory-mcp: rejects oversized header without OOM or hang', async () => {
  const oversizedHeader = `Content-Type: application/json; pad=${'x'.repeat(10 * 1024)}`;
  const res = await runNodeScriptWithStdin('app/host/server/agent/strata-memory-mcp.mjs', [oversizedHeader]);
  assert.equal(res.code, 0);
  assert.match(res.stdout, /Header too large/);
});

// ---------------------------------------------------------------------------
// 4. admin-tool-mcp.mjs: flushes piped stdout cleanly before exit
// ---------------------------------------------------------------------------

test('admin-tool-mcp: flushes complete JSON-RPC responses when stdin closes immediately', async () => {
  const req1 = JSON.stringify({ jsonrpc: '2.0', id: 10, method: 'initialize', params: {} }) + '\n';
  const req2 = JSON.stringify({ jsonrpc: '2.0', id: 11, method: 'tools/list', params: {} }) + '\n';
  const res = await runNodeScriptWithStdin('app/host/server/agent/admin-tool-mcp.mjs', [req1, req2]);
  assert.equal(res.code, 0, `expected exit 0, got ${res.code}; stderr=${res.stderr}`);
  const lines = res.stdout.trim().split('\n').map(l => JSON.parse(l));
  assert.equal(lines.length, 2);
  assert.equal(lines[0].id, 10);
  assert.equal(lines[0].result.serverInfo.name, 'strata-admin');
  assert.equal(lines[1].id, 11);
  assert.ok(Array.isArray(lines[1].result.tools) && lines[1].result.tools.length >= 1);
});

// ---------------------------------------------------------------------------
// 5. stage-control.py: LAUNCHER POSIX path resolution + directory symlink cleanup
// ---------------------------------------------------------------------------

test('stage-control.py: LAUNCHER resolves sibling binary for absolute and multi-segment relative paths', () => {
  const pySrc = readFileSync(join(REPO_ROOT, 'app/desktop/scripts/stage-control.py'), 'utf8');
  const match = /LAUNCHER\s*=\s*"""([\s\S]*?)"""/.exec(pySrc);
  assert.ok(match, 'LAUNCHER template should exist in stage-control.py');
  const launcherBody = match[1].replace('%s', 'real-py');

  const tmp = mkdtempSync(join(tmpdir(), 'strata-t06-launcher-'));
  try {
    const binDir = join(tmp, 'nested', 'bin');
    mkdirSync(binDir, { recursive: true });
    const realBin = join(binDir, 'real-py');
    const wrapper = join(binDir, 'python3');

    writeFileSync(realBin, '#!/bin/sh\necho "OK:$*"\n');
    writeFileSync(wrapper, launcherBody);
    chmodSync(realBin, 0o755);
    chmodSync(wrapper, 0o755);

    // Case A: invoked by absolute path (previously broken by `${0%%/*}` producing empty dir)
    const absRun = spawnSync('/bin/sh', [wrapper, '--version', 'test-arg'], { encoding: 'utf8' });
    assert.equal(absRun.status, 0, `abs invocation failed: ${absRun.stderr}`);
    assert.equal(absRun.stdout.trim(), 'OK:--version test-arg');

    // Case B: invoked by multi-segment relative path
    const relRun = spawnSync('/bin/sh', ['nested/bin/python3', 'hello'], { cwd: tmp, encoding: 'utf8' });
    assert.equal(relRun.status, 0, `relative invocation failed: ${relRun.stderr}`);
    assert.equal(relRun.stdout.trim(), 'OK:hello');
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test('stage-control.py: cleanup branch unlinks symlinks to directories instead of passing them to rmtree', () => {
  const pySrc = readFileSync(join(REPO_ROOT, 'app/desktop/scripts/stage-control.py'), 'utf8');
  assert.match(pySrc, /child\.is_dir\(\)\s+and\s+not\s+child\.is_symlink\(\)/);
});

// ---------------------------------------------------------------------------
// 6. repack-appimage.sh: option parsing when OUT is omitted before --check / --resources
// ---------------------------------------------------------------------------

test('repack-appimage.sh: syntax valid and --check without OUT does not consume --check as OUT', () => {
  const scriptPath = join(REPO_ROOT, 'app/desktop/scripts/repack-appimage.sh');
  const syntax = spawnSync('bash', ['-n', scriptPath], { encoding: 'utf8' });
  assert.equal(syntax.status, 0, `bash -n failed: ${syntax.stderr}`);

  const scriptSrc = readFileSync(scriptPath, 'utf8');
  // Extract only the argument-parsing block up to the first `OUT="${OUT:-$IN}"` (or `case` loop end)
  const parseEnd = scriptSrc.indexOf('done');
  assert.ok(parseEnd > 0);
  const parseSnippet = scriptSrc.slice(0, parseEnd + 4) + '\necho "IN=$IN|OUT=$OUT|CHECK=$CHECK|RES=$RES"\n';

  const tmp = mkdtempSync(join(tmpdir(), 'strata-t06-repack-'));
  try {
    const fakeApp = join(tmp, 'Strata.AppImage');
    const fakeRes = join(tmp, 'res');
    writeFileSync(fakeApp, 'stub');
    mkdirSync(fakeRes, { recursive: true });
    // Provide a fallback ../src-tauri/resources relative to the temp script
    mkdirSync(join(tmp, 'src-tauri', 'resources'), { recursive: true });
    mkdirSync(join(tmp, 'scripts'), { recursive: true });
    const tempScript = join(tmp, 'scripts', 'parse-only.sh');
    writeFileSync(tempScript, parseSnippet);

    // 1) in.AppImage --check (OUT omitted)
    const run1 = spawnSync('bash', [tempScript, fakeApp, '--check'], { encoding: 'utf8' });
    assert.equal(run1.status, 0, `parse failed: ${run1.stderr}`);
    assert.match(run1.stdout, /OUT=\|CHECK=1\|/, `expected empty OUT and CHECK=1, got: ${run1.stdout}`);

    // 2) in.AppImage --resources <dir> --check (OUT omitted)
    const run2 = spawnSync('bash', [tempScript, fakeApp, '--resources', fakeRes, '--check'], { encoding: 'utf8' });
    assert.equal(run2.status, 0, `parse failed: ${run2.stderr}`);
    assert.match(run2.stdout, /OUT=\|CHECK=1\|/, `expected empty OUT and CHECK=1, got: ${run2.stdout}`);

    // 3) in.AppImage out.AppImage --check (OUT provided)
    const run3 = spawnSync('bash', [tempScript, fakeApp, join(tmp, 'out.AppImage'), '--check'], { encoding: 'utf8' });
    assert.equal(run3.status, 0, `parse failed: ${run3.stderr}`);
    assert.match(run3.stdout, /OUT=.*out\.AppImage\|CHECK=1\|/);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 7. stage-harness.mjs: symlink-safe realDir filter avoids false node_modules skip
// ---------------------------------------------------------------------------

test('stage-harness.mjs: uses realDir for relative() filter in browser MCP copy', () => {
  const src = readFileSync(join(REPO_ROOT, 'app/desktop/scripts/stage-harness.mjs'), 'utf8');
  assert.match(src, /const realDir = realpathSync\(dir\);/);
  assert.match(src, /cpSync\(realDir,\s*to,\s*\{[\s\S]*?relative\(realDir,\s*f\)/);

  // Verify why the bug mattered: when `dir` is a symlink into `node_modules/.pnpm/...`,
  // `relative(dir, realFile)` produces `../../...node_modules/...`, whereas `relative(realDir, realFile)` does not.
  const tmp = mkdtempSync(join(tmpdir(), 'strata-t06-harness-'));
  try {
    const storePkg = join(tmp, 'node_modules', '.pnpm', 'playwright', 'pkg');
    mkdirSync(storePkg, { recursive: true });
    const entryFile = join(storePkg, 'index.js');
    writeFileSync(entryFile, 'export default 1;\n');
    const linkDir = join(tmp, 'link-pkg');
    symlinkSync(storePkg, linkDir);

    const realDir = realpathSync(linkDir);
    const realEntry = realpathSync(entryFile);
    assert.equal(relative(linkDir, realEntry).split(sep).includes('node_modules'), true);
    assert.equal(relative(realDir, realEntry).split(sep).includes('node_modules'), false);
    assert.equal(existsSync(realEntry), true);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

// --- Agent & desktop Round 2 deep adversarial tests ---

describe('R2-T07: Node 18 script compatibility (test.mjs & stage-harness.mjs)', () => {
  it('removes Node 20+ import.meta.dirname from test.mjs and stage-harness.mjs', () => {
    const testRunnerSrc = readFileSync(resolve('app/host/scripts/test.mjs'), 'utf8');
    const stageHarnessSrc = readFileSync(resolve('app/desktop/scripts/stage-harness.mjs'), 'utf8');
    assert.doesNotMatch(testRunnerSrc, /\bimport\.meta\.dirname\b/);
    assert.doesNotMatch(stageHarnessSrc, /\bimport\.meta\.dirname\b/);
    assert.match(testRunnerSrc, /fileURLToPath\(import\.meta\.url\)/);
    assert.match(stageHarnessSrc, /fileURLToPath\(import\.meta\.url\)/);
  });

  it('stage-harness.mjs runs on Node 18 and exits cleanly with usage code 2 when --src is missing', () => {
    const res = spawnSync(process.execPath, [resolve('app/desktop/scripts/stage-harness.mjs')], {
      encoding: 'utf8',
      env: { ...process.env, STRATA_HARNESS_SRC: '' },
      timeout: 15_000,
    });
    assert.equal(res.error, undefined);
    assert.equal(res.status, 2, `expected exit 2, got ${res.status}: ${res.stderr}`);
    assert.doesNotMatch(res.stderr, /ERR_INVALID_ARG_TYPE/);
  });
});

describe('R2-T07: strata-gate maskQuotes / isReadOnlyShell quote-escape bypass', () => {
  it('fails closed on backslash-escaped or doubled double-quotes that split differently in bash vs PowerShell', () => {
    const payloads = [
      'ls "a\\"" ; echo PWNED # "',
      'ls "a\\\\"" ; echo PWNED # "',
      'echo "foo\\"" && rm -rf / # "',
      'ls "a\\\\"',
      'ls "a""b"',
    ];
    for (const payload of payloads) {
      assert.equal(maskQuotes(payload), null, `maskQuotes must fail closed: ${payload}`);
      assert.equal(isReadOnlyShell(payload), false, `isReadOnlyShell must reject: ${payload}`);
    }
  });

  it('preserves valid quoted Windows paths and PowerShell single-quote doubling', () => {
    assert.equal(maskQuotes('Get-ChildItem "C:\\Q&A" | Select-Object Name'), 'Get-ChildItem "_" | Select-Object Name');
    assert.equal(isReadOnlyShell('Get-ChildItem "C:\\Q&A" | Select-Object Name'), true);
    assert.equal(maskQuotes("echo 'it''s'"), 'echo "_"');
    assert.equal(isReadOnlyShell("echo 'it''s'"), true);
  });
});

describe('R2-T07: security/sandbox classifyCommandRisk dangerous flags on GREEN commands', () => {
  it('classifies code-execution and file-write flags on node --test, git diff, and rg as RED', () => {
    const dangerous = [
      ['node --test -e "process.exit(1)"', 'node_eval_or_preload'],
      ['node --test --eval="console.log(1)"', 'node_eval_or_preload'],
      ['node --test -r ./evil.cjs tests/a.test.mjs', 'node_eval_or_preload'],
      ['node --test --import=./evil.mjs tests/a.test.mjs', 'node_eval_or_preload'],
      ['node --test -p "1+1"', 'node_eval_or_preload'],
      ['git diff --output=/tmp/overwrite.txt', 'git_diff_output_write'],
      ['git diff --output /tmp/overwrite.txt HEAD', 'git_diff_output_write'],
      ['rg --pre=sh pattern src/', 'rg_preprocessor_exec'],
      ['rg --pre-glob="*.txt" pattern src/', 'rg_preprocessor_exec'],
      ['rg --hostname-bin=sh pattern src/', 'rg_preprocessor_exec'],
    ];
    const gate = createSecurityGate({ workspaceRoot: '/workspace', allowAmber: true });
    for (const [cmd, expectedRule] of dangerous) {
      const cls = classifyCommandRisk(cmd);
      assert.equal(cls.risk, 'RED', `must be RED: ${cmd}`);
      assert.equal(cls.matchedRule, expectedRule, `rule mismatch for: ${cmd}`);
      const decision = gate.checkCommand(cmd);
      assert.equal(decision.allowed, false, `gate must deny: ${cmd}`);
    }
  });

  it('keeps legitimate read-only node --test, git diff, and rg commands GREEN', () => {
    assert.equal(classifyCommandRisk('node --test tests/sample.test.mjs').risk, 'GREEN');
    assert.equal(classifyCommandRisk('git diff --stat HEAD~1').risk, 'GREEN');
    assert.equal(classifyCommandRisk('rg -n "foo" app/host/server').risk, 'GREEN');
  });
});

describe('R2-T07: backup-power absolute path & trailing-slash sensitive bypass', () => {
  it('rejects absolute POSIX and UNC paths and blocks trailing-slash sensitive paths and /./ duplicates', () => {
    const plan = planPortableBackup([
      { path: '/etc/passwd', sizeBytes: 128, category: 'settings' },
      { path: '\\\\server\\share\\secret.json', sizeBytes: 128, category: 'settings' },
      { path: '.env/', sizeBytes: 64, category: 'settings' },
      { path: 'certs/app.key/', sizeBytes: 64, category: 'settings' },
      { path: 'profiles/default.json', sizeBytes: 256, category: 'profiles' },
      { path: 'profiles/./default.json', sizeBytes: 256, category: 'profiles' },
    ]);
    assert.equal(plan.ok, true);
    assert.deepEqual(plan.included.map(e => e.path), ['profiles/default.json']);
    const reasons = Object.fromEntries(plan.excluded.map(e => [e.path, e.reason]));
    assert.equal(reasons['/etc/passwd'], 'invalid_entry');
    assert.equal(reasons['\\\\server\\share\\secret.json'], 'invalid_entry');
    assert.equal(reasons['.env/'], 'sensitive_pattern');
    assert.equal(reasons['certs/app.key/'], 'sensitive_pattern');
    assert.equal(reasons['profiles/./default.json'], 'duplicate_path');
  });
});

describe('R2-T07: StrataSnapPromotionFilter.importIndex duplicate key quota accounting', () => {
  it('does not double-count promotedCount or diskUsedBytes when importing duplicate keys', () => {
    const filter = new StrataSnapPromotionFilter({ maxDiskBytes: 1024 * 1024 });
    filter.importIndex({
      entries: [
        { key: 'dup-key', envFingerprint: 'fp1', prefixHash: 'h1', tokenCount: 40000, hits: 2, promoted: true, snapBytes: 1000, lastAccessTick: 1 },
        { key: 'dup-key', envFingerprint: 'fp1', prefixHash: 'h1', tokenCount: 40000, hits: 3, promoted: true, snapBytes: 2500, lastAccessTick: 2 },
        { key: 'other-key', envFingerprint: 'fp1', prefixHash: 'h2', tokenCount: 40000, hits: 2, promoted: 'yes', snapBytes: 500, lastAccessTick: 3 },
      ],
    });
    const st = filter.stats();
    assert.equal(st.indexEntries, 2);
    assert.equal(st.promotedCount, 2);
    assert.equal(st.diskUsedBytes, 3000);
    // Pruning everything must return diskUsedBytes and promotedCount to exact 0
    filter.pruneByEnvFingerprint('fp2');
    const after = filter.stats();
    assert.equal(after.indexEntries, 0);
    assert.equal(after.promotedCount, 0);
    assert.equal(after.diskUsedBytes, 0);
  });
});

describe('R2-T07: agent-bridge-controls watchIdleHelper synchronous stream completion', () => {
  it('closes the stream handle when openStream completes synchronously before returning', async () => {
    let closedCount = 0;
    const chatState = { id: 'chat-1', turn: null, last: { agents: [] } };
    const chats = new Map([['chat-1', chatState]]);
    const rt = {
      hp: { running: true },
      gw: {
        rpc: async () => ({ messageId: 'm-1' }),
        openStream: (_method, _params, handlers) => {
          handlers.onEnd();
          return { close: () => { closedCount += 1; } };
        },
      },
    };
    const controls = createBridgeControls({
      allowWork: () => {},
      getRt: () => rt,
      getStarting: () => null,
      sessionMap: { 'chat-1': { sessionId: 'sess-1' } },
      chats,
      chat: id => chats.get(id),
      plans: new Map(),
      queues: new Map(),
      queueView: () => [],
      pending: new Map(),
      questions: new Map(),
      onQueue: () => {},
      scheduleIdleReap: () => {},
      notifyIdle: () => {},
      interruptChild: async () => {},
      applyMode: async () => {},
      ensureRuntime: async () => rt,
      armWake: () => {},
      localInstances: () => [],
      log: () => {},
      sayKey: () => {},
      stop: async () => {},
      close: async () => {},
      root: '',
      checkpointDir: '',
      pauseMarker: '',
      helperStopMs: 5000,
      startTimeoutMs: 5000,
      controlRpcMs: 5000,
      getUpdatePaused: () => false,
      setUpdatePaused: () => {},
      getPreparation: () => null,
      setPreparation: () => {},
    });

    const res = await controls.messageHelper({ chatId: 'chat-1', helperId: 'helper-1', text: 'hello' });
    assert.equal(res.ok, true);
    assert.equal(closedCount, 1, 'synchronously ended idle helper stream must be closed');
  });
});
