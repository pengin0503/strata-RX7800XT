import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { Readable } from 'node:stream';
import {
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

import { resolveSafeWorkspaceWritePath } from '../app/host/server/visual-browser.mjs';
import { isPublicHttpUrl } from '../app/host/server/web-search-bing.mjs';
import { createDuckDuckGoSearch, parseHtmlResults, parseLiteResults, realUrl } from '../app/host/server/web-search-ddg.mjs';
import { terminateProcess } from '../app/host/server/native-control-spawn.mjs';
import { createWddmVramSupervisor } from '../app/host/server/wddm-vram-supervisor.mjs';
import { requestUrl, PayloadTooLargeError } from '../app/host/server/util.mjs';
import { runVisualBrowserTurn } from '../app/host/server/visual-agent-loop.mjs';
import { parseMultipart } from '../app/host/server/chat-uploads.mjs';
import { createStaticHandler, isPathInsideRoot } from '../app/host/server/index-static.mjs';
import { mimeOf, rawFile, createAttachments, createChatFolders } from '../app/host/server/chat-files.mjs';
import { foreignOrigin } from '../app/host/server/serving.mjs';
import { copySkillExtras, materializeSkills } from '../app/host/server/skill-files.mjs';
import { createTurnSubsystem } from '../app/host/server/index-turns.mjs';
import { nativeGateway } from '../app/host/server/native-gateway.mjs';
import { createForkTimeskip } from '../app/host/server/timeskip-fork.mjs';
import { createLocalRlhfStore, createLocalRlhfHandler } from '../app/host/server/local-rlhf.mjs';
import { createWorkspaceApiRoutes } from '../app/host/server/index-routes-workspace.mjs';
import { createCoreApiRoutes } from '../app/host/server/index-routes-core.mjs';
import { createAgentAndOpenAiRoutes } from '../app/host/server/index-routes-agent.mjs';

// --- Host server Round 1 adversarial tests ---

test('visual-browser: resolveSafeWorkspaceWritePath blocks dangling and escaping symlinks', () => {
  const base = mkdtempSync(join(tmpdir(), 'strata-t05-vb-'));
  const ws = join(base, 'workspace');
  const outside = join(base, 'outside');
  mkdirSync(ws, { recursive: true });
  mkdirSync(outside, { recursive: true });
  try {
    // Valid new file and existing regular file
    assert.ok(resolveSafeWorkspaceWritePath(ws, 'index.html'));
    writeFileSync(join(ws, 'existing.html'), '<p>ok</p>', 'utf8');
    assert.ok(resolveSafeWorkspaceWritePath(ws, 'existing.html'));

    // Dangling symlink pointing outside workspace must be blocked
    const danglingTarget = join(outside, 'pwned-new.html');
    symlinkSync(danglingTarget, join(ws, 'dangling.html'));
    assert.equal(resolveSafeWorkspaceWritePath(ws, 'dangling.html'), null);

    // Existing symlink pointing outside workspace must be blocked
    const outsideExisting = join(outside, 'secret.html');
    writeFileSync(outsideExisting, 'secret', 'utf8');
    symlinkSync(outsideExisting, join(ws, 'escape.html'));
    assert.equal(resolveSafeWorkspaceWritePath(ws, 'escape.html'), null);

    // Symlinked parent directory pointing outside workspace must be blocked
    symlinkSync(outside, join(ws, 'outlink'));
    assert.equal(resolveSafeWorkspaceWritePath(ws, 'outlink/file.html'), null);

    // Path traversal, NUL byte, and directory target must be blocked
    assert.equal(resolveSafeWorkspaceWritePath(ws, '../outside/a.html'), null);
    assert.equal(resolveSafeWorkspaceWritePath(ws, 'bad\0.html'), null);
    mkdirSync(join(ws, 'subdir'));
    assert.equal(resolveSafeWorkspaceWritePath(ws, 'subdir'), null);

    // Symlink staying strictly inside workspace is allowed
    symlinkSync(join(ws, 'existing.html'), join(ws, 'inside-link.html'));
    assert.ok(resolveSafeWorkspaceWritePath(ws, 'inside-link.html'));
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});

test('web-search-ddg: realUrl blocks SSRF/credentials and fixes duckduckgo suffix check', () => {
  const blocked = [
    'http://127.0.0.1:8787/api/health',
    'http://localhost/admin',
    'http://169.254.169.254/latest/meta-data/',
    'http://10.0.0.1/internal',
    'http://192.168.1.1/',
    'http://[::1]:8080/',
    'http://[::ffff:127.0.0.1]/',
    'https://user:pass@example.com/secret',
    'https://duckduckgo.com/l/?uddg=' + encodeURIComponent('http://127.0.0.1:8787/'),
    'https://duckduckgo.com/l/?uddg=' + encodeURIComponent('http://169.254.169.254/latest/meta-data/'),
    'https://duckduckgo.com/about',
    'https://html.duckduckgo.com/html/',
  ];
  for (const u of blocked) {
    assert.equal(realUrl(u), null, `expected blocked: ${u}`);
  }
  assert.equal(realUrl('https://notduckduckgo.com/page'), 'https://notduckduckgo.com/page');
  assert.equal(
    realUrl('https://duckduckgo.com/l/?uddg=' + encodeURIComponent('https://example.com/docs?a=1')),
    'https://example.com/docs?a=1',
  );
  assert.equal(isPublicHttpUrl(new URL('https://example.com/')), true);
  assert.equal(isPublicHttpUrl(new URL('http://127.0.0.1/')), false);
});

test('web-search-ddg: entity decode does not leak Object.prototype or decode surrogates', () => {
  const html = `<div class="result"><a class="result__a" href="https://example.com/a">Title &constructor; &toString; &#xd800; &#55296; &amp; ok</a><a class="result__snippet">Snip &proto;</a></div>`;
  const rows = parseHtmlResults(html);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].title, 'Title &constructor; &toString; &#xd800; &#55296; & ok');
  assert.equal(rows[0].snippet, 'Snip &proto;');

  const lite = `<tr><td><a class="result-link" href="https://example.com/b">Lite &constructor; &#xDFFF;</a></td><td class="result-snippet">S &valueOf;</td></tr>`;
  const liteRows = parseLiteResults(lite);
  assert.equal(liteRows.length, 1);
  assert.equal(liteRows[0].title, 'Lite &constructor; &#xDFFF;');
  assert.equal(liteRows[0].snippet, 'S &valueOf;');
});

test('web-search-ddg: oversized search response is rejected without unbounded buffering', async () => {
  let cancelled = false;
  const bigChunk = Buffer.alloc(600 * 1024, 0x61);
  const fetcher = async () => ({
    status: 200,
    headers: new Headers(),
    body: {
      getReader() {
        let count = 0;
        return {
          async read() {
            if (count++ >= 10) return { done: true, value: undefined };
            return { done: false, value: bigChunk };
          },
          async cancel() { cancelled = true; },
          releaseLock() {},
        };
      },
    },
  });
  let fakeNow = 1_000_000;
  const search = createDuckDuckGoSearch({
    fetch: fetcher,
    now: () => fakeNow,
    sleep: async ms => { fakeNow += ms; },
    random: () => 0,
  });
  await assert.rejects(() => search.search({ query: 'oversized response test' }), /could not reach the internet|limited/i);
  assert.equal(cancelled, true);
});

test('native-control-spawn: terminateProcess refuses POSIX kill(-1) broadcast on pid === 1', () => {
  if (process.platform === 'win32') return;
  const origKill = process.kill;
  const killCalls = [];
  process.kill = (pid, sig) => { killCalls.push([pid, sig]); };
  try {
    let instanceKilled = null;
    terminateProcess({ pid: 1, kill(sig) { instanceKilled = sig; } }, 'SIGTERM');
    assert.deepEqual(killCalls, [], 'must never call process.kill(-1, SIGTERM)');
    assert.equal(instanceKilled, 'SIGTERM');

    terminateProcess({ pid: 424242, kill() {} }, 'SIGTERM');
    assert.deepEqual(killCalls, [[-424242, 'SIGTERM']]);
  } finally {
    process.kill = origKill;
  }
});

test('wddm-vram-supervisor: blocks pid <= 1 and Job Bridge slot protocol injection', async () => {
  const writes = [];
  const fakeBridge = Object.assign(new EventEmitter(), {
    killed: false,
    exitCode: null,
    stdin: {
      writable: true,
      write(chunk) { writes.push(String(chunk)); },
      end() {},
    },
    kill() { this.killed = true; },
  });
  const taskkills = [];
  const sup = createWddmVramSupervisor({
    env: { STRATA_WDDM_VRAM_SUPERVISOR: '1' },
    platform: 'win32',
    spawnFn: () => fakeBridge,
    spawnSyncFn: (cmd, args) => { taskkills.push([cmd, args]); return { status: 0 }; },
  });

  // Malicious slot names and invalid pids must be rejected before writing to bridge
  assert.equal(await sup.attachEnginePid('eng 1\nCLOSE', 1234), false);
  assert.equal(await sup.attachEnginePid('eng\r\nTERMINATE all', 1234), false);
  assert.equal(await sup.attachEnginePid('', 1234), false);
  assert.equal(await sup.attachEnginePid('engine', 1), false);
  assert.equal(await sup.attachEnginePid('engine', 0), false);
  assert.equal(await sup.attachEnginePid('engine', -5), false);
  assert.equal(await sup.terminateEngineSlot('eng\nCLOSE'), false);
  assert.deepEqual(writes, []);
  assert.deepEqual(taskkills, []);

  // Valid slot and pid > 1 succeeds
  assert.equal(await sup.attachEnginePid('engine_0', 4321), true);
  assert.deepEqual(writes, ['ASSIGN engine_0 4321\n']);
  assert.equal(await sup.terminateEngineSlot('engine_0'), true);
  assert.deepEqual(writes, ['ASSIGN engine_0 4321\n', 'TERMINATE engine_0\n']);
  assert.equal(taskkills.length, 1);
  assert.deepEqual(taskkills[0][1], ['/PID', '4321', '/T', '/F']);
});

test('util: requestUrl rejects protocol-relative, cross-authority, NUL, and backslash targets', () => {
  const badUrls = [
    '//evil.com/api/health',
    'http://evil.com/api/health',
    'https://evil.com/api/health',
    '/api/health\0/x',
    '/api/health%00/x',
    '/api\\health',
    'relative/no-slash',
  ];
  for (const url of badUrls) {
    assert.equal(requestUrl({ url, headers: { host: '127.0.0.1:8787' } }), null, `expected null for ${url}`);
  }
  const ok = requestUrl({ url: '/api/health?ok=1', headers: { host: '127.0.0.1:8787' } });
  assert.equal(ok?.href, 'http://127.0.0.1:8787/api/health?ok=1');
  const noHost = requestUrl({ url: '/ping', headers: {} });
  assert.equal(noHost?.href, 'http://localhost/ping');
});

test('visual-agent-loop: rejects oversized SSE line and bounds stalled reader.cancel()', async () => {
  const bigLine = Buffer.alloc(4 * 1024 * 1024 + 64, 0x61);
  let cancelCalled = false;
  const hangingFetcher = async () => ({
    ok: true,
    status: 200,
    body: {
      getReader() {
        let sent = false;
        return {
          async read() {
            if (!sent) {
              sent = true;
              return { done: false, value: bigLine };
            }
            return { done: true, value: undefined };
          },
          cancel() {
            cancelCalled = true;
            return new Promise(() => {}); // intentionally never resolves
          },
          releaseLock() {},
        };
      },
    },
  });

  const started = Date.now();
  await assert.rejects(
    () => runVisualBrowserTurn({
      visualBrowser: {},
      sessionId: 's1',
      message: 'audit',
      endpoint: { url: 'http://127.0.0.1:8080/v1', model: 'test', apiKey: '' },
      onFrame: () => {},
      fetcher: hangingFetcher,
    }),
    /maximum buffer size/i,
  );
  const elapsed = Date.now() - started;
  assert.equal(cancelCalled, true);
  assert.ok(elapsed < 4000, `expected bounded cancel timeout, took ${elapsed}ms`);
});

test('chat-uploads: parseMultipart rejects excessive file parts early', () => {
  const boundary = '----t05boundary';
  const parts = [];
  for (let i = 0; i < 15; i++) {
    parts.push(
      `--${boundary}\r\n`
      + `Content-Disposition: form-data; name="file"; filename="f${i}.txt"\r\n`
      + `Content-Type: text/plain\r\n\r\n`
      + `payload-${i}\r\n`,
    );
  }
  const body = Buffer.from(parts.join('') + `--${boundary}--\r\n`, 'utf8');
  assert.throws(
    () => parseMultipart(body, `multipart/form-data; boundary=${boundary}`),
    /Drop up to ten files at a time/i,
  );
});

test('index-static: handles uppercase INDEX.HTML with CSP/token and case-insensitive MIME', () => {
  const dist = mkdtempSync(join(tmpdir(), 'strata-t05-static-'));
  try {
    writeFileSync(join(dist, 'INDEX.HTML'), '<!doctype html><html><head></head><body><script>1</script></body></html>', 'utf8');
    writeFileSync(join(dist, 'APP.CSS'), 'body { color: red; }', 'utf8');

    const handler = createStaticHandler({
      distDir: dist,
      guard: {
        mayHaveToken: () => true,
        inject: html => html.replace('</head>', '<meta name="strata-token" content="tok"></head>'),
      },
    });

    const capture = () => {
      let status = 0;
      let headers = {};
      let body = Buffer.alloc(0);
      return {
        res: {
          headersSent: false,
          writeHead(code, h) { status = code; headers = h; this.headersSent = true; },
          end(chunk) { if (chunk) body = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk)); },
        },
        result: () => ({ status, headers, body: body.toString('utf8') }),
      };
    };

    const htmlCap = capture();
    handler({ method: 'GET', headers: {} }, htmlCap.res, '/INDEX.HTML');
    const htmlRes = htmlCap.result();
    assert.equal(htmlRes.status, 200);
    assert.equal(htmlRes.headers['x-frame-options'], 'SAMEORIGIN');
    assert.match(htmlRes.headers['content-security-policy'], /script-src 'self' 'nonce-/);
    assert.match(htmlRes.body, /strata-token/);

    const cssCap = capture();
    handler({ method: 'HEAD', headers: {} }, cssCap.res, '/APP.CSS');
    const cssRes = cssCap.result();
    assert.equal(cssRes.status, 200);
    assert.equal(cssRes.headers['content-type'], 'text/css; charset=utf-8');
  } finally {
    rmSync(dist, { recursive: true, force: true });
  }
});

// --- Host server Round 2 deep adversarial tests ---

function makeTempDir(prefix = 'strata-r2-t06-') {
  return mkdtempSync(join(tmpdir(), prefix));
}

function makeMockRes() {
  const res = new EventEmitter();
  res.statusCode = null;
  res.headers = {};
  res.chunks = [];
  res.writableEnded = false;
  res.destroyed = false;
  res.closed = false;
  res.writeHead = (code, headers = {}) => {
    res.statusCode = code;
    res.headers = { ...res.headers, ...headers };
  };
  res.write = (chunk) => {
    res.chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk)));
    return true;
  };
  res.end = (chunk) => {
    if (chunk !== undefined) res.write(chunk);
    res.writableEnded = true;
    res.emit('finish');
  };
  res.bodyText = () => Buffer.concat(res.chunks).toString('utf8');
  res.bodyJson = () => JSON.parse(res.bodyText());
  return res;
}

function makeMockReq({ method = 'POST', url = '/', headers = {}, body = '', remoteAddress = '127.0.0.1' } = {}) {
  const buf = Buffer.isBuffer(body) ? body : Buffer.from(typeof body === 'string' ? body : JSON.stringify(body));
  const req = Readable.from(buf.length ? [buf] : []);
  req.method = method;
  req.url = url;
  req.headers = { 'content-type': 'application/json', ...headers };
  req.socket = { remoteAddress };
  return req;
}

test('chat-files: mimeOf & rawFile block Object.prototype key lookup bypass', () => {
  assert.equal(mimeOf('secret.toString'), 'application/octet-stream');
  assert.equal(mimeOf('secret.constructor'), 'application/octet-stream');
  assert.equal(mimeOf('secret.valueOf'), 'application/octet-stream');
  assert.equal(mimeOf('secret.__proto__'), 'application/octet-stream');
  assert.equal(mimeOf('photo.PNG'), 'image/png');

  const dir = makeTempDir();
  try {
    writeFileSync(join(dir, 'secret.toString'), 'top-secret');
    assert.throws(
      () => rawFile(dir, 'secret.toString'),
      (err) => err && err.code === 'bad-type',
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('chat-files: createAttachments evicts empty entries and bounds chat table', () => {
  const att = createAttachments();
  att.add('c1', 'a.txt');
  assert.deepEqual(att.remove('c1', 'a.txt'), []);
  assert.deepEqual(att.list('c1'), []);

  for (let i = 0; i < 600; i++) {
    att.add(`chat-${i}`, `f-${i}.txt`);
  }
  assert.deepEqual(att.list('chat-0'), []);
  assert.deepEqual(att.list('chat-599'), ['f-599.txt']);
});

test('chat-files: createChatFolders writes atomically without lingering temp files', () => {
  const dir = makeTempDir();
  try {
    const file = join(dir, 'folders.json');
    const sub = join(dir, 'proj');
    mkdirSync(sub);
    const cf = createChatFolders({ file });
    cf.set('chat-1', sub);
    cf.set('chat-2', sub);
    const files = readdirSync(dir);
    assert.ok(files.includes('folders.json'));
    assert.equal(files.filter((f) => f.endsWith('.tmp')).length, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('serving: foreignOrigin rejects non-HTTP(S) schemes even with localhost hostname', () => {
  assert.equal(foreignOrigin(undefined), false);
  assert.equal(foreignOrigin('http://localhost:8080'), false);
  assert.equal(foreignOrigin('https://127.0.0.1:443'), false);
  assert.equal(foreignOrigin('file://localhost/evil.html'), true);
  assert.equal(foreignOrigin('ftp://localhost/file'), true);
  assert.equal(foreignOrigin('javascript://localhost/alert(1)'), true);
  assert.equal(foreignOrigin('data:text/html,hello'), true);
  assert.equal(foreignOrigin('https://evil.example.com'), true);
});

test('index-static: isPathInsideRoot blocks non-existent leaf under symlinked parent escaping root', () => {
  const base = makeTempDir();
  try {
    const root = join(base, 'root');
    const outside = join(base, 'outside');
    mkdirSync(root);
    mkdirSync(outside);
    symlinkSync(outside, join(root, 'escape'));

    assert.equal(isPathInsideRoot(join(root, 'escape', 'new-file.txt'), root), false);
    assert.equal(isPathInsideRoot(join(root, 'escape', 'nested', 'deep.txt'), root), false);
    assert.equal(isPathInsideRoot(join(root, 'safe', 'new-file.txt'), root), true);
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});

test('skill-files: copySkillExtras blocks symlinked subdir writes & deletes; materializeSkills avoids prototype lookup', () => {
  const base = makeTempDir();
  try {
    const from = join(base, 'from');
    const to = join(base, 'to');
    const outside = join(base, 'outside');
    mkdirSync(join(from, 'scripts'), { recursive: true });
    mkdirSync(to, { recursive: true });
    mkdirSync(outside, { recursive: true });

    writeFileSync(join(from, 'scripts', 'run.sh'), 'echo hi\n');
    writeFileSync(join(outside, 'victim.txt'), 'keep-me');
    symlinkSync(outside, join(to, 'scripts'));
    writeFileSync(join(to, '.strata-copied.json'), JSON.stringify(['scripts/victim.txt']));

    copySkillExtras(from, to);

    assert.equal(existsSync(join(outside, 'run.sh')), false, 'must not write through symlinked subdir');
    assert.equal(existsSync(join(outside, 'victim.txt')), true, 'must not delete through symlinked subdir');

    const matRoot = join(base, 'mat');
    assert.doesNotThrow(() => {
      materializeSkills(matRoot, [{ id: 'toString', name: 'To String', body: 'hello' }], {});
    });
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});

test('index-turns: workspaceListing skips symlinks and does not traverse outside root', () => {
  const base = makeTempDir();
  try {
    const ws = join(base, 'ws');
    const secret = join(base, 'secret');
    mkdirSync(ws);
    mkdirSync(secret);
    writeFileSync(join(ws, 'normal.txt'), 'ok');
    writeFileSync(join(secret, 'leaked.txt'), 'secret');
    symlinkSync(secret, join(ws, 'link-dir'));
    symlinkSync(join(secret, 'leaked.txt'), join(ws, 'link-file.txt'));

    const { workspaceListing } = createTurnSubsystem({
      ROOT: base,
      HERE: base,
      store: { DATA_DIR: base, get: () => ({}) },
      ROOT: ws,
      WORKSPACE: ws,
      state: { workspaces: [{ id: 'w1', path: ws }], skillState: {} },
    });
    const res = workspaceListing(ws);
    const paths = res.entries.map((e) => e.path);
    assert.ok(paths.includes('normal.txt'));
    assert.equal(paths.some((p) => p.includes('link-dir') || p.includes('leaked') || p.includes('link-file')), false);
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});

test('native-gateway: rejects malformed paths and aborts immediately on pre-destroyed response', async () => {
  const fakeControl = {
    resolveInstance: () => ({ id: 'inst-1', apiModelId: 'm1', port: 19999, key: 'k', gpus: [] }),
  };
  const fakeServing = {
    open: () => ({ id: 'req-1' }),
    mark: () => {},
    finish: () => {},
  };

  // Malformed path rejected with 400
  let fetchCalled = false;
  const resBad = makeMockRes();
  await nativeGateway({
    req: makeMockReq({ body: { model: 'm1' } }),
    res: resBad,
    path: '//evil.example/v1/chat/completions',
    body: { model: 'm1' },
    control: fakeControl,
    serving: fakeServing,
    fetcher: async () => { fetchCalled = true; return { ok: true, status: 200, headers: new Headers(), text: async () => '{}' }; },
  });
  assert.equal(resBad.statusCode, 400);
  assert.equal(fetchCalled, false);

  // Pre-destroyed res aborts signal before upstream fetch completes
  let observedAborted = false;
  const resDead = makeMockRes();
  resDead.destroyed = true;
  await nativeGateway({
    req: makeMockReq({ body: { model: 'm1' } }),
    res: resDead,
    path: '/v1/chat/completions',
    body: { model: 'm1' },
    control: fakeControl,
    serving: fakeServing,
    fetcher: async (_url, opts) => {
      observedAborted = opts.signal.aborted;
      throw Object.assign(new Error('Aborted'), { name: 'AbortError' });
    },
  });
  assert.equal(observedAborted, true);
});

test('timeskip-fork: apply refuses symlink escape and restore does not leak .index.json', () => {
  const base = makeTempDir();
  try {
    const stateDir = join(base, 'ts-state');
    const ws = join(base, 'workspace');
    const outside = join(base, 'outside');
    mkdirSync(ws, { recursive: true });
    mkdirSync(outside, { recursive: true });
    writeFileSync(join(ws, 'keep.txt'), 'original');
    writeFileSync(join(outside, 'target.txt'), 'outside-original');
    symlinkSync(outside, join(ws, 'escape-dir'));

    createForkTimeskip({ agent: {}, dir: stateDir });
    const runDir = join(stateDir, 'run-1');
    const aDir = join(runDir, 'A');
    const bDir = join(runDir, 'B');
    mkdirSync(join(aDir, 'escape-dir'), { recursive: true });
    mkdirSync(join(bDir, 'escape-dir'), { recursive: true });
    writeFileSync(join(bDir, 'keep.txt'), 'updated-by-b');
    writeFileSync(join(bDir, 'created.txt'), 'new-file');
    writeFileSync(join(bDir, 'escape-dir', 'target.txt'), 'pwned');

    writeFileSync(join(runDir, 'run.json'), JSON.stringify({
      id: 'run-1',
      chatId: 'c1',
      workspace: ws,
      phase: 'completed',
      a: { root: aDir, state: 'done' },
      b: { root: bDir, state: 'done' },
    }));

    const tsReloaded = createForkTimeskip({ agent: {}, dir: stateDir });
    const applied = tsReloaded.apply({ id: 'run-1', which: 'b' });
    assert.equal(applied.applied, 'b');
    assert.equal(readFileSync(join(ws, 'keep.txt'), 'utf8'), 'updated-by-b');
    assert.equal(readFileSync(join(outside, 'target.txt'), 'utf8'), 'outside-original', 'must not write through symlinked dir');

    const restored = tsReloaded.apply({ id: 'run-1', restore: true });
    assert.equal(restored.restored, true);
    assert.equal(readFileSync(join(ws, 'keep.txt'), 'utf8'), 'original');
    assert.equal(existsSync(join(ws, 'created.txt')), false);
    assert.equal(existsSync(join(ws, '.index.json')), false, 'must not leak .index.json into workspace');
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});

test('local-rlhf: atomic settings write, adapterId validation on /train, and args cap/NUL check on /verify', async () => {
  const dir = makeTempDir();
  try {
    const store = createLocalRlhfStore(dir);
    store.updateSettings({ enabled: true, autoTest: true, minPairsToTrain: 1 });
    assert.equal(readdirSync(dir).filter((f) => f.endsWith('.tmp')).length, 0);

    const handleRlhf = createLocalRlhfHandler({ store, verifierBin: process.execPath });

    // /train rejects traversal adapterId
    const resTrain = makeMockRes();
    await handleRlhf(
      makeMockReq({ method: 'POST', url: '/api/local-rlhf/train', body: { adapterId: '../escape', force: true } }),
      resTrain,
    );
    assert.equal(resTrain.statusCode, 400);
    assert.equal(resTrain.bodyJson().reason, 'invalid_adapter_id');

    // /verify rejects NUL byte in args
    const resVerifyNul = makeMockRes();
    await handleRlhf(
      makeMockReq({ method: 'POST', url: '/api/local-rlhf/verify', body: { args: ['ok', 'bad\0arg'] } }),
      resVerifyNul,
    );
    assert.equal(resVerifyNul.statusCode, 400);
    assert.equal(resVerifyNul.bodyJson().reason, 'invalid_verifier_args');

    // /verify rejects > 64 args
    const resVerifyMany = makeMockRes();
    await handleRlhf(
      makeMockReq({ method: 'POST', url: '/api/local-rlhf/verify', body: { args: Array.from({ length: 65 }, () => 'x') } }),
      resVerifyMany,
    );
    assert.equal(resVerifyMany.statusCode, 400);
    assert.equal(resVerifyMany.bodyJson().reason, 'invalid_verifier_args');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('index-routes-workspace: SVG upload gets sandbox CSP and oversized upload returns 413', async () => {
  const ws = makeTempDir();
  try {
    const fakeSvg = Buffer.from('<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>');
    const handleWorkspaceApi = createWorkspaceApiRoutes({
      ROOT: ws,
      WORKSPACE: ws,
      store: { get: () => ({}), update: () => {} },
      state: { workspaces: [{ id: 'w1', path: ws }], skillState: {} },
      hub: { send: () => {} },
      agent: { isRunning: () => false },
      native: { resolveInstance: () => null, state: () => ({ defaultId: null }) },
      uploads: {
        image: (id) => (id === '00000000-0000-0000-0000-000000000001' ? { type: 'image/svg+xml', bytes: fakeSvg } : null),
        accept: () => { throw new PayloadTooLargeError('Too large'); },
      },
      chatFolders: { info: () => null },
      chatAttachments: { list: () => [] },
      chatRoot: () => ws,
      userRules: { read: () => ({}) },
      syncAgentSkills: () => {},
      timeskip: {},
      trialByChat: new Map(),
      stopTrial: async () => false,
    });

    const resGet = makeMockRes();
    await handleWorkspaceApi(
      makeMockReq({ method: 'GET' }),
      resGet,
      '/api/chat/upload/00000000-0000-0000-0000-000000000001',
      'GET',
      new URL('http://127.0.0.1/api/chat/upload/00000000-0000-0000-0000-000000000001'),
    );
    assert.equal(resGet.statusCode, 200);
    assert.match(String(resGet.headers['content-security-policy'] ?? ''), /sandbox/);

    const resPost = makeMockRes();
    await handleWorkspaceApi(
      makeMockReq({ method: 'POST', body: 'abc' }),
      resPost,
      '/api/chat/upload',
      'POST',
      new URL('http://127.0.0.1/api/chat/upload?sessionId=s1'),
    );
    assert.equal(resPost.statusCode, 413);
  } finally {
    rmSync(ws, { recursive: true, force: true });
  }
});

test('index-routes-core: /api/setup/step sanitizes choices and bounds history; /api/chats/:id maps 413', async () => {
  const saved = { setup: { choices: { a: 1 }, history: Array.from({ length: 60 }, (_, i) => ({ step: 1, at: `t${i}` })) } };
  const coreWs = makeTempDir();
  const handleCoreApi = createCoreApiRoutes({
    WORKSPACE: coreWs,
    store: {
      DATA_DIR: makeTempDir(),
      MODELS_DIR: makeTempDir(),
      get: () => saved,
      update: (patch) => Object.assign(saved, patch),
    },
    state: { storageChanging: false },
    hub: { send: () => {} },
    setupState: () => saved.setup,
    chatStore: {
      save: () => { throw new PayloadTooLargeError('Chat too big'); },
    },
    trackChatSave: (fn) => fn(),
    helperRecords: { forget: () => {} },
    agent: { forget: () => {} },
    native: { state: () => ({ jobs: [] }), hasLive: () => false },
    models: { library: () => ({ loaded: false }) },
    engine: { config: async () => ({ engine: { version: '1.0' } }) },
    visualBrowser: {},
  });

  const resStep = makeMockRes();
  await handleCoreApi(
    makeMockReq({ method: 'POST', body: { step: 2, choices: ['not', 'an', 'object'] } }),
    resStep,
    '/api/setup/step',
    'POST',
    new URL('http://127.0.0.1/api/setup/step'),
  );
  assert.equal(resStep.statusCode, 200);
  assert.equal('0' in saved.setup.choices, false, 'array choices must not pollute numeric keys');
  assert.equal(saved.setup.history.length, 50, 'setup history must be capped at 50');

  const resPut = makeMockRes();
  await handleCoreApi(
    makeMockReq({ method: 'PUT', headers: { 'x-strata-client': 'desktop' }, body: '{}' }),
    resPut,
    '/api/chats/c1',
    'PUT',
    new URL('http://127.0.0.1/api/chats/c1'),
  );
  assert.equal(resPut.statusCode, 413);
});

test('index-routes-agent: /api/chat/attach avoids unhandled rejection when client disconnects before ended rejects', async () => {
  let unhandled = null;
  const onUnhandled = (err) => { unhandled = err; };
  process.on('unhandledRejection', onUnhandled);
  try {
    let rejectEnded;
    const ended = new Promise((_res, rej) => { rejectEnded = rej; });
    const { handleAgentApi } = createAgentAndOpenAiRoutes({
      store: { get: () => ({}), update: () => {} },
      agent: {
        attach: ({ onFrame }) => {
          onFrame({ type: 'delta', text: 'hi' });
          return { ended };
        },
      },
      trialByChat: new Map(),
      stopTrial: async () => false,
    });

    const res = makeMockRes();
    const pending = handleAgentApi(
      makeMockReq({ method: 'POST', body: { sessionId: 'chat-1' } }),
      res,
      '/api/chat/attach',
      'POST',
      new URL('http://127.0.0.1/api/chat/attach'),
    );

    // Wait a tick for attach to register listeners, then simulate disconnect and later rejection
    await new Promise((r) => setTimeout(r, 20));
    res.emit('close');
    await pending;
    rejectEnded(new Error('late stream failure'));
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(unhandled, null, 'must not trigger unhandledRejection');
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
});
