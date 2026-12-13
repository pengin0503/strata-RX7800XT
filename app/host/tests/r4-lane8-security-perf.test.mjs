import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { readFileSync } from 'node:fs';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { EventHub, EVENT_CLIENTS_MAX, EVENT_BACKLOG_MAX } from '../server/util.mjs';

function makeFakeRes() {
  const ee = new EventEmitter();
  ee.destroyed = false;
  ee.writableEnded = false;
  ee.writableNeedDrain = false;
  ee.writableLength = 0;
  ee.chunks = [];
  ee.writeHead = () => {};
  ee.write = (chunk) => { ee.chunks.push(String(chunk)); return true; };
  ee.destroy = () => { ee.destroyed = true; };
  return ee;
}

test('EventHub ignores already-closed responses and detaches listeners on early eviction', () => {
  const hub = new EventHub();
  const dead = makeFakeRes();
  dead.destroyed = true;
  hub.add(dead);
  assert.equal(hub.size, 0);
  assert.equal(dead.listenerCount('close'), 0);
  assert.equal(dead.listenerCount('error'), 0);

  const slow = makeFakeRes();
  hub.add(slow);
  assert.equal(hub.size, 1);
  assert.equal(slow.listenerCount('close'), 1);
  assert.equal(slow.listenerCount('error'), 1);

  slow.writableLength = EVENT_BACKLOG_MAX + 1;
  hub.send('status', { ok: true });
  assert.equal(hub.size, 0);
  assert.equal(slow.destroyed, true);
  assert.equal(slow.listenerCount('close'), 0);
  assert.equal(slow.listenerCount('error'), 0);
});

test('EventHub enforces EVENT_CLIENTS_MAX by evicting the oldest client and serializes undefined as null', () => {
  const hub = new EventHub();
  const clients = [];
  for (let i = 0; i < EVENT_CLIENTS_MAX + 2; i++) {
    const res = makeFakeRes();
    clients.push(res);
    hub.add(res);
  }
  assert.equal(hub.size, EVENT_CLIENTS_MAX);
  assert.equal(clients[0].destroyed, true);
  assert.equal(clients[1].destroyed, true);
  assert.equal(clients[0].listenerCount('close'), 0);
  assert.equal(clients[2].destroyed, false);

  hub.send('ping\r\ninjected', undefined);
  const lastFrame = clients.at(-1).chunks.at(-1);
  assert.equal(lastFrame, 'event: pinginjected\ndata: null\n\n');

  for (const res of clients) res.emit('close');
  assert.equal(hub.size, 0);
});

test('store.update ignores prototype-pollution keys (__proto__, constructor, prototype)', async () => {
  const home = mkdtempSync(join(tmpdir(), 'strata-store-proto-'));
  const prevHome = process.env.STRATA_HOME;
  process.env.STRATA_HOME = home;
  try {
    const store = await import(`../server/store.mjs?t=${Date.now()}`);
    const payload = JSON.parse('{"__proto__":{"r4Polluted":true},"constructor":{"bad":1},"prototype":{"bad":2},"safeKey":"ok"}');
    const next = store.update(payload);
    assert.equal(next.safeKey, 'ok');
    assert.equal(({}).r4Polluted, undefined);
    assert.equal(Object.prototype.hasOwnProperty.call(next, '__proto__'), false);
    assert.equal(Object.prototype.hasOwnProperty.call(next, 'constructor'), false);
    assert.equal(Object.prototype.hasOwnProperty.call(next, 'prototype'), false);
  } finally {
    if (prevHome === undefined) delete process.env.STRATA_HOME;
    else process.env.STRATA_HOME = prevHome;
    rmSync(home, { recursive: true, force: true });
  }
});

test('open-external.ts enforces http/https URL validation before host post and window.open', () => {
  const src = readFileSync(new URL('../src/lib/open-external.ts', import.meta.url), 'utf8');
  assert.match(src, /export function safeExternalUrl/);
  assert.match(src, /parsed\.protocol !== 'http:' && parsed\.protocol !== 'https:'/);
  assert.match(src, /const safe = safeExternalUrl\(url\);\s*if \(!safe\) return;/);
});

test('client.ts streamPost uses cursor-based NDJSON scanning with bounded frame ceiling', () => {
  const src = readFileSync(new URL('../src/lib/client.ts', import.meta.url), 'utf8');
  assert.match(src, /MAX_STREAM_LINE_CHARS/);
  assert.match(src, /buffer\.indexOf\('\\n', start\)/);
  assert.match(src, /if \(buffer\.length > MAX_STREAM_LINE_CHARS\)/);
});

test('shell.rs XML-escapes macos_launchagent_plist executable paths', () => {
  const src = readFileSync(new URL('../../desktop/src-tauri/src/shell.rs', import.meta.url), 'utf8');
  assert.match(src, /'&' => escaped\.push_str\("&amp;"\)/);
  assert.match(src, /'<' => escaped\.push_str\("&lt;"\)/);
  assert.match(src, /'>' => escaped\.push_str\("&gt;"\)/);
});
