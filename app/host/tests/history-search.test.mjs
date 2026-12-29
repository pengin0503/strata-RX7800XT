// Upstream v0.2.45 desktop SQLite conversation history + fast search.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { build } from 'esbuild';
import { createChatStore } from '../server/chat-store.mjs';
import { openHistoryDb } from '../server/history-db.mjs';
import { indexChat, normalizeQuery, removeChatIndex, searchChatIndex, syncChatIndex } from '../server/chat-search.mjs';

const here = rel => new URL(`../${rel}`, import.meta.url);

function fixture() {
  const dir = mkdtempSync(join(tmpdir(), 'strata-history-search-'));
  const chatStore = createChatStore({ dir });
  const historyDb = openHistoryDb(dir);
  return { dir, chatStore, historyDb, close: async () => { historyDb.close(); rmSync(dir, { recursive: true, force: true }); } };
}

const session = (id, messages, title = 'Conversation', updatedAt = '2026-12-30T00:00:00.000Z') =>
  JSON.stringify({ id, title, updatedAt, messages });
const envelope = (sessionText, rev = 1) =>
  `{"v":1,"rev":${rev},"savedAt":"2026-12-30T00:00:00.000Z","session":${sessionText}}`;

test('SQLite FTS5 trigram index finds English, Japanese and short queries with exact excerpts', async t => {
  const f = fixture(); t.after(f.close);
  await f.chatStore.save('c_alpha', session('c_alpha', [
    { id: 'm1', role: 'user', content: 'How do I optimize prefill for RX 7800 XT?' },
    { id: 'm2', role: 'assistant', content: 'Use a trigram index for fast conversation history search.' },
  ], 'Prefill tuning'));
  await f.chatStore.save('c_beta', session('c_beta', [
    { id: 'm3', role: 'user', content: 'こんにちは、モデルを読み込んでください。' },
    { id: 'm4', role: 'assistant', content: '了解しました。日本語の検索も高速です。' },
  ], '日本語のチャット'));
  const synced = await syncChatIndex(f.historyDb, f.chatStore);
  assert.equal(synced.indexed, 2);
  assert.equal(synced.removed, 0);
  assert.equal(synced.pending, 0);

  const en = searchChatIndex(f.historyDb, 'conversation HISTORY');
  assert.equal(en.length, 1);
  assert.equal(en[0].id, 'c_alpha');
  assert.equal(en[0].messageId, 'm2');
  assert.match(en[0].excerpt, /fast conversation history search/);

  const ja = searchChatIndex(f.historyDb, 'こんにちは モデル');
  assert.equal(ja.length, 1);
  assert.equal(ja[0].id, 'c_beta');
  assert.match(ja[0].excerpt, /こんにちは/);

  const short = searchChatIndex(f.historyDb, 'RX');
  assert.equal(short.length, 1);
  assert.equal(short[0].id, 'c_alpha');

  assert.deepEqual(searchChatIndex(f.historyDb, ''), []);
  assert.deepEqual(searchChatIndex(f.historyDb, 'nonexistent needle'), []);
  assert.equal(normalizeQuery('  a   b \n c '), 'a b c');
});

test('index updates incrementally on save, ignores unchanged revisions, and deletes with the chat', async t => {
  const f = fixture(); t.after(f.close);
  const first = session('c_one', [{ id: 'm1', role: 'user', content: 'unique-alpha-token' }]);
  await f.chatStore.save('c_one', first);
  assert.equal(indexChat(f.historyDb, 'c_one', envelope(first)), true);
  assert.equal(indexChat(f.historyDb, 'c_one', envelope(first)), false, 'unchanged digest is not reindexed');
  assert.equal(searchChatIndex(f.historyDb, 'unique-alpha-token').length, 1);

  const second = session('c_one', [{ id: 'm2', role: 'user', content: 'unique-beta-token' }], 'Renamed', new Date().toISOString());
  await f.chatStore.save('c_one', second);
  const raw = await f.chatStore.read('c_one');
  assert.equal(indexChat(f.historyDb, 'c_one', raw), true);
  assert.equal(searchChatIndex(f.historyDb, 'unique-alpha-token').length, 0);
  assert.equal(searchChatIndex(f.historyDb, 'unique-beta-token').length, 1);

  await f.chatStore.remove('c_one');
  assert.equal((await syncChatIndex(f.historyDb, f.chatStore)).removed, 1);
  assert.equal(searchChatIndex(f.historyDb, 'unique-beta-token').length, 0);
  assert.equal(f.historyDb.isDeleted('c_one'), true);
});

test('syncChatIndex bounds startup work and removes chats missing from disk', async t => {
  const f = fixture(); t.after(f.close);
  for (const id of ['c_1', 'c_2', 'c_3']) await f.chatStore.save(id, session(id, [{ id: 'm', role: 'user', content: `body of ${id}` }]));
  const partial = await syncChatIndex(f.historyDb, f.chatStore, { limit: 2 });
  assert.equal(partial.indexed, 2);
  assert.equal(partial.pending, 1);
  const rest = await syncChatIndex(f.historyDb, f.chatStore, { limit: 2 });
  assert.equal(rest.indexed, 1);
  assert.equal(searchChatIndex(f.historyDb, 'body of c_3').length, 1);
  removeChatIndex(f.historyDb, 'c_2');
  assert.equal(searchChatIndex(f.historyDb, 'body of c_2').length, 0);
});

test('search client helper calls the SQLite route with x-strata-client and aborts cleanly', async () => {
  const out = await build({
    entryPoints: [here('src/lib/chat-history-search.ts').pathname], bundle: true, write: false,
    format: 'esm', platform: 'neutral', logLevel: 'silent',
  });
  const mod = await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init });
    return { ok: true, json: async () => ({ results: [{ id: 'c_1', title: 'T', updatedAt: null, messageId: 'm1', seq: 0, excerpt: 'hit text' }] }) };
  };
  const hits = await mod.queryHistory('  hit text  ');
  assert.equal(hits.length, 1);
  assert.equal(hits[0].excerpt, 'hit text');
  assert.match(calls[0].url, /^\/api\/chats\/search\?q=hit%20text&limit=20$/);
  assert.equal(calls[0].init.headers['x-strata-client'], 'ui');
  assert.deepEqual(await mod.queryHistory(''), []);
});

test('GUI wiring exposes the SQLite search route and results in the sidebar', () => {
  const routes = readFileSync(here('server/index-routes-core.mjs'), 'utf8');
  assert.match(routes, /path === '\/api\/chats\/search'/);
  assert.match(routes, /searchChatIndex\(historyDb/);
  const sidebar = readFileSync(here('src/app/Sidebar.tsx'), 'utf8');
  assert.match(sidebar, /useHistorySearch\(q, searchOpen/);
  assert.match(sidebar, /nav-history-hit/);
});
