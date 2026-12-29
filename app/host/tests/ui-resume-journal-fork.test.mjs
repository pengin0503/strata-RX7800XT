// Upstream v0.2.45 Web UI R4 (client side): input restore and multi-tab
// conflict prevention through the host's SQLite resume journal.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const here = rel => fileURLToPath(new URL(`../${rel}`, import.meta.url));
const out = await build({
  entryPoints: [here('src/lib/ui-resume.ts'), here('src/lib/draft-journal.ts')],
  bundle: true, write: false, format: 'esm', platform: 'neutral', logLevel: 'silent',
  outdir: 'out',
});
const mod = await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
const journal = await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[1].text).toString('base64')}`);

function storage() {
  const map = new Map();
  return {
    get length() { return map.size; },
    key: i => [...map.keys()][i] ?? null,
    getItem: k => map.has(k) ? map.get(k) : null,
    setItem: (k, v) => { map.set(k, String(v)); },
    removeItem: k => { map.delete(k); },
    clear: () => map.clear(),
  };
}

function browser(rows = [], calls = []) {
  const ls = storage(), ss = storage();
  globalThis.localStorage = ls;
  globalThis.sessionStorage = ss;
  globalThis.document = { querySelector: () => ({ getAttribute: () => 'tok' }), hidden: false };
  globalThis.window = { location: { hash: '' }, history: { replaceState: (_s, _t, h) => { window.location.hash = h; } }, fetch: undefined };
  globalThis.fetch = async (path, init = {}) => {
    calls.push({ path, method: init.method ?? 'GET', body: init.body ? JSON.parse(init.body) : null });
    if ((init.method ?? 'GET') === 'GET') return { ok: true, status: 200, json: async () => ({ rows }) };
    const edit = JSON.parse(init.body);
    const current = rows.find(r => r.key === edit.key);
    if (current && edit.base !== current.edited && edit.base !== 0) {
      return { ok: false, status: 409, json: async () => ({ code: 'stale-draft' }) };
    }
    if (current) { current.value = edit.value; current.edited = edit.edited; }
    else rows.push({ key: edit.key, value: edit.value, edited: edit.edited });
    return { ok: true, status: 200, json: async () => ({ edited: edit.edited }) };
  };
  return { ls, ss, rows, calls };
}

test('prepareUiResume restores unsent drafts and location from the host journal', async t => {
  const now = Date.now();
  const rows = [
    { key: 'location', value: 'c_chat1', edited: now - 100 },
    { key: 'strata.chat-draft.c_chat1', value: 'unsent question', edited: now - 50 },
    { key: 'strata.chat-draft.c_other', value: '', edited: now - 20 },
  ];
  const env = browser(rows);
  journal.resetResumeJournalForTests();
  mod.resetUiResumeForTests();
  await mod.prepareUiResume();
  const snap = mod.readUiResume();
  assert.equal(snap.activeSession, 'c_chat1');
  assert.equal(snap.hash, '#/chat/c_chat1');
  assert.equal(snap.drafts['strata.chat-draft.c_chat1'], 'unsent question');
  assert.equal(snap.drafts['strata.chat-draft.c_other'], undefined);
  assert.ok(snap.editedAt['strata.chat-draft.c_chat1'] >= now - 50);
  assert.equal(env.calls[0].path, '/api/ui-resume');
  assert.equal(env.calls[0].method, 'GET');
  // hydrateInitialUiResume puts the restored draft into this window's composer storage.
  assert.deepEqual(mod.hydrateInitialUiResume(), snap);
  assert.equal(env.ss.getItem('strata.chat-draft.c_chat1'), 'unsent question');
  t.after(() => mod.resetUiResumeForTests());
});

test('draft edits are journaled with monotonic timestamps and previous-value conflict guard', async t => {
  const env = browser([]);
  journal.resetResumeJournalForTests();
  mod.resetUiResumeForTests();
  await mod.prepareUiResume();
  assert.equal(mod.syncDraftToResume('strata.chat-draft.c_new', 'hello'), true);
  await new Promise(r => setTimeout(r, 20));
  assert.equal(mod.syncDraftToResume('strata.chat-draft.c_new', '', 'hello'), true);
  assert.equal(env.rows.length, 1);
  assert.equal(env.rows[0].value, '');
  assert.ok(env.rows[0].edited > 0);
  // A stale clear from a window that held an older draft is rejected.
  assert.equal(mod.syncDraftToResume('strata.chat-draft.c_new', '', 'stale'), false);
  // Oversized drafts stay local and are not journaled.
  assert.equal(mod.syncDraftToResume('strata.chat-draft.c_new', 'x'.repeat(65_537)), false);
  t.after(() => mod.resetUiResumeForTests());
});

test('readUiResume ignores expired snapshots and keeps remoteModel/previewOpen', () => {
  browser([]);
  const now = Date.now();
  localStorage.setItem('strata.ui-resume.v1', JSON.stringify({
    hash: '#/chat/c_1', activeSession: 'c_1',
    remoteModel: { connectionId: 'conn', modelId: 'm1' }, previewOpen: 'p1',
    drafts: { 'strata.chat-draft.c_1': 'typed' }, savedAt: now,
  }));
  const snap = mod.readUiResume();
  assert.equal(snap.remoteModel.modelId, 'm1');
  assert.equal(snap.previewOpen, 'p1');
  assert.equal(snap.drafts['strata.chat-draft.c_1'], 'typed');
  localStorage.setItem('strata.ui-resume.v1', JSON.stringify({ savedAt: now - 9 * 86400_000, drafts: {} }));
  assert.equal(mod.readUiResume(), null);
});
