// Input-restore journal must survive a WebKitGTK WebView where localStorage throws SecurityError.
import test from 'node:test';
import assert from 'node:assert/strict';

const PROFILE_RE = /^[A-Za-z0-9_-]{8,64}$/;

function installGlobals({ storageMode = 'ok', rows = [] } = {}) {
  const calls = [];
  const backing = new Map();
  globalThis.document = {
    querySelector(sel) {
      return sel === 'meta[name="strata-token"]' ? { getAttribute: () => 'test-token' } : null;
    },
  };
  globalThis.localStorage = {
    getItem(k) {
      if (storageMode === 'throw') throw new Error('SecurityError: localStorage disabled');
      return backing.has(k) ? backing.get(k) : null;
    },
    setItem(k, v) {
      if (storageMode === 'throw') throw new Error('SecurityError: localStorage disabled');
      backing.set(k, v);
    },
  };
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init });
    if (String(url) === '/api/ui-resume' && (!init || !init.method || init.method === 'GET')) {
      return { ok: true, status: 200, json: async () => ({ rows }) };
    }
    return { ok: true, status: 200, json: async () => ({ edited: JSON.parse(init.body).edited }) };
  };
  return { calls, backing };
}

const { readJournal, saveResumeRow, resetResumeJournalForTests } = await import('../src/lib/draft-journal.ts');

test('restricted localStorage still establishes a journal profile and saves a draft', async () => {
  const { calls } = installGlobals({ storageMode: 'throw' });
  resetResumeJournalForTests();
  const rows = await readJournal();
  assert.deepEqual(rows, []);
  const get = calls.find(c => (!c.init || !c.init.method) && String(c.url) === '/api/ui-resume');
  assert.ok(get, 'journal GET attempted');
  const id = get.init.headers['x-strata-window'];
  assert.match(id, PROFILE_RE, 'a stable profile ID is sent even without localStorage');

  saveResumeRow('strata.chat-draft.abcdefgh', 'unsent text', Date.now(), 0);
  await new Promise(r => setTimeout(r, 20));
  const put = calls.find(c => c.init?.method === 'PUT');
  assert.ok(put, 'draft PUT attempted');
  assert.equal(put.init.headers['x-strata-window'], id, 'same profile ID used for writes');
  assert.equal(JSON.parse(put.init.body).base, 0);
});

test('normal localStorage caches one profile ID across reads', async () => {
  const { calls, backing } = installGlobals({ storageMode: 'ok' });
  resetResumeJournalForTests();
  await readJournal();
  const cached = backing.get('strata.resume-profile');
  assert.match(cached, PROFILE_RE);
  await readJournal();
  const ids = calls.filter(c => String(c.url) === '/api/ui-resume' && (!c.init || !c.init.method))
    .map(c => c.init.headers['x-strata-window']);
  assert.deepEqual(ids, [cached, cached]);
});
