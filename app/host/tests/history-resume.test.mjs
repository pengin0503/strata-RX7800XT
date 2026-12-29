// Upstream v0.2.45 Web UI R4: SQLite UI resume journal — input restore and
// multi-tab conflict prevention (history-db.mjs + ui-resume.mjs).
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { openHistoryDb } from '../server/history-db.mjs';
import { openResumeJournal, createUiResumeRoute } from '../server/ui-resume.mjs';

const PROFILE_A = '11111111-2222-4333-8444-555555555555';
const PROFILE_B = 'w_bbbbbbbb1234';
const DRAFT = 'strata.chat-draft.c_abc123';

function fixture() {
  const dir = mkdtempSync(join(tmpdir(), 'strata-history-resume-'));
  const db = openHistoryDb(dir);
  return { dir, db, close: () => { db.close(); rmSync(dir, { recursive: true, force: true }); } };
}

test('SQLite history DB is private WAL with resume and FTS5 search tables', t => {
  const f = fixture(); t.after(f.close);
  assert.equal(f.db.path, join(f.dir, 'chats', 'history.sqlite'));
  assert.equal(f.db.db.prepare('PRAGMA journal_mode').get().journal_mode, 'wal');
  const tables = f.db.db.prepare("SELECT name FROM sqlite_master WHERE type='table'").all().map(r => r.name);
  for (const name of ['ui_resume', 'deleted', 'chat_index', 'chat_messages', 'chat_fts']) assert.ok(tables.includes(name));
});

test('drafts survive a restart and edits are versioned per window profile', t => {
  let f = fixture();
  const now = 1_800_000_000_000;
  try {
    let journal = openResumeJournal(f.db.db);
    assert.deepEqual(journal(PROFILE_A, undefined, now).rows, []);
    assert.deepEqual(journal(PROFILE_A, { key: DRAFT, value: 'first draft', edited: now, base: 0 }, now), { edited: now });
    // A second window has its own independent drafts.
    assert.deepEqual(journal(PROFILE_B, { key: DRAFT, value: 'other window', edited: now + 1, base: 0 }, now + 1), { edited: now + 1 });
    assert.equal(journal(PROFILE_A, undefined, now + 2).rows.length, 1);
    f.db.close();
    f.db = openHistoryDb(f.dir);
    journal = openResumeJournal(f.db.db);
    assert.deepEqual(journal(PROFILE_A, undefined, now + 3).rows.map(r => r.value), ['first draft']);
    assert.deepEqual(journal(PROFILE_B, undefined, now + 3).rows.map(r => r.value), ['other window']);
  } finally { f.close(); }
});

test('a delayed edit cannot overwrite a newer copy or revive a cleared draft', t => {
  const f = fixture(); t.after(f.close);
  const journal = openResumeJournal(f.db.db), now = 1_800_000_000_000;
  journal(PROFILE_A, { key: DRAFT, value: 'v1', edited: now, base: 0 }, now);
  journal(PROFILE_A, { key: DRAFT, value: 'v2', edited: now + 10, base: now }, now + 10);
  assert.throws(() => journal(PROFILE_A, { key: DRAFT, value: 'late', edited: now + 5, base: now }, now + 5),
    e => e.code === 'stale-draft' && e.status === 409);
  assert.throws(() => journal(PROFILE_A, { key: DRAFT, value: 'wrong base', edited: now + 11, base: now }, now + 11),
    e => e.code === 'stale-draft');
  // Lost acknowledgement: identical value and edited is accepted idempotently.
  assert.deepEqual(journal(PROFILE_A, { key: DRAFT, value: 'v2', edited: now + 10, base: now }, now + 10), { edited: now + 10 });
  // Clearing leaves an empty tombstone; a pre-send edit cannot resurrect it.
  journal(PROFILE_A, { key: DRAFT, value: '', edited: now + 20, base: now + 10 }, now + 20);
  assert.throws(() => journal(PROFILE_A, { key: DRAFT, value: 'resurrect', edited: now + 15, base: now + 10 }, now + 15),
    e => e.code === 'stale-draft');
  assert.deepEqual(journal(PROFILE_A, undefined, now + 21).rows.map(r => r.value), ['']);
});

test('deleting a chat clears its drafts and rejects further writes for it', t => {
  const f = fixture(); t.after(f.close);
  const journal = openResumeJournal(f.db.db), now = 1_800_000_000_000;
  journal(PROFILE_A, { key: DRAFT, value: 'unsent', edited: now, base: 0 }, now);
  journal(PROFILE_A, { key: 'strata.unsent-files.c_abc123', value: '2', edited: now + 1, base: 0 }, now + 1);
  journal(PROFILE_A, { key: 'location', value: 'c_abc123', edited: now + 2 }, now + 2);
  f.db.markDeleted('c_abc123');
  assert.deepEqual(journal(PROFILE_A, undefined, now + 3).rows, []);
  assert.throws(() => journal(PROFILE_A, { key: DRAFT, value: 'back', edited: now + 4, base: 0 }, now + 4),
    e => e.code === 'chat-deleted' && e.status === 409);
});

test('journal validates profile, key, value and timestamp bounds', t => {
  const f = fixture(); t.after(f.close);
  const journal = openResumeJournal(f.db.db), now = 1_800_000_000_000;
  assert.throws(() => journal('bad!', undefined, now), e => e.code === 'bad-profile');
  assert.throws(() => journal(PROFILE_A, { key: 'strata.chat-draft.bad/id', value: 'x', edited: now, base: 0 }, now), e => e.code === 'bad-draft');
  assert.throws(() => journal(PROFILE_A, { key: DRAFT, value: 'x'.repeat(65_537), edited: now, base: 0 }, now), e => e.code === 'bad-draft');
  assert.throws(() => journal(PROFILE_A, { key: DRAFT, value: 'x', edited: now - 8 * 86400_000, base: 0 }, now), e => e.code === 'bad-draft');
  assert.throws(() => journal(PROFILE_A, { key: DRAFT, value: 'x', edited: now + 120_000, base: 0 }, now), e => e.code === 'bad-draft');
  assert.throws(() => journal(PROFILE_A, { key: 'location', value: '../etc', edited: now }, now), e => e.code === 'bad-draft');
});

test('createUiResumeRoute handles edits and maps failures to ChatStoreError', t => {
  const f = fixture(); t.after(f.close);
  const now = 1_800_000_000_000;
  const route = createUiResumeRoute(f.db, { now: () => now });
  assert.deepEqual(route(PROFILE_A, undefined), { rows: [] });
  assert.deepEqual(route(PROFILE_A, { key: DRAFT, value: 'typed', edited: now, base: 0 }), { edited: now });
  assert.throws(() => route('x', undefined), e => e.code === 'bad-profile');
});
