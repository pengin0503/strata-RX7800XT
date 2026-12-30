/** X15: an interrupted local copy of a still-generating reply is one chat, never a conflict copy. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, readdirSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { sameInterruptedSnapshot } from '../server/interrupted-snapshot.mjs';
import { createChatStore } from '../server/chat-store.mjs';

const base = (extra = {}) => ({
  id: 's_x', title: 'A long question', createdAt: '2026-12-29T10:00:00.000Z', updatedAt: '2026-12-29T10:00:01.000Z',
  workspace: '/work', tokensIn: 3, tokensOut: 1,
  messages: [
    { id: 'm1', role: 'user', content: '日本語の質問', at: '2026-12-29T10:00:00.000Z', photos: [{ path: '/p/1.png' }] },
    { id: 'm2', role: 'assistant', content: '途中の回答', at: '2026-12-29T10:00:01.000Z', tools: [{ name: 'read', state: 'done', result: 'file text' }] },
  ],
  ...extra,
});
const generating = () => base({
  messages: [
    base().messages[0],
    { ...base().messages[1], streaming: true, tokens: 1, tps: 42, drafts: [{ name: 'edit' }] },
  ],
});
const interrupted = () => base({
  updatedAt: '2026-12-29T10:00:09.000Z', ackedAt: '2026-12-29T10:00:09.100Z',
  messages: [
    { ...base().messages[0], at: '2026-12-29T10:00:00.500Z' },
    { ...base().messages[1], streaming: false, error: 'Response interrupted.', errorCode: 'interrupted', ttftMs: 120, tokens: 5, tps: 30 },
  ],
});

test('same request, generating on the host and interrupted in the page: equal', () => {
  assert.equal(sameInterruptedSnapshot(generating(), interrupted()), true);
  assert.equal(sameInterruptedSnapshot(interrupted(), generating()), true);
});

test('content, previous messages, tools, permissions and attachments must all match', () => {
  const cases = [
    s => ({ ...s, messages: [{ ...s.messages[0], content: '別の質問' }, s.messages[1]] }),
    s => ({ ...s, messages: [...s.messages, { id: 'm3', role: 'user', content: 'new turn' }] }),
    s => ({ ...s, messages: [s.messages[0], { ...s.messages[1], content: '別の回答' }] }),
    s => ({ ...s, messages: [s.messages[0], { ...s.messages[1], tools: [{ name: 'read', state: 'done', result: 'other text' }] }] }),
    s => ({ ...s, messages: [{ ...s.messages[0], photos: [] }, s.messages[1]] }),
    s => ({ ...s, preferences: { access: 'write' } }),
    s => ({ ...s, title: 'Renamed' }),
    s => ({ ...s, workspace: '/other' }),
    s => ({ ...s, pinned: true }),
  ];
  for (const change of cases) {
    assert.equal(sameInterruptedSnapshot(generating(), change(interrupted())), false, 'durable difference must stay a conflict');
  }
});

test('requires the same id, same last assistant message, and an actual generating/interrupted transition', () => {
  assert.equal(sameInterruptedSnapshot(generating(), { ...interrupted(), id: 's_other' }), false);
  assert.equal(sameInterruptedSnapshot(generating(), { ...interrupted(), messages: [interrupted().messages[0], { ...interrupted().messages[1], id: 'm9' }] }), false);
  assert.equal(sameInterruptedSnapshot(base(), interrupted()), false, 'no generating copy');
  assert.equal(sameInterruptedSnapshot(generating(), { ...interrupted(), messages: [interrupted().messages[0], { ...interrupted().messages[1], streaming: undefined, error: undefined, errorCode: undefined }] }), false);
  assert.equal(sameInterruptedSnapshot(null, interrupted()), false);
  assert.equal(sameInterruptedSnapshot(generating(), {}), false);
});

test('chat store: a stale interrupted save advances the revision without creating a conflict copy', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-x15-'));
  try {
    const store = createChatStore({ dir });
    const hostCopy = generating();
    const first = await store.save('s_x', JSON.stringify(hostCopy), { baseRev: null });
    assert.equal(first.conflict, false);

    // The page still holds rev 1 and marks the reply interrupted after a reload.
    const second = await store.save('s_x', JSON.stringify(interrupted()), { baseRev: first.rev });
    assert.equal(second.conflict, false);
    assert.equal(second.rev, 2);
    assert.equal(existsSync(join(dir, 'chats', 'conflicts')), false);
    const back = JSON.parse(await store.read('s_x'));
    assert.equal(back.session.messages[1].error, 'Response interrupted.');

    // A genuinely different stale save must still keep the displaced version.
    const changed = interrupted();
    changed.messages[1].content = 'a different answer';
    const third = await store.save('s_x', JSON.stringify(changed), { baseRev: first.rev });
    assert.equal(third.conflict, true);
    assert.equal(readdirSync(join(dir, 'chats', 'conflicts')).length, 1);
    const kept = JSON.parse(readFileSync(join(dir, 'chats', 'conflicts', 's_x.rev2.json'), 'utf8'));
    assert.equal(kept.session.messages[1].content, '途中の回答');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
