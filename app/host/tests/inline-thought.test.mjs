/**
 * Offline tests for the leading inline <think> splitter (X01/X02).
 * No sockets, no localhost bind, no GPU.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createInlineThought } from '../server/inline-thought.mjs';

function split(chunks) {
  const reasoning = [];
  const answer = [];
  const s = createInlineThought(t => reasoning.push(t), t => answer.push(t));
  for (const c of chunks) s.push(c);
  return { complete: s.finish(), reasoning: reasoning.join(''), answer: answer.join(''), reasoningParts: reasoning, answerParts: answer };
}

test('split inline think tags route reasoning before the answer', () => {
  const code = '\n```html\n<think>🎮</think>\n```';
  const r = split(['<thi', 'nk>plan</th', 'ink>' + code]);
  assert.equal(r.complete, true);
  assert.equal(r.reasoning, 'plan');
  assert.equal(r.answer, code, 'literal think tags inside code examples stay in the answer');
});

test('a leading tag that does not open thinking stays a literal answer', () => {
  const r = split(['<think', 'ing about code</thinking> and <think>🎮</think>']);
  assert.equal(r.complete, true);
  assert.equal(r.reasoning, '');
  assert.equal(r.answer, '<thinking about code</thinking> and <think>🎮</think>');
});

test('a short partial opening tag is held, not leaked as a delta', () => {
  const r = split(['<', 'th', 'ink>secret</think>ok']);
  assert.equal(r.complete, true);
  assert.equal(r.reasoning, 'secret');
  assert.equal(r.answer, 'ok');
  assert.deepEqual(r.answerParts, ['ok']);
});

test('an unclosed thinking tag is reported as incomplete and its received text is preserved', () => {
  const r = split(['<think>un', 'finished</thi']);
  assert.equal(r.complete, false);
  assert.equal(r.reasoning, 'unfinished</thi', 'the held partial close tag stays with the reasoning');
  assert.equal(r.answer, '');
});

test('a truncated partial opening tag at EOF is incomplete without leaking a delta', () => {
  const r = split(['<thi']);
  assert.equal(r.complete, false);
  assert.equal(r.reasoning, '');
  assert.equal(r.answer, '<thi');
});

test('ordinary answers with no think markup pass through verbatim', () => {
  for (const chunks of [['hello'], ['  '], ['<p>hi</p>', ' more'], ['日本語', ' — 世界']]) {
    const r = split(chunks);
    assert.equal(r.complete, true);
    assert.equal(r.reasoning, '');
    assert.equal(r.answer, chunks.join(''));
  }
});
