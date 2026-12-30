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
  return { complete: s.finish(), reasoning: reasoning.join(''), answer: answer.join('') };
}

test('only leading think tags split reasoning at every chunk boundary', () => {
  const answer = '\n```html\n<think>🎮</think>\n```';
  const input = '<think>İ日本語</THINK>' + answer;
  for (let i = 0; i <= input.length; i++) {
    const r = split([input.slice(0, i), input.slice(i)]);
    assert.equal(r.complete, true);
    assert.equal(r.reasoning, 'İ日本語');
    assert.equal(r.answer, answer);
  }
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
  for (const chunks of [['<think', 'ing about code</thinking>'], ['hello'], ['  '], ['<p>hi</p>', ' more'], ['日本語', ' — 世界']]) {
    const r = split(chunks);
    assert.equal(r.complete, true);
    assert.equal(r.reasoning, '');
    assert.equal(r.answer, chunks.join(''));
  }
});
