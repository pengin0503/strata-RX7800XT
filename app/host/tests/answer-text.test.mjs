// QA report F01: reasoning wrappers and stray tag fragments never show in an answer or its Markdown export.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
async function loadTs(path) {
  const result = await build({
    entryPoints: [fileURLToPath(new URL(path, import.meta.url))], bundle: true,
    write: false, platform: 'node', format: 'esm',
  });
  const code = result.outputFiles[0].text;
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
}
const { tidyAnswer } = await loadTs('../src/lib/answer-text.ts');
const { appendText } = await loadTs('../src/lib/deliverables.ts');

test('a literal <analysis> or <think> wrapper is removed, the words stay', () => {
  assert.equal(tidyAnswer('<analysis>The answer is 4.'), 'The answer is 4.');
  assert.equal(tidyAnswer('Sure.\n<think>\nplan\n</think>\nIt is 4.'), 'Sure.\n\nplan\n\nIt is 4.');
  assert.equal(tidyAnswer('x </ANALYSIS> y <Thinking style="a"> z'), 'x  y  z');
});

test('a tag that lost its "<" at the very start is not shown as a prefix', () => {
  assert.equal(tidyAnswer('p> CEDAR-742'), 'CEDAR-742');
  assert.equal(tidyAnswer('  /p> done'), 'done');
  assert.equal(tidyAnswer('analysis> 4'), '4');
});

test('ordinary text, code and comparisons are untouched', () => {
  for (const text of ['CEDAR-742', 'if a > b then c', 'x -> y', '```html\n<p>hi</p>\n```', 'The p> in the middle', '<div>kept</div>', 'a <b and c> d', 'Result: 5 > 3', '']) assert.equal(tidyAnswer(text), text);
});

test('streaming: a tag that arrives in pieces is removed once it is complete', () => {
  let content = '';
  for (const piece of ['<', 'ana', 'lysis', '>', 'The code is ', 'p', '> no']) content = tidyAnswer(content + piece);
  assert.equal(content, 'The code is p> no');
  let lead = '';
  for (const piece of ['p', '>', ' CEDAR', '-742']) lead = tidyAnswer(lead + piece);
  assert.equal(lead, 'CEDAR-742');
});

test('literal reasoning tags inside fenced and inline code stay, including an unfinished fence', () => {
  // Upstream v0.2.45: the wrapper cleanup must not rewrite code examples (X02 keeps literal code intact).
  const fence = 'Use <think>plan</think> in your template:\n```html\n<think>🎮</think>\n```\nDone.';
  assert.equal(tidyAnswer(fence), 'Use plan in your template:\n```html\n<think>🎮</think>\n```\nDone.');
  const tilde = '~~~markdown\n<analysis>kept</analysis>\n~~~';
  assert.equal(tidyAnswer(tilde), tilde);
  const inline = 'Write `<think>reasoning</think>` literally, then <think>hidden</think>answer';
  assert.equal(tidyAnswer(inline), 'Write `<think>reasoning</think>` literally, then hiddenanswer');
  // Streaming: an unclosed code fence still protects its example.
  let partial = '<think>hidden</think>Example:\n```html\n<think>still';
  assert.equal(tidyAnswer(partial), 'hiddenExample:\n```html\n<think>still');
  partial += ' streaming</think>\n```';
  assert.equal(tidyAnswer(partial), 'hiddenExample:\n```html\n<think>still streaming</think>\n```');
});

test('the store applies it to the answer, the ordered pieces and the Markdown export', async () => {
  const store = await readFile(new URL('../src/lib/store.ts', import.meta.url), 'utf8');
  assert.match(store, /tidyAnswer\(m\.content\s*\+\s*text\)/);   // applyDelta, which the queued pieces go through
  assert.match(store, /m\.role === 'assistant' \? tidyAnswer\(m\.content\) : m\.content\)/);
  const split = appendText(undefined, '<ana');
  assert.deepEqual(appendText(split, 'lysis>回答'), [{ kind: 'text', text: '回答' }]);
  assert.deepEqual(appendText(undefined, '<think>done'), [{ kind: 'text', text: 'done' }]);
});
