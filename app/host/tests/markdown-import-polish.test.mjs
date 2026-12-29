// Upstream v0.2.45 Web UI R4 Markdown import/export + RC polish (lifecycle / remote turns).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build, transform } from 'esbuild';
import { markdownFilename, parseMarkdownConversation } from '../src/lib/markdown-import.ts';

const here = rel => fileURLToPath(new URL(`../${rel}`, import.meta.url));
const read = rel => readFileSync(here(rel), 'utf8').replace(/\r\n/g, '\n');

test('parseMarkdownConversation round-trips Strata Markdown exports', () => {
  const exported = '# Prefill tuning\n\n## user\n\nHow do I optimize prefill?\n\n## assistant\n\nUse a trigram index.\n\n```md\n## user\nnot a message\n```\n';
  const parsed = parseMarkdownConversation(exported);
  assert.equal(parsed.title, 'Prefill tuning');
  assert.equal(parsed.messages.length, 2);
  assert.equal(parsed.messages[0].role, 'user');
  assert.equal(parsed.messages[0].content, 'How do I optimize prefill?');
  assert.equal(parsed.messages[1].role, 'assistant');
  assert.match(parsed.messages[1].content, /## user\nnot a message/);

  const crlf = parseMarkdownConversation('\uFEFF# CRLF Chat\r\n\r\n## User:\r\nHello\r\n\r\n## Assistant\r\nHi\r\n');
  assert.equal(crlf.title, 'CRLF Chat');
  assert.deepEqual(crlf.messages.map(m => [m.role, m.content]), [['user', 'Hello'], ['assistant', 'Hi']]);
  assert.equal(parseMarkdownConversation('just prose, no messages'), null);
  assert.equal(parseMarkdownConversation(''), null);
  assert.equal(parseMarkdownConversation('x'.repeat(13 * 1024 * 1024)), null);
  assert.equal(markdownFilename('My / Chat: <1>'), 'My Chat 1.md');
  assert.equal(markdownFilename('..'), 'conversation.md');
});

test('lifecyclePolicy reports numeric active counts, never "A active"', async () => {
  const code = (await transform(read('src/lib/lifecycle.ts'), { loader: 'ts', format: 'esm' })).code;
  const { lifecyclePolicy } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
  const blocked = lifecyclePolicy({ connected: true, streaming: true, stats: { running: 0, waiting: 0 }, busy: {} });
  assert.equal(blocked.allowed, false);
  assert.equal(blocked.reason, '1 active · 0 queued. Finish or cancel requests first.');
  const two = lifecyclePolicy({ connected: true, streaming: false, stats: { running: 2, waiting: 1 }, busy: {} });
  assert.match(two.reason, /^2 active · 1 queued\./);
  assert.equal(lifecyclePolicy({ connected: true, streaming: false, stats: { running: 0, waiting: 0 }, busy: {} }).allowed, true);
});

test('remote/cloud turns do not block local model loads and Markdown import is wired into the GUI', () => {
  const store = read('src/lib/store.ts');
  assert.match(store, /localLiveChats/);
  assert.match(store, /s\.localLiveChats > 0 \|\| \(!!s\.streaming && !s\.remoteModel\)/);
  assert.match(store, /importMarkdownConversation\(text: string\)/);
  const commands = read('src/lib/commands.ts');
  assert.match(commands, /id: 'import-md'/);
  assert.match(commands, /importMarkdownConversation\(text\)/);
  assert.match(commands, /id: 'export'/);
});

test('markdown-import.ts bundles cleanly with esbuild', async () => {
  const out = await build({ entryPoints: [here('src/lib/markdown-import.ts')], bundle: true, write: false, format: 'esm', platform: 'neutral', logLevel: 'silent' });
  assert.match(out.outputFiles[0].text, /parseMarkdownConversation/);
});
