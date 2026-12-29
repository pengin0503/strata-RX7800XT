// The page side of the context fixes (2026-10-22 hands-on test): what the error card offers, what the context meter reads while a turn runs,
// and that every sentence the host or the page says about the context is in the catalog in all nine languages.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

const here = rel => fileURLToPath(new URL(rel, import.meta.url));
const read = rel => readFileSync(here(rel), 'utf8').replace(/\r\n/g, '\n');
globalThis.window ??= globalThis; globalThis.localStorage ??= { getItem: () => null, setItem: () => {} };
globalThis.navigator ??= { language: 'en' };

async function load(file, stubs = {}) {
  const result = await build({
    entryPoints: [here(`../src/lib/${file}`)], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent', loader: { '.json': 'json' },
    plugins: [{ name: 'stubs', setup(b) { b.onResolve({ filter: /^\.\/(store)$/ }, () => ({ path: 'store', namespace: 'stub' })); b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({ contents: stubs.store, loader: 'js' })); } }],
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}

const calls = [];
globalThis.__calls = calls;
const recovery = await load('context-recovery.ts', {
  store: `export const sendOversized = (mode) => globalThis.__calls.push(['oversized', mode]);
          export const summarizeAndContinue = () => globalThis.__calls.push(['summarize']);
          export const startNewChat = () => globalThis.__calls.push(['new-chat']);`,
});
const { chatMetrics } = await load('chat-metrics.ts');

test('a conversation that no longer fits offers "Summarize and continue" and "Start a new chat", never "try again"', () => {
  const r = recovery.contextRecovery('CONTEXT_WINDOW_EXCEEDED');
  assert.equal(r.action, 'Summarize and continue');
  assert.equal(r.secondary.label, 'Start a new chat');
  assert.match(r.next, /Summarize it now and continue, or start a new chat\./);
  assert.doesNotMatch(r.next, /again/i);
  calls.length = 0;
  r.onRetry(); r.secondary.onClick();
  assert.deepEqual(calls, [['summarize'], ['new-chat']]);
});

test('chat-only mode cannot summarize, so an overflow offers only a new chat or switching mode', () => {
  const r = recovery.contextRecovery('CONTEXT_WINDOW_EXCEEDED', 'chat');
  assert.equal(r.action, 'Start a new chat');
  assert.equal(r.secondary, undefined, 'no summarize button in chat-only mode');
  assert.match(r.next, /Chat only mode does not summarize older messages/);
  calls.length = 0;
  r.onRetry();
  assert.deepEqual(calls, [['new-chat']]);
  const agent = recovery.contextRecovery('CONTEXT_WINDOW_EXCEEDED', 'manual');
  assert.equal(agent.action, 'Summarize and continue');
});

test('a message that is too large offers the two ways that fit: a file the assistant reads in parts, or a shortened preview', () => {
  const r = recovery.contextRecovery('CONTEXT_MESSAGE_TOO_LARGE');
  assert.equal(r.action, 'Attach as a file');
  assert.equal(r.secondary.label, 'Send a shortened preview');
  calls.length = 0;
  r.onRetry(); r.secondary.onClick();
  assert.deepEqual(calls, [['oversized', 'file'], ['oversized', 'preview']]);
});

test('any other error keeps the card as it was: one sentence, no buttons of ours', () => {
  for (const code of [undefined, 'UNKNOWN', 'AGENT_STOPPED']) {
    const r = recovery.contextRecovery(code);
    assert.equal(r.next, 'Try sending the message again.');
    assert.equal(r.onRetry, undefined);
    assert.equal(r.secondary, undefined);
  }
});

test('the chat shows the error card with Details and the recovery buttons, and the card can hold a second button', () => {
  const chat = read('../src/screens/Chat.tsx');
  assert.match(chat, /<ErrorNotice message=\{m\.error\} detail=\{m\.errorDetail\} \{\.\.\.contextRecovery\(m\.errorCode, chatMode\)\}\/>/);
  const ui = read('../src/components/ui.tsx');
  assert.match(ui, /secondary\?: \{ label: string; onClick: \(\) => void \}/);
  assert.match(ui, /<Btn size="sm" variant="ghost" onClick=\{secondary\.onClick\}>/);
});

test('the chat-only recovery sentence is in all ten locale catalogs with the fx92 key', () => {
  const en = JSON.parse(read('../src/locales/fix-en.json'));
  const id = Object.keys(en).find(k => en[k] === 'Chat only mode does not summarize older messages. Start a new chat or switch to an assistant mode.');
  assert.equal(id, 'fx92');
  for (const l of ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he']) {
    const catalog = JSON.parse(read(`../src/locales/fix-${l}.json`));
    assert.ok(typeof catalog.fx92 === 'string' && catalog.fx92.trim(), `fx92 must be translated in ${l}`);
    if (l !== 'en') assert.notEqual(catalog.fx92, en.fx92, `fx92 must be translated in ${l}`);
  }
});

test('the store keeps the code and the engine\'s text of an error, shows a sentence the host wrote in the person\'s language, and follows the context live', () => {
  const store = read('../src/lib/store.ts');
  assert.match(store, /typeof frame\.key === 'string' \? tr\(frame\.key,/);
  assert.match(store, /errorCode: frame\.code/);
  // the engine's own details come first; else the engine line chatFailure kept (7bcb5a69c)
  assert.match(store, /const detail = typeof frame\.details === 'string' && frame\.details \? frame\.details : failure && failure\.kind !== 'plain'/);
  assert.match(store, /\.\.\.\(detail \? \{ errorDetail: detail \} : \{\}\)/);
  assert.match(store, /type === 'context'/);
  const summarize = store.slice(store.indexOf('export async function summarizeAndContinue'), store.indexOf('export async function sendOversized'));
  assert.ok(summarize.indexOf("sendMessage('/compact')") > 0 && summarize.indexOf("sendMessage('Please answer my last message now.')") > summarize.indexOf("sendMessage('/compact')"), 'summarise first, then ask for the answer');
  assert.doesNotMatch(summarize, /failed.prompt|dropFailedExchange/, 'the refused question is not sent a second time (it is already in the conversation, and a large one twice would not fit)');
  const oversized = store.slice(store.indexOf('export async function sendOversized'), store.indexOf('export function startNewChat'));
  assert.match(oversized, /'\/api\/chat\/oversize'/);
  assert.ok(oversized.indexOf('dropFailedExchange') > oversized.indexOf("'/api/chat/oversize'"), 'the failed message stays until the shorter one is ready');
});

const reply = (extra) => ({ id: 'r', role: 'assistant', content: '', at: '2026-10-22T12:00:00Z', ...extra });
const session = messages => ({ id: 's', title: 't', createdAt: '', updatedAt: '', messages, tokensIn: 0, tokensOut: 0, statsAvailable: true });

test('the context meter follows the turn that is running: a tool step does not read as 1%', () => {
  // The 2026-10-22 chat: an earlier reply left the meter at 1% (about 600 tokens), then a turn with tools ran on a 65,536 window.
  const earlier = reply({ id: 'a', inputTokens: 590, tokens: 20, contextUsed: 610, contextMax: 65536 });
  const running = reply({ id: 'b', streaming: true, contextMax: 65536 });
  const before = chatMetrics(session([earlier, running]), null, 65536);
  assert.equal(Math.round(before.pct), 1, 'with nothing reported yet for the turn, the earlier reply is all there is');
  const stepped = reply({ id: 'b', streaming: true, contextMax: 65536, contextUsed: 43000 });
  const during = chatMetrics(session([earlier, stepped]), null, 65536);
  assert.equal(during.used, 43000);
  assert.equal(Math.round(during.pct), 66);
  const monitor = { phase: 'idle', context: { sessionId: 's', usedTokens: 600, maxTokens: 65536 } };
  assert.equal(chatMetrics(session([earlier, stepped]), monitor, 65536).used, 43000, 'the engine\'s figure for the request in flight does not override the turn\'s own');
  const done = reply({ id: 'b', inputTokens: 43000, tokens: 90, contextUsed: 43090, contextMax: 65536 });
  assert.equal(chatMetrics(session([earlier, done]), null, 65536).used, 43090, 'when the turn has ended its final figure stands');
});

test('the command menu offers /compact, and picking it summarises the chat at once (it used to say "No command matches")', () => {
  const chat = read('../src/screens/Chat.tsx');
  const menu = chat.slice(chat.indexOf('function useSlashCommands'), chat.indexOf('function SlashMenu'));
  assert.match(menu, /\{ id: 'compact', label: '\/compact', hint: '([^']+)', icon: 'layers', run: \(\) => \{ clear\(\); void sendMessage\('\/compact'\); \} \}/);
  const hint = /id: 'compact', label: '\/compact', hint: '([^']+)'/.exec(menu)[1];
  for (const l of ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he']) {
    const t = JSON.parse(read(`../src/locales/fix-${l}.json`)).fx86;
    assert.ok(typeof t === 'string' && t.trim(), `fx86 in ${l}`);
    if (l === 'en') assert.equal(t, hint); else assert.notEqual(t, hint, `fx86 is translated in ${l}`);
  }
});

test('a command that runs at once clears only the "/..." typed to find it, never a message being written (PR #5092 review)', () => {
  const chat = read('../src/screens/Chat.tsx');
  const pattern = /const SLASH_ONLY_RE = \/(.*)\/;/.exec(chat);
  assert.ok(pattern);
  const onlySlash = new RegExp(pattern[1]);
  assert.ok(onlySlash.test('/') && onlySlash.test('/help'));
  for (const draft of ['text', '/help me', '/a\n/b', ' /']) assert.ok(!onlySlash.test(draft));
  assert.match(chat, /const clearSlashDraft = useCallback\(\(\) => \{ if \(SLASH_ONLY_RE.test\(draftRef.current\)\) clearDraft\(\);/);
  assert.match(chat, /useSlashCommands\(clearSlashDraft, setDraft\)/);
});
