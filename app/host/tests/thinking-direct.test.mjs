import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

/* The direct chat path (no agent): the composer's Reasoning effort menu reaches the server as reasoning_effort ("Off" -> "none", which the
   server turns into enable_thinking=false), and the Thinking budget as reasoning_budget_tokens, never when thinking is off. */
const host = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
const turns = readFileSync(new URL('../server/index-turns.mjs', import.meta.url), 'utf8');
const composer = readFileSync(new URL('../src/components/ComposerControls.tsx', import.meta.url), 'utf8');
const store = readFileSync(new URL('../src/lib/store.ts', import.meta.url), 'utf8');

test('Off is sent as none and Max as high for Qwen (Max as max for Hy4-Flash); the budget only with thinking on', () => {
  assert.match(turns, /\(\{off:'none',max:'high'\}\[thinkKey\]/);
  assert.match(turns, /\(\{off:'none',(?:minimal:'high',)?low:'high',medium:'high',high:'high',max:'max'\}\[thinkKey\]/);
  assert.match(turns, /safeBudget>0&&thinkKey!=='off'\?\{reasoning_budget_tokens:safeBudget\}/);
});

test('the budget travels from the slider to the request', () => {
  assert.match(composer, /CHAT_BUDGET_STEPS/);
  assert.match(composer, /thinkingBudget: value/);
  assert.match(store, /const latestSess = state\.sessions\.find\(s => s.id === sessionId\);\s*const latestPrefs = latestSess\?\.preferences;/);
  assert.match(store, /thinkingBudget: latestPrefs\?\.thinkingBudget \?\? 0/);
  assert.match(host, /thinkingBudget:Number\.isInteger\(body\.thinkingBudget\)/);
});
