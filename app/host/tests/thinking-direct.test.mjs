import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

/* The direct chat path (no agent): the composer's Reasoning effort menu reaches the server as reasoning_effort ("Off" -> "none", which the
   server turns into enable_thinking=false), and the Thinking budget as reasoning_budget_tokens, never when thinking is off. */
const host = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
import { strataChatOptions } from '../server/inference.mjs';
const composer = readFileSync(new URL('../src/components/ComposerControls.tsx', import.meta.url), 'utf8');
const store = readFileSync(new URL('../src/lib/store.ts', import.meta.url), 'utf8');

test('Off is sent as none and Max as high for Qwen (Max as max for Hy4-Flash); the budget only with thinking on', () => {
  for (const [model, thinking, effort] of [
    ['qwen4-swift-iq3-xxs', 'Off', 'none'], ['qwen4-swift-iq3-xxs', 'Max', 'high'],
    ['hy4-flash', 'Low', 'high'], ['hy4-flash', 'Max', 'max'], ['inkling-2-mini', 'XHigh', 'max'],
  ]) {
    const options = strataChatOptions({ model, thinking, thinkingBudget: 0 });
    assert.equal(options.reasoning_effort, effort);
    assert.equal(options.reasoning_budget_tokens, thinking === 'Off' ? undefined : 0);
  }
  assert.equal(strataChatOptions({ arch: 'hy4flash', thinking: 'Max', thinkingBudget: 999999 }).reasoning_budget_tokens, 262144);
});

test('the budget travels from the composer menu to the request', () => {
  assert.match(composer, /THINKING_BUDGETS/);
  assert.match(composer, /thinkingBudget: value/);
  assert.match(store, /const latestSess = state\.sessions\.find\(s => s.id === sessionId\);\s*const latestPrefs = latestSess\?\.preferences;/);
  assert.match(store, /thinkingBudget: latestPrefs\?\.thinkingBudget \?\? 0/);
  assert.match(host, /thinkingBudget:Number\.isInteger\(body\.thinkingBudget\)/);
});
