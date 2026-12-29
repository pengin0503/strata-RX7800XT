// Per-turn prefill readings are released when the turn ends, and the status line has no dead playful-word rotation.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { extractNativePrefill, clearTurnPrefillMemory } from '../src/lib/live-prefill.ts';

const now = 1_800_000_000_000;
const native = {
  defaultId: 'local',
  instances: [{
    id: 'local', status: 'ready',
    metrics: {
      time: now / 1000,
      live: { state: 'generating', prompt_tokens: 4200, generated: 12, running: 1 },
    },
  }],
};
const noLive = { defaultId: 'local', instances: [] };
const session = {
  id: 's1',
  messages: [{ id: 'm1', role: 'assistant', at: new Date(now).toISOString(), streaming: true, tokens: 12 }],
};

test('turn prefill memory bridges a sample gap and clears cleanly at turn end', () => {
  clearTurnPrefillMemory();
  const live = extractNativePrefill(native, session, [session], now);
  assert.equal(live?.promptTokens, 4200);
  assert.equal(live?.contextUsed, 4212);
  // A metrics gap falls back to the remembered reading for the same turn.
  const cached = extractNativePrefill(noLive, session, [session], now + 2000);
  assert.equal(cached?.promptTokens, 4200);
  assert.equal(cached?.contextUsed, 4212);
  clearTurnPrefillMemory();
  assert.equal(extractNativePrefill(noLive, session, [session], now + 3000), null);
});

test('clearing one turn key leaves other turns intact', () => {
  clearTurnPrefillMemory();
  const other = {
    id: 's2',
    messages: [{ id: 'm2', role: 'assistant', at: new Date(now).toISOString(), streaming: true, tokens: 3 }],
  };
  assert.ok(extractNativePrefill(native, session, [session, other], now));
  assert.ok(extractNativePrefill(native, other, [session, other], now));
  clearTurnPrefillMemory('s1:m1');
  assert.equal(extractNativePrefill(noLive, session, [session, other], now + 1000), null);
  assert.equal(extractNativePrefill(noLive, other, [session, other], now + 1000)?.promptTokens, 4200);
  clearTurnPrefillMemory();
});

test('production wiring releases prefill memory and drops dead rotation code', () => {
  const host = readFileSync(new URL('../src/lib/store.ts', import.meta.url), 'utf8');
  assert.match(host, /import \{ clearTurnPrefillMemory \} from '\.\/live-prefill'/);
  const owned = host.slice(host.indexOf('if (owned) {', host.indexOf('turnFinished = true;')));
  assert.match(owned, /clearStatus\(sessionId\);\s*clearTurnPrefillMemory\(\);/);
  const line = readFileSync(new URL('../src/components/StatusLine.tsx', import.meta.url), 'utf8');
  assert.doesNotMatch(line, /isPlayful|setRotation|3500/);
  assert.match(line, /role="progressbar"/);
  assert.match(line, /aria-live="polite"/);
});
