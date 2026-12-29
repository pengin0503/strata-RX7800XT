// A thrown chat-stream error gets the same plain-language recovery as an SSE error frame.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chatFailure } from '../src/lib/plain-errors.ts';

const store = readFileSync(new URL('../src/lib/store.ts', import.meta.url), 'utf8');

test('store.ts reduces thrown stream errors through chatFailure and keeps raw detail for Details', () => {
  const catchBlock = store.slice(store.indexOf('} catch (err) {'));
  const generationCatch = catchBlock.slice(0, catchBlock.indexOf('turnFinished = true;'));
  assert.match(generationCatch, /const failure = chatFailure\(err instanceof Error \? err\.message : 'Engine error'\);/);
  assert.match(generationCatch, /error: failure\.message, \.\.\.\(detail \? \{ errorDetail: detail \} : \{\}\)/);
  assert.match(generationCatch, /pushToast\('error', 'Generation failed', failure\.message\)/);
  assert.doesNotMatch(generationCatch, /error: err instanceof Error \? err\.message/);
});

test('thrown HTTP 400 launcher OOM error becomes plain memory guidance, not JSON', () => {
  const f = chatFailure('HTTP 400: {"error":"strata-glimmer-kfd exited early (137)"}');
  assert.equal(f.kind, 'memory');
  assert.match(f.message, /ran low on memory/);
  assert.ok(f.next, 'a concrete next step');
  assert.match(f.detail, /exited early \(137\)/);
});

test('thrown engine and network failures offer a retry next step with technical detail', () => {
  const engine = chatFailure('strata_generate failed: verify timeout, the next request restarts it');
  assert.equal(engine.kind, 'engine-stopped-answering');
  assert.match(engine.message, /stopped while it was answering/);
  assert.match(engine.next, /Send your message again/);
  assert.equal(engine.detail, 'strata_generate failed: verify timeout, the next request restarts it');

  const network = chatFailure('network error: failed to fetch');
  assert.equal(network.kind, 'engine-error-answering');
  assert.match(network.message, /ran into a problem while answering/);
  assert.match(network.next, /Send your message again/);
  assert.doesNotMatch(network.message, /failed to fetch/);
});
