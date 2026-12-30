/**
 * Regression for X02 through the real proxyCompletion path, with a stubbed fetch:
 * an engine that emits finish_reason and leaves the SSE connection open must not
 * hang the turn forever. No localhost bind, no GPU, no real sockets.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

test('proxyCompletion finishes after the trail deadline when the engine never sends [DONE]', async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-trail-'));
  const prevHome = process.env.STRATA_HOME;
  const prevModels = process.env.STRATA_MODELS_DIR;
  const prevFetch = globalThis.fetch;
  process.env.STRATA_HOME = home;
  process.env.STRATA_MODELS_DIR = join(home, 'models');
  try {
    const { proxyCompletion } = await import('../server/inference.mjs');
    const body = `data: ${JSON.stringify({ choices: [{ delta: { content: '答え' }, finish_reason: 'stop' }] })}\n\n`;
    let controller = null;
    globalThis.fetch = async () => ({
      ok: true,
      body: {
        getReader() {
          return {
            read() {
              if (controller) return new Promise(() => {}); // connection stays open, never [DONE]
              controller = {};
              return Promise.resolve({ done: false, value: Buffer.from(body, 'utf8') });
            },
            cancel() { return Promise.resolve(); },
            releaseLock() {},
          };
        },
      },
    });
    const frames = [];
    const work = proxyCompletion({
      baseUrl: 'http://127.0.0.1:1/v1', message: 'x',
      onFrame: (f) => frames.push(f),
      signal: new AbortController().signal,
    });
    // Pristine hangs indefinitely here; the fix ends the trail after 1 s.
    const guard = new Promise((_, reject) => setTimeout(() => reject(new Error('proxyCompletion hung after finish_reason')), 2500));
    const result = await Promise.race([work, guard]);
    assert.equal(result.finishReason, 'stop');
    assert.equal(frames.filter(f => f.type === 'delta').map(f => f.text).join(''), '答え');
    assert.equal(frames.at(-1).type, 'done');
  } finally {
    globalThis.fetch = prevFetch;
    if (prevHome === undefined) delete process.env.STRATA_HOME; else process.env.STRATA_HOME = prevHome;
    if (prevModels === undefined) delete process.env.STRATA_MODELS_DIR; else process.env.STRATA_MODELS_DIR = prevModels;
    await rm(home, { recursive: true, force: true });
  }
});
