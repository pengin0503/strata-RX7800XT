// D1 (design 2026-12-30 Strata v0.2.45/0.2.46): align benchmark timings with the KFD
// streaming format (prefill_ms / decode_ms / tok_per_s / cached_tokens / df2_avg_accept)
// and keep total, reused and fresh prompt tokens separate. Offline only: injected
// fetchers return in-memory streams; no GPU, engine or network is used.
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  absorbEngineFrame,
  deriveEngineMetrics,
  runFourStageBenchmark,
  sanitizeBenchmarkForCard,
} from '../server/benchmark.mjs';
import { sanitizeBenchmarkForCard as sanitizeCardReport } from '../server/benchmark-card.mjs';

const encoder = new TextEncoder();

function sseResponse(events) {
  return new Response(new ReadableStream({
    start(controller) {
      for (const event of events) controller.enqueue(encoder.encode(event));
      controller.close();
    },
  }), { status: 200, headers: { 'content-type': 'text/event-stream' } });
}

function sseEvents(id, usage, timings, extra = []) {
  return [
    `data: ${JSON.stringify({ id, choices: [{ index: 0, delta: { content: 'tok ' } }] })}\n\n`,
    ...extra,
    `data: ${JSON.stringify({
      id,
      choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
      usage,
      timings,
    })}\n\n`,
    'data: [DONE]\n\n',
  ];
}

function jsonResponse(id, usage, timings, content = 'tok ') {
  return new Response(JSON.stringify({
    id,
    choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
    usage,
    timings,
  }), { status: 200, headers: { 'content-type': 'application/json' } });
}

const instance = {
  id: 'inst-kfd', model: 'muse-glimmer-1.5-30b', apiModelId: 'muse-glimmer-1.5-30b',
  label: 'Muse Glimmer', arch: 'muse-glimmer', port: 18500, context: 131072, engineVersion: '0.2.45',
};

test('deriveEngineMetrics computes fresh prefill speed from total minus reused over prefill_ms', () => {
  const m = deriveEngineMetrics('read', {
    cached_tokens: 6144,
    prefill_ms: 256,
    decode_ms: 1000,
    tok_per_s: 120.5,
    df2_avg_accept: 2.5,
  }, {
    prompt_tokens: 8192,
    completion_tokens: 121,
    prompt_tokens_details: { cached_tokens: 6144 },
  });
  assert.equal(m.promptN, 8192);
  assert.equal(m.cachedN, 6144);
  assert.equal(m.freshN, 2048);
  assert.equal(m.freshTps, 8000);
  assert.equal(m.freshSource, 'engine:prefill_ms');
  assert.equal(m.parkIncluded, true);
  assert.equal(m.decodeTps, 120.5);
  assert.equal(m.decodeSource, 'engine:tok_per_s');
  assert.equal(m.df2AvgAccept, 2.5);
});

test('deriveEngineMetrics separates total/reused/fresh tokens and rejects invalid or all-hit cache data', () => {
  const cold = deriveEngineMetrics('read', { cached_tokens: 0, prefill_ms: 100 }, {
    prompt_tokens: 4096, prompt_tokens_details: { cached_tokens: 0 },
  });
  assert.equal(cold.cachedN, 0);
  assert.equal(cold.freshN, 4096);
  assert.equal(cold.freshTps, 40960);

  const allHit = deriveEngineMetrics('read', { cached_tokens: 4096, prefill_ms: 100 }, {
    prompt_tokens: 4096, prompt_tokens_details: { cached_tokens: 4096 },
  });
  assert.equal(allHit.cachedN, 4096);
  assert.equal(allHit.freshN, 0);
  assert.equal(allHit.freshTps, null);

  for (const [timings, usage] of [
    [{ cached_tokens: 5000, prefill_ms: 100 }, { prompt_tokens: 4096 }],
    [{ cached_tokens: -1, prefill_ms: 100 }, { prompt_tokens: 4096 }],
    [{ prefill_ms: 100 }, { prompt_tokens: 4096 }],
    [{ cached_tokens: 10, prefill_ms: 100 }, { prompt_tokens: 4096, prompt_tokens_details: { cached_tokens: 11 } }],
  ]) {
    const m = deriveEngineMetrics('read', timings, usage);
    assert.equal(m.freshTps, null, JSON.stringify({ timings, usage }));
    assert.ok(m.freshN === null || m.freshN === 0, 'invalid cache counts do not yield a fresh count');
  }
  for (const prefillMs of [0, Number.NaN, Number.POSITIVE_INFINITY]) {
    const m = deriveEngineMetrics('read', { cached_tokens: 10, prefill_ms: prefillMs }, { prompt_tokens: 4096 });
    assert.equal(m.freshTps, null, `prefill_ms=${prefillMs}`);
    assert.equal(m.freshN, 4086, 'token counts remain separate even when speed cannot be computed');
  }
});

test('deriveEngineMetrics prefers a valid tok_per_s and falls back to predicted_per_second', () => {
  const preferred = deriveEngineMetrics('write', { tok_per_s: 90.5, predicted_per_second: 10 }, {});
  assert.equal(preferred.decodeTps, 90.5);
  assert.equal(preferred.decodeSource, 'engine:tok_per_s');

  const fallback = deriveEngineMetrics('write', { tok_per_s: 0, predicted_per_second: 44.4 }, {});
  assert.equal(fallback.decodeTps, 44.4);
  assert.equal(fallback.decodeSource, 'engine:predicted_per_second');

  const invalid = deriveEngineMetrics('write', { tok_per_s: Number.NaN, predicted_per_second: -1 }, {});
  assert.equal(invalid.decodeTps, null);
  assert.equal(invalid.decodeSource, null);
});

test('absorbEngineFrame combines timing and usage only from the same request id', () => {
  const state = { timings: null, usage: null, requestId: null };
  absorbEngineFrame({ id: 'req-a', choices: [{ index: 0, delta: { content: 'x' } }] }, state);
  absorbEngineFrame({ id: 'req-a', usage: { prompt_tokens: 100, completion_tokens: 5 } }, state);
  absorbEngineFrame({ id: 'req-b', usage: { prompt_tokens: 999 }, timings: { tok_per_s: 999 } }, state);
  absorbEngineFrame({ id: 'req-a', timings: { prefill_ms: 25, tok_per_s: 12.5 } }, state);
  assert.equal(state.requestId, 'req-a');
  assert.equal(state.usage.prompt_tokens, 100);
  assert.equal(state.usage.completion_tokens, 5);
  assert.equal(state.timings.tok_per_s, 12.5);
  assert.equal(state.timings.prefill_ms, 25);
});

function kfdStages({ prefillUsage, prefillTimings }) {
  return [
    {
      id: 'stage-conv', usage: { prompt_tokens: 40, completion_tokens: 200, prompt_tokens_details: { cached_tokens: 10 } },
      timings: { tok_per_s: 133.4, predicted_per_second: 1, decode_ms: 1500, prefill_ms: 20, cached_tokens: 10, df2_avg_accept: 2.5 },
    },
    {
      id: 'stage-struct', usage: { prompt_tokens: 50, completion_tokens: 100, prompt_tokens_details: { cached_tokens: 0 } },
      timings: { tok_per_s: 0, predicted_per_second: 22.2, prefill_ms: 15, cached_tokens: 0, df2_avg_accept: 0 },
    },
    {
      id: 'stage-prose', usage: { prompt_tokens: 60, completion_tokens: 120, prompt_tokens_details: { cached_tokens: 20 } },
      timings: { predicted_per_second: 33.3, prefill_ms: 10, cached_tokens: 20, df2_avg_accept: 0 },
    },
    {
      id: 'stage-prefill', usage: prefillUsage ?? { prompt_tokens: 8192, completion_tokens: 20, prompt_tokens_details: { cached_tokens: 6144 } },
      timings: prefillTimings ?? { cached_tokens: 6144, prefill_ms: 256, decode_ms: 100, tok_per_s: 20, df2_avg_accept: 1.5 },
    },
  ];
}

test('runFourStageBenchmark reads the KFD SSE format for every stage', async () => {
  const stages = kfdStages({});
  let index = 0;
  const result = await runFourStageBenchmark({
    instance,
    fetcher: async () => {
      const s = stages[index++];
      // Split badge frame and terminal frame are separate SSE events.
      return sseResponse(sseEvents(s.id, s.usage, s.timings));
    },
  });
  assert.equal(result.rows.conv.tps, 133.4);
  assert.equal(result.rows.conv.tpsSource, 'engine:tok_per_s');
  assert.equal(result.rows.conv.n, 200);
  assert.equal(result.rows.conv.promptN, 40);
  assert.equal(result.rows.conv.cachedN, 10);
  assert.equal(result.rows.conv.freshN, 30);
  assert.equal(result.rows.conv.decodeMs, 1500);
  assert.equal(result.rows.conv.df2AvgAccept, 2.5);
  assert.equal(result.rows.conv.parkIncluded, true);
  assert.equal(result.rows.conv.est, undefined);

  assert.equal(result.rows.struct.tps, 22.2);
  assert.equal(result.rows.struct.tpsSource, 'engine:predicted_per_second');
  assert.equal(result.rows.struct.cachedN, 0);
  assert.equal(result.rows.struct.freshN, 50);

  assert.equal(result.rows.prose.tps, 33.3);
  assert.equal(result.rows.prose.promptN, 60);
  assert.equal(result.rows.prose.cachedN, 20);
  assert.equal(result.rows.prose.freshN, 40);

  assert.equal(result.rows.prefill.tps, 8000);
  assert.equal(result.rows.prefill.n, 8192);
  assert.equal(result.rows.prefill.promptN, 8192);
  assert.equal(result.rows.prefill.cachedN, 6144);
  assert.equal(result.rows.prefill.freshN, 2048);
  assert.equal(result.rows.prefill.freshTps, 8000);
  assert.equal(result.rows.prefill.parkIncluded, true);
  assert.equal(result.rows.prefill.tpsSource, 'engine:prefill_ms');
  assert.equal(result.rows.prefill.est, undefined);
  assert.equal(result.rows.prefill.df2AvgAccept, 1.5);
});

test('runFourStageBenchmark reads the same timings from a non-streaming JSON body', async () => {
  const stages = kfdStages({});
  let index = 0;
  const result = await runFourStageBenchmark({
    instance,
    fetcher: async () => {
      const s = stages[index++];
      return jsonResponse(s.id, s.usage, s.timings);
    },
  });
  assert.equal(result.rows.conv.tps, 133.4);
  assert.equal(result.rows.struct.tps, 22.2);
  assert.equal(result.rows.prose.tps, 33.3);
  assert.equal(result.rows.prefill.tps, 8000);
  assert.equal(result.rows.prefill.parkIncluded, true);
  assert.equal(result.rows.prefill.tpsSource, 'engine:prefill_ms');
  assert.equal(result.rows.prefill.est, undefined);
});

test('all-hit prefill leaves fresh prefill speed blank instead of inventing one', async () => {
  const stages = kfdStages({
    prefillUsage: { prompt_tokens: 8192, completion_tokens: 20, prompt_tokens_details: { cached_tokens: 8192 } },
    prefillTimings: { cached_tokens: 8192, prefill_ms: 12, decode_ms: 100, tok_per_s: 20, df2_avg_accept: 1.5 },
  });
  let index = 0;
  const result = await runFourStageBenchmark({
    instance,
    fetcher: async () => {
      const s = stages[index++];
      return sseResponse(sseEvents(s.id, s.usage, s.timings));
    },
  });
  assert.equal(result.rows.prefill, undefined);
  assert.equal(result.rows.conv.tps, 133.4);
  assert.equal(JSON.stringify(result).includes('8192'), false, 'all-hit prefill row is not stored as an exact speed');
});

test('invalid KFD cache counts or zero time fall back to wall-clock estimates, never exact speeds', async () => {
  const stages = kfdStages({
    prefillUsage: { prompt_tokens: 4096, completion_tokens: 20, prompt_tokens_details: { cached_tokens: 5000 } },
    prefillTimings: { cached_tokens: 5000, prefill_ms: 100, decode_ms: 100, tok_per_s: 20 },
  });
  let index = 0;
  const result = await runFourStageBenchmark({
    instance,
    fetcher: async () => {
      const s = stages[index++];
      return sseResponse(sseEvents(s.id, s.usage, s.timings));
    },
  });
  assert.equal(result.rows.prefill.est, true);
  assert.equal(result.rows.prefill.tpsSource, 'wall-clock');
  assert.equal(result.rows.prefill.freshTps, undefined);
  assert.equal(result.rows.prefill.cachedN, undefined);
  assert.equal(result.rows.prefill.freshN, undefined);
});

test('a user cancellation discards buffered timings instead of returning a row', async () => {
  const ac = new AbortController();
  await assert.rejects(() => runFourStageBenchmark({
    instance,
    signal: ac.signal,
    fetcher: async (_url, opts) => new Response(new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify({ id: 'x', timings: { tok_per_s: 50 }, usage: { prompt_tokens: 10, completion_tokens: 5 } })}\n\n`));
        setTimeout(() => ac.abort(), 20);
        opts.signal.addEventListener('abort', () => { try { controller.error(new Error('aborted')); } catch { /* closed */ } }, { once: true });
      },
    }), { status: 200, headers: { 'content-type': 'text/event-stream' } }),
  }), err => err.cancelled === true || err.name === 'AbortError');
});

test('shared card sanitizer keeps engine/wall-clock provenance and fresh/cache fields', () => {
  const report = {
    at: 1767057600000, model: 'Muse Glimmer', quant: 'IQ3_S', build: '0.2.45',
    rows: {
      conv: {
        tps: 133.4, n: 200, promptN: 40, cachedN: 10, freshN: 30, df2AvgAccept: 2.5,
        decodeMs: 1500, draftN: 20, draftAccepted: 15, tpsSource: 'engine:tok_per_s',
      },
      prose: { tps: 63.6, n: 100, est: true, tpsSource: 'wall-clock' },
      prefill: {
        tps: 8000, n: 8192, promptN: 8192, cachedN: 6144, freshN: 2048, freshTps: 8000,
        parkIncluded: true, tpsSource: 'engine:prefill_ms',
      },
    },
  };
  for (const sanitize of [sanitizeBenchmarkForCard, sanitizeCardReport]) {
    const card = sanitize(report);
    assert.equal(card.rows.conv.tps, 133.4);
    assert.equal(card.rows.conv.tpsSource, 'engine:tok_per_s');
    assert.equal(card.rows.conv.promptN, 40);
    assert.equal(card.rows.conv.cachedN, 10);
    assert.equal(card.rows.conv.freshN, 30);
    assert.equal(card.rows.conv.df2AvgAccept, 2.5);
    assert.equal(card.rows.conv.decodeMs, 1500);
    assert.equal(card.rows.conv.draftN, 20);
    assert.equal(card.rows.conv.draftAccepted, 15);
    assert.equal(card.rows.conv.est, undefined);
    assert.equal(card.rows.prose.est, true);
    assert.equal(card.rows.prose.tpsSource, 'wall-clock');
    assert.equal(card.rows.prefill.tps, 8000);
    assert.equal(card.rows.prefill.freshTps, 8000);
    assert.equal(card.rows.prefill.parkIncluded, true);
    assert.equal(card.rows.prefill.tpsSource, 'engine:prefill_ms');
    assert.equal(card.rows.prefill.est, undefined);
  }
});

test('broken streams cannot publish engine timing rows even when a plausible trailer arrived', async () => {
  const good = sseEvents('valid', { prompt_tokens: 40, completion_tokens: 3 }, { tok_per_s: 15 });
  for (const invalid of [
    [good[0], 'data: {"timings":{"tok_per_s":999}}\n\n'], // unconfirmed EOF
    [good[0], 'data: {broken\n\n', ...good.slice(1)],
    [good[0], 'data: {"choices":[{"finish_reason":"cancelled"}],"timings":{"tok_per_s":999}}\n\ndata: [DONE]\n\n'],
  ]) {
    let i = 0;
    const result = await runFourStageBenchmark({ instance, fetcher: async () =>
      sseResponse(i++ === 0 ? invalid : good) });
    assert.equal(result.rows.conv, undefined, 'do not score a partial or failed stage');
    assert.equal(result.rows.struct.tps, 15, 'the following independent stage still runs');
  }
});

test('a finished stage does not wait for the full generation timeout on a kept-open socket', async () => {
  const good = sseEvents('valid', { prompt_tokens: 40, completion_tokens: 3 }, { tok_per_s: 15 });
  let i = 0, cancelled = false;
  const ac = new AbortController();
  // Guard only the broken implementation; a correct terminal deadline finishes first.
  const guard = setTimeout(() => ac.abort(), 2700);
  try {
    const result = await runFourStageBenchmark({ instance, signal: ac.signal, fetcher: async () =>
      i++ === 0 ? new Response(new ReadableStream({
        start(c) { for (const frame of good.slice(0, -1)) c.enqueue(encoder.encode(frame)); },
        cancel() { cancelled = true; },
      }), { headers: { 'content-type': 'text/event-stream' } }) : sseResponse(good) });
    assert.equal(result.rows.conv.tps, 15);
    assert.ok(cancelled);
  } finally { clearTimeout(guard); }
});

test('multi-line SSE events keep their usage and split token deltas', async () => {
  const payload = ['data: {"choices":\r\ndata: [{"delta":{"content":"語"}}]}\r\n\r\n',
    'data: {"timings":\ndata: {"tok_per_s":123},"choices":[{"finish_reason":"stop"}]}\n\n',
    'data: [DONE]\n\n'];
  const result = await runFourStageBenchmark({ instance, fetcher: async () => sseResponse(payload) });
  assert.equal(result.rows.conv.tps, 123);
});
