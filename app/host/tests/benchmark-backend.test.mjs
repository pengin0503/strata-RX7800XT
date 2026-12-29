// Offline checks of the ported upstream v0.2.45 4-stage benchmark runner, payloads,
// privacy scrubbing and share-card helper bridge (adapted from appreview8-benchmark-share
// Part 2; no GPU, engine, network or built strata-cards binary needed).
import test from 'node:test';
import assert from 'node:assert/strict';
import { chmodSync, existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  BENCHMARK_STAGES, DEFAULT_WRITE_BUDGET_MS, benchmarkFilename, cleanModelName, filler,
  normalizeBenchmarkReport, prefillText, resolveActiveHardware, runFourStageBenchmark,
  sanitizeBenchmarkForCard, stagePayload,
} from '../server/benchmark.mjs';
import { findCardsBinary, renderBenchmarkCard } from '../server/benchmark-cards.mjs';

function sseStream(events) {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const ev of events) {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(ev)}\n\n`));
      }
      controller.enqueue(encoder.encode('data: [DONE]\n\n'));
      controller.close();
    },
  });
}

test('filler matches bench.rs exactly (32,700 chars, pinned SHA-256)', () => {
  const text = filler();
  assert.equal(text.length, 32_700);
  assert.equal(createHash('sha256').update(text).digest('hex'),
    'ce2ee52182e24b6a7297421ba346f74c7f40194f36ac7e016ecbadac2811cef3');
});

test('stagePayload builds all four stages and turns thinking off per model family', () => {
  assert.deepEqual(BENCHMARK_STAGES.map(s => s.id), ['conv', 'struct', 'prose', 'prefill']);
  assert.equal(DEFAULT_WRITE_BUDGET_MS, 0);

  const qwen = stagePayload('struct', { apiModelId: 'qwen4', arch: 'qwen4_35b' });
  assert.equal(qwen.payload.max_tokens, 2048);
  assert.equal(qwen.payload.temperature, 0);
  assert.equal(qwen.payload.presence_penalty, 0);
  assert.equal(qwen.payload.stream, true);
  assert.equal(qwen.payload.enable_thinking, false);
  assert.equal(qwen.payload.reasoning_effort, 'none');
  assert.deepEqual(qwen.payload.chat_template_kwargs, { enable_thinking: false });
  const structPrompt = qwen.payload.messages[0].content;
  assert.match(structPrompt, /JSON array of 200 objects/);
  assert.match(structPrompt, /"status"/);
  assert.match(structPrompt, /"region"/);
  assert.match(structPrompt, /"enabled"/);
  assert.doesNotMatch(structPrompt, /id\*7|even|cycle alpha/i);

  const qwen4Real = stagePayload('struct', { model: 'qwen4-35b-a3b-compact', apiModelId: 'Qwen4-35B-A3B', arch: 'qwen4exp_q4_lite' });
  assert.equal(qwen4Real.payload.reasoning_effort, 'off');
  assert.equal(qwen4Real.payload.enable_thinking, false);

  const glimmer = stagePayload('conv', { apiModelId: 'muse-glimmer-1.5-30b', arch: 'muse-glimmer' });
  assert.equal(glimmer.payload.reasoning_effort, 'low');
  assert.equal(glimmer.payload.max_tokens, 1200);
  assert.equal(glimmer.payload.temperature, 0.6);

  const dsv41 = stagePayload('prose', { apiModelId: 'deepseek-v4.1-flash', arch: 'deepseek41' });
  assert.equal(dsv41.payload.reasoning_effort, 'none');
  assert.equal(dsv41.payload.max_tokens, 1200);

  const hy4 = stagePayload('prefill', { apiModelId: 'hy4.1-flash', arch: 'hy4-flash' }, { maxContext: 4096, now: () => 1700000001234 });
  assert.equal(hy4.payload.reasoning_effort, 'none');
  assert.equal(hy4.payload.max_tokens, 32);
  assert.equal(hy4.shortened, true);
  assert.ok(hy4.estimatedPromptTokens < 4096 && hy4.estimatedPromptTokens >= 512);
  assert.match(hy4.payload.messages[0].content, /^Document 1700000001234:\n/);

  const fullPrefill = prefillText(131072, () => 1700000009999);
  assert.equal(fullPrefill.shortened, false);
  assert.ok(fullPrefill.prompt.includes(filler()));
});

test('runFourStageBenchmark reads engine timings, estimates time-capped stages and cancels on abort', async () => {
  const instance = {
    id: 'inst-1', model: 'qwen4-35b-a3b-compact', apiModelId: 'Qwen4-35B-A3B', label: 'Qwen4 35B',
    arch: 'qwen4_35b', port: 18500, key: 'secret-token-should-never-appear', gpus: [0],
    context: 131072, engineVersion: '0.2.46',
  };
  const nativeHardware = {
    ram_gb: 96,
    gpus: [
      { index: 0, name: 'NVIDIA GeForce RTX 5090', vram_gb: 32, usable: true },
      { index: 1, name: 'NVIDIA GeForce RTX 4060', vram_gb: 8, usable: true },
    ],
  };
  const hostHardware = { cpu: { model: 'AMD Ryzen 9 9950X 16-Core Processor' }, memory: { totalGb: 96 } };

  let callIndex = 0;
  const speeds = [133.4, 344.9, 63.6, 2417];
  const progressEvents = [];
  const fast = await runFourStageBenchmark({
    instance, nativeHardware, hostHardware,
    onProgress: p => progressEvents.push(p),
    fetcher: async () => {
      const idx = callIndex++;
      const isPrefill = idx === 3;
      return new Response(sseStream([
        { choices: [{ index: 0, delta: { content: 'Hello ' } }] },
        { choices: [{ index: 0, delta: { content: 'world' }, finish_reason: 'stop' }] },
        {
          usage: { prompt_tokens: isPrefill ? 16210 : 40, completion_tokens: isPrefill ? 20 : 200 },
          timings: isPrefill
            ? { prompt_n: 16210, prompt_per_second: speeds[idx], predicted_n: 20, predicted_per_second: 110 }
            : { prompt_n: 40, prompt_per_second: 1800, predicted_n: 200, predicted_per_second: speeds[idx] },
        },
      ]), { status: 200, headers: { 'content-type': 'text/event-stream' } });
    },
  });
  assert.equal(fast.rows.conv.tps, 133.4);
  assert.equal(fast.rows.struct.tps, 344.9);
  assert.equal(fast.rows.prose.tps, 63.6);
  assert.equal(fast.rows.prefill.tps, 2417);
  assert.equal(fast.rows.prefill.n, 16210);
  assert.equal(fast.rows.conv.est, undefined);
  assert.equal(fast.gpu, 'NVIDIA GeForce RTX 5090');
  assert.equal(fast.memory, '32 GB');
  assert.equal(fast.ram, '96 GB');
  assert.equal(fast.build, 'v0.2.46');
  assert.ok(fast.seed > 0);
  assert.ok(progressEvents.length >= 4);
  assert.ok(!JSON.stringify(fast).includes('secret-token'));

  const t0 = Date.now();
  const slow = await runFourStageBenchmark({
    instance: { ...instance, context: 4096 }, nativeHardware, hostHardware, stageBudgetMs: 140,
    fetcher: async (_url, opts) => new Response(new ReadableStream({
      async start(controller) {
        const enc = new TextEncoder();
        for (let i = 0; i < 40; i++) {
          if (opts.signal?.aborted) break;
          controller.enqueue(enc.encode(`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: 'tok ' } }] })}\n\n`));
          await new Promise(r => setTimeout(r, 25));
        }
        if (!opts.signal?.aborted) {
          controller.enqueue(enc.encode('data: [DONE]\n\n'));
          try { controller.close(); } catch { /* aborted */ }
        }
      },
    }), { status: 200, headers: { 'content-type': 'text/event-stream' } }),
  });
  assert.ok(Date.now() - t0 < 5000, 'time-capped slow benchmark finishes rapidly');
  assert.equal(slow.rows.conv.est, true);
  assert.ok(slow.rows.conv.tps > 0);
  assert.equal(slow.rows.struct.est, true);
  assert.equal(slow.rows.prose.est, true);
  assert.ok(slow.rows.prefill.n > 0 && slow.rows.prefill.n < 4096);
  assert.equal(slow.rows.prefill.est, true);

  const ac = new AbortController();
  await assert.rejects(() => runFourStageBenchmark({
    instance, signal: ac.signal,
    fetcher: async (_url, opts) => {
      setTimeout(() => ac.abort(), 30);
      return new Response(new ReadableStream({ start() { opts.signal.addEventListener('abort', () => {}); } }),
        { status: 200, headers: { 'content-type': 'text/event-stream' } });
    },
  }), err => err.cancelled === true || err.name === 'AbortError');
});

test('normalize, privacy scrub, filename and active hardware resolution', () => {
  const legacyNorm = normalizeBenchmarkReport({
    summary: 'Measured benchmark complete.', at: '2026-12-20T00:00:00.000Z', model: 'OldModel', outputTps: 88.5, promptTps: 1200,
  });
  assert.equal(legacyNorm.legacy, true);
  assert.equal(legacyNorm.rows.conv.tps, 88.5);
  assert.equal(legacyNorm.rows.prefill.tps, 1200);

  const sample = {
    at: 1798456073159, seed: 12345,
    model: 'C:\\Users\\owner\\secret-folder\\Qwen4-35B-A3B-Compact.strata', quant: 'Compact',
    gpu: 'NVIDIA GeForce RTX 5090', memory: '32 GB', cpu: 'AMD Ryzen 9 9950X 16-Core Processor', ram: '96 GB',
    build: '0.2.46',
    rows: { conv: { tps: 133.4 }, struct: { tps: 344.9 }, prose: { tps: 63.6 }, prefill: { tps: 2417, n: 16210 } },
  };
  const scrubbed = sanitizeBenchmarkForCard(sample, { showGpu: false, showCpu: false, showRam: false });
  assert.equal(scrubbed.model, 'Qwen4-35B-A3B-Compact');
  assert.doesNotMatch(scrubbed.model, /Users|secret-folder|:\\|\.strata/);
  assert.equal(scrubbed.gpu, '');
  assert.equal(scrubbed.memory, '');
  assert.equal(scrubbed.cpu, '');
  assert.equal(scrubbed.ram, '');
  assert.equal(scrubbed.build, 'v0.2.46');
  assert.match(benchmarkFilename(scrubbed), /^Strata-Benchmark-Qwen4-35B-A3B-Compact-\d{4}-\d{2}-\d{2}\.png$/);
  assert.equal(cleanModelName('/home/alice/weights/my-model-00001-of-00005.gguf'), 'my-model');
  const hw = resolveActiveHardware({
    instance: { gpus: [0] },
    nativeHardware: { gpus: [{ index: 0, name: 'Radeon RX 7800 XT', vram_gb: 16, usable: true }, { index: 1, name: 'NVIDIA GeForce RTX 3060', vram_gb: 12, usable: true }] },
    backend: 'hip',
  });
  assert.equal(hw.gpu, 'Radeon RX 7800 XT');
  assert.equal(hw.memory, '16 GB');
});

test('share-card bridge sanitizes, validates styles/errors and runs an offline card helper', async () => {
  const sample = {
    at: 1798456073159, model: 'Qwen4 35B', quant: 'Compact', build: '0.2.46',
    rows: { conv: { tps: 133.4 }, struct: { tps: 344.9 }, prose: { tps: 63.6 }, prefill: { tps: 2417 } },
  };
  await assert.rejects(() => renderBenchmarkCard(sample, { style: 'dark' }), err => err.code === 'invalid_style');
  await assert.rejects(() => renderBenchmarkCard({ rows: { prefill: { tps: 9 } } }), err => err.code === 'no_results');
  await assert.rejects(() => renderBenchmarkCard(sample, { helper: '/definitely/missing/strata-cards' }), err => err.code === 'renderer_unavailable');
  assert.equal(findCardsBinary({ env: { STRATA_CARDS_BIN: '/tmp/strata-cards' }, exists: p => p === '/tmp/strata-cards' }), '/tmp/strata-cards');

  const dir = mkdtempSync(join(tmpdir(), 'strata-fake-cards-'));
  try {
    const helper = join(dir, 'strata-cards');
    writeFileSync(helper, `#!/usr/bin/env node
const fs = require('node:fs'), path = require('node:path');
const argv = process.argv.slice(2), args = argv[0] === 'render' ? argv.slice(1) : argv, o = {};
for (let i = 0; i < args.length; i += 2) o[args[i]] = args[i + 1];
const png = Buffer.alloc(24);
Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]).copy(png, 0);
png.writeUInt32BE(2400, 16); png.writeUInt32BE(1260, 20);
const out = path.join(o['--out'], o['--style'] + '.png');
fs.writeFileSync(out, png);
console.log(JSON.stringify({ files: [out] }));
`);
    chmodSync(helper, 0o755);
    const out = await renderBenchmarkCard(sample, { helper, style: 'rank', showGpu: false, showCpu: false, showRam: false });
    assert.equal(out.width, 2400);
    assert.equal(out.height, 1260);
    assert.equal(out.style, 'rank');
    assert.equal(out.buffer.readUInt32BE(16), 2400);
    assert.match(out.dataUrl, /^data:image\/png;base64,/);
    assert.match(out.filename, /^Strata-Benchmark-Qwen4-35B-.*\.png$/);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('effort-word covers hy4.1 two-level template and inkling fallback', async () => {
  const { effortWord } = await import('../server/effort-word.mjs');
  assert.equal(effortWord({ arch: 'hy4-flash', apiModelId: 'hy4.1-flash-GSQ-RCO-IQ2_S' }, 'low'), 'high'); // two-level template
  assert.equal(effortWord({ arch: 'hy4-flash', apiModelId: 'hy4.1-flash-Q4_K_M' }, 'max'), 'max');
  assert.equal(effortWord({ arch: 'inkling2_loop' }, 'xhigh'), 'max');
  assert.equal(effortWord({ arch: 'ling32' }, 'off'), 'none');
  assert.equal(effortWord({ arch: 'nemochonk' }, 'off'), 'none');
});
