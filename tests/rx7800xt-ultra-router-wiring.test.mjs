import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { Readable } from 'node:stream';

import { createRamGuard, VRAM_CAP_GIB } from '../app/host/server/rx7800xt/ram-guard.mjs';
import { createRx7800xtRouter, handleRx7800xtRoute } from '../app/host/server/rx7800xt/router.mjs';

function mockRes() {
  return {
    status: 0,
    headers: {},
    body: '',
    writeHead(s, h) {
      this.status = s;
      this.headers = h;
    },
    end(b) {
      this.body = b;
    },
    json() {
      return JSON.parse(this.body);
    },
  };
}

function makeReq(method, url, { remoteAddress = '127.0.0.1', body } = {}) {
  const req = { method, url, socket: { remoteAddress } };
  if (body !== undefined) req.body = body;
  return req;
}

function makeStreamReq(method, url, rawBody, { remoteAddress = '127.0.0.1' } = {}) {
  const req = Readable.from([Buffer.from(rawBody, 'utf8')]);
  req.method = method;
  req.url = url;
  req.socket = { remoteAddress };
  return req;
}

describe('rx7800xt ultra router wiring: loopback-only 403 enforcement', () => {
  it('blocks non-loopback requests with 403 on all 5 new ultra/prefix-cache/governor routes', async () => {
    const router = createRx7800xtRouter({
      ramGuard: createRamGuard({ sampleRamFn: () => 18.0 }),
    });

    const routes = [
      ['GET', '/api/rx7800xt/ultra/telemetry'],
      ['POST', '/api/rx7800xt/prefix-cache/plan'],
      ['GET', '/api/rx7800xt/prefix-cache/stats'],
      ['GET', '/api/rx7800xt/governor/status'],
      ['POST', '/api/rx7800xt/governor/evaluate'],
    ];

    for (const [method, path] of routes) {
      const res = mockRes();
      await router(makeReq(method, path, { remoteAddress: '192.168.1.42', body: {} }), res);
      assert.equal(res.status, 403, `expected 403 for ${method} ${path}`);
      assert.equal(res.json().error, 'loopback_only');
    }

    // IPv6 loopback ::1 is allowed
    const resV6 = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/governor/status', { remoteAddress: '::1' }), resV6);
    assert.equal(resV6.status, 200);
    assert.equal(resV6.json().ok, true);
  });
});

describe('rx7800xt ultra router wiring: prefix-cache/plan & prefix-cache/stats', () => {
  it('canonicalizes prompts, defers volatile metadata, hits LCP on subsequent turn, and reports stats', async () => {
    const router = createRx7800xtRouter({
      ramGuard: createRamGuard({ sampleRamFn: () => 18.0 }),
    });

    const turn1Res = mockRes();
    await router(
      makeReq('POST', '/api/rx7800xt/prefix-cache/plan', {
        body: {
          sessionId: 'sess-r32',
          systemPrompt: 'You are Strata Assistant.\nCurrent Time: 2026-12-09T00:00:00Z\nFollow 0-SSD rules.',
          tools: [
            { name: 'zeta_tool', parameters: { type: 'object', required: ['b', 'a'], properties: { b: { type: 'string' }, a: { type: 'number' } } } },
            { name: 'alpha_tool', parameters: { type: 'object', properties: { x: { type: 'boolean' } } } },
          ],
          messages: [
            { role: 'user', content: 'Analyze RX 7800 XT VRAM cap.\n<environment_details>cwd=K:\\Strata</environment_details>' },
          ],
          preserve_thinking: false,
          reasoning_effort: 'high',
        },
      }),
      turn1Res,
    );

    assert.equal(turn1Res.status, 200);
    const t1 = turn1Res.json();
    assert.equal(t1.ok, true);
    assert.equal(t1.vramMiB, 0);
    assert.equal(t1.sessionId, 'sess-r32');
    assert.equal(t1.volatileDeferredCount, 2);
    assert.ok(t1.trailingVolatileSuffix.includes('<deferred_volatile_suffix>'));
    assert.equal(t1.guard.preserveThinking, true);
    assert.equal(t1.guard.lockedReasoningEffort, 'high');
    assert.equal(t1.requestPayload.preserve_thinking, true);
    assert.equal(t1.missReason, 'cold_start');
    assert.ok(t1.tokenCount > 0);

    // Turn 2: reordered tools + different volatile timestamp + attempted reasoning_effort mutation -> exact prefix hit!
    const turn2Res = mockRes();
    await router(
      makeReq('POST', '/api/rx7800xt/prefix-cache/plan', {
        body: {
          sessionId: 'sess-r32',
          systemPrompt: 'You are Strata Assistant.\nCurrent Time: 2026-12-09T01:30:00Z\nFollow 0-SSD rules.',
          tools: [
            { name: 'alpha_tool', parameters: { type: 'object', properties: { x: { type: 'boolean' } } } },
            { name: 'zeta_tool', parameters: { properties: { a: { type: 'number' }, b: { type: 'string' } }, required: ['a', 'b'], type: 'object' } },
          ],
          messages: [
            { role: 'user', content: 'Analyze RX 7800 XT VRAM cap.\n<environment_details>cwd=K:\\Strata\\tmp</environment_details>' },
          ],
          reasoning_effort: 'low',
        },
      }),
      turn2Res,
    );

    assert.equal(turn2Res.status, 200);
    const t2 = turn2Res.json();
    assert.equal(t2.ok, true);
    assert.equal(t2.prefixHash, t1.prefixHash);
    assert.equal(t2.lcp.isExact, true);
    assert.equal(t2.lcp.hitRate, 1);
    assert.equal(t2.cacheBusted, false);
    assert.equal(t2.guard.blocked, true);
    assert.equal(t2.guard.lockedReasoningEffort, 'high');

    // Stats endpoint reflects both requests and snapshot filter metadata
    const statsRes = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/prefix-cache/stats'), statsRes);
    assert.equal(statsRes.status, 200);
    const stats = statsRes.json();
    assert.equal(stats.ok, true);
    assert.equal(stats.vramMiB, 0);
    assert.equal(stats.requestsProcessed, 2);
    assert.equal(stats.cacheBustCount, 0);
    assert.ok(stats.totalPromptTokens > 0);
    assert.ok(stats.totalMatchedTokens > 0);
    assert.equal(stats.guard.blockedReasoningEffortChanges, 1);
    assert.equal(typeof stats.snap.indexEntries, 'number');
    assert.equal(typeof stats.tree.totalCachedTokens, 'number');
  });
});

describe('rx7800xt ultra router wiring: governor/status & governor/evaluate', () => {
  it('reports RAM headroom, escalates under heavy foreground pressure, and recovers step-by-step', async () => {
    const router = createRx7800xtRouter({
      ramGuard: createRamGuard({ sampleRamFn: () => 20.0 }),
    });

    // Initial status (default profile -> 6.50 GiB reserve, 12.00 GiB free -> +5.50 GiB headroom)
    const st1 = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/governor/status'), st1);
    assert.equal(st1.status, 200);
    const s1 = st1.json();
    assert.equal(s1.ok, true);
    assert.equal(s1.state, 'normal');
    assert.equal(s1.ramUsedGiB, 20.0);
    assert.equal(s1.freeRamGiB, 12.0);
    assert.equal(s1.reservedFreeRamGiB, 6.5);
    assert.equal(s1.headroomGiB, 5.5);
    assert.equal(s1.vramCapGiB, VRAM_CAP_GIB);

    // Heavy-dev profile query param -> 8.50 GiB reserve
    const stHeavy = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/governor/status?profile=heavy_dev'), stHeavy);
    assert.equal(stHeavy.status, 200);
    assert.equal(stHeavy.json().reserveMode, 'heavy_dev');
    assert.equal(stHeavy.json().reservedFreeRamGiB, 8.5);
    assert.equal(stHeavy.json().headroomGiB, 3.5);

    // Evaluate under severe Gradle build + RAM deficit -> escalates to critical and triggers degradation ladder
    const ev1 = mockRes();
    await router(
      makeReq('POST', '/api/rx7800xt/governor/evaluate', {
        body: {
          nowMs: 1000,
          freeRamGiB: 6.0,
          vramUsedGiB: 14.2,
          foregroundTasks: [
            { id: 'gradle-1', name: 'gradlew build', ramGiB: 4.5, cpuLoadPct: 85 },
          ],
          voiceOcrWorkers: [
            { id: 'voice-1', kind: 'voice', idle: true, ramGiB: 0.8, vramGiB: 0 },
          ],
          conversationSlots: [
            { id: 'slot-old', active: false, ramGiB: 1.2, vramGiB: 0.4, lastUsedAt: 100 },
          ],
          ctxTokens: 512000,
          kvFormat: 'k8v4',
        },
      }),
      ev1,
    );

    assert.equal(ev1.status, 200);
    const e1 = ev1.json();
    assert.equal(e1.ok, true);
    assert.equal(e1.state, 'critical');
    assert.equal(e1.reserveMode, 'heavy_dev');
    assert.equal(e1.inferenceProcessPreserved, true);
    const actionNames = e1.actions.map(a => a.action);
    assert.ok(actionNames.includes('release_idle_voice_ocr'));
    assert.ok(actionNames.includes('evict_inactive_slot_to_strata_snap'));
    assert.ok(actionNames.includes('propose_kv_format_switch'));
    assert.ok(actionNames.includes('throttle_cpu_workers'));
    assert.equal(e1.cpuWorkers, 4);

    // Status reflects escalated state
    const st2 = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/governor/status'), st2);
    assert.equal(st2.status, 200);
    assert.equal(st2.json().state, 'critical');
    assert.equal(st2.json().cpuWorkers, 4);

    // Recovery after foreground build finishes and recoveryHoldMs (5000ms) elapses
    const evRecPending = mockRes();
    await router(
      makeReq('POST', '/api/rx7800xt/governor/evaluate', {
        body: { nowMs: 2000, freeRamGiB: 14.0, vramUsedGiB: 12.0, foregroundTasks: [] },
      }),
      evRecPending,
    );
    assert.equal(evRecPending.status, 200);
    assert.equal(evRecPending.json().transitionReason, 'recovery_hold_pending');

    const evRecStep = mockRes();
    await router(
      makeReq('POST', '/api/rx7800xt/governor/evaluate', {
        body: { nowMs: 8000, freeRamGiB: 14.0, vramUsedGiB: 12.0, foregroundTasks: [] },
      }),
      evRecStep,
    );
    assert.equal(evRecStep.status, 200);
    assert.equal(evRecStep.json().state, 'degraded');

    // Invalid nowMs returns 400
    const evBadNow = mockRes();
    await router(
      makeReq('POST', '/api/rx7800xt/governor/evaluate', {
        body: { nowMs: 'not-a-finite-number' },
      }),
      evBadNow,
    );
    assert.equal(evBadNow.status, 400);
    assert.equal(evBadNow.json().error, 'invalid_governor_input');
  });
});

describe('rx7800xt ultra router wiring: GET /api/rx7800xt/ultra/telemetry', () => {
  it('merges ramGuard, governor state, prefix-cache stats, providers, and query inputs into unified 5-KPI payload', async () => {
    const router = createRx7800xtRouter({
      ramGuard: createRamGuard({ sampleRamFn: () => 22.0 }),
      adlxDxgiProvider: async () => ({ vram_global_used_mib: 13800, dxgi_budget_mib: 14848 }),
      healthProvider: async () => ({ zeroSsdOk: true }),
      ultraTelemetryProvider: async () => ({
        configuredCtxTokens: 512000,
        activeCtxTokens: 256000,
        baselineThinkingTokens: 4000,
        actualThinkingTokens: 1600,
        earlyExitCount: 3,
        qualityAlerts: 0,
        residentExperts: 112,
        totalExperts: 128,
      }),
    });

    // Populate prefix-cache stats first
    const p1 = mockRes();
    await router(
      makeReq('POST', '/api/rx7800xt/prefix-cache/plan', {
        body: {
          sessionId: 'ultra-s1',
          prefixTokens: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        },
      }),
      p1,
    );
    assert.equal(p1.status, 200);

    const p2 = mockRes();
    await router(
      makeReq('POST', '/api/rx7800xt/prefix-cache/plan', {
        body: {
          sessionId: 'ultra-s1',
          prefixTokens: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        },
      }),
      p2,
    );
    assert.equal(p2.status, 200);

    // Call /ultra/telemetry with merged sources
    const res1 = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/ultra/telemetry'), res1);
    assert.equal(res1.status, 200);
    const u1 = res1.json();
    assert.equal(u1.ok, true);
    assert.equal(u1.schemaVersion, 'rx7800xt.ultra-telemetry.v1');
    assert.equal(u1.kpis.context.level, 'GREEN');
    assert.equal(u1.kpis.context.effectiveCtxTokens, 512000);
    assert.equal(u1.kpis.thinkingReduction.level, 'GREEN');
    assert.equal(u1.kpis.thinkingReduction.reductionPct, 60);
    assert.equal(u1.kpis.vramPacking.level, 'GREEN');
    assert.equal(u1.kpis.vramPacking.vramUsedMib, 13800);
    assert.equal(u1.kpis.hostRamHeadroom.level, 'GREEN');
    assert.equal(u1.kpis.hostRamHeadroom.freeRamGib, 10);
    // Prefix cache metrics were merged (2 requests * 10 tokens = 20 total, 10 matched)
    assert.equal(u1.kpis.cacheHit.totalPromptTokens, 20);
    assert.equal(u1.kpis.cacheHit.lcpMatchedTokens, 10);
    assert.equal(u1.sources.ramGuard.usedGiB, 22);
    assert.equal(u1.sources.governor.state, 'normal');
    assert.equal(u1.sources.prefixCache.requestsProcessed, 2);
    assert.equal(u1.sources.telemetrySource, 'adlx+dxgi');

    // Query overrides can evaluate all-GREEN 99.999%+ cache hit and trigger RED alerts on violation
    const resGreen = mockRes();
    await router(
      makeReq('GET', '/api/rx7800xt/ultra/telemetry?totalPromptTokens=100000&lcpMatchedTokens=100000'),
      resGreen,
    );
    assert.equal(resGreen.status, 200);
    assert.equal(resGreen.json().overall.allGreen, true);
    assert.equal(resGreen.json().overall.level, 'GREEN');
    assert.equal(resGreen.json().drawer.achieved_kpis, '5/5');

    const resRed = mockRes();
    await router(
      makeReq('GET', '/api/rx7800xt/ultra/telemetry?zeroSsdMaintained=false&vramUsedMib=15200&freeRamGib=4.2'),
      resRed,
    );
    assert.equal(resRed.status, 200);
    const uRed = resRed.json();
    assert.equal(uRed.overall.level, 'RED');
    assert.equal(uRed.kpis.context.level, 'RED');
    assert.equal(uRed.kpis.vramPacking.capExceeded, true);
    assert.equal(uRed.kpis.hostRamHeadroom.level, 'RED');
    assert.ok(uRed.alerts.length >= 3);
  });
});

describe('rx7800xt ultra router wiring: invalid JSON 400 & oversized 413 handling', () => {
  it('returns 400 invalid_json and 413 payload_too_large on new POST routes', async () => {
    const router = createRx7800xtRouter({
      ramGuard: createRamGuard({ sampleRamFn: () => 18.0 }),
    });

    for (const path of ['/api/rx7800xt/prefix-cache/plan', '/api/rx7800xt/governor/evaluate']) {
      const badJson = mockRes();
      await router(makeStreamReq('POST', path, '{"broken": '), badJson);
      assert.equal(badJson.status, 400, `malformed JSON on ${path}`);
      assert.equal(badJson.json().error, 'invalid_json');

      const badArray = mockRes();
      await router(makeStreamReq('POST', path, '[1, 2]'), badArray);
      assert.equal(badArray.status, 400, `array JSON on ${path}`);
      assert.equal(badArray.json().error, 'invalid_json');

      const badNull = mockRes();
      await router(makeReq('POST', path, { body: null }), badNull);
      assert.equal(badNull.status, 400, `null body on ${path}`);
      assert.equal(badNull.json().error, 'invalid_json');

      const oversized = mockRes();
      await router(makeStreamReq('POST', path, 'x'.repeat(1024 * 1024 + 32)), oversized);
      assert.equal(oversized.status, 413, `oversized body on ${path}`);
      assert.equal(oversized.json().error, 'payload_too_large');
    }
  });
});

describe('rx7800xt ultra router wiring: DI loader error handling & lazy loading', () => {
  it('returns 503 module_unavailable when DI loaders fail, retries after failure, and keeps ultra/telemetry resilient', async () => {
    let prefixCalls = 0;
    let governorCalls = 0;
    let ultraCalls = 0;

    const routerFailing = createRx7800xtRouter({
      ramGuard: createRamGuard({ sampleRamFn: () => 18.0 }),
      radixPrefixCacheLoader: async () => {
        prefixCalls += 1;
        throw new Error('radix_load_boom');
      },
      multitaskGovernorLoader: async () => {
        governorCalls += 1;
        throw new Error('governor_load_boom');
      },
      ultraTelemetryLoader: async () => {
        ultraCalls += 1;
        throw new Error('ultra_load_boom');
      },
    });

    // Lazy: zero calls before routes are hit
    assert.equal(prefixCalls, 0);
    assert.equal(governorCalls, 0);
    assert.equal(ultraCalls, 0);

    const rPlan = mockRes();
    await routerFailing(makeReq('POST', '/api/rx7800xt/prefix-cache/plan', { body: {} }), rPlan);
    assert.equal(rPlan.status, 503);
    assert.equal(rPlan.json().error, 'module_unavailable');
    assert.equal(rPlan.json().module, 'radix-prefix-cache');
    assert.equal(rPlan.json().detail, 'radix_load_boom');

    const rStats = mockRes();
    await routerFailing(makeReq('GET', '/api/rx7800xt/prefix-cache/stats'), rStats);
    assert.equal(rStats.status, 503);
    assert.equal(rStats.json().module, 'radix-prefix-cache');
    // Failed promise was cleared, so it retried
    assert.equal(prefixCalls, 2);

    const rGovStatus = mockRes();
    await routerFailing(makeReq('GET', '/api/rx7800xt/governor/status'), rGovStatus);
    assert.equal(rGovStatus.status, 503);
    assert.equal(rGovStatus.json().module, 'multitask-governor');

    const rGovEval = mockRes();
    await routerFailing(makeReq('POST', '/api/rx7800xt/governor/evaluate', { body: {} }), rGovEval);
    assert.equal(rGovEval.status, 503);
    assert.equal(rGovEval.json().module, 'multitask-governor');
    assert.equal(governorCalls, 2);

    const rUltra = mockRes();
    await routerFailing(makeReq('GET', '/api/rx7800xt/ultra/telemetry'), rUltra);
    assert.equal(rUltra.status, 503);
    assert.equal(rUltra.json().module, 'ultra-telemetry');
    assert.equal(ultraCalls, 1);

    // Partial failure: ultra/telemetry still returns 200 even if governor & prefix-cache loaders fail
    const routerPartial = createRx7800xtRouter({
      ramGuard: createRamGuard({ sampleRamFn: () => 19.0 }),
      radixPrefixCacheLoader: async () => { throw new Error('prefix_down'); },
      multitaskGovernorLoader: async () => { throw new Error('governor_down'); },
    });
    const rPartial = mockRes();
    await routerPartial(makeReq('GET', '/api/rx7800xt/ultra/telemetry?configuredCtxTokens=512000'), rPartial);
    assert.equal(rPartial.status, 200);
    assert.equal(rPartial.json().ok, true);
    assert.equal(rPartial.json().sources.governor, null);
    assert.equal(rPartial.json().sources.prefixCache, null);
    assert.equal(rPartial.json().kpis.hostRamHeadroom.freeRamGib, 13);
  });
});

describe('rx7800xt ultra router wiring: backward compatibility with existing routes & exports', () => {
  it('preserves handleRx7800xtRoute export and all existing core/extended endpoints', async () => {
    assert.equal(typeof createRx7800xtRouter, 'function');
    assert.equal(typeof handleRx7800xtRoute, 'function');

    const router = createRx7800xtRouter({
      env: { STRATA_HC_Q8: '0', STRATA_HIP_GRAPH: '0' },
      ramGuard: createRamGuard({ sampleRamFn: () => 18.0 }),
      telemetryProvider: async () => ({ tMemC: 72, gpuW: 150, cpuW: 25, decodeTokS: 120 }),
    });

    const rHealth = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/health'), rHealth);
    assert.equal(rHealth.status, 200);
    assert.equal(rHealth.json().level, 'GREEN');

    const rBoot = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/boot-check'), rBoot);
    assert.equal(rBoot.status, 200);
    assert.equal(rBoot.json().ok, true);

    const rProfiles = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/profiles'), rProfiles);
    assert.equal(rProfiles.status, 200);
    assert.equal(rProfiles.json().activeId, 'balanced_40_40_20');

    const rTel = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/telemetry'), rTel);
    assert.equal(rTel.status, 200);
    assert.equal(rTel.json().ok, true);

    const r404 = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/does-not-exist'), r404);
    assert.equal(r404.status, 404);
    assert.equal(r404.json().error, 'not_found');
  });
});
