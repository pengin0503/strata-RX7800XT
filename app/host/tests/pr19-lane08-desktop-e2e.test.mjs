import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  AB_MODE_ALL_TURNS,
  mountLocalRlhfMiddleware,
} from '../server/local-rlhf-wiring.mjs';
import {
  FIXED_BASELINE_KLD_GOLD_CAP,
  FIXED_BASELINE_KLD_SILVER_CAP,
  createRlhfTelemetryTracker,
  formatKldTierBadge,
} from '../server/local-rlhf-orchestrator.mjs';
import {
  RX7800XT_SAFE_HIP_CAP_MIB,
  RX7800XT_WDDM_BUDGET_MIB,
  computeVramHeadroom,
  createWddmVramSupervisor,
} from '../server/wddm-vram-supervisor.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const SERVER_INDEX_PATH = path.join(__dirname, '..', 'server', 'index.mjs');
const SETTING_TSX_PATH = path.join(__dirname, '..', 'src', 'components', 'LocalRlhfSetting.tsx');
const COMPARE_TSX_PATH = path.join(__dirname, '..', 'src', 'components', 'LocalRlhfCompareCard.tsx');

function makeTempDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'strata-pr19-lane08-'));
}

async function withDesktopRlhfServer(middlewareOpts, fn) {
  const localRlhf = mountLocalRlhfMiddleware(middlewareOpts);
  const server = http.createServer(async (req, res) => {
    if (await localRlhf.handler(req, res)) return;
    const urlPath = new URL(req.url || '/', 'http://127.0.0.1').pathname;
    if (req.method === 'GET' && urlPath === '/api/health') {
      const body = JSON.stringify({ ok: true, host: 'strata-desktop' });
      res.writeHead(200, {
        'content-type': 'application/json; charset=utf-8',
        'content-length': Buffer.byteLength(body),
      });
      res.end(body);
      return;
    }
    const body = JSON.stringify({ ok: false, reason: 'not_found' });
    res.writeHead(404, {
      'content-type': 'application/json; charset=utf-8',
      'content-length': Buffer.byteLength(body),
    });
    res.end(body);
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

  async function request(method, route, body) {
    const res = await fetch(`${baseUrl}${route}`, {
      method,
      headers: body !== undefined ? { 'content-type': 'application/json' } : {},
      body: body !== undefined ? (typeof body === 'string' ? body : JSON.stringify(body)) : undefined,
    });
    const json = await res.json();
    return { status: res.status, json };
  }

  try {
    await fn({ localRlhf, request, baseUrl });
  } finally {
    await localRlhf.shutdown();
    server.closeAllConnections?.();
    await new Promise((resolve) => server.close(resolve));
  }
}

describe('PR19 Lane 08: Strata Desktop Live RLHF Wiring, WDDM VRAM Supervisor & UI Telemetry', () => {
  it('1) Desktop middleware mounts cleanly with WDDM VRAM supervisor, passes through host routes, and shuts down cleanly', async () => {
    assert.ok(fs.existsSync(SERVER_INDEX_PATH), 'app/host/server/index.mjs must exist');
    const dir = makeTempDir();
    try {
      const vramSupervisor = createWddmVramSupervisor({ env: {} });
      const localRlhf = mountLocalRlhfMiddleware({ dataDir: dir, vramSupervisor });
      assert.equal(localRlhf.vramSupervisor, vramSupervisor);
      assert.equal(localRlhf.store.getStatus().enabled, false);
      assert.equal(localRlhf.store.getStatus().abMode, AB_MODE_ALL_TURNS);
      assert.equal(localRlhf.store.getStatus().vram.safeCapMiB, RX7800XT_SAFE_HIP_CAP_MIB);
      const handledNonRlhf = await localRlhf.handler({ url: '/api/health', method: 'GET' }, {});
      assert.equal(handledNonRlhf, false);
      await localRlhf.shutdown();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('2) Strict default-OFF invariant: ΔKLD=0, 0-SSD wear, and all mutation/eval endpoints gated with 409', async () => {
    const dir = makeTempDir();
    try {
      await withDesktopRlhfServer({ dataDir: dir }, async ({ request }) => {
        const statusRes = await request('GET', '/api/local-rlhf/status');
        assert.equal(statusRes.status, 200);
        assert.equal(statusRes.json.enabled, false);
        assert.equal(statusRes.json.abMode, AB_MODE_ALL_TURNS);
        assert.equal(statusRes.json.deltaKld, 0);
        assert.equal(statusRes.json.deltaKldWhenOff, 0);
        assert.equal(statusRes.json.kldTier.tier, 'OFF');
        assert.equal(statusRes.json.adaptiveBon.scheduledN, 1);
        assert.equal(statusRes.json.vram.safeCapMiB, RX7800XT_SAFE_HIP_CAP_MIB);

        // Zero SSD wear when OFF: no files written into dataDir
        assert.deepEqual(fs.readdirSync(dir), []);

        const bonPlanOff = await request('POST', '/api/local-rlhf/bon/plan', { turnIndex: 0 });
        assert.equal(bonPlanOff.status, 200);
        assert.equal(bonPlanOff.json.enabled, false);
        assert.equal(bonPlanOff.json.mode, 'single');
        assert.equal(bonPlanOff.json.runAb, false);
        assert.equal(bonPlanOff.json.n, 1);
        assert.equal(bonPlanOff.json.deltaKld, 0);

        const rsdBlocked = await request('POST', '/api/local-rlhf/rsd/evaluate', {
          draftSegments: ['seg-1'],
          scores: [0.9],
        });
        assert.equal(rsdBlocked.status, 409);
        assert.equal(rsdBlocked.json.reason, 'disabled');
        assert.equal(rsdBlocked.json.deltaKld, 0);

        const promoteBlocked = await request('POST', '/api/local-rlhf/promote', {
          adapterId: 'adapter-off',
          candidateKld: 0.0105,
          fixedBaselineKld: 0.01,
        });
        assert.equal(promoteBlocked.status, 409);
        assert.equal(promoteBlocked.json.reason, 'disabled');

        // Still zero SSD writes
        assert.deepEqual(fs.readdirSync(dir), []);
      });
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('3) WDDM VRAM Supervisor exposes RX 7800 XT 14848 MiB safe HIP cap headroom and handles sampler errors cleanly', async () => {
    assert.equal(RX7800XT_SAFE_HIP_CAP_MIB, 14848);
    assert.equal(RX7800XT_WDDM_BUDGET_MIB, 15408);

    for (const [dedicatedMiB, sharedMiB, headroomMiB, withinSafeCap] of [
      [10000, 64, 4848, true],
      [14200, 0, 648, true],
      [14848, 0, 0, true],
      [15000, 32, 0, false],
    ]) {
      const actual = computeVramHeadroom({ dedicatedMiB, sharedMiB });
      assert.equal(actual.safeCapMiB, 14848);
      assert.equal(actual.headroomMiB, headroomMiB, String(dedicatedMiB));
      assert.equal(actual.withinSafeCap, withinSafeCap, String(dedicatedMiB));
    }

    // Default OFF mode has zero child helpers and still exposes safe cap headroom
    const offSup = createWddmVramSupervisor({ env: {} });
    assert.equal(offSup.enabled, false);
    assert.equal(offSup.status().safeCapMiB, 14848);
    assert.equal(offSup.status().headroom.headroomMiB, 14848);

    // Enabled mode recovers cleanly from transient sampler error and records headroom
    let call = 0;
    const onSup = createWddmVramSupervisor({
      env: {
        STRATA_WDDM_VRAM_SUPERVISOR: '1',
        STRATA_WDDM_QUIESCE_SAMPLES: '2',
        STRATA_WDDM_QUIESCE_INTERVAL_MS: '10',
        STRATA_WDDM_QUIESCE_TIMEOUT_MS: '1000',
      },
      platform: 'linux',
      sleepFn: async () => {},
      sampleVramFn: async () => {
        call += 1;
        if (call === 1) throw new Error('transient WMI glitch');
        return { luid: 'RX 7800 XT', dedicatedMiB: 256, sharedMiB: 32 };
      },
    });
    const quiesced = await onSup.waitForVramQuiescence({ reason: 'test-load', targetModel: 'qwen4' });
    assert.equal(quiesced.quiescent, true);
    assert.equal(quiesced.samples, 2);
    assert.equal(quiesced.headroom.safeCapMiB, 14848);
    assert.equal(quiesced.headroom.headroomMiB, 14592);
    assert.equal(onSup.status().lastError, 'transient WMI glitch');
    await onSup.shutdown();
  });

  it('4) End-to-end ON flow: UI aliases, all_turns BoN plan, RSD evaluate, Fixed-Baseline Gold/Silver/Reject gate, and host isolation', async () => {
    const dir = makeTempDir();
    try {
      await withDesktopRlhfServer({ dataDir: dir }, async ({ request }) => {
        // Existing host route unaffected
        const health = await request('GET', '/api/health');
        assert.equal(health.status, 200);
        assert.deepEqual(health.json, { ok: true, host: 'strata-desktop' });

        // Enable using UI setting aliases (rlvrEnabled, hybridAlpha)
        const setRes = await request('POST', '/api/local-rlhf/settings', {
          enabled: true,
          rlvrEnabled: true,
          hybridAlpha: 0.7,
        });
        assert.equal(setRes.status, 200);
        assert.equal(setRes.json.status.enabled, true);
        assert.equal(setRes.json.status.rlvrEnabled, true);
        assert.equal(setRes.json.status.autoTest, true);
        assert.equal(setRes.json.status.hybridAlpha, 0.7);
        assert.equal(setRes.json.status.alphaRlvr, 0.7);
        assert.equal(setRes.json.status.abMode, 'all_turns');

        // Adaptive BoN plan on turn 0..3 -> all_turns with N=4 and baseWeightDeltaKld=0
        const bonPlan = await request('POST', '/api/local-rlhf/bon/plan', { turnIndex: 3, baseSeed: 100 });
        assert.equal(bonPlan.status, 200);
        assert.equal(bonPlan.json.mode, 'adaptive_bon');
        assert.equal(bonPlan.json.abMode, 'all_turns');
        assert.equal(bonPlan.json.runAb, true);
        assert.equal(bonPlan.json.n, 4);
        assert.equal(bonPlan.json.baseWeightDeltaKld, 0);

        // UI vote payload using `choice` alias
        const voteRes = await request('POST', '/api/local-rlhf/vote', {
          pairId: 'pair-1',
          choice: 'A',
          prompt: 'Test prompt',
          responseA: 'Resp A',
          responseB: 'Resp B',
        });
        assert.equal(voteRes.status, 200);
        assert.equal(voteRes.json.ok, true);
        assert.equal(voteRes.json.entry.vote, 'A');

        // RSD evaluate endpoint updates telemetry
        const rsdRes = await request('POST', '/api/local-rlhf/rsd/evaluate', {
          draftSegments: ['s0', 's1', 's2', 's3'],
          scores: [0.9, 0.4, 0.8, 0.75],
          acceptThreshold: 0.7,
        });
        assert.equal(rsdRes.status, 200);
        assert.equal(rsdRes.json.acceptedCount, 3);
        assert.equal(rsdRes.json.refinedCount, 1);
        assert.equal(rsdRes.json.acceptRate, 0.75);
        assert.equal(rsdRes.json.estimatedFlopsSavingsRatio, 0.625);

        // Fixed-Baseline KLD Promotion Gate: Gold (<=0.001) -> Silver (<=0.005) -> Reject (>0.005 + rollback)
        const goldRes = await request('POST', '/api/local-rlhf/promote', {
          adapterId: 'lora-gold-v1',
          candidateKld: 0.0108,
          fixedBaselineKld: 0.01,
        });
        assert.equal(goldRes.status, 200);
        assert.equal(goldRes.json.promoted, true);
        assert.equal(goldRes.json.tier, 'GOLD_AUTO_ACCEPT');
        assert.equal(goldRes.json.kldTier.shortLabel, 'GOLD');
        assert.equal(goldRes.json.status.activeAdapter, 'lora-gold-v1');

        const silverRes = await request('POST', '/api/local-rlhf/promote', {
          adapterId: 'lora-silver-v2',
          candidateKld: 0.014,
          fixedBaselineKld: 0.01,
        });
        assert.equal(silverRes.status, 200);
        assert.equal(silverRes.json.promoted, true);
        assert.equal(silverRes.json.tier, 'SILVER_ACCEPTABLE');
        assert.equal(silverRes.json.kldTier.shortLabel, 'SILVER');
        assert.equal(silverRes.json.status.activeAdapter, 'lora-silver-v2');

        const rejectRes = await request('POST', '/api/local-rlhf/promote', {
          adapterId: 'lora-reject-v3',
          candidateKld: 0.0165,
          fixedBaselineKld: 0.01,
        });
        assert.equal(rejectRes.status, 200);
        assert.equal(rejectRes.json.promoted, false);
        assert.equal(rejectRes.json.tier, 'REJECT');
        assert.equal(rejectRes.json.rolledBack, true);
        assert.equal(rejectRes.json.status.activeAdapter, null);
        assert.equal(rejectRes.json.status.deltaKld, 0);

        // Telemetry & VRAM endpoints reflect accumulated stats cleanly
        const telRes = await request('GET', '/api/local-rlhf/telemetry');
        assert.equal(telRes.status, 200);
        assert.equal(telRes.json.ok, true);
        assert.equal(telRes.json.rsd.totalSteps, 1);
        assert.equal(telRes.json.rsd.acceptRate, 0.75);
        assert.equal(telRes.json.vram.safeCapMiB, 14848);

        const vramRes = await request('GET', '/api/local-rlhf/vram');
        assert.equal(vramRes.status, 200);
        assert.equal(vramRes.json.safeCapMiB, 14848);

        // Invalid JSON & invalid promotion payload return 400 cleanly
        const badJson = await request('POST', '/api/local-rlhf/bon/plan', '{bad-json');
        assert.equal(badJson.status, 400);
        assert.equal(badJson.json.reason, 'invalid_json');

        const badPromote = await request('POST', '/api/local-rlhf/promote', { adapterId: '' });
        assert.equal(badPromote.status, 400);
        assert.equal(badPromote.json.reason, 'invalid_promotion_payload');
      });
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('5) KLD tier badge formatter & UI components expose all_turns, Adaptive BoN/RSD, KLD tiers, and 14848 MiB safe cap', () => {
    assert.equal(FIXED_BASELINE_KLD_GOLD_CAP, 0.001);
    assert.equal(FIXED_BASELINE_KLD_SILVER_CAP, 0.005);

    assert.equal(formatKldTierBadge(0.004, { enabled: false }).tier, 'OFF');
    assert.equal(formatKldTierBadge(0.0008, { enabled: true }).tier, 'GOLD_AUTO_ACCEPT');
    assert.equal(formatKldTierBadge(0.003, { enabled: true }).tier, 'SILVER_ACCEPTABLE');
    assert.equal(formatKldTierBadge(0.009, { enabled: true }).tier, 'REJECT');

    const tracker = createRlhfTelemetryTracker();
    const snap = tracker.snapshot({ enabled: false, pairCount: 10 });
    assert.equal(snap.kldTierBadge.tier, 'OFF');
    assert.equal(snap.bon.scheduledN, 1);

    const settingSrc = fs.readFileSync(SETTING_TSX_PATH, 'utf8');
    for (const token of [
      'all_turns',
      'Adaptive BoN / RSD',
      'Fixed-Baseline ΔKLD',
      '14848',
      'GOLD_AUTO_ACCEPT',
      'SILVER_ACCEPTABLE',
      'REJECT',
    ]) {
      assert.ok(settingSrc.includes(token), `LocalRlhfSetting.tsx must include ${token}`);
    }

    const compareSrc = fs.readFileSync(COMPARE_TSX_PATH, 'utf8');
    for (const token of [
      'all_turns',
      'Adaptive BoN',
      'RSD 採択',
      'GOLD_AUTO_ACCEPT',
      'SILVER_ACCEPTABLE',
      'REJECT',
    ]) {
      assert.ok(compareSrc.includes(token), `LocalRlhfCompareCard.tsx must include ${token}`);
    }
  });
});
