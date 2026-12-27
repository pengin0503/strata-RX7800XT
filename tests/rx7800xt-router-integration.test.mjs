import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Readable } from 'node:stream';

import {
  VRAM_CAP_GIB,
  RAM_HARD_CAP_GIB,
  checkMemoryCaps,
  createRamGuard,
  planEvictions,
} from '../app/host/server/rx7800xt/ram-guard.mjs';
import {
  BLOCKED_MTP_FLAGS,
  computeEnvFingerprint,
  diffEnvFingerprint,
  validateRx7800xtEnv,
} from '../app/host/server/rx7800xt/env-fingerprint.mjs';
import { createRx7800xtRouter } from '../app/host/server/rx7800xt/router.mjs';

function mockRes() {
  return {
    status: 0,
    headers: {},
    body: '',
    writeHead(s, h) { this.status = s; this.headers = h; },
    end(b) { this.body = b; },
    json() { return JSON.parse(this.body); },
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

describe('rx7800xt locales: ja/en 100% key parity', () => {
  it('matches all keys and {n} placeholders between rx7800xt-ja.json and rx7800xt-en.json', () => {
    const ja = JSON.parse(readFileSync(new URL('../app/host/src/locales/rx7800xt-ja.json', import.meta.url), 'utf8'));
    const en = JSON.parse(readFileSync(new URL('../app/host/src/locales/rx7800xt-en.json', import.meta.url), 'utf8'));
    assert.deepEqual(Object.keys(en), Object.keys(ja));
    for (const k of Object.keys(ja)) {
      const jaPh = [...ja[k].matchAll(/\{\d+\}/g)].map(m => m[0]).sort();
      const enPh = [...en[k].matchAll(/\{\d+\}/g)].map(m => m[0]).sort();
      assert.deepEqual(enPh, jaPh, `placeholder mismatch on ${k}`);
    }
  });
});

describe('rx7800xt extended router: live lazy-loaded modules & loopback guard', () => {
  it('blocks non-loopback requests with 403 and serves all 5 extended endpoints via real lazy imports', async () => {
    const router = createRx7800xtRouter({
      env: { STRATA_HC_Q8: '0', STRATA_HIP_GRAPH: '0' },
      ramGuard: createRamGuard({ sampleRamFn: () => 18.0 }),
      workspaceRoot: 'K:\\Strata',
      telemetryProvider: async () => ({ tMemC: 86, consecutiveAmberSessions: 3, gpuW: 140, cpuW: 25, decodeTokS: 143.7 }),
    });

    const r403 = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/telemetry', { remoteAddress: '192.168.1.20' }), r403);
    assert.equal(r403.status, 403);

    const rTel = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/telemetry'), rTel);
    assert.equal(rTel.status, 200);
    assert.equal(rTel.json().tmemLadder.action, 'switch_summer_cool');
    assert.equal(rTel.json().jpyPer1MOut, 13.32);

    const rSec = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/security/check', { body: { path: 'K:\\Strata\\.env', command: 'git status' } }), rSec);
    assert.equal(rSec.status, 200);
    assert.equal(rSec.json().allowed, false);
    assert.equal(rSec.json().pathAccess.reason, 'immutable_denylist');
    assert.equal(rSec.json().commandRisk.risk, 'GREEN');

    const rVis = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/vision/route', { body: { hint: 'hwinfo', ocrText: 'GPU 温 度 65 C' } }), rVis);
    assert.equal(rVis.status, 200);
    assert.equal(rVis.json().route, 'tier0_winrt_ocr');
    assert.equal(rVis.json().vramMib, 0);

    const rVoice = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/voice/status'), rVoice);
    assert.equal(rVoice.status, 200);
    assert.equal(rVoice.json().VOICE_ONNX_SESSION_OPTIONS.enableCpuMemArena, false);

    const rBkp = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/backup/plan', {
      body: { entries: [{ path: 'profiles/a.json', sizeBytes: 1024, category: 'profiles' }, { path: '.env', sizeBytes: 100, category: 'settings' }] },
    }), rBkp);
    assert.equal(rBkp.status, 200);
    assert.equal(rBkp.json().ok, true);
    assert.equal(rBkp.json().included.length, 1);
    assert.equal(rBkp.json().excluded[0].reason, 'sensitive_pattern');
  });
});

describe('rx7800xt router hardening: malformed JSON & oversized payloads', () => {
  it('returns 400 invalid_json for malformed stream JSON, arrays, null, and primitives, and 413 for >1MiB', async () => {
    const router = createRx7800xtRouter({
      env: { STRATA_HC_Q8: '0', STRATA_HIP_GRAPH: '0' },
      ramGuard: createRamGuard({ sampleRamFn: () => 18.0 }),
    });

    const badStream = mockRes();
    await router(makeStreamReq('POST', '/api/rx7800xt/profiles', '{"activeId": '), badStream);
    assert.equal(badStream.status, 400);
    assert.equal(badStream.json().error, 'invalid_json');

    const badArray = mockRes();
    await router(makeStreamReq('POST', '/api/rx7800xt/profiles', '[1, 2, 3]'), badArray);
    assert.equal(badArray.status, 400);
    assert.equal(badArray.json().error, 'invalid_json');

    const badNull = mockRes();
    await router(makeStreamReq('POST', '/api/rx7800xt/security/check', 'null'), badNull);
    assert.equal(badNull.status, 400);
    assert.equal(badNull.json().error, 'invalid_json');

    const badStringBody = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/profiles', { body: '{not-valid-json' }), badStringBody);
    assert.equal(badStringBody.status, 400);
    assert.equal(badStringBody.json().error, 'invalid_json');

    const oversized = mockRes();
    await router(makeStreamReq('POST', '/api/rx7800xt/profiles', 'a'.repeat(1024 * 1024 + 16)), oversized);
    assert.equal(oversized.status, 413);
    assert.equal(oversized.json().error, 'payload_too_large');
  });
});

describe('rx7800xt strict profile VRAM / 25.50 GiB RAM cap enforcement', () => {
  it('never raises the Linux display or override cap from provider and query values', async () => {
    const router = createRx7800xtRouter({
      platform: 'linux',
      env: { STRATA_OS_PROFILE: 'linux_rocm_display', STRATA_HIP_SAFE_CAP_MIB: '15123' },
      ramGuard: createRamGuard({ sampleRamFn: () => 16 }),
      healthProvider: async () => ({ level: 'GREEN', vramUsedGib: 15124 / 1024, vramBudgetGib: 16 }),
      linuxTelemetryProvider: async () => ({ source: 'sysfs', vramCapMiB: 15872, gpu: { vramUsedMiB: 15124 } }),
    });
    const get = async (path) => {
      const res = mockRes();
      await router(makeReq('GET', '/api/rx7800xt/' + path), res);
      assert.equal(res.status, 200);
      return res.json();
    };
    const health = await get('health');
    assert.equal(health.vramBudgetGib, 15123 / 1024);
    assert.equal(health.vramCapExceeded, true);
    const telemetry = await get('telemetry');
    assert.equal(telemetry.dxgi_budget_mib, 15123);
    assert.equal(telemetry.vramCapExceeded, true);
    const ultra = await get('ultra/telemetry?vramCapMib=16384');
    assert.equal(ultra.kpis.vramPacking.vramCapMib, 15123);
    assert.equal(ultra.kpis.vramPacking.capExceeded, true);
    const zero = await get('ultra/telemetry?vramCapMib=0');
    assert.equal(zero.kpis.vramPacking.vramCapMib, 15123);
    const status = await get('governor/status');
    assert.equal(status.vramCapGiB, 15123 / 1024);
    const res = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/governor/evaluate', {
      body: { ramUsedGiB: 16, vramUsedGiB: 15124 / 1024 },
    }), res);
    assert.equal(res.status, 200);
    assert.equal(res.json().invariants.vramOk, false);
  });

  it('enforces host VRAM and 25.50 GiB RAM caps in ram-guard and health/telemetry/profiles routes', async () => {
    assert.equal(RAM_HARD_CAP_GIB, 25.5);

    // Invalid / NaN RAM sample fails closed
    const badSample = planEvictions({ ramUsedGiB: 'not-a-number', reqGiB: 1.0 });
    assert.equal(badSample.admitted, false);
    assert.equal(badSample.code, 'invalid_ram_sample');

    // VRAM cap exceeded fails closed even when RAM has plenty of headroom
    const vramOver = planEvictions({ ramUsedGiB: 16.0, reqGiB: 0.5, vramUsedGiB: VRAM_CAP_GIB, vramReqGiB: 1 / 1024 });
    assert.equal(vramOver.admitted, false);
    assert.equal(vramOver.code, 'vram_cap_exceeded');

    // Custom thresholds cannot bypass strict 25.50 GiB RAM cap
    const ramOver = planEvictions({
      ramUsedGiB: 25.6,
      reqGiB: 0.1,
      thresholds: { SOFT_RECOVER: 22.5, SOFT_WARN: 24.0, ADMISSION_MAX: 30.0, HARD_REFUSE: 31.0 },
    });
    assert.equal(ramOver.admitted, false);
    assert.equal(ramOver.code, 'ram_cap_exceeded');

    assert.equal(checkMemoryCaps({ ramUsedGiB: 25.5, vramUsedGib: VRAM_CAP_GIB }).ok, true);
    assert.equal(checkMemoryCaps({ ramUsedGiB: 25.51, vramUsedGib: 14.0 }).ramCapExceeded, true);
    assert.equal(checkMemoryCaps({ ramUsedGiB: 20.0, vramUsedGib: VRAM_CAP_GIB + 1 / 1024 }).vramCapExceeded, true);

    // Keep the historical WDDM checks independent of the host OS.
    const vramHealthRouter = createRx7800xtRouter({
      platform: 'win32', env: {},
      ramGuard: createRamGuard({ sampleRamFn: () => 18.0 }),
      healthProvider: async () => ({ level: 'GREEN', vramUsedGib: 14.8, vramBudgetGib: 16.0 }),
    });
    const rHealthVram = mockRes();
    await vramHealthRouter(makeReq('GET', '/api/rx7800xt/health'), rHealthVram);
    assert.equal(rHealthVram.status, 200);
    assert.equal(rHealthVram.json().level, 'RED');
    assert.equal(rHealthVram.json().vramBudgetGib, 14.5);
    assert.equal(rHealthVram.json().vramCapExceeded, true);

    // Health endpoint forces RED when RAM > 25.50 GiB
    const ramHealthRouter = createRx7800xtRouter({
      ramGuard: createRamGuard({ sampleRamFn: () => 25.6 }),
      healthProvider: async () => ({ vramUsedGib: 12.0 }),
    });
    const rHealthRam = mockRes();
    await ramHealthRouter(makeReq('GET', '/api/rx7800xt/health'), rHealthRam);
    assert.equal(rHealthRam.status, 200);
    assert.equal(rHealthRam.json().level, 'RED');
    assert.equal(rHealthRam.json().ramCapExceeded, true);

    // Profiles endpoint rejects profiles exceeding 14.50 GiB VRAM cap
    const badProfileRouter = createRx7800xtRouter({
      platform: 'win32', env: {},
      profilesStore: {
        activeId: 'safe',
        profiles: [
          { id: 'safe', vramBudgetGib: 14.5, active: true },
          { id: 'over', vramBudgetGib: 15.2, active: false },
        ],
      },
    });
    const rProf = mockRes();
    await badProfileRouter(makeReq('POST', '/api/rx7800xt/profiles', { body: { activeId: 'over' } }), rProf);
    assert.equal(rProf.status, 400);
    assert.equal(rProf.json().error, 'vram_cap_exceeded');
  });
});

describe('rx7800xt env-fingerprint & boot-check: #7682 STRATA_DRIVE_TEMP and PR #8737 MTP flags', () => {
  it('enforces STRATA_DRIVE_TEMP unset and PR #8737 blocked MTP flags in env-fingerprint and /boot-check', async () => {
    assert.deepEqual(BLOCKED_MTP_FLAGS, [
      'STRATA_MTP_COND_GRAPH',
      'STRATA_MTP_DUAL_STREAM',
      'STRATA_MTP_FAST_PROB_SAMPLE',
    ]);

    const cleanEnv = { STRATA_HC_Q8: '0', STRATA_HIP_GRAPH: '0', STRATA_HIP_VMM: '0' };
    assert.equal(validateRx7800xtEnv(cleanEnv).ok, true);

    // #7682 STRATA_DRIVE_TEMP must be unset
    const driveTempCheck = validateRx7800xtEnv({ ...cleanEnv, STRATA_DRIVE_TEMP: '1' });
    assert.equal(driveTempCheck.ok, false);
    assert.ok(driveTempCheck.issues.includes('strata_drive_temp_must_be_unset'));

    // PR #8737 blocked MTP flags fail when "1", pass when "0"
    for (const flag of BLOCKED_MTP_FLAGS) {
      assert.equal(validateRx7800xtEnv({ ...cleanEnv, [flag]: '1' }).ok, false);
      assert.equal(validateRx7800xtEnv({ ...cleanEnv, [flag]: '0' }).ok, true);

      const bootBad = mockRes();
      const routerBad = createRx7800xtRouter({ env: { ...cleanEnv, [flag]: '1' } });
      await routerBad(makeReq('GET', '/api/rx7800xt/boot-check'), bootBad);
      assert.equal(bootBad.status, 200);
      assert.equal(bootBad.json().ok, false);
    }

    // PR #8737 STRATA_MTP_STOCH_TAU requires STRATA_SPEC_PROB_GATE=top
    assert.equal(validateRx7800xtEnv({ ...cleanEnv, STRATA_MTP_STOCH_TAU: '0.15', STRATA_SPEC_PROB_GATE: 'pick' }).ok, false);
    assert.equal(validateRx7800xtEnv({ ...cleanEnv, STRATA_MTP_STOCH_TAU: '0.15', STRATA_SPEC_PROB_GATE: 'top' }).ok, true);

    // diffEnvFingerprint handles malformed fingerprint string by recomputing from config
    const fp = computeEnvFingerprint({ rocmVersion: '10.2.0', adrenalinVersion: '26.11.2', modelHash: 'h1', pleHash: 'p1' });
    const diff = diffEnvFingerprint({ fingerprint: 'invalid-fp', config: fp.config }, { ...fp.config, rocmVersion: '10.2.1' });
    assert.equal(diff.prevFingerprint, fp.fingerprint);
    assert.deepEqual(diff.quarantineTargets, ['hipblaslt_cache', 'miopen_cache']);
  });
});
