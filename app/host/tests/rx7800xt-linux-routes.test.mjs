import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRx7800xtRouter } from '../server/rx7800xt/router.mjs';

function makeMockReq(method, url) {
  return {
    method,
    url,
    headers: { host: '127.0.0.1:4321' },
    socket: { remoteAddress: '127.0.0.1' },
  };
}

function makeMockRes() {
  let statusCode = 0;
  let headers = {};
  let body = '';
  return {
    headersSent: false,
    writableEnded: false,
    destroyed: false,
    writeHead(status, hdrs) {
      statusCode = status;
      headers = hdrs ?? {};
      this.headersSent = true;
    },
    end(chunk = '') {
      body += chunk;
      this.writableEnded = true;
    },
    get statusCode() { return statusCode; },
    get headers() { return headers; },
    json() { return JSON.parse(body); },
  };
}

test('GET /api/rx7800xt/linux-preflight returns Linux ROCm/TTM 85% UI-compatible payload', async () => {
  const router = createRx7800xtRouter({
    env: { STRATA_KV_FP8: '0', STRATA_NO_ARENA_THP: '1' },
    platform: 'linux',
    linuxPreflightCollector: () => ({
      ok: true,
      platform: 'linux',
      status: 'READY',
      ttm: { available: true, ttmLimitGib: 32, pinnedRamCap85Gib: 27.2, status: 'OK' },
      vram: { available: true, totalGib: 16, recommendedVisionMode: 'cpu', status: 'OK' },
      cgroup: { available: true, version: 'v2', reclaimablePageCacheGib: 4.5, status: 'OK' },
      envChecks: { ok: true, strataKvFp8: { ok: true, value: '0' } },
      rocm: { rocminfoAvailable: true, hipccAvailable: true, rocmVersion: '10.2', status: 'OK' },
      recommendationsJa: [],
    }),
  });

  const req = makeMockReq('GET', '/api/rx7800xt/linux-preflight');
  const res = makeMockRes();
  await router(req, res);
  assert.equal(res.writableEnded, true);
  assert.equal(res.statusCode, 200);
  const data = res.json();
  assert.equal(data.ok, true);
  assert.equal(data.status, 'READY');
  assert.equal(data.rocmVersion, '10.2');
  assert.equal(data.ttmPinnedCapGib, 27.2);
  assert.equal(data.ttmPinnedPct, 85);
  assert.equal(data.vramTotalGib, 16);
  assert.equal(data.kvFp8Disabled, true);
  assert.equal(data.cpuVisionVramGib, 0);
});

test('GET /api/rx7800xt/linux-models?preset=nemochonk_95b_compact_16gb_hybrid auto-discovers and maps paths', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-rx-linux-models-'));
  try {
    const modelFile = path.join(tmpDir, 'NemoChonk-Nano-95B-A7B-Compact.mix1');
    const drafterFile = path.join(tmpDir, 'nemochonk-dmtp5-partial.strata');
    fs.writeFileSync(modelFile, 'stub-model');
    fs.writeFileSync(drafterFile, 'stub-drafter');

    const router = createRx7800xtRouter({
      env: { STRATA_MODELS_DIR: tmpDir },
      platform: 'linux',
      linuxModelDirsProvider: () => [tmpDir],
    });

    const req = makeMockReq('GET', '/api/rx7800xt/linux-models?preset=nemochonk_95b_compact_16gb_hybrid');
    const res = makeMockRes();
    await router(req, res);
    assert.equal(res.writableEnded, true);
    assert.equal(res.statusCode, 200);
    const data = res.json();
    assert.equal(data.ok, true);
    assert.equal(data.presetId, 'nemochonk_95b_compact_16gb_hybrid');
    assert.equal(data.models.length, 1);
    assert.equal(data.models[0].modelPath, modelFile);
    assert.equal(data.models[0].mixPath, modelFile);
    assert.equal(data.models[0].drafterPath, drafterFile);
    assert.equal(data.paths.modelPath, modelFile);
    assert.equal(data.paths.mixPath, modelFile);
    assert.equal(data.paths.drafterPath, drafterFile);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
