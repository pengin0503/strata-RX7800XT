import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

import {
  QWEN4_GSQ_RCO_BUILDS,
  QWEN4_GGUF_BUILDS,
  RX7800XT_GSQ_RCO_PROFILES,
  qwen4BuildOfConfig,
  isQwen4GsqRcoBuild,
  validateRx7800xtGsqRcoConfig,
} from '../app/host/server/rx7800xt/gsq-rco-parity.mjs';
import { createRx7800xtRouter } from '../app/host/server/rx7800xt/router.mjs';
import {
  pickAmdGpuTempC,
  evaluateTjunctionStatus,
  normalizeTelemetrySnapshot,
} from '../app/host/server/rx7800xt/hwinfo-vsb.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, '..');

function mockRes() {
  let status = 0;
  let body = '';
  return {
    writableEnded: false,
    destroyed: false,
    writeHead(code) { status = code; },
    end(chunk) { body += chunk ?? ''; this.writableEnded = true; },
    json() { return { status, data: JSON.parse(body) }; },
  };
}

function placeholdersOf(text) {
  return [...String(text).matchAll(/\{\d+\}/g)].map(m => m[0]).sort();
}

describe('Round 27 Strata v0.2.29 Node parity (GSQ-RCO, #7682, #7198, i18n)', () => {
  it('qwen4BuildOfConfig recognizes all three GSQ-RCO builds (65edd19ec7 parity)', () => {
    for (const build of QWEN4_GSQ_RCO_BUILDS) {
      assert.equal(qwen4BuildOfConfig({ model_name: `qwen4-35b-a3b-${build.toLowerCase()}` }), build);
      assert.equal(qwen4BuildOfConfig({ args: ['--native', `/models/trunk40-${build}.gguf`] }), build);
      assert.equal(
        qwen4BuildOfConfig({ args: ['--model', `K:\\Models\\Qwen4-35B-A3B-${build}-00001-of-00002.gguf`] }),
        build,
      );
      assert.equal(isQwen4GsqRcoBuild(`qwen4-35b-a3b-${build.toLowerCase()}`), true);
    }
    for (const build of QWEN4_GGUF_BUILDS) {
      assert.equal(qwen4BuildOfConfig({ model_name: `qwen4-35b-a3b-${build.toLowerCase()}` }), build);
    }
    assert.deepEqual(
      RX7800XT_GSQ_RCO_PROFILES.map(p => p.build),
      ['GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S'],
    );
  });

  it('validateRx7800xtGsqRcoConfig blocks STRATA_SPEC_COST=1 on IQ3_XXS and passes on IQ3_S', () => {
    const bad = validateRx7800xtGsqRcoConfig(
      { model_name: 'qwen4-35b-a3b-gsq-rco-iq3_xxs' },
      { STRATA_SPEC_COST: '1', STRATA_HC_Q8: '0' },
    );
    assert.equal(bad.ok, false);
    assert.deepEqual(bad.issues, ['spec_cost_forbidden_on_iq3_xxs']);

    const ok = validateRx7800xtGsqRcoConfig(
      { model_name: 'qwen4-35b-a3b-gsq-rco-iq3_s' },
      { STRATA_HC_Q8: '0', STRATA_HIP_VMM: '0' },
    );
    assert.equal(ok.ok, true);
    assert.equal(ok.build, 'GSQ-RCO-IQ3_S');
  });

  it('#7682: /boot-check passes when STRATA_DRIVE_TEMP is unset and fails when set to 1', async () => {
    const baseEnv = {
      STRATA_HC_Q8: '0',
      STRATA_HIP_GRAPH: '0',
      STRATA_HIP_VMM: '0',
    };
    const okRouter = createRx7800xtRouter({ env: baseEnv });
    const r1 = mockRes();
    await okRouter({ method: 'GET', url: '/api/rx7800xt/boot-check', socket: { remoteAddress: '127.0.0.1' } }, r1);
    assert.equal(r1.json().data.ok, true);
    assert.equal(r1.json().data.items.find(i => i.id === 'strata_drive_temp')?.ok, true);

    const badRouter = createRx7800xtRouter({ env: { ...baseEnv, STRATA_DRIVE_TEMP: '1' } });
    const r2 = mockRes();
    await badRouter({ method: 'GET', url: '/api/rx7800xt/boot-check', socket: { remoteAddress: '127.0.0.1' } }, r2);
    assert.equal(r2.json().data.ok, false);
    assert.equal(r2.json().data.items.find(i => i.id === 'strata_drive_temp')?.ok, false);
  });

  it('#7198: pickAmdGpuTempC prefers junction over edge and keeps T_mem separate', () => {
    assert.equal(pickAmdGpuTempC({ junctionC: 95, edgeC: 45 }), 95);
    assert.equal(pickAmdGpuTempC({ hotspotC: 88, edgeC: 44 }), 88);
    assert.equal(pickAmdGpuTempC({ junctionC: 0, edgeC: 44 }), 44);
    assert.equal(evaluateTjunctionStatus(95).level, 'GREEN');
    assert.equal(evaluateTjunctionStatus(100).level, 'ORANGE');
    assert.equal(evaluateTjunctionStatus(110).level, 'RED');

    const snap = normalizeTelemetrySnapshot(
      { t_mem_c: 74, t_junction_c: 95, t_edge_c: 45, tbp_watts: 212 },
      { source: 'hwinfo64' },
    );
    assert.equal(snap.t_mem_c, 74);
    assert.equal(snap.t_junction_c, 95);
    assert.equal(snap.gpu_temp_c, 95);
    assert.equal(snap.ladder_state, 'GREEN');
  });

  it('rx7800xt-ja.json and rx7800xt-en.json maintain 100% key and placeholder parity', () => {
    const ja = JSON.parse(readFileSync(join(ROOT, 'app/host/src/locales/rx7800xt-ja.json'), 'utf8'));
    const en = JSON.parse(readFileSync(join(ROOT, 'app/host/src/locales/rx7800xt-en.json'), 'utf8'));
    assert.deepEqual(Object.keys(ja).sort(), Object.keys(en).sort());
    assert.ok(Object.keys(ja).length >= 60);
    for (const key of Object.keys(ja)) {
      assert.equal(typeof ja[key], 'string');
      assert.equal(typeof en[key], 'string');
      assert.ok(ja[key].trim().length > 0, `ja.${key} must be non-empty`);
      assert.ok(en[key].trim().length > 0, `en.${key} must be non-empty`);
      assert.deepEqual(
        placeholdersOf(ja[key]),
        placeholdersOf(en[key]),
        `placeholder mismatch for key "${key}"`,
      );
    }
    assert.ok(ja.mtpRefreshBadge && en.mtpRefreshBadge);
    assert.ok(ja.amdStrataVisionOffNote && en.amdStrataVisionOffNote);
  });

  it('i18n keys surface v0.2.29 status (STRATA_DRIVE_TEMP, PR #8737, Base_W9 KLD, 31 JPY/kWh, 256K VRAM-fast)', () => {
    const ja = JSON.parse(readFileSync(join(ROOT, 'app/host/src/locales/rx7800xt-ja.json'), 'utf8'));
    const en = JSON.parse(readFileSync(join(ROOT, 'app/host/src/locales/rx7800xt-en.json'), 'utf8'));

    assert.match(ja.v0229StatusBadge, /v0\.2\.29/);
    assert.match(en.v0229StatusBadge, /v0\.2\.29/);
    assert.match(ja.metricDriveTempEnv, /STRATA_DRIVE_TEMP/);
    assert.match(en.metricDriveTempEnv, /STRATA_DRIVE_TEMP/);
    assert.match(ja.v0229Pr8737Label, /PR #8737/);
    assert.match(en.v0229Pr8737Label, /PR #8737/);
    assert.match(ja.v0229BaseW9KldLabel, /Base_W9 KLD/);
    assert.match(en.v0229BaseW9KldLabel, /Base_W9 KLD/);
    assert.match(ja.metricCost, /31 円\/kWh/);
    assert.match(en.metricCost, /31 JPY\/kWh/);
    assert.match(ja.metricSessionJpy, /31 円\/kWh/);
    assert.match(en.metricSessionJpy, /31 JPY\/kWh/);
    assert.match(ja.presetVramFast256k, /256K VRAM高速/);
    assert.match(en.presetVramFast256k, /256K VRAM-fast/);
    assert.match(ja.v0229VramFastLabel, /256K VRAM高速/);
    assert.match(en.v0229VramFastLabel, /256K VRAM-fast/);
  });

  it('Rx7800XtDrawer.tsx references valid i18n keys, surfaces v0.2.29 status, and includes accessibility attributes', () => {
    const drawer = readFileSync(join(ROOT, 'app/host/src/components/rx7800xt/Rx7800XtDrawer.tsx'), 'utf8');
    const ja = JSON.parse(readFileSync(join(ROOT, 'app/host/src/locales/rx7800xt-ja.json'), 'utf8'));
    const en = JSON.parse(readFileSync(join(ROOT, 'app/host/src/locales/rx7800xt-en.json'), 'utf8'));

    const referencedKeys = [
      ...[...drawer.matchAll(/\bja\.(?!json\b)([a-zA-Z0-9_]+)/g)].map(m => m[1]),
      ...[...drawer.matchAll(/\b(?:rxText\(\s*language\s*,|t\()\s*'([a-zA-Z0-9_]+)'/g)].map(m => m[1]),
    ];
    assert.ok(referencedKeys.length > 0);
    for (const key of referencedKeys) {
      assert.ok(Object.hasOwn(ja, key), `Missing ja.${key} referenced by Rx7800XtDrawer.tsx`);
      assert.ok(Object.hasOwn(en, key), `Missing en.${key} referenced by Rx7800XtDrawer.tsx`);
    }

    for (const expectedKey of [
      'v0229StatusTitle',
      'v0229StatusBadge',
      'v0229Pr8737Label',
      'v0229BaseW9KldLabel',
      'v0229VramFastLabel',
      'presetVramFast256k',
      'metricDriveTempEnv',
    ]) {
      assert.ok(drawer.includes(expectedKey), `Rx7800XtDrawer.tsx must reference ${expectedKey}`);
    }

    assert.match(drawer, /void loadBootCheck\(\)/);
    for (const a11yAttr of [
      'role="tabpanel"',
      'role="status"',
      'role="alert"',
      'aria-live="polite"',
      'aria-live="assertive"',
      'aria-busy={busy}',
      'aria-label=',
      '<dl',
      '<dt',
      '<dd',
      'tabIndex={0}',
    ]) {
      assert.ok(drawer.includes(a11yAttr), `Rx7800XtDrawer.tsx must include accessibility attribute ${a11yAttr}`);
    }
  });
});
