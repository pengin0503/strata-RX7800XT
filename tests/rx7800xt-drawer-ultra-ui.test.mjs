import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join, resolve } from 'node:path';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, '..');

const DRAWER_PATH = join(ROOT, 'app/host/src/components/rx7800xt/Rx7800XtDrawer.tsx');
const JA_LOCALE_PATH = join(ROOT, 'app/host/src/locales/rx7800xt-ja.json');
const EN_LOCALE_PATH = join(ROOT, 'app/host/src/locales/rx7800xt-en.json');

function placeholdersOf(text) {
  return [...String(text).matchAll(/\{\d+\}/g)].map((m) => m[0]).sort();
}

describe('R32-T3: Rx7800XtDrawer Ultra 5-KPI & Multitask Governor UI', () => {
  it('parses rx7800xt-ja.json and rx7800xt-en.json as valid JSON with 100% key and placeholder symmetry', () => {
    const jaRaw = readFileSync(JA_LOCALE_PATH, 'utf8');
    const enRaw = readFileSync(EN_LOCALE_PATH, 'utf8');
    const ja = JSON.parse(jaRaw);
    const en = JSON.parse(enRaw);

    const jaKeys = Object.keys(ja).sort();
    const enKeys = Object.keys(en).sort();
    assert.deepEqual(jaKeys, enKeys, 'JA and EN locale key sets must be 100% symmetric');

    for (const key of jaKeys) {
      assert.equal(typeof ja[key], 'string', `ja.${key} must be a string`);
      assert.equal(typeof en[key], 'string', `en.${key} must be a string`);
      assert.ok(ja[key].trim().length > 0, `ja.${key} must be non-empty`);
      assert.ok(en[key].trim().length > 0, `en.${key} must be non-empty`);
      assert.deepEqual(
        placeholdersOf(ja[key]),
        placeholdersOf(en[key]),
        `Placeholder mismatch for key "${key}"`,
      );
    }

    const requiredUltraKeys = [
      'ultraSectionTitle',
      'ultraSectionSub',
      'ultraScoreBadge',
      'ultraAwaiting',
      'ultraZeroSsdBadgeOk',
      'ultraZeroSsdBadgeWarn',
      'ultraParetoBadgeDominant',
      'ultraParetoBadgePending',
      'ultraMetricContext512k',
      'ultraMetricContextValue',
      'ultraMetricVramCap',
      'ultraMetricVramValue',
      'ultraMetricCacheHit',
      'ultraMetricCacheHitValue',
      'ultraMetricThinkingSavings',
      'ultraMetricThinkingValue',
      'ultraMetricGovernorState',
      'ultraMetricGovernorValue',
      'ultraGovernorNormal',
      'ultraGovernorGuarded',
      'ultraGovernorDegraded',
      'ultraGovernorCritical',
      'ultraGovernorModeDefault',
      'ultraGovernorModeHeavyDev',
      'ultraMetricRamHeadroom',
      'ultraMetricRamHeadroomValue',
      'ultraAlertsTitle',
      'ultraAlertsNone',
    ];
    for (const key of requiredUltraKeys) {
      assert.ok(Object.hasOwn(ja, key), `Missing required JA key: ${key}`);
      assert.ok(Object.hasOwn(en, key), `Missing required EN key: ${key}`);
    }

    // Verify key domain targets appear in both locales
    assert.match(ja.ultraMetricVramCap, /14\.50 GiB/);
    assert.match(en.ultraMetricVramCap, /14\.50 GiB/);
    assert.match(ja.ultraMetricCacheHit, /99\.999%/);
    assert.match(en.ultraMetricCacheHit, /99\.999%/);
    assert.match(ja.ultraMetricThinkingSavings, /50%\+/);
    assert.match(en.ultraMetricThinkingSavings, /50%\+/);
    assert.match(ja.ultraMetricRamHeadroom, /6\.50 \/ 8\.50 GiB/);
    assert.match(en.ultraMetricRamHeadroom, /6\.50 \/ 8\.50 GiB/);
    assert.match(ja.ultraParetoBadgeDominant, /Sub-200B Frontier Pareto/);
    assert.match(en.ultraParetoBadgeDominant, /Sub-200B Frontier Pareto/);
  });

  it('fetches /api/rx7800xt/ultra/telemetry and /api/rx7800xt/governor/status and binds all 5 KPIs + Pareto + bilingual alerts', () => {
    const drawer = readFileSync(DRAWER_PATH, 'utf8');
    const ja = JSON.parse(readFileSync(JA_LOCALE_PATH, 'utf8'));
    const en = JSON.parse(readFileSync(EN_LOCALE_PATH, 'utf8'));

    // Endpoint fetches
    assert.ok(
      drawer.includes("'/api/rx7800xt/ultra/telemetry'"),
      'Rx7800XtDrawer.tsx must fetch /api/rx7800xt/ultra/telemetry',
    );
    assert.ok(
      drawer.includes("'/api/rx7800xt/governor/status'"),
      'Rx7800XtDrawer.tsx must fetch /api/rx7800xt/governor/status',
    );
    assert.match(drawer, /void loadUltraTelemetry\(ac\.signal\)/);
    assert.match(drawer, /void loadGovernorStatus\(ac\.signal\)/);

    // All 5 KPI bindings
    for (const kpiBinding of [
      'kpis?.context',
      'kpis?.vramPacking',
      'kpis?.cacheHit',
      'kpis?.thinkingReduction',
      'kpis?.hostRamHeadroom',
      'ultraMetricContext512k',
      'ultraMetricVramCap',
      'ultraMetricCacheHit',
      'ultraMetricThinkingSavings',
      'ultraMetricGovernorState',
      'ultraMetricRamHeadroom',
      'ultraZeroSsdBadgeOk',
      'ultraZeroSsdBadgeWarn',
      'ultraParetoBadgeDominant',
      'ultraParetoBadgePending',
      'ultraAlertsTitle',
      'alert.title.ja',
      'alert.title.en',
      'alert.message.ja',
      'alert.message.en',
      'alert.action.ja',
      'alert.action.en',
    ]) {
      assert.ok(
        drawer.includes(kpiBinding),
        `Rx7800XtDrawer.tsx must bind ${kpiBinding}`,
      );
    }

    // Every locale key reference (t('key') / rxText(..., 'key') / ja.<key>) in Rx7800XtDrawer.tsx must exist in both JA and EN locales
    const referencedKeys = [
      ...[...drawer.matchAll(/\bja\.(?!json\b)([a-zA-Z0-9_]+)/g)].map((m) => m[1]),
      ...[...drawer.matchAll(/\b(?:rxText\(\s*language\s*,|t\()\s*'([a-zA-Z0-9_]+)'/g)].map((m) => m[1]),
    ];
    assert.ok(referencedKeys.length > 0);
    for (const key of referencedKeys) {
      assert.ok(Object.hasOwn(ja, key), `Missing ja.${key} referenced in Rx7800XtDrawer.tsx`);
      assert.ok(Object.hasOwn(en, key), `Missing en.${key} referenced in Rx7800XtDrawer.tsx`);
    }
  });

  it('preserves 100% backward compatibility with existing tabs, props, endpoints, and has zero broken imports', () => {
    const drawer = readFileSync(DRAWER_PATH, 'utf8');

    // Existing props & tabs preserved
    assert.match(drawer, /export function Rx7800XtDrawer\(/);
    assert.match(drawer, /type DrawerTab = 'health' \| 'tune' \| 'tools';/);
    for (const preserved of [
      "api.get<ProfilesResponse>('/api/rx7800xt/profiles')",
      "api.get<TelemetryResponse>('/api/rx7800xt/telemetry')",
      "api.get<BootCheckResponse>('/api/rx7800xt/boot-check')",
      "api.post('/api/rx7800xt/profiles', { action: 'rollback' })",
      "api.post('/api/rx7800xt/tune/start'",
      "api.post('/api/rx7800xt/voice/start'",
    ]) {
      assert.ok(drawer.includes(preserved), `Existing behavior must be preserved: ${preserved}`);
    }

    // Verify all import specifiers are valid (no unknown/broken local imports)
    const drawerDir = dirname(DRAWER_PATH);
    const importMatches = [...drawer.matchAll(/^\s*import\s+(?:type\s+)?[\s\S]*?\s+from\s+['"]([^'"]+)['"];/gm)];
    assert.ok(importMatches.length >= 4, 'Expected at least 4 imports in Rx7800XtDrawer.tsx');

    // Allowed host-provided relative modules that live outside the subset stage
    const hostProvidedModules = new Set(['../ui', '../../lib/client']);
    for (const [, spec] of importMatches) {
      if (!spec.startsWith('.')) {
        assert.equal(spec, 'react', `Unexpected external package import: ${spec}`);
        continue;
      }
      if (hostProvidedModules.has(spec)) continue;
      const base = resolve(drawerDir, spec);
      const candidates = [
        base,
        `${base}.ts`,
        `${base}.tsx`,
        `${base}.js`,
        `${base}.mjs`,
        `${base}.json`,
        join(base, 'index.ts'),
        join(base, 'index.tsx'),
      ];
      assert.ok(
        candidates.some((p) => existsSync(p)),
        `Broken relative import in Rx7800XtDrawer.tsx: "${spec}" (resolved from ${drawerDir})`,
      );
    }
  });
});
