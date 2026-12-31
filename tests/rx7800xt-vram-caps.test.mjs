import { it } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { linuxRocmCapEnv } from '../app/host/server/native-control-spawn.mjs';

const cases = [
  [{}, 15872],
  [{ WAYLAND_DISPLAY: 'wayland-0' }, 15360],
  [{ DISPLAY: ':0', STRATA_OS_PROFILE: 'linux_rocm_headless' }, 15872],
  [{ STRATA_DGPU_DISPLAY: '1', STRATA_VRAM_CAP_MIB: '16384' }, 15360],
  [{ STRATA_OS_PROFILE: 'linux_rocm_display', STRATA_HIP_SAFE_CAP_MIB: '14848' }, 14848],
  [{ STRATA_VRAM_CAP_MIB: '15872', STRATA_HIP_SAFE_CAP_MIB: '15123', STRATA_SAFE_HIP_CAP_MIB: '15200' }, 15123],
];

it('applies the smallest HIP and topology cap without injecting a cap for generic backends', () => {
  assert.deepEqual(linuxRocmCapEnv({}, false), {});
  for (const [env, expected] of cases) {
    assert.deepEqual(linuxRocmCapEnv(env, true), {
      STRATA_VRAM_CAP_MIB: String(expected),
      STRATA_HIP_SAFE_CAP_MIB: String(expected),
      ...(Object.hasOwn(env, 'STRATA_SAFE_HIP_CAP_MIB') ? { STRATA_SAFE_HIP_CAP_MIB: String(expected) } : {}),
    }, JSON.stringify(env));
  }
});

it('keeps host admission, governor and telemetry within 1 MiB of the selected cap', {
  skip: process.platform !== 'linux',
}, () => {
  // Each host module snapshots the process environment once at startup.
  for (const [env, expected] of cases) {
    const output = execFileSync(process.execPath, ['--input-type=module', '--eval', `
      import * as guard from './ram-guard.mjs';
      import * as gov from './multitask-governor.mjs';
      import { evaluateVramPackingKpi } from './ultra-telemetry-kpis.mjs';
      const cap = Number(process.argv[1]);
      const used = (cap + 1) / 1024;
      const kpi = evaluateVramPackingKpi({ vramUsedMib: cap + 1, vramCapMib: 16384 });
      console.log(JSON.stringify({
        cap: [guard.VRAM_CAP_MIB, gov.VRAM_CAP_MIB, kpi.vramCapMib],
        exact: guard.checkMemoryCaps({ vramUsedGib: cap / 1024 }).ok,
        over: guard.checkMemoryCaps({ vramUsedGib: used }).vramCapExceeded,
        projected: guard.planEvictions({ ramUsedGiB: 12, vramUsedGiB: cap / 1024, vramReqGiB: 1 / 1024 }).code,
        governor: gov.checkInvariants(gov.normalizeTelemetry({ ramUsedGiB: 12, vramUsedGiB: used })).violations,
        telemetry: kpi.capExceeded,
      }));
    `, String(expected)], {
      cwd: new URL('../app/host/server/rx7800xt/', import.meta.url),
      env, encoding: 'utf8',
    });
    assert.deepEqual(JSON.parse(output), {
      cap: [expected, expected, expected],
      exact: true, over: true, projected: 'vram_cap_exceeded',
      governor: ['vram_cap_exceeded'], telemetry: true,
    }, JSON.stringify(env));
  }
});
