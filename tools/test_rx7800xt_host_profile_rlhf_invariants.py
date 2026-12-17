#!/usr/bin/env python3
"""Compact invariant tests for R56 Stream 10 (Desktop Host: profile, local-rlhf, orchestrator, wddm-vram-supervisor).

Runs a single batched `node --input-type=module` probe in setUpClass (<0.3s total).
"""

import json
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

NODE_PROBE_SCRIPT = r"""
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const root = process.argv[1];
const imp = (rel) => import(pathToFileURL(path.join(root, rel)).href);

const [profileMod, rlhfMod, orchMod, wddmMod] = await Promise.all([
  imp('app/host/server/agent/profile.mjs'),
  imp('app/host/server/local-rlhf.mjs'),
  imp('app/host/server/local-rlhf-orchestrator.mjs'),
  imp('app/host/server/wddm-vram-supervisor.mjs'),
]);

const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'r56-s10-'));
const out = {};

try {
  // 1) agent/profile.mjs
  const skillsDir = path.join(tmpRoot, 'skills');
  fs.mkdirSync(path.join(skillsDir, 'disabled-skill'), { recursive: true });
  fs.writeFileSync(path.join(skillsDir, 'disabled-skill', 'SKILL.md'), '---\ndisable-model-invocation: true\n---\n# Skip\n');
  const skipped = [];
  const mcpEnv = {};
  const rows = profileMod.mcpRows({
    good_stdio: { command: 'node', args: ['a.js'], env: { API_TOKEN: 's3cr3t' }, timeoutSec: 12 },
    good_http: { url: 'http://127.0.0.1:9000/mcp', headers: { Authorization: 'Bearer tok' } },
    'bad name!': { command: 'node' },
    no_addr: {},
    'good-stdio': { command: 'node' },
  }, mcpEnv, skipped);
  const notices = profileMod.mcpSkippedNotices(skipped);

  const profDisabledSkills = profileMod.buildProfile({
    local: [{ id: 'loc1', label: 'RX7800XT', baseUrl: 'http://127.0.0.1:8080/v1', modelId: 'qwen4-32b', context: 65536, key: 'loc-secret', slots: 2 }],
    connections: [{
      id: 'or1', name: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1', protocol: 'openai-chat',
      apiKey: 'or-secret-xyz', models: [{ id: 'deepseek/r1', reasoning: true, contextMax: 131072 }],
    }],
    proxyBase: 'http://127.0.0.1:4100/shape',
    skillsDir,
  });

  fs.mkdirSync(path.join(skillsDir, 'enabled-skill'), { recursive: true });
  fs.writeFileSync(path.join(skillsDir, 'enabled-skill', 'SKILL.md'), '---\nname: enabled\n---\n# Hello\n');
  const profEnabledSkills = profileMod.buildProfile({
    local: [{ id: 'loc1', baseUrl: 'http://127.0.0.1:8080/v1', modelId: 'hy4-flash-1', context: 32768 }],
    skillsDir,
  });

  const parsedDisabled = JSON.parse(profDisabledSkills.patch.split('\n').slice(1).join('\n').replace(/!!js ([A-Za-z0-9_.]+)/g, '"@@$1@@"'));
  const parsedEnabled = JSON.parse(profEnabledSkills.patch.split('\n').slice(1).join('\n').replace(/!!js ([A-Za-z0-9_.]+)/g, '"@@$1@@"'));
  const presetDis = parsedDisabled.find((e) => e.id === 'preset-standard');
  const presetEn = parsedEnabled.find((e) => e.id === 'preset-standard');

  out.profile = {
    modeUnknown: profileMod.modeOf('legacy'),
    effortXhigh: profileMod.effortOf('xhigh'),
    localBudget64k: profileMod.localOutputBudget(65536),
    compactionThreshold64k: profileMod.compactionThreshold(65536, profileMod.localOutputBudget(65536)),
    mcpRowCount: rows.length,
    mcpEnvSecretPresent: Object.values(mcpEnv).includes('s3cr3t') && Object.values(mcpEnv).includes('Bearer tok'),
    skippedReasons: notices.map((n) => n.code.split('-')[2]),
    noSecretLeakInPatch: !profDisabledSkills.patch.includes('loc-secret') && !profDisabledSkills.patch.includes('or-secret-xyz'),
    routeLookupLocal: profileMod.routeFor(profDisabledSkills, { instanceId: 'loc1' })?.route ?? null,
    routeLookupApi: profileMod.routeFor(profDisabledSkills, { connectionId: 'or1', modelId: 'deepseek/r1' })?.modelId ?? null,
    shapedCount: Object.keys(profDisabledSkills.shapeTargets).length,
    signatureLen: profDisabledSkills.signature.length,
    toolsSignatureLen: profDisabledSkills.toolsSignature.length,
    disabledSkillToolPresent: JSON.stringify(presetDis).includes('"tool-skill"'),
    enabledSkillToolPresent: JSON.stringify(presetEn).includes('"tool-skill"'),
  };

  // 2) local-rlhf-orchestrator.mjs
  const telemetry = orchMod.createRlhfTelemetryTracker();
  const offTurn = await orchMod.orchestrateRlhfTurn({
    status: { enabled: false },
    prompt: 'hi',
    generateCandidate: async () => 'single-ok',
    telemetry,
  });
  const abTurn = await orchMod.orchestrateRlhfTurn({
    status: { enabled: true, abMode: orchMod.AB_MODE_ALL_TURNS, alphaRlvr: 0.6 },
    prompt: 'code',
    generateCandidate: async ({ label }) => `resp-${label}`,
    codeVerifier: async ({ label }) => (label === 'A' ? 1.0 : 0.0),
    jaScorer: async ({ label }) => (label === 'A' ? 0.8 : 0.9),
    telemetry,
  });
  const bonTurn = await orchMod.orchestrateRlhfTurn({
    status: { enabled: true, abMode: orchMod.AB_MODE_ALL_TURNS },
    prompt: 'bon',
    useAdaptiveBon: true,
    pairCount: 5,
    generateBatch: async ({ seeds }) => seeds.map((s, i) => `cand-${i}-${s}`),
    rewardScorer: async (_c, { index }) => 0.1 * (index + 1),
    telemetry,
  });
  const rsdOff = await orchMod.orchestrateRsdDraftStep({ status: { enabled: false }, draftSegments: ['a'], telemetry });
  const rsdOn = await orchMod.orchestrateRsdDraftStep({
    status: { enabled: true },
    draftSegments: ['good', 'bad'],
    rewardModel: async (seg) => (seg === 'good' ? 0.9 : 0.1),
    acceptThreshold: 0.5,
    refineWithTarget: async (seg) => `${seg}-refined`,
    telemetry,
  });

  const memStore = { activeAdapter: null };
  const goldPromo = orchMod.evaluateAdapterPromotion({ candidateKld: 0.1005, fixedBaselineKld: 0.1, adapterId: 'a-gold', store: memStore, telemetry });
  const silverPromo = orchMod.evaluateAdapterPromotion({ candidateKld: 0.103, fixedBaselineKld: 0.1, adapterId: 'a-silver', store: memStore, telemetry });
  const rejectPromo = orchMod.evaluateAdapterPromotion({ candidateKld: 0.11, fixedBaselineKld: 0.1, adapterId: 'a-bad', store: memStore, telemetry });
  const snap = telemetry.snapshot({ enabled: true, pairCount: 5 });

  out.orchestrator = {
    offRunAb: offTurn.runAb,
    offDeltaKld: offTurn.deltaKld,
    abMode: abTurn.mode,
    abRecommended: abTurn.autoHint.recommended,
    abBadgesA: abTurn.candidateA.badges,
    bonMode: bonTurn.mode,
    bonN: bonTurn.bonMeta.n,
    bonDeltaKld: bonTurn.bonMeta.baseWeightDeltaKld,
    rsdOffEnabled: rsdOff.enabled,
    rsdOnAccepted: rsdOn.acceptedCount,
    rsdOnRefined: rsdOn.refinedCount,
    goldPromoted: goldPromo.promoted && goldPromo.tier === 'GOLD_AUTO_ACCEPT' && !('silverNotice' in goldPromo),
    silverPromoted: silverPromo.promoted && silverPromo.tier === 'SILVER_ACCEPTABLE' && silverPromo.silverNotice === true,
    rejectRolledBack: rejectPromo.promoted === false && rejectPromo.rolledBack === true && memStore.activeAdapter === null,
    telemetryPromos: snap.kld.promotions,
    badgeOff: orchMod.formatKldTierBadge(0.02, { enabled: false }).tier,
  };

  // 3) local-rlhf.mjs
  const rlhfDir = path.join(tmpRoot, 'rlhf-store');
  const store = rlhfMod.createLocalRlhfStore(rlhfDir);
  const initStatus = store.getStatus();
  const blockedVote = store.recordVote({ vote: 'A' });
  store.updateSettings({ enabled: true, minPairsToTrain: 2 });
  const v1 = store.recordVote({ prompt: 'p1', responseA: 'a1', responseB: 'b1', vote: 'A', rlvrScoreA: 1.0, rlvrScoreB: 0.0 });
  const v2 = store.recordVote({ prompt: 'p2', responseA: 'a2', responseB: 'b2', vote: 'B', rlvrScoreA: 0.0, rlvrScoreB: 1.0 });
  // External append to preferences.jsonl must invalidate pairCount cache
  fs.appendFileSync(store.preferencesPath, `${JSON.stringify({ id: 'ext', vote: 'tie' })}\n`, 'utf8');
  const afterExtStatus = store.getStatus();
  // External edit to settings must invalidate settings cache
  fs.writeFileSync(store.settingsPath, JSON.stringify({ enabled: true, autoTest: true, alphaRlvr: 0.75, minPairsToTrain: 2, activeAdapter: 'ext-adp' }), 'utf8');
  const afterExtSettings = store.getSettings();

  // Handler fast-path + endpoints
  const handler = rlhfMod.createLocalRlhfHandler({ store });
  const callHandler = async (method, url, body) => {
    let statusCode = 0;
    let payload = '';
    const res = {
      writableEnded: false,
      destroyed: false,
      writeHead(code) { statusCode = code; },
      end(data) { payload = data; this.writableEnded = true; },
    };
    const handled = await handler({ method, url, body }, res);
    return { handled, statusCode, json: payload ? JSON.parse(payload) : null };
  };
  const nonRlhf = await callHandler('GET', '/api/other/route');
  const httpStatus = await callHandler('GET', '/api/local-rlhf/status?foo=1');
  const httpRollback = await callHandler('POST', '/api/local-rlhf/rollback', {});

  out.rlhf = {
    initEnabled: initStatus.enabled,
    initDeltaKldWhenOff: initStatus.deltaKldWhenOff,
    blockedReason: blockedVote.reason,
    v1Count: v1.pairCount,
    v2Count: v2.pairCount,
    afterExtPairCount: afterExtStatus.pairCount,
    afterExtRewardReady: afterExtStatus.rewardModelReady,
    afterExtAlpha: afterExtSettings.alphaRlvr,
    afterExtAdapter: afterExtSettings.activeAdapter,
    nonRlhfHandled: nonRlhf.handled,
    httpStatusCode: httpStatus.statusCode,
    httpStatusPairCount: httpStatus.json?.pairCount,
    rollbackPrevious: httpRollback.json?.previousAdapter,
    rollbackActive: httpRollback.json?.activeAdapter,
  };

  // 4) wddm-vram-supervisor.mjs
  const supOff = wddmMod.createWddmVramSupervisor({ env: {} });
  const offQuiesce = await supOff.waitForVramQuiescence();
  const offFlight = await supOff.withSingleFlight('o1', async () => 42);

  let sampleIdx = 0;
  const samples = [
    { luid: 'card0:0x747e', dedicatedMiB: 1024, sharedMiB: 16 },
    { luid: 'card0:0x747e', dedicatedMiB: 256, sharedMiB: 32 },
    { luid: 'card0:0x747e', dedicatedMiB: 128, sharedMiB: 16, secondaryDedicatedMiB: 512 },
  ];
  let fetchCalled = false;
  const pidFile = path.join(tmpRoot, 'plamo.pid');
  fs.writeFileSync(pidFile, '99999999\n', 'utf8');
  const supOn = wddmMod.createWddmVramSupervisor({
    env: {
      STRATA_WDDM_VRAM_SUPERVISOR: '1',
      STRATA_WDDM_QUIESCE_SAMPLES: '2',
      STRATA_WDDM_QUIESCE_INTERVAL_MS: '10',
      STRATA_WDDM_QUIESCE_TIMEOUT_MS: '1000',
      STRATA_PLAMO3_STOP_URL: 'http://127.0.0.1:9999/stop',
      STRATA_PLAMO3_PID_FILE: pidFile,
    },
    platform: 'linux',
    fetcher: async () => { fetchCalled = true; return { ok: true }; },
    sampleVramFn: async () => samples[Math.min(sampleIdx++, samples.length - 1)],
    sleepFn: async () => {},
  });
  const order = [];
  await Promise.all([
    supOn.withSingleFlight('a', async () => { order.push('a-start'); await Promise.resolve(); order.push('a-end'); }),
    supOn.withSingleFlight('b', async () => { order.push('b-start'); order.push('b-end'); }),
  ]);
  const qRes = await supOn.waitForVramQuiescence({ reason: 'test', targetModel: 'gemma-4-27b' });
  const stopRes = await supOn.stopPlamo3('switch-to-gemma4');
  await supOn.shutdown();

  out.wddm = {
    offEnabled: supOff.enabled,
    offSkipped: offQuiesce.skipped,
    offFlight,
    singleFlightOrder: order,
    quiescent: qRes.quiescent,
    quiesceSamples: qRes.samples,
    headroomPrimaryWithin: qRes.headroom.withinSafeCap,
    headroomSecondaryCap: qRes.headroom.secondary?.safeCapMiB,
    plamoStopped: stopRes.stopped && fetchCalled && !fs.existsSync(pidFile),
    qwen4Hit: wddmMod.isQwen4Target({ model: 'Qwen4-32B-Instruct' }),
    gemma4Hit: wddmMod.isGemma4Target({ model: 'gemma_4_27b' }),
    gemma4SplitHit: wddmMod.isGemma4Target({ model: 'gemma', arch: '4' }),
    gemma4Miss: wddmMod.isGemma4Target({ model: 'qwen4-14b' }),
  };

  console.log(JSON.stringify(out));
} finally {
  fs.rmSync(tmpRoot, { recursive: true, force: true });
}
"""


class TestRx7800XtHostProfileRlhfInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", NODE_PROBE_SCRIPT, str(REPO_ROOT)],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Batched node probe failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        cls.data = json.loads(proc.stdout)

    def test_profile_invariants(self) -> None:
        p = self.data["profile"]
        self.assertEqual(p["modeUnknown"], "manual")
        self.assertEqual(p["effortXhigh"], "max")
        self.assertEqual(p["localBudget64k"], 19660)
        self.assertGreater(p["compactionThreshold64k"], 0)
        self.assertEqual(p["mcpRowCount"], 2)
        self.assertTrue(p["mcpEnvSecretPresent"])
        self.assertEqual(p["skippedReasons"], ["name", "address", "duplicate"])
        self.assertTrue(p["noSecretLeakInPatch"])
        self.assertEqual(p["routeLookupLocal"], "strata-local")
        self.assertEqual(p["routeLookupApi"], "deepseek/r1")
        self.assertGreaterEqual(p["shapedCount"], 1)
        self.assertEqual(p["signatureLen"], 16)
        self.assertEqual(p["toolsSignatureLen"], 16)
        self.assertFalse(p["disabledSkillToolPresent"])
        self.assertTrue(p["enabledSkillToolPresent"])

    def test_orchestrator_invariants(self) -> None:
        o = self.data["orchestrator"]
        self.assertFalse(o["offRunAb"])
        self.assertEqual(o["offDeltaKld"], 0.0)
        self.assertEqual(o["abMode"], "ab_all_turns")
        self.assertEqual(o["abRecommended"], "A")
        self.assertEqual(o["abBadgesA"], {"codeRlvr": "RLVR PASS", "jaQuality": "JA 80%"})
        self.assertEqual(o["bonMode"], "adaptive_bon")
        self.assertEqual(o["bonN"], 4)
        self.assertEqual(o["bonDeltaKld"], 0.0)
        self.assertFalse(o["rsdOffEnabled"])
        self.assertEqual(o["rsdOnAccepted"], 1)
        self.assertEqual(o["rsdOnRefined"], 1)
        self.assertTrue(o["goldPromoted"])
        self.assertTrue(o["silverPromoted"])
        self.assertTrue(o["rejectRolledBack"])
        self.assertEqual(o["telemetryPromos"], {"gold": 1, "silver": 1, "rejected": 1})
        self.assertEqual(o["badgeOff"], "OFF")

    def test_local_rlhf_store_and_handler_invariants(self) -> None:
        r = self.data["rlhf"]
        self.assertFalse(r["initEnabled"])
        self.assertEqual(r["initDeltaKldWhenOff"], 0.0)
        self.assertEqual(r["blockedReason"], "disabled")
        self.assertEqual(r["v1Count"], 1)
        self.assertEqual(r["v2Count"], 2)
        self.assertEqual(r["afterExtPairCount"], 3)
        self.assertTrue(r["afterExtRewardReady"])
        self.assertAlmostEqual(r["afterExtAlpha"], 0.75)
        self.assertEqual(r["afterExtAdapter"], "ext-adp")
        self.assertFalse(r["nonRlhfHandled"])
        self.assertEqual(r["httpStatusCode"], 200)
        self.assertEqual(r["httpStatusPairCount"], 3)
        self.assertEqual(r["rollbackPrevious"], "ext-adp")
        self.assertIsNone(r["rollbackActive"])

    def test_wddm_vram_supervisor_invariants(self) -> None:
        w = self.data["wddm"]
        self.assertFalse(w["offEnabled"])
        self.assertTrue(w["offSkipped"])
        self.assertEqual(w["offFlight"], 42)
        self.assertEqual(w["singleFlightOrder"], ["a-start", "a-end", "b-start", "b-end"])
        self.assertTrue(w["quiescent"])
        self.assertEqual(w["quiesceSamples"], 2)
        self.assertTrue(w["headroomPrimaryWithin"])
        self.assertEqual(w["headroomSecondaryCap"], 11264)
        self.assertTrue(w["plamoStopped"])
        self.assertTrue(w["qwen4Hit"])
        self.assertTrue(w["gemma4Hit"])
        self.assertTrue(w["gemma4SplitHit"])
        self.assertFalse(w["gemma4Miss"])


if __name__ == "__main__":
    unittest.main()
