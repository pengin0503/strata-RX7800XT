#!/usr/bin/env python3
"""Invariants and Node ESM behavioral tests for R55 Stream 2:
Desktop Native Control, Engine Spawn, Health Probes & Model Registry.

Covers:
  - app/host/server/native-control.mjs
  - app/host/server/native-control-spawn.mjs
  - app/host/server/native-control-health.mjs
  - app/host/server/native-control-models.mjs
"""

from __future__ import annotations

import os
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(os.environ.get("STRATA_WORK_ROOT", str(Path(__file__).resolve().parent.parent)))
SERVER_DIR = ROOT / "app" / "host" / "server"
OWNED_MODULES = (
    "native-control.mjs",
    "native-control-spawn.mjs",
    "native-control-health.mjs",
    "native-control-models.mjs",
)


class HostNativeControlInvariantsTest(unittest.TestCase):
    _BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';
import { readFileSync as __readFileSync } from 'node:fs';
import { join as __join } from 'node:path';

const __targetDir = process.argv[1];
const __ownedModules = JSON.parse(process.argv[2]);
const __results = {
  syntax: {},
  esm_runtime: { ok: false, error: null },
};

for (const __name of __ownedModules) {
  const __fullPath = __join(__targetDir, __name);
  try {
    const __code = __readFileSync(__fullPath, 'utf8');
    new vm.SourceTextModule(__code, { identifier: __fullPath });
    __results.syntax[__name] = { ok: true, error: null };
  } catch (__err) {
    __results.syntax[__name] = {
      ok: false,
      error: __err && __err.stack ? __err.stack : String(__err),
    };
  }
}

try {
  const serverDir = process.argv[1];
  const modUrl = name => pathToFileURL(`${serverDir}/${name}`).href;

  const spawnMod = await import(modUrl('native-control-spawn.mjs'));
  const healthMod = await import(modUrl('native-control-health.mjs'));
  const modelsMod = await import(modUrl('native-control-models.mjs'));
  const ctrlMod = await import(modUrl('native-control.mjs'));

  const tmpBase = mkdtempSync(join(tmpdir(), 'strata-r55-s2-'));
  try {
    // -------------------------------------------------------------------------
    // 1. Export parity across all 4 modules
    // -------------------------------------------------------------------------
    assert.deepEqual(Object.keys(spawnMod).sort(), [
      'LINUX_ROCM_RX7800XT_DEFAULTS',
      'attachStreamLines',
      'createMcpClient',
      'createUpdateRunner',
      'executeCommand',
      'freePort',
      'linuxRocmCapEnv',
      'linuxRocmEnv',
      'safeReadJson',
      'sleep',
      'spawnProgramProcess',
      'startPackagedInstance',
      'stopProcessGracefully',
      'terminateProcess',
    ]);
    assert.deepEqual(Object.keys(healthMod).sort(), [
      'buildHardwareSummary',
      'busy',
      'createDiskSpaceCache',
      'createHealthController',
      'createJobLifecycle',
      'createSourceMetaCache',
      'createStartWaitHelper',
      'exitCodeText',
      'followsRuntimeCeiling',
      'formatNativeState',
      'humanStartError',
      'inspectInstalledEntry',
      'makeAutotuneLauncher',
      'mapPackagedStatusModels',
      'prepareLoadSlot',
      'readDraftingNote',
      'restoreSavedJobs',
      'startAutotuneRun',
      'validateOperation',
      'waitForHealthReady',
    ]);
    assert.deepEqual(Object.keys(modelsMod).sort(), [
      'applyGpuSelection',
      'autoChoice',
      'createDraftingHelpers',
      'createModelConfigManager',
      'createModelsFolderManager',
      'createPicturesManager',
      'createPreferencesStore',
      'finalizeLaunchConfig',
      'markLocalFilesOnDisk',
      'normalizeLoadArgs',
      'ownFilesDataFolder',
      'repairControlPaths',
      'retiredDeepSeek',
      'safeId',
      'savedKv',
      'withoutVisionFlag',
    ]);
    assert.deepEqual(Object.keys(ctrlMod).sort(), [
      'DRAFTER_DOWNLOAD_SUMMARY',
      'ENGINE_NOT_RECOGNISED',
      'MTP_OFFLINE_NOTE',
      'createNativeControl',
      'drafterDownloadStart',
      'drafterProgress',
      'markLocalFilesOnDisk',
    ]);

    // -------------------------------------------------------------------------
    // 2. native-control-spawn.mjs
    // -------------------------------------------------------------------------
    {
      const bomPath = join(tmpBase, 'bom.json');
      writeFileSync(bomPath, '\uFEFF{"ok":true,"n":7}', 'utf8');
      assert.deepEqual(spawnMod.safeReadJson(bomPath, {}), { ok: true, n: 7 });
      const arrPath = join(tmpBase, 'arr.json');
      writeFileSync(arrPath, '[1,2,3]', 'utf8');
      assert.deepEqual(spawnMod.safeReadJson(arrPath, {}), {});
      assert.deepEqual(spawnMod.safeReadJson(arrPath, []), [1, 2, 3]);
      assert.deepEqual(spawnMod.safeReadJson(join(tmpBase, 'missing.json'), { a: 1 }), { a: 1 });

      assert.deepEqual(spawnMod.linuxRocmCapEnv({}, false), {});
      assert.deepEqual(spawnMod.linuxRocmCapEnv({}, true), {
        STRATA_VRAM_CAP_MIB: '15360',
        STRATA_HIP_SAFE_CAP_MIB: '15360',
      });
      assert.deepEqual(
        spawnMod.linuxRocmCapEnv({ STRATA_VRAM_CAP_MIB: '16000', STRATA_HIP_SAFE_CAP_MIB: '14800', STRATA_SAFE_HIP_CAP_MIB: 'bad' }, true),
        { STRATA_VRAM_CAP_MIB: '14800', STRATA_HIP_SAFE_CAP_MIB: '14800' },
      );

      if (process.platform === 'linux') {
        const fakeRocm = join(tmpBase, 'rocm');
        mkdirSync(join(fakeRocm, 'lib'), { recursive: true });
        mkdirSync(join(fakeRocm, 'bin'), { recursive: true });
        const env = spawnMod.linuxRocmEnv({
          ROCM_PATH: fakeRocm,
          LD_LIBRARY_PATH: join(fakeRocm, 'lib'),
          PATH: '/usr/bin',
          GPU_MAX_HW_QUEUES: '8',
          HSA_OVERRIDE_GFX_VERSION: '11.0.0',
          STRATA_HIP_GRAPH: '0',
        }, { backend: 'hip' });
        assert.equal(env.GPU_MAX_HW_QUEUES, undefined);
        assert.equal(env.HSA_OVERRIDE_GFX_VERSION, undefined);
        assert.equal(env.STRATA_HIP_GRAPH, '0');
        assert.equal(env.HIP_FORCE_DEV_KERNARG, '1');
        assert.equal(env.STRATA_VRAM_CAP_MIB, '15360');
        assert.equal(env.LD_LIBRARY_PATH, join(fakeRocm, 'lib'));
        assert.ok(env.PATH.includes(join(fakeRocm, 'bin')));
      }

      // freePort skips used ports in instances Map
      const portInstances = new Map([['a', { port: 28500 }], ['b', { port: 28501 }]]);
      const pickedPort = await spawnMod.freePort(undefined, () => ({ port: 28500 }), portInstances);
      assert.ok(pickedPort >= 28502 && pickedPort <= 28520);

      // createMcpClient: batched JSON-RPC framing & O(1) definitionNames lookup
      const fakeChild = new EventEmitter();
      fakeChild.stdout = new EventEmitter();
      fakeChild.stderr = new EventEmitter();
      fakeChild.stdin = new EventEmitter();
      fakeChild.stdin.destroyed = false;
      fakeChild.stdin.writableEnded = false;
      fakeChild.stdin.end = () => { fakeChild.stdin.writableEnded = true; };
      fakeChild.kill = () => {};
      fakeChild.stdin.write = data => {
        const msg = JSON.parse(String(data).trim());
        if (msg.method === 'initialize') {
          queueMicrotask(() => {
            fakeChild.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { ok: true } }) + '\n'));
          });
        } else if (msg.method === 'tools/list') {
          queueMicrotask(() => {
            fakeChild.stdout.emit('data', Buffer.from(
              '\n' + JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { tools: [{ name: 'strata_models' }] } }) + '\n',
            ));
          });
        } else if (msg.method === 'tools/call') {
          queueMicrotask(() => {
            // Send garbage + valid response in a single batched chunk
            fakeChild.stdout.emit('data', Buffer.from(
              'not-json\n' +
              JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { structuredContent: { ok: true, tool: msg.params.name } } }) +
              '\n',
            ));
          });
        }
        return true;
      };
      const mcp = spawnMod.createMcpClient({
        packaged: false,
        control: null,
        spawnProcess: () => fakeChild,
        mcpIdleMs: 0,
        repo: () => tmpBase,
        python: () => ({ command: 'python3', args: [] }),
        modelPort: () => ({ port: null }),
        currentModelsFolder: () => null,
        jobs: new Map(),
        isClosing: () => false,
        append: () => {},
        setSnapshotError: () => {},
        updateLog: () => {},
      });
      const mcpRes = await mcp.mcpCall('strata_models', {});
      assert.deepEqual(mcpRes, { ok: true, tool: 'strata_models' });
      await assert.rejects(() => mcp.mcpCall('nonexistent_tool', {}), /does not support nonexistent_tool/);
      mcp.disconnect();
    }

    // -------------------------------------------------------------------------
    // 3. native-control-health.mjs
    // -------------------------------------------------------------------------
    {
      assert.equal(healthMod.busy([{ state: 'idle' }]), false);
      assert.equal(healthMod.busy([{ state: 'queued' }]), true);
      assert.equal(healthMod.busy([{ state: 'generating' }]), true);

      assert.equal(healthMod.followsRuntimeCeiling('a = 1\r\n"start wait": runtime.MAX_START_WAIT\r\n', '"start wait"'), true);
      assert.equal(healthMod.followsRuntimeCeiling('"start wait": min(600, runtime.MAX_START_WAIT)\n', '"start wait"'), false);
      assert.equal(healthMod.followsRuntimeCeiling('no marker here\n', '"start wait"'), false);

      // inspectInstalledEntry single-pass args extraction
      const nativeModelFile = join(tmpBase, 'custom_dir', 'foo.gguf');
      mkdirSync(join(tmpBase, 'custom_dir'), { recursive: true });
      writeFileSync(nativeModelFile, 'x');
      const instMap = new Map([['i1', { model: 'qwen-test', status: 'ready', vision: true }]]);
      const inspected = healthMod.inspectInstalledEntry(
        { model: 'qwen-test', disk_gb: 9.5 },
        { args: ['--native', nativeModelFile, '--resident-experts', '--pack', join(tmpBase, 'packs', 'p1')] },
        { data_folder: tmpBase },
        instMap,
      );
      assert.equal(inspected.ownGgufDir, join(tmpBase, 'custom_dir'));
      assert.equal(inspected.runDataFolder, tmpBase);
      assert.equal(inspected.lowRamMode, 'resident');
      assert.equal(inspected.visionEnabled, true);

      // mapPackagedStatusModels
      const mapped = healthMod.mapPackagedStatusModels(
        {
          models: [
            {
              id: 'm1',
              source_config: '/tmp/strata-m1.json',
              name: 'Model 1',
              component_status: 'missing_or_invalid',
              missing: [{ part: 'vision/mmproj' }],
              issue_codes: ['COMPONENT_MISSING'],
            },
            { id: 'bad', source_config: '/tmp/strata-bad.json', component_status: 'invalid' },
          ],
        },
        { installed: { models: [{ model: 'm1', disk_gb: 12.3, parts_missing: 0 }] } },
      );
      assert.equal(mapped.length, 1);
      assert.equal(mapped[0].ready, true);
      assert.equal(mapped[0].picturesMissing, true);
      assert.equal(mapped[0].diskGb, 12.3);

      // waitForHealthReady: cancels non-OK body and wakes immediately on abort
      let cancelledBodies = 0;
      const job = { state: 'running', abort: new AbortController() };
      const t0 = Date.now();
      const waitPromise = healthMod.waitForHealthReady({
        fetcher: async () => {
          setTimeout(() => { job.state = 'cancelled'; job.abort.abort(); }, 30);
          return { ok: false, body: { cancel: async () => { cancelledBodies++; } } };
        },
        control: null,
        instance: { port: 18500, status: 'loading' },
        key: 'k',
        job,
        emit: () => {},
      });
      const waitOutcome = await waitPromise;
      assert.equal(waitOutcome, 'cancelled');
      assert.equal(cancelledBodies, 1);
      assert.ok(Date.now() - t0 < 800, 'abortable sleep should wake promptly without waiting 1200ms');

      // createHealthController: poll merge + resolveInstance precedence
      const healthInstances = new Map([
        ['inst-1', { id: 'inst-1', apiModelId: 'model-a', aliases: ['shared', 'only-a'], status: 'ready', port: 18501, key: 'k1', metrics: null }],
        ['inst-2', { id: 'inst-2', apiModelId: 'model-b', aliases: ['shared'], status: 'ready', port: 18502, key: 'k2', metrics: null }],
      ]);
      let pollStep = 0;
      const hc = healthMod.createHealthController({
        directory: tmpBase,
        fetcher: async url => {
          if (url.endsWith('/mcp')) return { ok: false, body: { cancel: async () => {} } };
          pollStep++;
          return {
            ok: true,
            text: async () => JSON.stringify({
              totals: { requests: 2 },
              live: { state: 'idle' },
              requests: pollStep <= 2
                ? [{ time: 100, id: 'old' }, { time: 200, id: 'mid' }]
                : [{ time: 200, id: 'mid2' }, { time: 300, id: 'new' }],
            }),
          };
        },
        control: null,
        requests: () => [],
        instances: healthInstances,
        processes: new Map(),
        jobs: new Map(),
        getDefaultId: () => 'inst-1',
        setDefaultId: () => {},
        isClosing: () => false,
        emit: () => {},
        getState: () => ({}),
        onPower: () => {},
      });
      assert.equal(hc.resolveInstance('inst-1').id, 'inst-1');
      assert.equal(hc.resolveInstance('model-b').id, 'inst-2');
      assert.equal(hc.resolveInstance('only-a').id, 'inst-1');
      assert.throws(() => hc.resolveInstance('shared'), /more than one instance/);
      await hc.poll();
      await hc.poll();
      assert.deepEqual(healthInstances.get('inst-1').metrics.requests.map(r => r.time), [200, 300, 100]);
    }

    // -------------------------------------------------------------------------
    // 4. native-control-models.mjs
    // -------------------------------------------------------------------------
    {
      assert.equal(modelsMod.safeId('qwen3-8b'), true);
      assert.equal(modelsMod.safeId('../escape'), false);
      assert.equal(modelsMod.retiredDeepSeek({ arch: 'deepseek_v3' }), true);
      assert.equal(modelsMod.retiredDeepSeek({ arch: 'qwen4exp' }), false);
      assert.deepEqual(modelsMod.withoutVisionFlag(['--vision', 'gpu', '--ctx', '8192']), ['--ctx', '8192']);

      // markLocalFilesOnDisk with single readdirSync + .part exclusion
      const modelsRoot = join(tmpBase, 'models_root');
      const inkDir = join(modelsRoot, 'inkling-2-mini');
      mkdirSync(inkDir, { recursive: true });
      writeFileSync(join(inkDir, 'Inkling-2-Mini-SQ-10.strata'), Buffer.alloc(0));
      const cat = {
        families: [{ family: 'inkling-2-mini', sizes: [{ model: 'SQ-10', id: 'inkling-sq10' }] }],
      };
      const marked = modelsMod.markLocalFilesOnDisk(cat, modelsRoot);
      // Size doesn't match pin (0 != 10471526400), so files_on_disk remains undefined
      assert.equal(marked.families[0].sizes[0].files_on_disk, undefined);

      // repairControlPaths skips write when nothing changed, rewrites when stale
      const cfgDir = join(tmpBase, 'cfg_repair');
      const newCtrl = join(tmpBase, 'new', 'control');
      mkdirSync(cfgDir, { recursive: true });
      mkdirSync(join(newCtrl, 'bin'), { recursive: true });
      writeFileSync(join(newCtrl, 'bin', 'tool.py'), '# ok');
      const unchangedPath = join(cfgDir, 'strata-clean.json');
      writeFileSync(unchangedPath, JSON.stringify({ cwd: newCtrl, args: ['--ok'] }));
      const stalePath = join(cfgDir, 'strata-stale.json');
      writeFileSync(stalePath, JSON.stringify({ cwd: join(tmpBase, 'old', 'control'), args: [join(tmpBase, 'old', 'control', 'bin', 'tool.py')] }));
      const written = [];
      modelsMod.repairControlPaths(cfgDir, true, { control: { dir: newCtrl } }, (p, next) => { written.push({ p, next }); });
      assert.equal(written.length, 1);
      assert.equal(written[0].p, stalePath);
      assert.equal(written[0].next.cwd, newCtrl);
      assert.equal(written[0].next.args[0], join(newCtrl, 'bin', 'tool.py'));

      // pictureCard picks highest-VRAM usable GPU
      const pics = modelsMod.createPicturesManager({
        packaged: true,
        control: {},
        repo: () => tmpBase,
        getSnapshot: () => ({
          hardware: {
            engine_vendor: 'amd',
            gpus: [
              { index: 0, vendor: 'amd', vram_gb: 8, arch: 'gfx1100' },
              { index: 1, vendor: 'amd', vram_gb: 16, arch: 'gfx1101' },
              { index: 2, vendor: 'amd', vram_gb: 24, usable: false },
            ],
          },
        }),
        getPreferences: () => ({}),
        modelsDirectory: () => tmpBase,
        nativeDataDirectory: v => v,
        writeModelConfig: () => {},
        recordFile: () => ({}),
        checkedSettingsConfig: () => ({}),
        refresh: async () => {},
        emit: () => {},
        append: () => {},
        PICTURES_WORDS: {},
        PLAIN_PICTURE_CODES: ['offline'],
      });
      assert.deepEqual(pics.pictureCard({}), { vram_gb: 16, make: 'amd', arch: 'gfx1101' });
    }

    // -------------------------------------------------------------------------
    // 5. native-control.mjs (end-to-end packaged refresh + O(1) log ring)
    // -------------------------------------------------------------------------
    {
      const ctrlDir = join(tmpBase, 'ctrl_state');
      const engineDir = join(tmpBase, 'engine_bin');
      const installDir = join(tmpBase, 'install_dir');
      mkdirSync(engineDir, { recursive: true });
      mkdirSync(installDir, { recursive: true });
      writeFileSync(join(engineDir, 'strata-vision'), '#!/bin/sh\n');
      let engineCalls = 0;
      const mockControl = {
        version: '1.0.0-test',
        control: { dir: tmpBase, python: 'python3', cli: 'cli.py' },
        installedModels: async () => ({ install_dir: installDir, models: [] }),
        engine: async () => {
          engineCalls++;
          return { usable: true, backend: 'hip', engine: { version: '10.2', platform: 'linux', backend: 'hip', root: engineDir } };
        },
      };
      const nc = ctrlMod.createNativeControl({
        directory: ctrlDir,
        control: mockControl,
        spawnProcess: () => {
          const c = new EventEmitter();
          c.stdout = new EventEmitter();
          c.stderr = new EventEmitter();
          c.stdin = new EventEmitter();
          c.stdin.write = data => {
            const msg = JSON.parse(String(data).trim());
            if (msg.method === 'initialize') {
              queueMicrotask(() => c.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: {} }) + '\n')));
            } else if (msg.method === 'tools/list') {
              queueMicrotask(() => c.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { tools: [{ name: 'strata_status' }, { name: 'strata_models' }] } }) + '\n')));
            } else if (msg.method === 'tools/call') {
              const payload = msg.params.name === 'strata_models'
                ? { families: [], contexts: [], recommendation: { family: null, model: null } }
                : { installed: { models: [] }, hardware: { gpus: [] } };
              queueMicrotask(() => c.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { structuredContent: payload } }) + '\n')));
            }
            return true;
          };
          c.stdin.end = () => {};
          c.kill = () => {};
          return c;
        },
        mcpIdleMs: 0,
      });
      const st = await nc.refresh(true);
      assert.equal(st.available, true);
      assert.equal(st.visionReader, true);
      // control.engine() should be called ONLY ONCE (inside controlTool), not a second time in refresh()
      assert.equal(engineCalls, 1);
      assert.equal(nc.hasPendingResume(), false);
      await nc.close();
    }

    console.log('ALL_NATIVE_CONTROL_INVARIANTS_OK');
  } finally {
    rmSync(tmpBase, { recursive: true, force: true });
  }
  __results.esm_runtime = { ok: true, error: null };
} catch (__err) {
  __results.esm_runtime = {
    ok: false,
    error: __err && __err.stack ? __err.stack : String(__err),
  };
}

process.stdout.write('\n__BATCH_JSON_START__\n' + JSON.stringify(__results) + '\n__BATCH_JSON_END__\n');
"""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._missing_modules = [
            name for name in OWNED_MODULES if not (SERVER_DIR / name).is_file()
        ]
        proc = subprocess.run(
            [
                "node",
                "--experimental-vm-modules",
                "--no-warnings",
                "--input-type=module",
                "-e",
                cls._BATCHED_NODE_SCRIPT,
                str(SERVER_DIR),
                json.dumps(list(OWNED_MODULES)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        cls._node_proc = proc
        cls._node_results = None
        if proc.returncode == 0:
            start_tag = "__BATCH_JSON_START__\n"
            end_tag = "\n__BATCH_JSON_END__"
            s_idx = proc.stdout.rfind(start_tag)
            e_idx = proc.stdout.rfind(end_tag)
            if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
                cls._node_results = json.loads(
                    proc.stdout[s_idx + len(start_tag) : e_idx]
                )

    def test_node_syntax_check_all_owned_modules(self) -> None:
        for name in OWNED_MODULES:
            path = SERVER_DIR / name
            self.assertTrue(path.is_file(), f"Missing module: {path}")
        self.assertEqual(
            self._node_proc.returncode,
            0,
            f"Batched node invocation failed:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        self.assertIsNotNone(
            self._node_results,
            f"Missing batched JSON output:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        syntax_results = self._node_results["syntax"]
        for name in OWNED_MODULES:
            entry = syntax_results.get(name)
            self.assertIsNotNone(entry, f"Missing syntax result for {name}")
            self.assertTrue(
                entry["ok"],
                f"node syntax check failed for {name}:\n{entry.get('error')}",
            )
    def test_static_optimization_invariants(self) -> None:
        spawn_src = (SERVER_DIR / "native-control-spawn.mjs").read_text(encoding="utf-8")
        self.assertIn("const DIGITS_ONLY_RE =", spawn_src)
        self.assertIn("const STARTUP_WAIT_EXPIRED_RE =", spawn_src)
        self.assertIn("const ACCESS_DENIED_RE =", spawn_src)
        self.assertIn("const OFFICIAL_STRATA_REMOTE_RE =", spawn_src)
        self.assertIn("const CAP_KEYS_SET = new Set(CAP_KEYS);", spawn_src)
        self.assertIn("const LINUX_ROCM_NON_CAP_DEFAULTS = Object.freeze(", spawn_src)
        self.assertIn("usedPorts = new Set();", spawn_src)
        self.assertIn("definitionNames = new Set()", spawn_src)
        self.assertIn("const lastNl = buffer.lastIndexOf('\\n');", spawn_src)
        self.assertNotIn("CAP_KEYS.includes(key)", spawn_src)
        self.assertNotIn("definitions.some(d => d.name === name)", spawn_src)

        health_src = (SERVER_DIR / "native-control-health.mjs").read_text(encoding="utf-8")
        self.assertIn("const HOST_CPU_CORES =", health_src)
        self.assertIn("const RUNTIME_CEILING_REF_RE =", health_src)
        self.assertIn("const LITERAL_600_RE =", health_src)
        self.assertIn("const MAX_START_WAIT_RE =", health_src)
        self.assertIn("const COMPONENT_ISSUE_RE =", health_src)
        self.assertIn("const NVIDIA_RE =", health_src)
        self.assertIn("const BUSY_REQUEST_STATES = new Set(", health_src)
        self.assertIn("const TERMINAL_INSTANCE_STATES = new Set(", health_src)
        self.assertIn("const APP_OWNED_FIELDS_SET = new Set(APP_OWNED_FIELDS);", health_src)
        self.assertIn("const DISK_INVALIDATING_KINDS = new Set(", health_src)
        self.assertIn("const CANCELLABLE_PROCESS_KINDS = new Set(", health_src)
        self.assertIn("function sameGpuPlacement(", health_src)
        self.assertIn("function sleepAbortable(", health_src)
        self.assertNotIn("['queued', 'generating'].includes(", health_src)
        self.assertNotIn("JSON.stringify(i.gpus) === JSON.stringify(placement)", health_src)

        models_src = (SERVER_DIR / "native-control-models.mjs").read_text(encoding="utf-8")
        self.assertIn("const SAVED_KV_FAMILIES = new Set(", models_src)
        self.assertIn("const VALID_KV_VALUES = new Set(", models_src)
        self.assertIn("const ASKED_PICTURES_SET = new Set(", models_src)
        self.assertIn("const MODELS_FOLDER_CHOICES = new Set(", models_src)
        self.assertIn("const SAFE_ID_RE =", models_src)
        self.assertIn("const STRATA_CONFIG_FILE_RE =", models_src)
        self.assertIn("const CONTROL_SUBPATH_RE =", models_src)
        self.assertIn("const STANDALONE_FLAG_RE =", models_src)
        self.assertIn("const JOINED_FLAG_RE =", models_src)
        self.assertIn("const CONTROL_CHAR_RE =", models_src)
        self.assertIn("const sizeCache = new Map();", models_src)
        self.assertNotIn("JSON.stringify(next) !== JSON.stringify(config)", models_src)
        self.assertNotIn("[...path].some(c => c.charCodeAt(0) < 32)", models_src)

        ctrl_src = (SERVER_DIR / "native-control.mjs").read_text(encoding="utf-8")
        self.assertIn("const LOG_RING_CAP = 400;", ctrl_src)
        self.assertIn("const DOWNLOADING_STEP_RE =", ctrl_src)
        self.assertIn("const STRATA_CONFIG_FILE_RE =", ctrl_src)
        self.assertIn("const SINGLE_GPU_INDEX_RE =", ctrl_src)
        self.assertIn("const INSTALL_ALLOWED_KEYS = Object.freeze(", ctrl_src)
        self.assertIn("const PICTURES_WORDS = Object.freeze(", ctrl_src)
        self.assertIn("function findCatalogSizeById(", ctrl_src)
        self.assertIn("function argFlagValue(", ctrl_src)
        self.assertNotIn("logs.shift()", ctrl_src)

    def test_esm_runtime_parity_and_behavior(self) -> None:
        self.assertEqual(
            self._node_proc.returncode,
            0,
            f"Node ESM behavioral test failed:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        self.assertIsNotNone(
            self._node_results,
            f"Missing batched JSON output:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        esm_res = self._node_results["esm_runtime"]
        self.assertTrue(
            esm_res["ok"],
            f"Node ESM behavioral assertions failed:\n{esm_res.get('error')}\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        self.assertIn("ALL_NATIVE_CONTROL_INVARIANTS_OK", self._node_proc.stdout)

if __name__ == "__main__":
    unittest.main()
