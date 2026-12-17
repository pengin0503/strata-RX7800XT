#!/usr/bin/env python3
"""Invariants and runtime verification for R60 Stream 10:
RX 7800 XT Linux ROCm telemetry, native control (spawn/models/health),
multi-turn execution (index-turns), and agent-bridge optimizations.
"""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

OWNED_MJS_FILES = [
    "app/host/server/rx7800xt/linux-rocm-telemetry.mjs",
    "app/host/server/native-control-spawn.mjs",
    "app/host/server/native-control-models.mjs",
    "app/host/server/native-control-health.mjs",
    "app/host/server/index-turns.mjs",
    "app/host/server/agent/agent-bridge.mjs",
]


def run_node_esm(script: str) -> dict:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node ESM probe failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip())


class TestRx7800XtHostRocmControlBridgeInvariants(unittest.TestCase):
    def test_node_syntax_check_all_owned_mjs(self):
        for rel in OWNED_MJS_FILES:
            full = REPO_ROOT / rel
            self.assertTrue(full.is_file(), f"Missing owned file: {rel}")
            proc = subprocess.run(
                ["node", "--check", str(full)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"node --check failed for {rel}: {proc.stderr}",
            )

    def test_linux_rocm_telemetry_invariants_and_runtime(self):
        src = (REPO_ROOT / "app/host/server/rx7800xt/linux-rocm-telemetry.mjs").read_text(encoding="utf-8")
        # Frozen bounds & sysfs path cache & single-chunk buffer fast-path
        self.assertIn("BOUNDS_TEMP_MC", src)
        self.assertIn("SYSFS_DEVICE_PATHS_CACHE", src)
        self.assertIn("SYSFS_HWMON_PATHS_CACHE", src)
        self.assertIn("cachedRocmCliEnv", src)
        self.assertIn("stdoutChunks.length === 1", src)
        self.assertIn("trimmed.startsWith('MemTotal:')", src)

        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "device"
            dev.mkdir()
            (dev / "mem_info_vram_total").write_text(str(16 * 1024**3) + "\n", encoding="utf-8")
            (dev / "mem_info_vram_used").write_text(str(4 * 1024**3) + "\n", encoding="utf-8")
            (dev / "gpu_busy_percent").write_text("42\n", encoding="utf-8")
            (dev / "pp_dpm_sclk").write_text("0: 500Mhz\n1: 2124Mhz *\n", encoding="utf-8")

            meminfo = Path(tmp) / "meminfo"
            meminfo.write_text(
                "MemTotal:       33554432 kB\n"
                "MemFree:        10000000 kB\n"
                "MemAvailable:   25165824 kB\n"
                "SwapCached:            0 kB\n"
                "SwapTotal:       8388608 kB\n"
                "SwapFree:        8388608 kB\n",
                encoding="utf-8",
            )

            probe = f"""
            import {{
              parseStrictNumber,
              readSysfsGpuMetrics,
              readProcMeminfo,
              parseAmdSmiJson,
              computePowerEfficiency,
            }} from './app/host/server/rx7800xt/linux-rocm-telemetry.mjs';

            const sysfs = await readSysfsGpuMetrics({json.dumps(str(dev))});
            const mem = await readProcMeminfo({json.dumps(str(meminfo))});
            const smi = parseAmdSmiJson(JSON.stringify([{{
              bdf: '0000:03:00.0',
              device_id: '0x747e',
              temperature: {{ edge: {{ value: 52, unit: 'C' }}, hotspot: {{ value: 65, unit: 'C' }}, mem: {{ value: 70, unit: 'C' }} }},
              power: {{ socket_power: {{ value: 185.5, unit: 'W' }} }},
              mem_usage: {{ total_vram: {{ value: 16384, unit: 'MB' }}, used_vram: {{ value: 6144, unit: 'MB' }} }},
              usage: {{ gfx_activity: {{ value: 88 }} }},
            }}]));
            const eff = computePowerEfficiency({{ powerW: 185.5, tokensPerSec: 120 }});
            console.log(JSON.stringify({{
              negZero: Object.is(parseStrictNumber(-0), 0),
              nanNull: parseStrictNumber(NaN) === null,
              naNull: parseStrictNumber('N/A') === null,
              sysfs,
              mem,
              smi,
              eff,
            }}));
            """
            res = run_node_esm(probe)
            self.assertTrue(res["negZero"])
            self.assertTrue(res["nanNull"])
            self.assertTrue(res["naNull"])
            self.assertIsNone(res["sysfs"]["hwmonDir"])
            self.assertEqual(res["sysfs"]["vramUsedMiB"], 4096)
            self.assertEqual(res["sysfs"]["vramTotalMiB"], 16384)
            self.assertEqual(res["sysfs"]["gpuBusyPercent"], 42)
            self.assertEqual(res["sysfs"]["sclkMhz"], 2124)
            self.assertTrue(res["mem"]["zeroSsdCompliant"])
            self.assertEqual(res["mem"]["swapUsedMiB"], 0)
            self.assertEqual(res["smi"]["tMemC"], 70)
            self.assertEqual(res["smi"]["powerW"], 185.5)
            self.assertGreater(res["eff"]["tokensPerSecPerWatt"], 0.6)

    def test_native_control_spawn_invariants_and_runtime(self):
        src = (REPO_ROOT / "app/host/server/native-control-spawn.mjs").read_text(encoding="utf-8")
        self.assertIn("DIR_EXISTS_CACHE", src)
        self.assertIn("let flushed = false;", src)
        self.assertIn("const stdoutDecoder = new StringDecoder('utf8');", src)

        probe = """
        import { EventEmitter } from 'node:events';
        import { linuxRocmEnv, attachStreamLines } from './app/host/server/native-control-spawn.mjs';

        const env = linuxRocmEnv({
          PATH: '/usr/bin',
          GPU_MAX_HW_QUEUES: '4',
          HSA_OVERRIDE_GFX_VERSION: '11.0.0',
          STRATA_VRAM_CAP_MIB: '15872',
        }, { backend: 'hip' });

        const stream = new EventEmitter();
        const received = [];
        attachStreamLines(stream, (lines) => received.push(...lines));
        stream.emit('data', Buffer.from('line1\\npartial'));
        stream.emit('end');
        stream.emit('close');

        console.log(JSON.stringify({
          hasQueues: 'GPU_MAX_HW_QUEUES' in env,
          hasOverride: 'HSA_OVERRIDE_GFX_VERSION' in env,
          vramCap: env.STRATA_VRAM_CAP_MIB,
          safeCap: env.STRATA_HIP_SAFE_CAP_MIB,
          hipGraph: env.STRATA_HIP_GRAPH,
          received,
        }));
        """
        res = run_node_esm(probe)
        self.assertFalse(res["hasQueues"])
        self.assertFalse(res["hasOverride"])
        self.assertEqual(res["vramCap"], "15872")
        self.assertEqual(res["safeCap"], "15872")
        self.assertEqual(res["hipGraph"], "1")
        # Idempotent flush ensures 'partial' is emitted once even when both end and close fire
        self.assertEqual(res["received"], ["line1", "partial"])

    def test_native_control_models_invariants_and_runtime(self):
        src = (REPO_ROOT / "app/host/server/native-control-models.mjs").read_text(encoding="utf-8")
        self.assertIn("function clonePlainJson(", src)
        self.assertIn("function deepEqualJson(", src)
        self.assertIn("function hasBusyRequestForModel(", src)

        probe = """
        import {
          withoutVisionFlag,
          normalizeLoadArgs,
          applyGpuSelection,
        } from './app/host/server/native-control-models.mjs';

        const stripped = withoutVisionFlag(['--ctx', '32768', '--vision', 'gpu', '--kv', 'k8v4']);
        const orig = { model: 'qwen4', gpuRoles: { 0: 'main' }, values: { ctx: 32768, nested: [1, 2] } };
        const norm = normalizeLoadArgs(orig, 18500);
        orig.gpuRoles[0] = 'off';
        orig.values.nested.push(3);

        const cfg = {};
        applyGpuSelection(cfg, { gpus: [0] }, {}, { hardware: { gpus: [{ index: 0, vendor: 'amd' }] } }, false);
        let rejected = false;
        try {
          applyGpuSelection({}, { gpus: [7] }, {}, { hardware: { gpus: [{ index: 0, vendor: 'amd' }] } }, false);
        } catch { rejected = true; }

        console.log(JSON.stringify({
          stripped,
          normRole: norm.gpuRoles[0],
          normNestedLen: norm.values.nested.length,
          cfgGpu: cfg.gpu,
          rejected,
        }));
        """
        res = run_node_esm(probe)
        self.assertEqual(res["stripped"], ["--ctx", "32768", "--kv", "k8v4"])
        self.assertEqual(res["normRole"], "main")
        self.assertEqual(res["normNestedLen"], 2)
        self.assertEqual(res["cfgGpu"], 0)
        self.assertTrue(res["rejected"])

    def test_native_control_health_invariants_and_runtime(self):
        src = (REPO_ROOT / "app/host/server/native-control-health.mjs").read_text(encoding="utf-8")
        self.assertIn("function clonePublicInstance(", src)
        self.assertIn("function hasBusyRequestForInstance(", src)
        self.assertIn("function hasAnyBusyInstanceRequest(", src)
        self.assertIn("const pollEndpoints = new WeakMap();", src)
        self.assertIn("if (instances.size === 1)", src)

        probe = """
        import {
          formatNativeState,
          createHealthController,
        } from './app/host/server/native-control-health.mjs';

        const inst = {
          id: 'inst-1',
          model: 'qwen4',
          apiModelId: 'qwen4',
          aliases: ['qwen-local'],
          status: 'ready',
          port: 18500,
          key: 'secret-key',
          configPath: '/tmp/secret.json',
          fingerprint: 'abc',
          mcpServers: {},
          loadArgs: { model: 'qwen4' },
          lastFullRequestsTotal: 1,
          lastMcp: { tools: [] },
          pollTicks: 3,
          metrics: { totals: { requests: 1 }, live: { state: 'idle' }, requests: [{ time: 100 }] },
        };
        const instances = new Map([['inst-1', inst]]);
        const jobs = new Map();
        for (let i = 0; i < 15; i++) jobs.set(`j-${i}`, { id: `j-${i}`, state: 'done', process: { pid: i } });

        const state = formatNativeState({
          snapshot: { available: true, hardware: { gpus: [] } },
          everRead: true,
          failedReads: 0,
          readTries: 3,
          preferences: {},
          modelsDirectory: null,
          diskSpace: () => null,
          sourceMeta: () => ({ fields: [], responses: true }),
          instances,
          defaultId: 'inst-1',
          stoppedForUpdate: null,
          jobs,
          packaged: false,
          control: {},
          previousEngine: () => false,
          dflash2Capabilities: {},
        });

        // Mutate returned state to verify deep clone isolation
        state.instances[0].metrics.requests.push({ time: 999 });

        const fetchedUrls = [];
        const ctrl = createHealthController({
          directory: '/tmp',
          fetcher: async (url) => {
            fetchedUrls.push(url);
            return {
              ok: true,
              text: async () => url.endsWith('/mcp')
                ? JSON.stringify({ tools: ['read'] })
                : JSON.stringify({ totals: { requests: 2 }, live: { state: 'idle' }, requests: [{ time: 200 }] }),
            };
          },
          control: {},
          requests: () => [{ instanceId: 'inst-1', state: 'generating' }],
          instances,
          processes: new Map(),
          jobs,
          getDefaultId: () => 'inst-1',
          setDefaultId: () => {},
          isClosing: () => false,
          emit: () => {},
          getState: () => state,
          onPower: () => {},
        });

        await ctrl.poll();
        const resolvedByAlias = ctrl.resolveInstance('qwen-local').id;
        const resolvedEmpty = ctrl.resolveInstance('').id;
        const active = ctrl.hasActiveWork();

        console.log(JSON.stringify({
          strippedKey: !('key' in state.instances[0]),
          strippedConfigPath: !('configPath' in state.instances[0]),
          strippedPollTicks: !('pollTicks' in state.instances[0]),
          isolatedRequestsLen: inst.metrics.requests.length,
          jobsLen: state.jobs.length,
          firstJobId: state.jobs[0].id,
          strippedJobProcess: !('process' in state.jobs[0]),
          fetchedUrls,
          resolvedByAlias,
          resolvedEmpty,
          active,
        }));
        """
        res = run_node_esm(probe)
        self.assertTrue(res["strippedKey"])
        self.assertTrue(res["strippedConfigPath"])
        self.assertTrue(res["strippedPollTicks"])
        self.assertEqual(res["jobsLen"], 12)
        self.assertEqual(res["firstJobId"], "j-3")
        self.assertTrue(res["strippedJobProcess"])
        self.assertEqual(res["resolvedByAlias"], "inst-1")
        self.assertEqual(res["resolvedEmpty"], "inst-1")
        self.assertTrue(res["active"])
        self.assertIn("http://127.0.0.1:18500/metrics", res["fetchedUrls"][0])

    def test_index_turns_and_agent_bridge_invariants(self):
        turns_src = (REPO_ROOT / "app/host/server/index-turns.mjs").read_text(encoding="utf-8")
        bridge_src = (REPO_ROOT / "app/host/server/agent/agent-bridge.mjs").read_text(encoding="utf-8")

        # index-turns.mjs invariants
        self.assertIn("computeSkillsSyncFingerprint", turns_src)
        self.assertIn("MAX_CONSOLIDATE_TEXT_CHARS", turns_src)
        self.assertIn("EMPTY_STRING_ARRAY", turns_src)
        self.assertIn("assistantTextChunks", turns_src)
        self.assertIn("Array.isArray(history) && history.length ? historyWithSkills(", turns_src)

        # agent-bridge.mjs invariants
        self.assertIn("let singleSubscriber = null;", bridge_src)
        self.assertIn("function hasPendingFor(chatId)", bridge_src)
        self.assertIn("const bySession = new Map();", bridge_src)
        self.assertIn("turn.follow = null;", bridge_src)
        self.assertIn("child.stopDeadline = null;", bridge_src)
        self.assertNotIn("[c?.last, ...(c?.woken ?? [])]", bridge_src)
        self.assertNotIn("[...(c.woken ?? []).filter(", bridge_src)


if __name__ == "__main__":
    unittest.main()
