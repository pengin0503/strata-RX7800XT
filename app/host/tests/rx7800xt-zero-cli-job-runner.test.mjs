import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import path from 'node:path';

import {
  ZERO_CLI_JOB_TYPES,
  buildJobCommandSpec,
  createZeroCliJobRunner,
} from '../server/rx7800xt/zero-cli-job-runner.mjs';

const WORKSPACE = '/tmp/strata-rx7800xt-test-ws';

function createMockSpawn() {
  const calls = [];
  function spawnImpl(command, args, options) {
    const proc = new EventEmitter();
    proc.stdout = new EventEmitter();
    proc.stderr = new EventEmitter();
    proc.killedSignals = [];
    proc.kill = (signal = 'SIGTERM') => {
      proc.killedSignals.push(signal);
      return true;
    };
    calls.push({ command, args, options, proc });
    return proc;
  }
  return { spawnImpl, calls };
}

function assertEnforcedEnv(spec) {
  assert.equal(spec.envOverrides.STRATA_KV_FP8, '0');
  assert.equal(spec.envOverrides.STRATA_NO_ARENA_THP, '1');
  assert.equal(spec.envOverrides.STRATA_RX7800XT_AUTO_OPT, '1');
}

test('ZERO_CLI_JOB_TYPES is frozen and contains exact 7 types', () => {
  assert.equal(Object.isFrozen(ZERO_CLI_JOB_TYPES), true);
  assert.deepEqual(ZERO_CLI_JOB_TYPES, [
    'lora_merge',
    'super_lora_build',
    'super_lora_verify',
    'super_lora_autotune',
    'apply_patch_gz',
    'rebuild_app',
    'quick_bench',
  ]);
});

test('buildJobCommandSpec covers all 7 allowlisted job types with enforced RX 7800 XT env', () => {
  // 1. lora_merge
  const merge = buildJobCommandSpec(
    'lora_merge',
    {
      loras: [
        { path: 'loras/ja_fix.gguf', scale: 0.7 },
        { path: 'loras/omp_v3.gguf', scale: 0.5 },
        { path: 'loras/disabled.gguf', scale: 0.3, enabled: false },
      ],
      method: 'orthogonal',
      outPath: 'out/merged.gguf',
      outDtype: 'q8_0',
      svdEnergy: 0.98,
    },
    { workspaceRoot: WORKSPACE },
  );
  assert.equal(merge.command, 'python3');
  assert.deepEqual(merge.args, [
    'scripts/mix_lora_merge.py',
    'merge',
    'loras/ja_fix.gguf@0.7',
    'loras/omp_v3.gguf@0.5',
    '-o',
    'out/merged.gguf',
    '--method',
    'orthogonal',
    '--out-dtype',
    'q8_0',
    '--svd-energy',
    '0.98',
  ]);
  assert.equal(merge.cwd, path.resolve(WORKSPACE));
  assert.ok(merge.labelJa.length > 0);
  assertEnforcedEnv(merge);

  // 2. super_lora_build
  const build = buildJobCommandSpec(
    'super_lora_build',
    {
      presetId: 'all_in_one_super_lora',
      method: 'knots',
      normCapRatio: 1.35,
      sparseLayerBoost: 1.15,
      svdEnergy: 0.99,
      outDtype: 'q8_0',
      q8RefineIters: 2,
      pruneThreshold: 0.0001,
      rankBudgetMib: 512,
      outputPath: 'loras/super.gguf',
    },
    { workspaceRoot: WORKSPACE },
  );
  assert.equal(build.command, 'python3');
  assert.deepEqual(build.args, [
    'scripts/mix_lora_tool.py',
    'build-super-lora',
    '--preset',
    'all_in_one_super_lora',
    '--method',
    'knots',
    '--norm-cap-ratio',
    '1.35',
    '--sparse-layer-boost',
    '1.15',
    '--svd-energy',
    '0.99',
    '--out-dtype',
    'q8_0',
    '--q8-refine-iters',
    '2',
    '--prune-threshold',
    '0.0001',
    '--rank-budget-mib',
    '512',
    '-o',
    'loras/super.gguf',
  ]);
  assertEnforcedEnv(build);

  // 3. super_lora_verify
  const verify = buildJobCommandSpec(
    'super_lora_verify',
    { mergedPath: 'loras/super.gguf', osProfile: 'ubuntu_2404_display' },
    { workspaceRoot: WORKSPACE },
  );
  assert.equal(verify.command, 'python3');
  assert.deepEqual(verify.args, [
    'scripts/mix_lora_tool.py',
    'verify-super-lora',
    'loras/super.gguf',
    '--os-profile',
    'ubuntu_2404_display',
  ]);
  assertEnforcedEnv(verify);

  // 4. super_lora_autotune
  const autotune = buildJobCommandSpec(
    'super_lora_autotune',
    { presetId: 'ja_fix_plus_omp_v3', osProfile: 'ubuntu_2404_headless' },
    { workspaceRoot: WORKSPACE },
  );
  assert.equal(autotune.command, 'python3');
  assert.deepEqual(autotune.args, [
    'scripts/bench_mix_lora.py',
    '--auto-tune-super-lora',
    '--preset',
    'ja_fix_plus_omp_v3',
    '--os-profile',
    'ubuntu_2404_headless',
  ]);
  assertEnforcedEnv(autotune);

  // 5. apply_patch_gz
  const patch = buildJobCommandSpec(
    'apply_patch_gz',
    { patchPath: 'patches/update.patch.gz', strip: 1, checkOnly: true },
    { workspaceRoot: WORKSPACE },
  );
  assert.equal(patch.command, 'python3');
  assert.equal(patch.args[0], '-c');
  assert.equal(patch.args[2], path.resolve(WORKSPACE, 'patches/update.patch.gz'));
  assert.equal(patch.args[3], '1');
  assert.equal(patch.args[4], '1');
  assertEnforcedEnv(patch);

  // 6. rebuild_app
  const rebuild = buildJobCommandSpec(
    'rebuild_app',
    { target: 'build' },
    { workspaceRoot: WORKSPACE },
  );
  assert.equal(rebuild.command, 'npm');
  assert.deepEqual(rebuild.args, ['run', 'build']);
  assert.equal(rebuild.cwd, path.resolve(WORKSPACE, 'app', 'host'));
  assertEnforcedEnv(rebuild);

  // 7. quick_bench
  const bench = buildJobCommandSpec(
    'quick_bench',
    { presetId: 'all_in_one_super_lora', osProfile: 'ubuntu_2404_display', runs: 2 },
    { workspaceRoot: WORKSPACE },
  );
  assert.equal(bench.command, 'python3');
  assert.deepEqual(bench.args, [
    'scripts/bench_mix_lora.py',
    '--preset',
    'all_in_one_super_lora',
    '--os-profile',
    'ubuntu_2404_display',
    '--runs',
    '2',
  ]);
  assertEnforcedEnv(bench);
});

test('buildJobCommandSpec rejects unknown job types, shell metachars, traversal, and bad enums', () => {
  assert.throws(
    () => buildJobCommandSpec('rm_rf', {}, { workspaceRoot: WORKSPACE }),
    /Unknown jobType/,
  );

  // Shell metacharacters
  assert.throws(
    () => buildJobCommandSpec('super_lora_verify', { mergedPath: 'a.gguf; id' }, { workspaceRoot: WORKSPACE }),
    /shell metacharacters/,
  );
  assert.throws(
    () => buildJobCommandSpec('super_lora_verify', { mergedPath: '$(whoami).gguf' }, { workspaceRoot: WORKSPACE }),
    /shell metacharacters/,
  );
  assert.throws(
    () => buildJobCommandSpec('apply_patch_gz', { patchPath: 'a.patch.gz && echo pwn' }, { workspaceRoot: WORKSPACE }),
    /shell metacharacters/,
  );

  // Leading hyphen (option injection)
  assert.throws(
    () => buildJobCommandSpec('super_lora_verify', { mergedPath: '--help' }, { workspaceRoot: WORKSPACE }),
    /must not start with '-'/,
  );

  // Path traversal & escape
  assert.throws(
    () => buildJobCommandSpec('super_lora_verify', { mergedPath: '../secret.gguf' }, { workspaceRoot: WORKSPACE }),
    /path traversal/,
  );
  assert.throws(
    () => buildJobCommandSpec('apply_patch_gz', { patchPath: '/etc/evil.patch.gz' }, { workspaceRoot: WORKSPACE }),
    /escapes workspaceRoot/,
  );

  // Extension enforcement for apply_patch_gz
  assert.throws(
    () => buildJobCommandSpec('apply_patch_gz', { patchPath: 'patches/update.diff' }, { workspaceRoot: WORKSPACE }),
    /\.patch\.gz/,
  );

  // Less than 2 LoRAs
  assert.throws(
    () => buildJobCommandSpec('lora_merge', { loras: [{ path: 'a.gguf', scale: 1 }] }, { workspaceRoot: WORKSPACE }),
    /at least 2 active LoRAs/,
  );

  // Invalid enums
  assert.throws(
    () => buildJobCommandSpec('super_lora_autotune', { presetId: 'bad_preset' }, { workspaceRoot: WORKSPACE }),
    /Unsupported presetId/,
  );
  assert.throws(
    () => buildJobCommandSpec('rebuild_app', { target: 'publish' }, { workspaceRoot: WORKSPACE }),
    /Unsupported target/,
  );
});

test('runner executes lifecycle running -> succeeded with shell:false and enforced env', () => {
  const { spawnImpl, calls } = createMockSpawn();
  const runner = createZeroCliJobRunner({ workspaceRoot: WORKSPACE, spawnImpl });

  const initial = runner.startJob('super_lora_verify', { mergedPath: 'loras/super.gguf' });
  assert.equal(initial.status, 'running');
  assert.equal(initial.type, 'super_lora_verify');
  assert.equal(initial.exitCode, null);
  assert.equal(initial.finishedAt, null);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].options.shell, false);
  assert.equal(calls[0].options.env.STRATA_KV_FP8, '0');
  assert.equal(calls[0].options.env.STRATA_NO_ARENA_THP, '1');
  assert.equal(calls[0].options.env.STRATA_RX7800XT_AUTO_OPT, '1');

  calls[0].proc.stdout.emit('data', 'Step 1/4 loading\nProgress 50%\n');
  calls[0].proc.stderr.emit('data', 'warn: mild drift\n');
  calls[0].proc.emit('close', 0);

  const after = runner.getJob(initial.id);
  assert.equal(after.status, 'succeeded');
  assert.equal(after.exitCode, 0);
  assert.ok(after.finishedAt);
  assert.equal(after.progressHint, '50%');
  assert.deepEqual(after.logs, [
    'Step 1/4 loading',
    'Progress 50%',
    'warn: mild drift',
  ]);
  assert.equal(runner.listJobs()[0].id, initial.id);
});

test('runner transitions running -> failed on non-zero exit and spawn error', () => {
  const { spawnImpl, calls } = createMockSpawn();
  const runner = createZeroCliJobRunner({ workspaceRoot: WORKSPACE, spawnImpl });

  const j1 = runner.startJob('rebuild_app', { target: 'build' });
  calls[0].proc.stderr.emit('data', 'vite error');
  calls[0].proc.emit('close', 2);

  const s1 = runner.getJob(j1.id);
  assert.equal(s1.status, 'failed');
  assert.equal(s1.exitCode, 2);
  assert.deepEqual(s1.logs, ['vite error']);

  const j2 = runner.startJob('quick_bench', { runs: 1 });
  calls[1].proc.emit('error', new Error('ENOENT'));

  const s2 = runner.getJob(j2.id);
  assert.equal(s2.status, 'failed');
  assert.equal(s2.exitCode, null);
  assert.ok(s2.logs.some((l) => l.includes('ENOENT')));
});

test('runner caps log ring buffer and job history newest-first', () => {
  const { spawnImpl, calls } = createMockSpawn();
  const runner = createZeroCliJobRunner({
    workspaceRoot: WORKSPACE,
    spawnImpl,
    maxLogLines: 3,
    maxHistory: 2,
  });

  const j1 = runner.startJob('rebuild_app', { target: 'build' });
  calls[0].proc.stdout.emit('data', 'line1\nline2\nline3\nline4\nline5\n');
  calls[0].proc.emit('close', 0);

  assert.deepEqual(runner.getJob(j1.id).logs, ['line3', 'line4', 'line5']);

  const j2 = runner.startJob('rebuild_app', { target: 'typecheck' });
  calls[1].proc.emit('close', 0);

  const j3 = runner.startJob('rebuild_app', { target: 'check' });
  calls[2].proc.emit('close', 0);

  const all = runner.listJobs();
  assert.equal(all.length, 2);
  assert.equal(all[0].id, j3.id);
  assert.equal(all[1].id, j2.id);
  assert.equal(runner.getJob(j1.id), null);
});

test('cancelJob sends SIGTERM, marks canceled, and ignores subsequent close', () => {
  const { spawnImpl, calls } = createMockSpawn();
  const runner = createZeroCliJobRunner({ workspaceRoot: WORKSPACE, spawnImpl });

  assert.equal(runner.cancelJob('nonexistent'), null);

  const job = runner.startJob('super_lora_autotune', { presetId: 'all_in_one_super_lora' });
  const canceled = runner.cancelJob(job.id);
  assert.equal(canceled.status, 'canceled');
  assert.ok(canceled.finishedAt);
  assert.deepEqual(calls[0].proc.killedSignals, ['SIGTERM']);

  calls[0].proc.emit('close', 143);
  const finalSnap = runner.getJob(job.id);
  assert.equal(finalSnap.status, 'canceled');
  assert.equal(finalSnap.exitCode, 143);
});
