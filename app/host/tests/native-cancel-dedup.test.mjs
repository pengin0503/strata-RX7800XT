/**
 * X19 (v0.2.45/46 duplicate job operation suppression): concurrent cancel requests for one job
 * must share a single in-flight cancel (one strata_install cancel / one graceful process stop).
 */
import test from 'node:test';
import assert from 'node:assert/strict';

import { createJobLifecycle } from '../server/native-control-health.mjs';

function makeLifecycle(jobs, { toolCalls = [], toolGate = null } = {}) {
  let emits = 0;
  const lifecycle = createJobLifecycle({
    packaged: true,
    control: {},
    jobs,
    instances: new Map(),
    mcp: { getInstallStart: () => null, stopInstallForQuit: async () => {} },
    tool: async (name, args) => {
      toolCalls.push({ name, args });
      if (toolGate) return toolGate();
      return { summary: 'Cancelled', install: { running: false, exit_code: 0 } };
    },
    emit: () => { emits += 1; },
    getState: () => ({ jobs: [...jobs.values()] }),
    invalidateDiskSpace: () => {},
    disconnect: () => {},
    resetLastRead: () => {},
    refresh: async () => {},
    unload: async () => {},
    setClosing: () => {},
    stopPoll: () => {},
    clearMcpIdle: () => {},
    jobStore: { close: () => {} },
  });
  return { lifecycle, emits: () => emits };
}

test('duplicate install cancel shares one strata_install cancel command', async () => {
  let release;
  const gate = () => new Promise(resolve => { release = resolve; });
  const toolCalls = [];
  const job = { id: 'install-1', kind: 'install', state: 'running', engineAbort: { aborted: false, abort() { this.aborted = true; } } };
  const jobs = new Map([[job.id, job]]);
  const { lifecycle, emits } = makeLifecycle(jobs, { toolCalls, toolGate: gate });

  const first = lifecycle.cancel(job.id);
  const second = lifecycle.cancel(job.id);
  const third = lifecycle.cancel(job.id);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(toolCalls.length, 1, 'only one cancel command is sent');
  assert.deepEqual(toolCalls[0], { name: 'strata_install', args: { cancel: true } });
  assert.equal(job.engineAbort.aborted, true);
  assert.equal(job.state, 'running', 'still in flight until the cancel finishes');

  release({ summary: 'Cancelled', install: { running: false, exit_code: 0 } });
  const results = await Promise.all([first, second, third]);
  assert.equal(job.state, 'cancelled');
  assert.equal(job.summary, 'Stopped. Completed downloads are kept.');
  assert.equal(emits(), 1, 'only one state emission');
  assert.equal(results[0], results[1]);
  assert.equal(results[1], results[2]);

  // Once the cancel has completed, a further cancel still reports "no longer running".
  await assert.rejects(lifecycle.cancel(job.id), /no longer running/);
  assert.equal(toolCalls.length, 1);
});

test('duplicate cancel of a cancellable process waits on one graceful stop', async () => {
  const child = {
    exitCode: null,
    signalCode: null,
    kills: 0,
    listeners: new Map(),
    once(event, fn) { this.listeners.set(event, fn); },
    off(event) { this.listeners.delete(event); },
    kill() {
      this.kills += 1;
      setTimeout(() => { this.exitCode = 0; this.listeners.get('exit')?.(); }, 5);
      return true;
    },
  };
  const job = { id: 'proc-1', kind: 'tune', state: 'running', process: child };
  const jobs = new Map([[job.id, job]]);
  const { lifecycle, emits } = makeLifecycle(jobs);

  await Promise.all([lifecycle.cancel(job.id), lifecycle.cancel(job.id)]);
  assert.equal(job.state, 'cancelled');
  assert.equal(child.kills, 1, 'only one SIGTERM is sent');
  assert.equal(emits(), 1);
});

test('a failed cancel clears the in-flight guard so the operation can be retried', async () => {
  let attempts = 0;
  const toolCalls = [];
  const job = { id: 'install-2', kind: 'install', state: 'running' };
  const jobs = new Map([[job.id, job]]);
  const { lifecycle } = makeLifecycle(jobs, {
    toolCalls,
    toolGate: async () => {
      attempts += 1;
      if (attempts === 1) throw new Error('Installer busy');
      return { summary: 'Cancelled' };
    },
  });

  await assert.rejects(Promise.all([lifecycle.cancel(job.id), lifecycle.cancel(job.id)]), /Installer busy/);
  assert.equal(toolCalls.length, 1, 'the two concurrent calls shared one attempt');
  assert.equal(job.state, 'running', 'failed cancel did not mark the job cancelled');
  await lifecycle.cancel(job.id);
  assert.equal(toolCalls.length, 2, 'a later cancel can retry');
  assert.equal(job.state, 'cancelled');
});
