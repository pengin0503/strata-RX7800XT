import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';

import {
  AB_MODE_ALL_TURNS,
  DEFAULT_AB_CANDIDATE_PARAMS,
  buildAbTurnPlan,
  mountLocalRlhfMiddleware,
  shouldRunAbTurn,
} from '../server/local-rlhf-wiring.mjs';

function makeTempDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'strata-local-rlhf-wiring-'));
}

async function withWiredServer(middlewareOpts, fn) {
  const localRlhf = mountLocalRlhfMiddleware(middlewareOpts);
  const server = http.createServer(async (req, res) => {
    if (await localRlhf.handler(req, res)) {
      return;
    }
    const urlPath = new URL(req.url || '/', 'http://127.0.0.1').pathname;
    if (req.method === 'GET' && urlPath === '/api/health') {
      const body = JSON.stringify({ ok: true, route: 'host' });
      res.writeHead(200, {
        'content-type': 'application/json; charset=utf-8',
        'content-length': Buffer.byteLength(body),
      });
      res.end(body);
      return;
    }
    const body = JSON.stringify({ ok: false, reason: 'not_found' });
    res.writeHead(404, {
      'content-type': 'application/json; charset=utf-8',
      'content-length': Buffer.byteLength(body),
    });
    res.end(body);
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

  async function request(method, route, body) {
    const res = await fetch(`${baseUrl}${route}`, {
      method,
      headers: body !== undefined ? { 'content-type': 'application/json' } : {},
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const json = await res.json();
    return { status: res.status, json };
  }

  try {
    await fn({ localRlhf, request, baseUrl });
  } finally {
    server.closeAllConnections?.();
    await new Promise((resolve) => server.close(resolve));
  }
}

describe('Strata Desktop Local RLHF All-Turn A/B Wiring Module', () => {
  it('defaults strictly to OFF with shouldRunAbTurn() === false across 10 consecutive turns and deltaKldWhenOff === 0', () => {
    const dir = makeTempDir();
    try {
      const localRlhf = mountLocalRlhfMiddleware({ dataDir: dir });
      const status = localRlhf.store.getStatus();

      assert.equal(status.enabled, false);
      assert.equal(status.abMode, AB_MODE_ALL_TURNS);
      assert.equal(status.deltaKldWhenOff, 0);

      for (let turn = 0; turn < 10; turn += 1) {
        assert.equal(localRlhf.shouldRunAbTurn(), false);
        assert.equal(shouldRunAbTurn(status), false);

        const plan = localRlhf.buildAbTurnPlan({ turnIndex: turn, baseSeed: 42 });
        assert.equal(plan.enabled, false);
        assert.equal(plan.abMode, 'all_turns');
        assert.equal(plan.runAb, false);
        assert.equal(plan.candidateCount, 1);
        assert.equal(plan.deltaKld, 0);
        assert.equal(plan.deltaKldWhenOff, 0);
        assert.equal(plan.candidateA, null);
        assert.equal(plan.candidateB, null);
        assert.equal(plan.candidates, null);
      }
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('runs A/B dual-candidate sampling on ALL 10 consecutive turns when toggled ON with distinct seeds', () => {
    const dir = makeTempDir();
    try {
      const localRlhf = mountLocalRlhfMiddleware({ dataDir: dir });
      localRlhf.store.updateSettings({ enabled: true });

      const status = localRlhf.store.getStatus();
      assert.equal(status.enabled, true);
      assert.equal(status.abMode, 'all_turns');

      const seenSeeds = new Set();
      for (let turn = 0; turn < 10; turn += 1) {
        assert.equal(localRlhf.shouldRunAbTurn(), true);
        assert.equal(shouldRunAbTurn(status), true);

        const plan = localRlhf.buildAbTurnPlan({ turnIndex: turn, baseSeed: 1000 });
        assert.equal(plan.enabled, true);
        assert.equal(plan.abMode, 'all_turns');
        assert.equal(plan.runAb, true);
        assert.equal(plan.candidateCount, 2);

        assert.equal(
          plan.candidateA.temperature,
          DEFAULT_AB_CANDIDATE_PARAMS.candidateA.temperature,
        );
        assert.equal(plan.candidateA.temperature, 0.6);
        assert.equal(plan.candidateA.seedOffset, 0);

        assert.equal(
          plan.candidateB.temperature,
          DEFAULT_AB_CANDIDATE_PARAMS.candidateB.temperature,
        );
        assert.equal(plan.candidateB.temperature, 0.85);
        assert.equal(plan.candidateB.seedOffset, 101);

        assert.notEqual(plan.candidateA.seed, plan.candidateB.seed);
        assert.equal(plan.candidateB.seed - plan.candidateA.seed, 101);
        seenSeeds.add(plan.candidateA.seed);
        seenSeeds.add(plan.candidateB.seed);

        const directPlan = buildAbTurnPlan(status, {
          turnIndex: turn,
          baseSeed: 1000,
        });
        assert.deepEqual(directPlan, plan);
      }

      assert.equal(seenSeeds.size, 20);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('wires end-to-end HTTP /api/local-rlhf/status -> /settings -> /vote -> /rollback without affecting host routes', async () => {
    const dir = makeTempDir();
    try {
      await withWiredServer({ dataDir: dir }, async ({ localRlhf, request }) => {
        const health = await request('GET', '/api/health');
        assert.equal(health.status, 200);
        assert.deepEqual(health.json, { ok: true, route: 'host' });

        const initialStatus = await request('GET', '/api/local-rlhf/status');
        assert.equal(initialStatus.status, 200);
        assert.equal(initialStatus.json.enabled, false);
        assert.equal(initialStatus.json.abMode, 'all_turns');
        assert.equal(initialStatus.json.deltaKldWhenOff, 0);
        assert.equal(localRlhf.shouldRunAbTurn(), false);

        const blockedVote = await request('POST', '/api/local-rlhf/vote', {
          prompt: 'Explain KV cache quantization.',
          responseA: 'Draft A',
          responseB: 'Draft B',
          vote: 'A',
        });
        assert.equal(blockedVote.status, 409);
        assert.equal(blockedVote.json.ok, false);
        assert.equal(blockedVote.json.reason, 'disabled');

        const enabledRes = await request('POST', '/api/local-rlhf/settings', {
          enabled: true,
          minPairsToTrain: 1,
        });
        assert.equal(enabledRes.status, 200);
        assert.equal(enabledRes.json.ok, true);
        assert.equal(enabledRes.json.status.enabled, true);
        assert.equal(enabledRes.json.status.abMode, 'all_turns');

        for (let turn = 0; turn < 10; turn += 1) {
          assert.equal(localRlhf.shouldRunAbTurn(), true);
          const plan = localRlhf.buildAbTurnPlan({ turnIndex: turn, baseSeed: 7 });
          assert.equal(plan.runAb, true);
          assert.notEqual(plan.candidateA.seed, plan.candidateB.seed);
        }

        const voteRes = await request('POST', '/api/local-rlhf/vote', {
          prompt: 'Optimize ROCm GEMM tile size.',
          responseA: 'Candidate A response',
          responseB: 'Candidate B response',
          vote: 'B',
          rlvrScoreA: 0.5,
          rlvrScoreB: 1.0,
        });
        assert.equal(voteRes.status, 200);
        assert.equal(voteRes.json.ok, true);
        assert.equal(voteRes.json.pairCount, 1);
        assert.equal(voteRes.json.entry.vote, 'B');

        const trainRes = await request('POST', '/api/local-rlhf/train', {
          adapterId: 'strata-k4-adapter',
        });
        assert.equal(trainRes.status, 200);
        assert.equal(trainRes.json.ok, true);
        assert.equal(trainRes.json.status.activeAdapter, 'strata-k4-adapter');

        const rollbackRes = await request('POST', '/api/local-rlhf/rollback', {});
        assert.equal(rollbackRes.status, 200);
        assert.equal(rollbackRes.json.ok, true);
        assert.equal(rollbackRes.json.previousAdapter, 'strata-k4-adapter');
        assert.equal(rollbackRes.json.activeAdapter, null);
        assert.equal(rollbackRes.json.deltaKld, 0);
        assert.equal(rollbackRes.json.status.activeAdapter, null);
        assert.equal(rollbackRes.json.status.abMode, 'all_turns');
      });
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
