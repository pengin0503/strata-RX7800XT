import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';

import {
  DEFAULT_LOCAL_RLHF_SETTINGS,
  createLocalRlhfHandler,
  createLocalRlhfStore,
  normalizeLocalRlhfSettings,
} from '../server/local-rlhf.mjs';

function makeTempDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'strata-local-rlhf-'));
}

async function withServer(handlerOpts, fn) {
  const handler = createLocalRlhfHandler(handlerOpts);
  const server = http.createServer(async (req, res) => {
    const handled = await handler(req, res);
    if (!handled) {
      res.writeHead(404, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ ok: false, reason: 'unhandled' }));
    }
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
    await fn({ request, baseUrl });
  } finally {
    server.closeAllConnections?.();
    await new Promise((resolve) => server.close(resolve));
  }
}

describe('Strata Local RLHF + RLVR Auto-Test backend module', () => {
  it('defaults strictly to OFF with deltaKldWhenOff === 0 and normalizes settings', () => {
    assert.deepEqual(DEFAULT_LOCAL_RLHF_SETTINGS, {
      enabled: false,
      autoTest: false,
      alphaRlvr: 0.6,
      minPairsToTrain: 20,
      activeAdapter: null,
    });

    assert.deepEqual(normalizeLocalRlhfSettings(null), DEFAULT_LOCAL_RLHF_SETTINGS);
    assert.deepEqual(
      normalizeLocalRlhfSettings({
        enabled: 'true',
        autoTest: 1,
        alphaRlvr: 2.5,
        minPairsToTrain: -5,
        activeAdapter: '   ',
      }),
      {
        enabled: false,
        autoTest: false,
        alphaRlvr: 1,
        minPairsToTrain: 20,
        activeAdapter: null,
      },
    );
    assert.equal(normalizeLocalRlhfSettings({ alphaRlvr: -0.4 }).alphaRlvr, 0);

    const dir = makeTempDir();
    try {
      const store = createLocalRlhfStore(dir);
      const status = store.getStatus();
      assert.equal(status.enabled, false);
      assert.equal(status.autoTest, false);
      assert.equal(status.alphaRlvr, 0.6);
      assert.equal(status.pairCount, 0);
      assert.equal(status.rewardModelReady, false);
      assert.equal(status.activeAdapter, null);
      assert.equal(status.deltaKldWhenOff, 0);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('blocks vote, verify, and train when OFF (returns 409 / disabled)', async () => {
    const dir = makeTempDir();
    try {
      const store = createLocalRlhfStore(dir);

      const directVote = store.recordVote({
        prompt: 'Explain attention',
        responseA: 'A',
        responseB: 'B',
        vote: 'A',
      });
      assert.deepEqual(directVote, { ok: false, reason: 'disabled' });
      assert.equal(fs.existsSync(store.preferencesPath), false);

      await withServer({ store }, async ({ request }) => {
        const statusRes = await request('GET', '/api/local-rlhf/status');
        assert.equal(statusRes.status, 200);
        assert.equal(statusRes.json.enabled, false);
        assert.equal(statusRes.json.autoTest, false);
        assert.equal(statusRes.json.deltaKldWhenOff, 0);

        const voteRes = await request('POST', '/api/local-rlhf/vote', {
          prompt: 'p1',
          responseA: 'a1',
          responseB: 'b1',
          vote: 'A',
        });
        assert.equal(voteRes.status, 409);
        assert.equal(voteRes.json.ok, false);
        assert.equal(voteRes.json.reason, 'disabled');

        const verifyRes = await request('POST', '/api/local-rlhf/verify', {
          prompt: 'p1',
        });
        assert.equal(verifyRes.status, 409);
        assert.equal(verifyRes.json.ok, false);
        assert.equal(verifyRes.json.reason, 'disabled');

        const trainRes = await request('POST', '/api/local-rlhf/train', {});
        assert.equal(trainRes.status, 409);
        assert.equal(trainRes.json.ok, false);
        assert.equal(trainRes.json.reason, 'disabled');

        const enableRes = await request('POST', '/api/local-rlhf/settings', {
          enabled: true,
          autoTest: false,
        });
        assert.equal(enableRes.status, 200);
        assert.equal(enableRes.json.settings.enabled, true);
        assert.equal(enableRes.json.settings.autoTest, false);

        const verifyStillBlocked = await request('POST', '/api/local-rlhf/verify', {});
        assert.equal(verifyStillBlocked.status, 409);
        assert.equal(verifyStillBlocked.json.ok, false);
        assert.equal(verifyStillBlocked.json.reason, 'auto_test_disabled');
      });
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('toggles ON, persists A/B/tie votes with hybrid RLVR+RLHF scoring, trains, and rolls back instantly', async () => {
    const dir = makeTempDir();
    try {
      const store = createLocalRlhfStore(dir);

      await withServer({ store }, async ({ request }) => {
        const settingsRes = await request('POST', '/api/local-rlhf/settings', {
          enabled: true,
          autoTest: true,
          alphaRlvr: 0.6,
          minPairsToTrain: 3,
        });
        assert.equal(settingsRes.status, 200);
        assert.equal(settingsRes.json.settings.enabled, true);
        assert.equal(settingsRes.json.settings.autoTest, true);
        assert.equal(settingsRes.json.settings.alphaRlvr, 0.6);

        const verifyRes = await request('POST', '/api/local-rlhf/verify', {
          passed: true,
          rlvrScore: 1.0,
        });
        assert.equal(verifyRes.status, 200);
        assert.equal(verifyRes.json.ok, true);
        assert.equal(verifyRes.json.rlvrScore, 1.0);

        const voteA = await request('POST', '/api/local-rlhf/vote', {
          prompt: 'Write Fibonacci',
          responseA: 'def fib(n): ...',
          responseB: 'broken',
          vote: 'A',
          rlvrScoreA: 1.0,
          rlvrScoreB: 0.0,
        });
        assert.equal(voteA.status, 200);
        assert.equal(voteA.json.ok, true);
        assert.equal(voteA.json.pairCount, 1);
        assert.equal(voteA.json.entry.hybridScoreA, 1.0);
        assert.equal(voteA.json.entry.hybridScoreB, 0.0);

        const voteB = await request('POST', '/api/local-rlhf/vote', {
          prompt: 'Sort array',
          responseA: 'passes test but verbose',
          responseB: 'concise but fails test',
          vote: 'B',
          rlvrScoreA: 1.0,
          rlvrScoreB: 0.0,
        });
        assert.equal(voteB.status, 200);
        assert.equal(voteB.json.ok, true);
        assert.equal(voteB.json.pairCount, 2);
        assert.equal(voteB.json.entry.hybridScoreA, 0.6);
        assert.equal(voteB.json.entry.hybridScoreB, 0.4);

        const voteTie = await request('POST', '/api/local-rlhf/vote', {
          prompt: 'Parse JSON',
          responseA: 'okA',
          responseB: 'okB',
          vote: 'tie',
          rlvrScoreA: 1.0,
          rlvrScoreB: 0.0,
        });
        assert.equal(voteTie.status, 200);
        assert.equal(voteTie.json.ok, true);
        assert.equal(voteTie.json.pairCount, 3);
        assert.equal(voteTie.json.entry.hybridScoreA, 0.8);
        assert.equal(voteTie.json.entry.hybridScoreB, 0.2);

        const rawLines = fs
          .readFileSync(store.preferencesPath, 'utf8')
          .trim()
          .split('\n');
        assert.equal(rawLines.length, 3);
        const parsed = rawLines.map((line) => JSON.parse(line));
        assert.deepEqual(
          parsed.map((p) => p.vote),
          ['A', 'B', 'tie'],
        );

        const statusBeforeTrain = await request('GET', '/api/local-rlhf/status');
        assert.equal(statusBeforeTrain.status, 200);
        assert.equal(statusBeforeTrain.json.pairCount, 3);
        assert.equal(statusBeforeTrain.json.rewardModelReady, true);

        const trainRes = await request('POST', '/api/local-rlhf/train', {
          adapterId: 'lora-v1',
        });
        assert.equal(trainRes.status, 200);
        assert.equal(trainRes.json.ok, true);
        assert.equal(trainRes.json.adapterId, 'lora-v1');
        assert.equal(trainRes.json.status.activeAdapter, 'lora-v1');

        const rollbackRes = await request('POST', '/api/local-rlhf/rollback', {});
        assert.equal(rollbackRes.status, 200);
        assert.equal(rollbackRes.json.ok, true);
        assert.equal(rollbackRes.json.previousAdapter, 'lora-v1');
        assert.equal(rollbackRes.json.activeAdapter, null);
        assert.equal(rollbackRes.json.deltaKld, 0.0);
        assert.equal(rollbackRes.json.status.activeAdapter, null);

        const persisted = JSON.parse(fs.readFileSync(store.settingsPath, 'utf8'));
        assert.equal(persisted.activeAdapter, null);
      });
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
