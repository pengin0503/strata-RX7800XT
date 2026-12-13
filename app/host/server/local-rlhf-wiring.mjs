import { createLocalRlhfHandler, createLocalRlhfStore } from './local-rlhf.mjs';
import { computeAdaptiveN } from './local-rlhf-bon-rsd.mjs';
import {
  createRlhfTelemetryTracker,
  evaluateAdapterPromotion,
  formatKldTierBadge,
  orchestrateRlhfTurn,
  orchestrateRsdDraftStep,
} from './local-rlhf-orchestrator.mjs';
import {
  RX7800XT_SAFE_HIP_CAP_MIB,
  createWddmVramSupervisor,
} from './wddm-vram-supervisor.mjs';

export const AB_MODE_ALL_TURNS = 'all_turns';

export const DEFAULT_LOCAL_RLHF_WIRING_CONFIG = Object.freeze({
  enabled: false,
  abMode: AB_MODE_ALL_TURNS,
  deltaKldWhenOff: 0.0,
});

export const DEFAULT_AB_CANDIDATE_PARAMS = Object.freeze({
  candidateA: Object.freeze({
    temperature: 0.6,
    seedOffset: 0,
  }),
  candidateB: Object.freeze({
    temperature: 0.85,
    seedOffset: 101,
  }),
});

const ROUTE_PREFIX = '/api/local-rlhf/';
const MAX_JSON_BODY_BYTES = 1024 * 1024;
const MAX_RSD_SEGMENTS = 1024;

function sendJson(res, statusCode, payload) {
  if (!res || res.writableEnded || res.destroyed) return;
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(body),
  });
  res.end(body);
}

function readJsonBody(req) {
  if (req && req.body !== undefined) {
    if (req.body === null || typeof req.body !== 'object' || Array.isArray(req.body)) {
      return Promise.reject(Object.assign(new Error('JSON body must be an object'), { statusCode: 400, code: 'invalid_json' }));
    }
    return Promise.resolve(req.body);
  }
  return new Promise((resolve, reject) => {
    const chunks = [];
    let totalBytes = 0;
    let settled = false;
    const cleanup = () => {
      if (typeof req.off === 'function') {
        req.off('data', onData);
        req.off('end', onEnd);
        req.off('error', onError);
        req.off('aborted', onAborted);
        req.off('close', onClose);
      } else if (typeof req.removeListener === 'function') {
        req.removeListener('data', onData);
        req.removeListener('end', onEnd);
        req.removeListener('error', onError);
        req.removeListener('aborted', onAborted);
        req.removeListener('close', onClose);
      }
    };
    const fail = (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    };
    const onData = (chunk) => {
      if (settled) return;
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk));
      totalBytes += buf.length;
      if (totalBytes > MAX_JSON_BODY_BYTES) {
        req.pause?.();
        fail(Object.assign(new Error('Payload too large'), { statusCode: 413, code: 'payload_too_large' }));
        return;
      }
      chunks.push(buf);
    };
    const onEnd = () => {
      if (settled) return;
      settled = true;
      cleanup();
      const raw = Buffer.concat(chunks).toString('utf8').trim();
      if (!raw) {
        resolve({});
        return;
      }
      try {
        const parsed = JSON.parse(raw);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          reject(Object.assign(new Error('JSON body must be an object'), { statusCode: 400, code: 'invalid_json' }));
          return;
        }
        resolve(parsed);
      } catch (err) {
        reject(Object.assign(err instanceof Error ? err : new Error('Invalid JSON'), { statusCode: 400, code: 'invalid_json' }));
      }
    };
    const onError = (err) => fail(err);
    const onAborted = () => fail(Object.assign(new Error('Request aborted'), { statusCode: 400, code: 'request_aborted' }));
    const onClose = () => {
      if (!settled && !req.complete) onAborted();
    };
    req.on('data', onData);
    req.on('end', onEnd);
    req.on('error', onError);
    req.on('aborted', onAborted);
    req.on('close', onClose);
  });
}

async function readJsonOrSendError(req, res) {
  try {
    return await readJsonBody(req);
  } catch (err) {
    const status = err?.statusCode === 413 ? 413 : 400;
    sendJson(res, status, { ok: false, reason: status === 413 ? 'payload_too_large' : 'invalid_json' });
    return null;
  }
}

function normalizeUiSettingsPatch(patch) {
  if (!patch || typeof patch !== 'object' || Array.isArray(patch)) {
    return patch;
  }
  const normalized = { ...patch };
  if (typeof normalized.rlvrEnabled === 'boolean' && normalized.autoTest === undefined) {
    normalized.autoTest = normalized.rlvrEnabled;
  }
  if (typeof normalized.hybridAlpha === 'number' && Number.isFinite(normalized.hybridAlpha) && normalized.alphaRlvr === undefined) {
    normalized.alphaRlvr = normalized.hybridAlpha;
  }
  return normalized;
}

/**
 * Determine whether the current turn should run dual-candidate A/B generation.
 * Strictly opt-in: returns false whenever Local RLHF is OFF (zero overhead,
 * single normal response, deltaKld: 0.0). When enabled === true, returns true
 * on every turn under abMode: 'all_turns'.
 */
export function shouldRunAbTurn(status) {
  if (!status || typeof status !== 'object') {
    return false;
  }
  if (status.enabled !== true) {
    return false;
  }
  const abMode =
    typeof status.abMode === 'string' ? status.abMode : AB_MODE_ALL_TURNS;
  return abMode === AB_MODE_ALL_TURNS;
}

/**
 * Build the per-turn sampling plan for Strata Desktop.
 * - OFF: single normal response with deltaKld: 0.0.
 * - ON:  dual-candidate A/B sampling parameters on every turn.
 */
export function buildAbTurnPlan(status, turnOptions = {}) {
  const opts = turnOptions && typeof turnOptions === 'object' ? turnOptions : {};
  const abMode =
    status && typeof status.abMode === 'string'
      ? status.abMode
      : AB_MODE_ALL_TURNS;

  if (!shouldRunAbTurn(status)) {
    return {
      enabled: false,
      abMode,
      runAb: false,
      candidateCount: 1,
      deltaKld: 0.0,
      deltaKldWhenOff: 0.0,
      candidateA: null,
      candidateB: null,
      candidates: null,
    };
  }

  const baseSeed =
    typeof opts.baseSeed === 'number' && Number.isFinite(opts.baseSeed)
      ? Math.trunc(opts.baseSeed)
      : 0;
  const turnIndex =
    typeof opts.turnIndex === 'number' && Number.isFinite(opts.turnIndex)
      ? Math.trunc(opts.turnIndex)
      : 0;

  const candidateA = {
    label: 'A',
    temperature: DEFAULT_AB_CANDIDATE_PARAMS.candidateA.temperature,
    seedOffset: DEFAULT_AB_CANDIDATE_PARAMS.candidateA.seedOffset,
    seed: baseSeed + turnIndex * 2 + DEFAULT_AB_CANDIDATE_PARAMS.candidateA.seedOffset,
  };
  const candidateB = {
    label: 'B',
    temperature: DEFAULT_AB_CANDIDATE_PARAMS.candidateB.temperature,
    seedOffset: DEFAULT_AB_CANDIDATE_PARAMS.candidateB.seedOffset,
    seed: baseSeed + turnIndex * 2 + DEFAULT_AB_CANDIDATE_PARAMS.candidateB.seedOffset,
  };

  return {
    enabled: true,
    abMode,
    runAb: true,
    candidateCount: 2,
    candidateA,
    candidateB,
    candidates: [candidateA, candidateB],
  };
}

/**
 * Mount Local RLHF middleware for Strata Desktop's Node.js ESM host server.
 * Strictly opt-in default OFF (deltaKld = 0, zero SSD wear, zero interference
 * with existing host routes).
 *
 *   const localRlhf = mountLocalRlhfMiddleware({ dataDir: store.DATA_DIR, vramSupervisor });
 *   if (await localRlhf.handler(req, res)) return;
 */
export function mountLocalRlhfMiddleware({
  dataDir,
  runVerifier,
  runTrainer,
  verifierBin,
  verifierTimeoutMs,
  vramSupervisor: providedVramSupervisor,
  telemetry: providedTelemetry,
} = {}) {
  const baseStore = createLocalRlhfStore(dataDir);
  const vramSupervisor = providedVramSupervisor ?? createWddmVramSupervisor();
  const telemetry = providedTelemetry ?? createRlhfTelemetryTracker();

  function buildTelemetryView(baseStatus) {
    const snap = telemetry.snapshot({
      enabled: baseStatus.enabled === true,
      pairCount: baseStatus.pairCount,
    });
    const effectiveDeltaKld =
      baseStatus.enabled === true && baseStatus.activeAdapter
        ? snap.kld.deltaKld
        : 0.0;
    const kldTier = formatKldTierBadge(effectiveDeltaKld, {
      enabled: baseStatus.enabled === true,
    });
    const vramStatus = vramSupervisor.status();
    return {
      deltaKld: effectiveDeltaKld,
      kldTier,
      kld: {
        ...snap.kld,
        deltaKld: effectiveDeltaKld,
      },
      adaptiveBon: snap.bon,
      rsd: snap.rsd,
      vram: vramStatus,
    };
  }

  const store = {
    ...baseStore,
    updateSettings(patch) {
      return baseStore.updateSettings(normalizeUiSettingsPatch(patch));
    },
    rollbackAdapter() {
      telemetry.resetOnRollback();
      return baseStore.rollbackAdapter();
    },
    getStatus() {
      const base = baseStore.getStatus();
      const view = buildTelemetryView(base);
      const rewardModelStatus = base.activeAdapter
        ? '適用中'
        : base.rewardModelReady
          ? '学習可能'
          : '未学習';
      return {
        ...base,
        rlvrEnabled: base.enabled === true && base.autoTest === true,
        hybridAlpha: base.alphaRlvr,
        rewardModelStatus,
        abMode: AB_MODE_ALL_TURNS,
        deltaKld: view.deltaKld,
        kldTier: view.kldTier,
        adaptiveBon: view.adaptiveBon,
        rsd: view.rsd,
        vram: view.vram,
      };
    },
  };

  const baseHandler = createLocalRlhfHandler({
    store,
    runVerifier,
    runTrainer,
    verifierBin,
    verifierTimeoutMs,
  });

  function boundShouldRunAbTurn(status) {
    const resolvedStatus = status !== undefined ? status : store.getStatus();
    return shouldRunAbTurn(resolvedStatus);
  }

  function boundBuildAbTurnPlan(statusOrTurnOptions, maybeTurnOptions) {
    if (
      statusOrTurnOptions &&
      typeof statusOrTurnOptions === 'object' &&
      typeof statusOrTurnOptions.enabled === 'boolean'
    ) {
      return buildAbTurnPlan(statusOrTurnOptions, maybeTurnOptions);
    }
    return buildAbTurnPlan(store.getStatus(), statusOrTurnOptions);
  }

  async function handler(req, res) {
    let urlPath = '/';
    try {
      urlPath = new URL(req.url || '/', 'http://localhost').pathname;
    } catch {
      return false;
    }
    if (!urlPath.startsWith(ROUTE_PREFIX)) {
      return false;
    }

    const method = (req.method || 'GET').toUpperCase();

    try {
      if (method === 'GET' && urlPath === '/api/local-rlhf/telemetry') {
        const status = store.getStatus();
        sendJson(res, 200, {
          ok: true,
          enabled: status.enabled,
          abMode: status.abMode,
          pairCount: status.pairCount,
          activeAdapter: status.activeAdapter,
          deltaKld: status.deltaKld,
          deltaKldWhenOff: 0.0,
          kldTier: status.kldTier,
          adaptiveBon: status.adaptiveBon,
          rsd: status.rsd,
          vram: status.vram,
        });
        return true;
      }

      if (method === 'GET' && urlPath === '/api/local-rlhf/vram') {
        const vramStatus = vramSupervisor.status();
        sendJson(res, 200, {
          ok: true,
          safeCapMiB: vramStatus.safeCapMiB ?? RX7800XT_SAFE_HIP_CAP_MIB,
          ...vramStatus,
        });
        return true;
      }

      if (method === 'POST' && urlPath === '/api/local-rlhf/bon/plan') {
        const body = await readJsonOrSendError(req, res);
        if (body === null) return true;
        const status = store.getStatus();
        const plan = buildAbTurnPlan(status, {
          turnIndex: body?.turnIndex,
          baseSeed: body?.baseSeed,
        });
        const maxN = Number.isFinite(body?.maxN) ? body.maxN : undefined;
        const n = computeAdaptiveN(status.pairCount, {
          enabled: status.enabled === true,
          maxN,
        });
        sendJson(res, 200, {
          ok: true,
          enabled: status.enabled,
          mode: status.enabled === true ? 'adaptive_bon' : 'single',
          abMode: status.abMode,
          runAb: plan.runAb,
          n,
          pairCount: status.pairCount,
          deltaKld: 0.0,
          baseWeightDeltaKld: 0.0,
          plan,
        });
        return true;
      }

      if (method === 'POST' && urlPath === '/api/local-rlhf/rsd/evaluate') {
        const status = store.getStatus();
        if (status.enabled !== true) {
          sendJson(res, 409, { ok: false, reason: 'disabled', deltaKld: 0.0 });
          return true;
        }
        const body = await readJsonOrSendError(req, res);
        if (body === null) return true;
        const draftSegments = Array.isArray(body?.draftSegments) ? body.draftSegments.slice(0, MAX_RSD_SEGMENTS) : [];
        const scores = Array.isArray(body?.scores) ? body.scores : [];
        const rsdResult = await orchestrateRsdDraftStep({
          status,
          draftSegments,
          acceptThreshold: typeof body?.acceptThreshold === 'number' && Number.isFinite(body.acceptThreshold) ? body.acceptThreshold : undefined,
          draftFlopsRatio: typeof body?.draftFlopsRatio === 'number' && Number.isFinite(body.draftFlopsRatio) ? body.draftFlopsRatio : undefined,
          rewardModel: async (_seg, { index }) => {
            const val = Number(scores[index]);
            return Number.isFinite(val) ? val : 0;
          },
          refineWithTarget: async (seg) => seg,
          telemetry,
        });
        sendJson(res, 200, {
          ok: true,
          ...rsdResult,
          telemetry: store.getStatus().rsd,
        });
        return true;
      }

      if (method === 'POST' && urlPath === '/api/local-rlhf/promote') {
        const status = store.getStatus();
        if (status.enabled !== true) {
          sendJson(res, 409, { ok: false, reason: 'disabled', deltaKld: 0.0 });
          return true;
        }
        const body = await readJsonOrSendError(req, res);
        if (body === null) return true;
        const candidateKld = typeof body?.candidateKld === 'number' ? body.candidateKld : NaN;
        const fixedBaselineKld = typeof body?.fixedBaselineKld === 'number' ? body.fixedBaselineKld : NaN;
        const rawAdapterId = typeof body?.adapterId === 'string' ? body.adapterId.trim() : '';
        const adapterId =
          rawAdapterId.length > 0 &&
          rawAdapterId.length <= 200 &&
          !rawAdapterId.includes('\0') &&
          !rawAdapterId.includes('/') &&
          !rawAdapterId.includes('\\') &&
          !rawAdapterId.includes('..')
            ? rawAdapterId
            : '';
        if (!Number.isFinite(candidateKld) || !Number.isFinite(fixedBaselineKld) || !adapterId) {
          sendJson(res, 400, {
            ok: false,
            reason: 'invalid_promotion_payload',
          });
          return true;
        }
        const promo = evaluateAdapterPromotion({
          candidateKld,
          fixedBaselineKld,
          adapterId,
          store,
          telemetry,
        });
        const nextStatus = store.getStatus();
        sendJson(res, 200, {
          ok: true,
          ...promo,
          kldTier: formatKldTierBadge(promo.deltaKld, { enabled: true }),
          status: nextStatus,
        });
        return true;
      }

      if (method === 'POST' && urlPath === '/api/local-rlhf/vote') {
        let body = await readJsonOrSendError(req, res);
        if (body === null) return true;
        if (body.vote === undefined && typeof body.choice === 'string') {
          body = { ...body, vote: body.choice };
        }
        req.body = body;
      }

      return await baseHandler(req, res);
    } catch (err) {
      if (res.headersSent) {
        try { res.end(); } catch {}
        return true;
      }
      sendJson(res, 500, {
        ok: false,
        reason: 'internal_error',
        message: err instanceof Error ? err.message : 'Local RLHF handler error',
      });
      return true;
    }
  }

  async function orchestrateTurn(opts) {
    const safeOpts = opts && typeof opts === 'object' ? opts : {};
    const currentStatus = store.getStatus();
    return orchestrateRlhfTurn({
      status: currentStatus,
      pairCount: currentStatus.pairCount,
      telemetry,
      ...safeOpts,
    });
  }

  async function orchestrateRsd(opts) {
    const safeOpts = opts && typeof opts === 'object' ? opts : {};
    return orchestrateRsdDraftStep({
      status: store.getStatus(),
      telemetry,
      ...safeOpts,
    });
  }

  function evaluatePromotion(opts) {
    const safeOpts = opts && typeof opts === 'object' ? opts : {};
    return evaluateAdapterPromotion({
      store,
      telemetry,
      ...safeOpts,
    });
  }

  async function shutdown() {
    await vramSupervisor.shutdown();
  }

  return {
    store,
    handler,
    telemetry,
    vramSupervisor,
    shouldRunAbTurn: boundShouldRunAbTurn,
    buildAbTurnPlan: boundBuildAbTurnPlan,
    orchestrateTurn,
    orchestrateRsd,
    evaluatePromotion,
    shutdown,
  };
}
