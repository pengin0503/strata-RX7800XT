/**
 * Benchmark report normalization, privacy scrubbing and share-card data
 * (adapted from upstream v0.2.45 server/benchmark.mjs for the GUI card flow).
 * Pure: no GPU, engine or network calls.
 */
export const BENCHMARK_STAGES = Object.freeze([
  Object.freeze({ id: 'conv', label: 'Conversation', kind: 'write' }),
  Object.freeze({ id: 'struct', label: 'Structured JSON', kind: 'write' }),
  Object.freeze({ id: 'prose', label: 'Prose', kind: 'write' }),
  Object.freeze({ id: 'prefill', label: 'Prefill', kind: 'read' }),
]);

const round1 = n => Math.round(n * 10) / 10;

export function sanitizeLabel(raw, { max = 96, fallback = '' } = {}) {
  if (typeof raw !== 'string') return fallback;
  let text = raw.replace(/[\u0000-\u001f\u007f\u202a-\u202e\u2066-\u2069]/g, '').trim();
  if (!text) return fallback;
  if (/^[a-zA-Z]:[\\/]/.test(text) || /^\\\\/.test(text) || /^\/(?:home|users|var|tmp|opt|mnt|Volumes|private|root)\b/i.test(text) || text.includes('\\')) {
    const parts = text.split(/[\\/]+/).filter(Boolean);
    text = parts.at(-1) ?? '';
  }
  text = text.replace(/\b(?:sk|ghp|hf)_[A-Za-z0-9_-]{8,}\b/g, '').trim();
  text = text
    .replace(/-\d{5}-of-\d{5}(?=\.(?:gguf|strata|safetensors)\b|$)/i, '')
    .replace(/\.(?:gguf|strata|safetensors|bin|part)$/i, '')
    .trim();
  if (!text) return fallback;
  return text.slice(0, max);
}

/** Clean model display name (never a local file path) for cards & filenames. */
export function cleanModelName(rawModel, { catalog, installedModel } = {}) {
  if (catalog?.families && installedModel) {
    for (const family of catalog.families) {
      const hit = (family.sizes ?? []).find(s => s.id === installedModel);
      if (hit && !hit.custom) {
        return sanitizeLabel(family.title || hit.model || installedModel, { max: 96, fallback: 'Local model' });
      }
    }
  }
  const raw = String(rawModel ?? '').trim();
  if (/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(raw) && !/\.(?:gguf|strata|safetensors)$/i.test(raw)) {
    return raw.slice(0, 96);
  }
  return sanitizeLabel(raw, { max: 96, fallback: 'Local model' });
}

export function benchmarkFilename(result) {
  const modelRaw = cleanModelName(result?.model ?? 'Model');
  const modelPart = modelRaw
    .replace(/^[^/]+\//, '')
    .replace(/[^A-Za-z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48) || 'Model';
  const at = typeof result?.at === 'number' && Number.isFinite(result.at)
    ? new Date(result.at)
    : typeof result?.at === 'string' && Number.isFinite(Date.parse(result.at))
      ? new Date(Date.parse(result.at))
      : new Date();
  return `Strata-Benchmark-${modelPart}-${at.toISOString().slice(0, 10)}.png`;
}

/** Scrub paths, keys and unmeasured rows before anything reaches a share card. */
export function sanitizeBenchmarkForCard(result, { showGpu = true, showCpu = true, showRam = true } = {}) {
  const rows = {};
  for (const stage of BENCHMARK_STAGES) {
    const row = result?.rows?.[stage.id];
    const tps = Number(row?.tps);
    if (!Number.isFinite(tps) || tps <= 0) continue;
    const cleanRow = { tps: stage.id === 'prefill' ? Math.round(tps) : round1(tps) };
    if (row?.est === true) cleanRow.est = true;
    const n = Number(row?.n);
    if (Number.isFinite(n) && n > 0) cleanRow.n = Math.round(n);
    const promptN = Number(row?.promptN);
    if (Number.isFinite(promptN) && promptN > 0) cleanRow.promptN = Math.round(promptN);
    const cachedN = Number(row?.cachedN);
    if (Number.isFinite(cachedN) && cachedN >= 0) cleanRow.cachedN = Math.round(cachedN);
    const freshN = Number(row?.freshN);
    if (Number.isFinite(freshN) && freshN >= 0) cleanRow.freshN = Math.round(freshN);
    const freshTps = Number(row?.freshTps);
    if (Number.isFinite(freshTps) && freshTps > 0) {
      cleanRow.freshTps = stage.id === 'prefill' ? Math.round(freshTps) : round1(freshTps);
    }
    const df2AvgAccept = Number(row?.df2AvgAccept);
    if (Number.isFinite(df2AvgAccept) && df2AvgAccept >= 0) cleanRow.df2AvgAccept = round1(df2AvgAccept);
    const decodeMs = Number(row?.decodeMs);
    if (Number.isFinite(decodeMs) && decodeMs > 0) cleanRow.decodeMs = Math.round(decodeMs);
    const draftN = Number(row?.draftN);
    if (Number.isFinite(draftN) && draftN > 0) cleanRow.draftN = Math.round(draftN);
    const draftAccepted = Number(row?.draftAccepted);
    if (Number.isFinite(draftAccepted) && draftAccepted >= 0) cleanRow.draftAccepted = Math.round(draftAccepted);
    if (typeof row?.tpsSource === 'string' && /^(?:engine(?::[a-z_]+)?|wall-clock)$/.test(row.tpsSource)) {
      cleanRow.tpsSource = row.tpsSource;
    }
    if (row?.parkIncluded === true) cleanRow.parkIncluded = true;
    rows[stage.id] = cleanRow;
  }
  const atMs = typeof result?.at === 'number' && Number.isFinite(result.at)
    ? result.at
    : typeof result?.at === 'string' && Number.isFinite(Date.parse(result.at))
      ? Date.parse(result.at)
      : Date.now();
  const rawBuild = sanitizeLabel(String(result?.build ?? ''), { max: 40 });
  const build = rawBuild ? (rawBuild.startsWith('v') ? rawBuild : `v${rawBuild}`) : '';
  return {
    at: atMs,
    model: cleanModelName(result?.model ?? 'Local model'),
    quant: sanitizeLabel(String(result?.quant ?? ''), { max: 48 }),
    gpu: showGpu ? sanitizeLabel(String(result?.gpu ?? ''), { max: 160 }) : '',
    memory: showGpu ? sanitizeLabel(String(result?.memory ?? ''), { max: 32 }) : '',
    cpu: showCpu ? sanitizeLabel(String(result?.cpu ?? ''), { max: 96 }) : '',
    ram: showRam ? sanitizeLabel(String(result?.ram ?? ''), { max: 32 }) : '',
    build,
    rows,
  };
}

/** Normalize either v2 (4-stage) or legacy (single 200-token) native-benchmark.json for the GUI. */
export function normalizeBenchmarkReport(raw) {
  if (!raw || typeof raw !== 'object') return null;
  if (raw.rows && typeof raw.rows === 'object') {
    const seed = Number.isInteger(raw.seed) && raw.seed > 0 ? raw.seed : 1;
    return { ...raw, seed };
  }
  const outTps = Number(raw.outputTps);
  const promptTps = Number(raw.promptTps);
  const rows = {};
  if (Number.isFinite(outTps) && outTps > 0) rows.conv = { tps: round1(outTps) };
  if (Number.isFinite(promptTps) && promptTps > 0) {
    rows.prefill = { tps: Math.round(promptTps), ...(Number(raw.tokensIn) > 0 ? { n: Math.round(raw.tokensIn) } : {}) };
  }
  const at = typeof raw.at === 'number' ? raw.at : Number.isFinite(Date.parse(raw.at)) ? Date.parse(raw.at) : Date.now();
  return {
    ...raw,
    legacy: true,
    seed: Number.isInteger(raw.seed) && raw.seed > 0 ? raw.seed : 1,
    at,
    model: cleanModelName(raw.model ?? 'Local model'),
    rows,
  };
}
