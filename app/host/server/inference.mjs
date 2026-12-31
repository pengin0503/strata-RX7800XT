/**
 * Inference bridge.
 *
 * Preference order:
 *   1. the Strata engine — the C++ engine behind Strata's own Python API worker. This is the
 *      product's inference path and is tried first. `STRATA_SERVER_URL` names it explicitly;
 *      otherwise the Strata worker's default loopback address is probed.
 *   2. the engine Strata supervises itself (llama.cpp), when one is configured
 *   3. a *different* OpenAI-compatible server already running on localhost, but only when it
 *      identifies itself as one; a host that merely answers a port is not adopted silently
 *   4. a clearly-labelled demo engine — **development only**. A packaged or `STRATA_REAL_ENGINE=1`
 *      run never reaches this branch: it raises a typed error instead, so no simulated answer can
 *      enter a production success path.
 */
import * as supervisor from './supervisor.mjs';
import { get as getStore } from './store.mjs';
import { which } from './util.mjs';
import { cancelOnAbort } from './stream-abort.mjs';
import { readCompletionStream } from './completion-stream.mjs';
import { createInlineThought } from './inline-thought.mjs';
import { samplingFromExpert } from './agent/llm-shape.mjs';

/** Where Strata's own API worker listens by default (`serve/server.py`, `--port 8095`). */
const STRATA_DEFAULT_URL = 'http://127.0.0.1:8095/v1';

const CANDIDATES = [
  { name: 'llama.cpp', url: 'http://127.0.0.1:8080/v1' },
  { name: 'Ollama', url: 'http://127.0.0.1:11434/v1' },
  { name: 'LM Studio', url: 'http://127.0.0.1:1234/v1' },
];

/** Model ids an OpenAI-style server lists that are not chat models (embeddings, rerankers, speech): never picked for a chat. */
const NOT_CHAT = /embed|rerank|(^|[\/:_-])bge-|(^|[\/:_-])e5-|whisper|(^|[\/:_-])tts/i;
const TRAILING_SLASHES_RE = /\/+$/;
const WHITESPACE_SPLIT_RE = /(\s+)/;
const HY4_FLASH_RE = /^hy4-flash/i;
const INKLING2_MINI_RE = /^inkling-2-mini/i;
const VALID_MESSAGE_ROLES = new Set(['system', 'user', 'assistant']);
const PREVIEW_EXAMPLES_RE = /preview examples|website.*(?:markdown|pdf)|(?:markdown|pdf).*website/i;
const DEMO_REPO_RE = /readme|repo|project|summar/;
const DEMO_CACHE_RE = /kv cache|cache|context/;
const README_EXACT_RE = /^readme\.md$/i;
const README_ANY_RE = /readme/i;
const MD_EXT_RE = /\.md$/i;
const PROPOSE_READ_RE = /readme|read the|open |file|repo|workspace|docs?\b/;
const PROPOSE_RUN_RE = /run|test|build|lint|install|command/;
const PROPOSE_EDIT_RE = /edit|change|fix|refactor|write|update the/;

function extractModelIds(list) {
  if (!Array.isArray(list) || !list.length) return [];
  const out = [];
  for (let i = 0; i < list.length; i++) {
    const id = list[i]?.id;
    if (typeof id === 'string' && id) out.push(id);
  }
  return out;
}

/** The model a chat on an adopted server asks for (#5574): the first listed chat model, else the first listed model; null when it lists none. */
export function chatModelId(ids) {
  if (!Array.isArray(ids) || !ids.length) return null;
  let firstValid = null;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (typeof id !== 'string' || !id) continue;
    if (firstValid === null) firstValid = id;
    if (!NOT_CHAT.test(id)) return id;
  }
  return firstValid;
}

let backend = null;
let checkedAt = 0;

/**
 * True when this process must not simulate inference.
 *
 * Packaged builds are always real. `STRATA_REAL_ENGINE` can force it either way for development,
 * but it can never turn a packaged build back into demo mode — that is the guarantee acceptance
 * checklist row U12 asks for ("no success path using demo responses/metrics").
 */
export function requiresRealEngine() {
  if (process.env.STRATA_FORCE_DEMO === '1' && process.env.STRATA_PACKAGED !== '1') return false;
  if (process.env.STRATA_REAL_ENGINE === '1') return true;
  return process.env.STRATA_PACKAGED === '1';
}

/** Where the Strata API worker is, if it was named explicitly. */
function strataUrl() {
  const raw = process.env.STRATA_SERVER_URL?.trim();
  if (!raw) return STRATA_DEFAULT_URL;
  const trimmed = raw.replace(TRAILING_SLASHES_RE, '');
  return trimmed.endsWith('/v1') ? trimmed : `${trimmed}/v1`;
}

/**
 * Probe a loopback endpoint and confirm it really is a Strata worker.
 *
 * A bare OpenAI-compatible listener is not enough: Strata's worker answers `/v1/status` with its
 * own shape (it carries `service: "strata"` and the reported context). Adopting an unrelated
 * server because it happens to hold the port is exactly the silent substitution the architecture
 * forbids, so the identity check is required.
 */
// Keep the deadline alive through the body read: a starting worker may send
// headers and then stall. These small discovery requests have no caller signal.
async function probeJson(url, timeoutMs) {
  const res = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) });
  if (!res.ok) {
    void res.body?.cancel?.().catch(() => {});
    return null;
  }
  return res.json();
}

// Coalesce overlapping polls, never cache a completed probe. Forced refreshes
// (e.g. immediately after loading a model) must see a new sample.
const workerProbes = new Map();
function workerProbe(baseUrl, force) {
  if (force) return probeStrata(baseUrl);
  const pending = workerProbes.get(baseUrl);
  if (pending) return pending;
  const probe = probeStrata(baseUrl).finally(() => workerProbes.delete(baseUrl));
  workerProbes.set(baseUrl, probe);
  return probe;
}

async function probeStrata(baseUrl) {
  try {
    const status = await probeJson(`${baseUrl}/status`, 900);
    if (status?.service !== 'strata' && status?.status !== 'ok') return null;
    const models = await probeJson(`${baseUrl}/models`, 900).catch(() => null);
    return {
      kind: 'strata',
      name: 'Strata engine',
      baseUrl,
      models: extractModelIds(models?.data),
      modelId: status.model ?? null,
      context: status.context?.native ?? null,
      loaded: status.loaded === true,
      dialects: Array.isArray(status.dialects) ? status.dialects : [],
      ...(typeof status.backend === 'string' && status.backend ? { backend: status.backend } : {}),
      ...(Array.isArray(status.backends) ? { backends: status.backends.filter((b) => typeof b === 'string' && b) } : {}),
      ...(Array.isArray(status.gpus) ? { gpus: status.gpus } : {}),
    };
  } catch {
    return null;
  }
}

export async function detectBackend(opts = {}) {
  const { force = false } = opts && typeof opts === 'object' ? opts : {};
  // 1. Strata's own engine, always first: it is the product's inference path.
  const strata = await workerProbe(strataUrl(), force);
  if (strata) {
    backend = strata;
    checkedAt = Date.now();
    return backend;
  }

  if (supervisor.isRunning()) {
    const status = supervisor.status();
    backend = {
      kind: 'engine',
      name: 'Strata engine · llama.cpp',
      baseUrl: `http://127.0.0.1:${status.port}/v1`,
      models: status.modelId ? [status.modelId] : [],
    };
    checkedAt = Date.now();
    return backend;
  }

  if (!force && backend && backend.kind !== 'engine' && backend.kind !== 'strata' && Date.now() - checkedAt < 20_000) return backend;

  for (const c of CANDIDATES) {
    try {
      const data = await probeJson(`${c.url}/models`, 700);
      const models = extractModelIds(data?.data);
      if (!chatModelId(models)) continue;   // a server that lists no model has nothing to answer with: not adopted (#5574)
      backend = {
        kind: 'openai-compatible',
        name: c.name,
        baseUrl: c.url,
        models,
      };
      checkedAt = Date.now();
      return backend;
    } catch {
      /* try the next candidate */
    }
  }

  if (requiresRealEngine()) {
    backend = {
      kind: 'unavailable',
      name: 'No Strata engine',
      baseUrl: null,
      models: [],
      error:
        `No Strata engine answered at ${strataUrl()} and no supervised engine is running. ` +
        'Start Strata (or load a model) and retry. Simulated output is disabled in this build.',
    };
    checkedAt = Date.now();
    return backend;
  }

  backend = {
    kind: 'demo',
    name: 'Strata demo engine',
    baseUrl: null,
    models: [],
    binary: null,
    // Every demo frame is labelled for the UI; nothing here may be recorded as a real result.
    simulated: true,
  };
  checkedAt = Date.now();
  return backend;
}

export function currentBackend() {
  if (supervisor.isRunning()) {
    const status = supervisor.status();
    return {
      kind: 'engine',
      name: 'Strata engine · llama.cpp',
      baseUrl: `http://127.0.0.1:${status.port}/v1`,
      models: status.modelId ? [status.modelId] : [],
    };
  }
  return backend;
}

/* ------------------------------------------------------------------- utils --- */

const CHUNK_MS = 26;

function tokenize(text) {
  const out = [];
  const words = text.split(WHITESPACE_SPLIT_RE);
  let buffer = '';
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    buffer += w;
    if (buffer.length >= 3 || w.includes('\n')) {
      out.push(buffer);
      buffer = '';
    }
  }
  if (buffer) out.push(buffer);
  return out;
}

export function estimateTokens(text) {
  const s = typeof text === 'string' ? text : '';
  return Math.max(1, Math.round(s.length / 3.8));
}

const sleep = (ms, signal) => new Promise((resolve) => {
  if (signal?.aborted) { resolve(); return; }
  const onAbort = () => { clearTimeout(t); resolve(); };
  const t = setTimeout(() => {
    signal?.removeEventListener?.('abort', onAbort);
    resolve();
  }, ms);
  t.unref?.();
  signal?.addEventListener?.('abort', onAbort, { once: true });
});

/* -------------------------------------------------------------- the stream --- */

// Same wire contract for an app-managed worker and an already-running
// Strata engine identified by /status. Never send these to arbitrary providers.
export function strataChatOptions({ model, arch, thinking = 'medium', thinkingBudget, rx7800xtAutoTune }) {
  const key = String(thinking).toLowerCase();
  let effort;
  if (arch === 'hy4flash' || HY4_FLASH_RE.test(model)) {
    effort = key === 'off' ? 'none' : key === 'max' || key === 'xhigh' ? 'max' : 'high';
  } else if (arch === 'inkling2_loop' || INKLING2_MINI_RE.test(model)) {
    effort = key === 'off' ? 'none' : key === 'xhigh' ? 'max' : key;
  } else {
    effort = key === 'off' ? 'none' : key === 'max' || key === 'xhigh' ? 'high' : key;
  }
  const extra = { reasoning_effort: effort };
  // Zero explicitly disables the engine's configured cap; omission preserves it.
  if (key !== 'off' && Number.isInteger(thinkingBudget) && thinkingBudget >= 0) {
    extra.reasoning_budget_tokens = Math.min(thinkingBudget, 262144);
  }
  if (rx7800xtAutoTune && typeof rx7800xtAutoTune === 'object' && !Array.isArray(rx7800xtAutoTune)) {
    extra.rx7800xtAutoTune = rx7800xtAutoTune;
  }
  return extra;
}

export async function streamChat({ message, history = [], systemPrompt = '', modelLabel, onFrame, signal, engine, candidates = [], thinking, thinkingBudget, rx7800xtAutoTune }) {
  const be = await detectBackend();

  if (be.kind === 'strata') {
    return proxyCompletion({
      baseUrl: be.baseUrl,
      message,
      history,
      systemPrompt,
      onFrame,
      signal,
      supervised: false,
      engine,
      modelId: be.modelId || 'strata',
      extra: strataChatOptions({ model: be.modelId, thinking, thinkingBudget, rx7800xtAutoTune }),
    });
  }

  if (be.kind === 'engine' || be.kind === 'openai-compatible') {
    return proxyCompletion({
      baseUrl: be.baseUrl,
      message,
      history,
      systemPrompt,
      onFrame,
      signal,
      supervised: be.kind === 'engine',
      engine,
      // an adopted server (Ollama, LM Studio, llama.cpp) is asked for a model it listed, not the placeholder "local" (#5574)
      ...(be.kind === 'openai-compatible' ? { modelId: chatModelId(be.models) } : {}),
    });
  }

  if (be.kind === 'unavailable') {
    // Fail loudly and specifically. This is a real, non-simulated error path.
    throw new Error(be.error ?? 'No Strata engine is available.');
  }

  return demoCompletion({ message, modelLabel, onFrame, signal, engine, candidates });
}

/* --------------------------------------------------------- real engine path --- */

export async function proxyCompletion({ baseUrl, message, history = [], systemPrompt = '', onFrame = () => {}, signal, supervised = false, engine, modelId = 'local', authorization, images = [], extra = {} } = {}) {
  const emitFrame = typeof onFrame === 'function' ? onFrame : () => {};
  const started = Date.now();
  engine?.beginReading(0, engine.variantId);
  const safeHistory = Array.isArray(history) ? history : [];
  const safeImages = Array.isArray(images) ? images : [];
  const safeExtra = extra && typeof extra === 'object' ? extra : {};
  const messages = [];
  if (systemPrompt) messages.push({ role: 'system', content: systemPrompt });
  for (let i = 0; i < safeHistory.length; i++) {
    const m = safeHistory[i];
    if (m && VALID_MESSAGE_ROLES.has(m.role)) messages.push({ role: m.role, content: m.content });
  }
  if (safeImages.length) {
    const parts = new Array(safeImages.length + 1);
    parts[0] = { type: 'text', text: message };
    for (let i = 0; i < safeImages.length; i++) {
      parts[i + 1] = { type: 'image_url', image_url: { url: safeImages[i]?.url } };
    }
    messages.push({ role: 'user', content: parts });
  } else {
    messages.push({ role: 'user', content: message });
  }

  const storeData = getStore();
  const sampling = samplingFromExpert(storeData?.expert) ?? {};
  // A desktop override (including greedy 0) beats Expert. Preserve the
  // existing desktop fallback for an explicit but invalid hint only.
  // Top-level request fields still win via ...safeExtra below.
  const { rx7800xtAutoTune: tune, ...wireExtra } = safeExtra;
  if (tune && Object.hasOwn(tune, 'temperature')) {
    sampling.temperature = Number.isFinite(tune.temperature)
      ? Math.min(2, Math.max(0, tune.temperature)) : sampling.temperature ?? 0.6;
  }
  const authHeader = authorization
    ? `Bearer ${authorization}`
    : supervised && storeData?.serving?.apiKey
      ? `Bearer ${storeData.serving.apiKey}`
      : null;
  const headers = authHeader
    ? { 'content-type': 'application/json', authorization: authHeader }
    : { 'content-type': 'application/json' };
  const res = await fetch(`${baseUrl}/chat/completions`, {
    method: 'POST',
    headers,
    signal,
    body: JSON.stringify({
      model: modelId,
      stream: true,
      stream_options: { include_usage: true },
      ...sampling,
      ...wireExtra,
      messages,
    }),
  });

  if (!res.ok || !res.body) {
    const detail = await res.text().catch(() => '');
    throw new Error(`Engine responded ${res.status}${detail ? `: ${detail.slice(0, 200)}` : ''}`);
  }

  const reader = res.body.getReader();
  // One underlying cancel across user abort, trailer timeout and final
  // cleanup. The proxy owns the bounded wait; the parser must not wait for
  // the same blocked cancellation a second time.
  let cancellation;
  const cancelOnce = (reason) => cancellation ??= (()=>{
    try { return Promise.resolve(reader.cancel(reason)).catch(()=>{}); }
    catch { return Promise.resolve(); }
  })();
  const stopListening = cancelOnAbort({cancel:cancelOnce}, signal);
  let out = null;
  let promptTokens = null;
  let cachedTokens = null;
  let firstTokenAt = null;
  let lastTokenAt = null;
  let streaming = true;
  let writing = false;
  let timings=null,finishReason=null;
  /* The speed shown while it streams is the decode speed of everything generated, reasoning included, from the first token: tokens
     (one per streamed chunk, or characters / 4 when the server batches) over the time since the first token, never the visible
     answer over the whole wall time. The engine's own numbers replace it when the answer is done. */
  let chunks=0,chars=0,lastStats=0;
  const liveStats=now=>{if(supervised||firstTokenAt===null)return;if(now-lastStats<400)return;const seconds=(now-firstTokenAt)/1000;if(seconds<.5)return;lastStats=now;
   const tokens=chars/Math.max(1,chunks)<8?chunks:Math.ceil(chars/4);emitFrame({type:'stats',tokensOut:tokens,tps:Number((tokens/seconds).toFixed(1)),source:'stream'});};

  let metricsInFlight = false;
  const metricsTicker = supervised
    ? setInterval(() => {
        if (metricsInFlight || !streaming) return;
        metricsInFlight = true;
        void supervisor.pollMetrics().then((m) => {
          if (streaming && m?.source === 'engine' && Number.isFinite(m.outputTps) && m.outputTps > 0) {
            emitFrame({ type: 'stats', tokensOut: out, tps: m.outputTps, promptTps: m.promptTps, source: 'engine' });
          }
        }).catch(() => {}).finally(() => { metricsInFlight = false; });
      }, 900)
    : null;
  metricsTicker?.unref?.();

  let streamDone = false;
  let hasAnswer = false;
  let toolSucceeded = false;
  let structuredReasoning = false;
  let inlineComplete = true;
  const PARTIAL = 'Partial output is preserved: the engine stream ended without a confirmed result.';
  const emitReasoning = (text) => {
    if (!text) return;
    const t=Date.now();
    if (firstTokenAt === null) {
      engine?.beginThinking();
      firstTokenAt = t;
    }
    lastTokenAt=t;
    chunks++; chars += text.length;
    emitFrame({ type: 'reasoning', text });
    signal?.throwIfAborted();
    liveStats(t);
    signal?.throwIfAborted();
  };
  const emitAnswer = (text) => {
    if (!text) return;
    const t=Date.now();
    if (!writing) { engine?.beginGenerating(); writing = true; }
    if (firstTokenAt === null) firstTokenAt = t;
    lastTokenAt=t;
    chunks++; chars += text.length;
    hasAnswer ||= /\S/.test(text);
    emitFrame({ type: 'delta', text });
    signal?.throwIfAborted();
    liveStats(t);
    signal?.throwIfAborted();
  };
  // X02: structured reasoning wins; only a leading inline <think> in a plain content stream
  // is split into reasoning / answer frames, with split tags held and literal code preserved.
  const inlineThought = createInlineThought(emitReasoning, emitAnswer);
  try {
    signal?.throwIfAborted();
    emitFrame({ type: 'start', demo: false });
    const stream = await readCompletionStream({
      reader,
      signal,
      fatalUtf8: true,
      strictFrames: true,
      cancelOnTermination: false,
      onEvent: (parsed) => {
        if (parsed.strata_mcp) {
          emitFrame({ type: 'native-tool', event: parsed.strata_mcp });
          if (parsed.strata_mcp.event === 'result' && parsed.strata_mcp.ok === true) toolSucceeded = true;
          signal?.throwIfAborted();
        }
        if (parsed.timings) timings = parsed.timings;
        const choice0 = parsed.choices?.[0];
        if (choice0?.finish_reason !== undefined && choice0.finish_reason !== null) {
          if (typeof choice0.finish_reason !== 'string') {
            throw new Error('Partial output is preserved: engine sent an invalid finish_reason.');
          }
          finishReason = choice0.finish_reason;
        }

        if (parsed.usage) {
          if (Number.isFinite(parsed.usage.prompt_tokens)) promptTokens = parsed.usage.prompt_tokens;
          if (Number.isFinite(parsed.usage.completion_tokens)) out = parsed.usage.completion_tokens;
          if (Number.isFinite(parsed.usage.prompt_tokens_details?.cached_tokens)) cachedTokens = parsed.usage.prompt_tokens_details.cached_tokens;
        }

        const delta = choice0?.delta;
        if (!delta) return;
        if ((delta.content != null && typeof delta.content !== 'string') ||
            (delta.reasoning_content != null && typeof delta.reasoning_content !== 'string')) {
          throw new Error('Partial output is preserved: engine sent a non-string delta.');
        }

        // Qwen3-style thinking models stream reasoning separately.
        if (typeof delta.reasoning_content === 'string' && delta.reasoning_content) {
          structuredReasoning = true;
          emitReasoning(delta.reasoning_content);
        }
        if (typeof delta.content === 'string' && delta.content) {
          if (structuredReasoning) emitAnswer(delta.content);
          else inlineThought.push(delta.content);
        }
      },
    });
    streamDone = Boolean(stream.doneSignal || stream.trailTimedOut);
    if (!structuredReasoning) inlineComplete = inlineThought.finish();
  } finally {
    streaming = false;
    if (metricsTicker) clearInterval(metricsTicker);
    stopListening();
    // X01/X02: always release the underlying stream — on success after [DONE], on a bounded
    // trail wait, on a parse failure, and on user abort — so no socket or reader is left behind.
    let cancelTimer = null;
    try {
      await Promise.race([
        cancelOnce(),
        new Promise((r) => {
          cancelTimer = setTimeout(r, 1000);
          cancelTimer.unref?.();
        }),
      ]);
    } catch { /* already closed */ } finally {
      if (cancelTimer !== null) clearTimeout(cancelTimer);
    }
    try { reader.releaseLock(); } catch { /* already released */ }
  }

  signal?.throwIfAborted();
  // X01: a clean terminal notice AND a substantive result (visible answer or successful tool
  // result) are both required. Reasoning-only, whitespace-only, cancelled, failed-tool-only,
  // unclosed reasoning tags and EOF before any terminal notice are preserved partials, never
  // counted as a successful turn. `length` is a real terminal reason, reported distinctly.
  const successFinish = finishReason === null || finishReason === 'stop' ||
    finishReason === 'length' || finishReason === 'tool_calls';
  if (!inlineComplete || !successFinish || !(streamDone || finishReason !== null) || !(hasAnswer || toolSucceeded)) {
    throw new Error(PARTIAL);
  }
  if (finishReason === null) finishReason = 'stop';
  const endedAt = Date.now();
  const durationMs = Math.max(0, endedAt - started);
  // The observed decode interval ends at the last received token, not after
  // a usage trailer or a slow cancellation. Wall duration remains separate.
  const decodeMs = firstTokenAt !== null && lastTokenAt !== null ? Math.max(0,lastTokenAt-firstTokenAt) : 0;
  // D1 / X02: an engine-reported timing frame is authoritative; a speed derived from stream
  // text or wall time is always flagged as estimated, never shown as engine-measured.
  const engineMeasured = Number.isFinite(timings?.predicted_per_second) && timings.predicted_per_second >= 0;
  const rawTps = engineMeasured
    ? timings.predicted_per_second
    : out !== null && decodeMs > 0
      ? Number((out / (decodeMs / 1000)).toFixed(1))
      : null;
  const tps = Number.isFinite(rawTps) ? rawTps : null;
  const tpsEstimated = !engineMeasured;
  const source = engineMeasured ? 'engine' : 'stream';
  const usageSource = promptTokens !== null && out !== null ? 'reported' : 'unavailable';

  const result = { tokensIn: promptTokens, tokensOut: out, cachedTokens, tps, tpsEstimated, source, promptTps:Number.isFinite(timings?.prompt_per_second)?timings.prompt_per_second:null,hitRate:Number.isFinite(timings?.hit_rate)?timings.hit_rate:null,pcieShare:Number.isFinite(timings?.pcie_share)?timings.pcie_share:null,finishReason,durationMs, usageSource, ttftMs: firstTokenAt === null ? null : Math.max(0, firstTokenAt - started) };
  emitFrame({ type: 'done', ...result, demo: false });
  return result;
}

/* --------------------------------------------------------------- demo path --- */

const wantsPreviewExamples = message => PREVIEW_EXAMPLES_RE.test(message);
const previewExamples = [
  { id:'sample-website', kind:'website', title:'Fieldnotes — website', url:'/examples/fieldnotes.html', demo:true },
  { id:'sample-markdown', kind:'markdown', title:'project-brief.md', url:'/examples/project-brief.md', demo:true },
  { id:'sample-pdf', kind:'pdf', title:'project-brief.pdf', url:'/examples/project-brief.pdf', demo:true },
];
function demoAnswer(prompt, variantLabel) {
  const p = prompt.toLowerCase();
  const lead = `Running on ${variantLabel}. `;
  if (wantsPreviewExamples(prompt)) return 'Here are three example outputs for a small project called Fieldnotes. Open the website, Markdown brief or PDF below to review it beside our conversation. These are built-in preview examples.';

  if (DEMO_REPO_RE.test(p)) {
    return `${lead}Here is the short version of what that file is telling you.

**What it is** — a local inference app: one model, one engine, tuned to the machine it runs on.

**The important parts**
- The engine host detects your hardware before anything downloads.
- Models are suggested by memory class. Fit and memory figures are estimates.
- Prompt reading and generation appear separately. This demo uses simulated values.

**What I would do next**
1. Check the \`Models\` tab and confirm the recommended variant matches your RAM class.
2. Open \`Monitor\` while a long prompt runs and watch prompt throughput — that is usually the bottleneck, not generation.
3. If replies feel slow, lower the context length in \`Engine tuning\` before changing sampling values.

Ask me about any specific section and I will go deeper.`;
  }

  if (DEMO_CACHE_RE.test(p)) {
    return `${lead}Think of the KV cache as the model's short-term memory for the conversation.

Every token you send gets turned into a key and a value vector, and those vectors are kept so the model does not have to re-read the whole prompt on every new token. That is why the first token is slow and the rest are fast.

**Why it matters on your machine**
- Cache size scales with **context length × layers × head width**.
- At INT8 the cache is roughly half the size of FP16, at a small quality cost.
- A 32K context can easily cost more memory than the model weights on a small machine.

If memory is tight, cut context length first — it is the single biggest lever.`;
  }

  return `${lead}Short answer first, then the reasoning.

**Short answer** — yes, and the useful part is *where* the cost lands. On a single local model the trade is almost always memory against latency.

**What I would check on this machine**
1. Monitor separates prompt reading from answer generation.
2. Each reading identifies its source, including simulated or unavailable values.
3. Context describes how much text the model can consider; it is not a quality score.

This is a demo response. Real answers require a connected inference engine.`;
}

/**
 * Picks a file that is actually in the workspace.
 *
 * The demo used to propose reading `README.md` on every machine, including ones
 * with no README at the root. A proposal naming a file that does not exist is a
 * bad demonstration and, worse, an approval that grants access to nothing.
 *
 * @param candidates relative paths the host found in the workspace.
 */
function pickReadable(candidates) {
  if (!candidates.length) return null;
  let anyReadme = null;
  let firstMd = null;
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    if (README_EXACT_RE.test(c)) return c;
    if (anyReadme === null && README_ANY_RE.test(c)) anyReadme = c;
    if (firstMd === null && MD_EXT_RE.test(c)) firstMd = c;
  }
  return anyReadme ?? firstMd ?? candidates[0];
}

/** Which tools the demo engine would reach for, given the prompt. */
function proposeTools(message, candidates = []) {
  const p = message.toLowerCase();
  const tools = [];
  if (PROPOSE_READ_RE.test(p)) {
    const path = pickReadable(candidates);
    if (path) {
      tools.push({
        id: 'read_file',
        name: 'Read file',
        args: { path },
        preview: path,
        effect: 'Reads a file inside the workspace. Nothing leaves this computer.',
        scope: 'read',
      });
    }
  }
  if (PROPOSE_RUN_RE.test(p)) {
    tools.push({
      id: 'run_command',
      name: 'Run command',
      args: { command: 'npm test -- --runInBand' },
      preview: 'npm test -- --runInBand',
      effect: 'Runs a shell command in the workspace and returns the output.',
      scope: 'write',
    });
  }
  if (PROPOSE_EDIT_RE.test(p)) {
    tools.push({
      id: 'write_file',
      name: 'Edit file',
      args: { path: 'src/app/App.tsx', change: 'apply the requested change' },
      preview: 'src/app/App.tsx · 1 hunk',
      effect: 'Writes to a file inside the workspace. A diff is shown first.',
      scope: 'write',
    });
  }
  return tools.slice(0, 2);
}

async function demoCompletion({ message = '', modelLabel, onFrame = () => {}, signal, engine, candidates = [] } = {}) {
  const safeMessage = typeof message === 'string' ? message : String(message ?? '');
  const variety = modelLabel ?? 'the loaded model';
  const promptTokens = estimateTokens(safeMessage);

  onFrame({ type: 'start', demo: true, backend: 'demo', promptTokens });

  // Propose tool calls before answering — this is how a local agent behaves,
  // and it is the flow the approval card exists for.
  for (const tool of wantsPreviewExamples(safeMessage) ? [] : proposeTools(safeMessage, Array.isArray(candidates) ? candidates : [])) {
    onFrame({ type: 'tool', tool });
  }
  await engine?.beginReading(promptTokens, engine?.variantId);

  const step = Math.max(1, Math.round(promptTokens / 14));
  for (let done = 0; done <= promptTokens; done += step) {
    signal?.throwIfAborted();
    engine?.progressReading(Math.min(done, promptTokens));
    await sleep(CHUNK_MS * 2, signal);
  }
  engine?.progressReading(promptTokens);
  await sleep(220, signal);
  signal?.throwIfAborted();

  engine?.beginGenerating();
  const chunks = tokenize(demoAnswer(safeMessage, variety));
  const started = Date.now();
  let emitted = 0;

  for (const chunk of chunks) {
    signal?.throwIfAborted();
    onFrame({ type: 'delta', text: chunk });
    emitted += estimateTokens(chunk);
    if (emitted % 3 === 0) {
      const seconds = Math.max(0.001, (Date.now() - started) / 1000);
      onFrame({ type: 'stats', tokensOut: emitted, tps: Number((emitted / seconds).toFixed(1)) });
    }
    await sleep(CHUNK_MS, signal);
  }

  const durationMs = Date.now() - started;
  const tps = Number((emitted / Math.max(0.001, durationMs / 1000)).toFixed(1));
  signal?.throwIfAborted();
  if (wantsPreviewExamples(safeMessage)) onFrame({ type: 'artifacts', artifacts: previewExamples });
  onFrame({ type: 'done', tokensIn: promptTokens, tokensOut: emitted, tps, durationMs, demo: true, usageSource: 'demo' });
  return { tokensIn: promptTokens, tokensOut: emitted, durationMs, tps, usageSource: 'demo' };
}

/**
 * The start-up line "inference · ...". The worker that serves a model is only running once a model is loaded, so on a restart nothing answers
 * at the worker's address even though the engine is installed and usable; the line says that instead of "No Strata engine".
 * `engine` is Control's answer (null when there is no Control, as in a source checkout).
 */
export function inferenceLine(opts = {}) {
  const { backend, engine = null, settled = true } = opts && typeof opts === 'object' ? opts : {};
  if (!settled) return 'unpacking the bundled engine… (about a minute the first time)';
  if (backend?.kind !== 'unavailable' || !engine) return backend?.name ?? 'No Strata engine';
  if (engine.usable) return `Strata engine${engine.engine?.version ? ' ' + engine.engine.version : ''} is installed; no model is loaded yet`;
  return engine.notice ? `No Strata engine for this PC. ${engine.notice}` : backend.name;
}
