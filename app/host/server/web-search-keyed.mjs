/**
 * Search through a service the person has their own key for: Exa or Perplexity (the Harness ships both as separate packages the app's
 * bundle leaves out, so these are the same two small calls written here; DeepSeek's provider is in the bundle and is used as it is).
 * Shapes follow the Harness's providers (packages/web/web-search-exa and web-search-perplexity at the pinned commit).
 */
import { SearchUnavailable } from './web-search-ddg.mjs';

const DEFAULT_TIMEOUT_MS = 20_000;
const MAX_RESPONSE_BYTES = 2 * 1024 * 1024;
const ALLOWED_HOSTS = new Set(['api.exa.ai', 'api.perplexity.ai']);

const abortError = e => e?.name === 'AbortError' || e?.name === 'TimeoutError';

function assertAllowedEndpoint(url) {
  let parsed;
  try { parsed = new URL(url); } catch { throw new SearchUnavailable('Invalid search endpoint.', 'WEB_PROVIDER_ERROR'); }
  if (parsed.protocol !== 'https:' || !ALLOWED_HOSTS.has(parsed.hostname)) {
    throw new SearchUnavailable('Search endpoint is not allowed.', 'WEB_PROVIDER_ERROR');
  }
}

function safeResultUrl(raw) {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:' ? trimmed : null;
  } catch {
    return null;
  }
}

async function readBoundedText(res, maxBytes) {
  if (!res.body || typeof res.body.getReader !== 'function') {
    const text = typeof res.text === 'function' ? await res.text() : JSON.stringify(await res.json());
    if (Buffer.byteLength(text, 'utf8') > maxBytes) throw new Error('Response body too large');
    return text;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const chunk = value instanceof Uint8Array ? value : Buffer.from(value);
      total += chunk.byteLength;
      if (total > maxBytes) {
        await reader.cancel().catch(() => {});
        throw new Error('Response body too large');
      }
      chunks.push(chunk);
    }
  } finally {
    try { reader.releaseLock(); } catch { /* already released */ }
  }
  return Buffer.concat(chunks).toString('utf8');
}

async function call(service, url, options, signal, timeoutMs = DEFAULT_TIMEOUT_MS) {
  assertAllowedEndpoint(url);
  if (signal?.aborted) throw new SearchUnavailable('The search was cancelled.', 'WEB_ABORTED', { cause: signal.reason });

  const controller = new AbortController();
  let timedOut = false;
  const safeTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : DEFAULT_TIMEOUT_MS;
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, safeTimeout);
  timer.unref?.();

  const onAbort = () => controller.abort(signal.reason);
  if (signal && typeof signal.addEventListener === 'function') {
    signal.addEventListener('abort', onAbort, { once: true });
  }

  let res;
  try {
    try { res = await fetch(url, { ...options, redirect: 'error', signal: controller.signal }); }
    catch (error) {
      if (timedOut) throw new SearchUnavailable(`${service} took too long to answer. Try again.`, 'WEB_PROVIDER_ERROR', { cause: error });
      if (signal?.aborted || abortError(error)) throw new SearchUnavailable('The search was cancelled.', 'WEB_ABORTED', { cause: error });
      throw new SearchUnavailable(`The search could not reach ${service}. Check the internet connection and try again.`, 'WEB_PROVIDER_ERROR', { cause: error });
    }
    if (!res.ok) {
      let detail = '';
      try {
        const rawText = await readBoundedText(res, 64 * 1024);
        const body = JSON.parse(rawText);
        if (body && typeof body === 'object') {
          detail = typeof body.error === 'string' ? body.error : body.error?.message ?? body.message ?? '';
        }
      } catch { /* not JSON or oversized */ }
      if (res.status === 401 || res.status === 403) throw new SearchUnavailable(`${service} did not accept the key. Check it in Settings, Tools.`, 'WEB_PROVIDER_ERROR');
      if (res.status === 429) throw new SearchUnavailable(`${service} says there have been too many searches. Try again in a minute.`, 'WEB_RATE_LIMITED');
      throw new SearchUnavailable(`${service} could not search (error ${res.status}).${detail ? ' ' + String(detail).slice(0, 200) : ''}`, 'WEB_PROVIDER_ERROR');
    }
    try {
      const rawText = await readBoundedText(res, MAX_RESPONSE_BYTES);
      const parsed = JSON.parse(rawText);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('Unexpected response shape');
      return parsed;
    } catch (error) {
      if (timedOut) throw new SearchUnavailable(`${service} took too long to answer. Try again.`, 'WEB_PROVIDER_ERROR', { cause: error });
      if (signal?.aborted || abortError(error)) throw new SearchUnavailable('The search was cancelled.', 'WEB_ABORTED', { cause: error });
      throw new SearchUnavailable(`${service} sent an answer that could not be read.`, 'WEB_PROVIDER_ERROR', { cause: error });
    }
  } finally {
    clearTimeout(timer);
    if (signal && typeof signal.removeEventListener === 'function') {
      signal.removeEventListener('abort', onAbort);
    }
  }
}

export function createExaSearch({ key }) {
  const resolveKey = () => String((typeof key === 'function' ? key() : key) ?? '').trim();
  return {
    id: 'exa',
    available: () => Boolean(resolveKey()),
    async search(request, signal) {
      const apiKey = resolveKey();
      if (!apiKey) throw new SearchUnavailable('Exa did not accept the key. Check it in Settings, Tools.', 'WEB_PROVIDER_ERROR');
      const query = String(request?.query ?? '');
      const numResults = Number.isFinite(request?.maxResults) && request.maxResults > 0 ? Math.floor(request.maxResults) : undefined;
      const body = await call('Exa', 'https://api.exa.ai/search', {
        method: 'POST',
        headers: { authorization: `Bearer ${apiKey}`, 'content-type': 'application/json', accept: 'application/json' },
        body: JSON.stringify({ query, type: 'auto', contents: { highlights: { highlightsPerUrl: 1 } }, ...(numResults ? { numResults } : {}) }),
      }, signal);
      const results = Array.isArray(body.results) ? body.results : [];
      const sources = results.flatMap(r => {
        if (!r || typeof r !== 'object') return [];
        const safeUrl = safeResultUrl(r.url);
        if (!safeUrl) return [];
        const highlights = Array.isArray(r.highlights) ? r.highlights : [];
        const snippet = highlights.find(h => String(h ?? '').trim());
        return snippet === undefined ? [] : [{ url: safeUrl, ...(r.title ? { title: String(r.title) } : {}), snippet: String(snippet), ...(r.publishedDate ? { publishedAt: String(r.publishedDate) } : {}) }];
      });
      return { sources, truncated: false };
    },
  };
}

export function createPerplexitySearch({ key }) {
  const resolveKey = () => String((typeof key === 'function' ? key() : key) ?? '').trim();
  return {
    id: 'perplexity',
    available: () => Boolean(resolveKey()),
    async search(request, signal) {
      const apiKey = resolveKey();
      if (!apiKey) throw new SearchUnavailable('Perplexity did not accept the key. Check it in Settings, Tools.', 'WEB_PROVIDER_ERROR');
      const query = String(request?.query ?? '');
      const body = await call('Perplexity', 'https://api.perplexity.ai/chat/completions', {
        method: 'POST',
        headers: { authorization: `Bearer ${apiKey}`, 'content-type': 'application/json', accept: 'application/json' },
        body: JSON.stringify({ model: 'sonar', max_tokens: 1024, messages: [{ role: 'user', content: query }] }),
      }, signal);
      const content = Array.isArray(body.choices) ? body.choices[0]?.message?.content : undefined;
      const sources = Array.isArray(body.search_results)
        ? body.search_results.flatMap(r => {
          if (!r || typeof r !== 'object') return [];
          const safeUrl = safeResultUrl(r.url);
          return safeUrl ? [{ url: safeUrl, ...(r.title ? { title: String(r.title) } : {}), ...(r.snippet ? { snippet: String(r.snippet) } : {}), ...(r.date ? { publishedAt: String(r.date) } : {}) }] : [];
        })
        : (Array.isArray(body.citations) ? body.citations : []).flatMap(url => {
          const safeUrl = safeResultUrl(url);
          return safeUrl ? [{ url: safeUrl }] : [];
        });
      return { ...(typeof content === 'string' && content ? { content } : {}), sources, truncated: false };
    },
  };
}
