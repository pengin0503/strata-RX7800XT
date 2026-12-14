/**
 * The engine's own answer speed for one assistant turn: every token its requests produced (thinking, answer and tool calls; with
 * MTP drafting only the tokens it kept) over the time they spent decoding. These are the numbers the Monitor and `/metrics` show,
 * so the chat footer reads the same. Nothing here is a guess from the stream: it returns null when the engine does not say.
 */

// A turn cancelled before its first model call owns no request. In
// particular, slice(-0) would return the entire engine history.
function requestLimit(attempts = Infinity) {
  if (attempts === Infinity) return Infinity;
  return Number.isFinite(attempts) && attempts >= 1 ? Math.floor(attempts) : 0;
}

/** Sum the engine's finished requests that began at or after `since` (ms). `attempts` is how many model requests the turn made:
 *  when the engine lists more (another chat ran at the same time), only the newest `attempts` are the turn's. */
export function sumEngineRequests(requests, { since, attempts = Infinity } = {}) {
  if (!Array.isArray(requests) || !Number.isFinite(since)) return null;
  const limit = requestLimit(attempts);
  if (!limit) return null;
  const mine = requests
    .filter(r => Number.isFinite(r?.time) && r.time * 1000 >= since - 1500)
    .sort((a, b) => a.time - b.time)
    .slice(-limit);
  let tokens = 0, decodeMs = 0, promptRead = 0, promptMs = 0;
  for (const r of mine) {
    const made = Number.isFinite(r.engine_generated) ? r.engine_generated : r.output_tokens;
    if (!Number.isFinite(made) || !(made > 0) || !Number.isFinite(r.decode_ms) || !(r.decode_ms > 0)) continue;
    tokens += made; decodeMs += r.decode_ms;
    const promptTokens = Number.isFinite(r.prompt_tokens) ? r.prompt_tokens : 0;
    const reused = Number.isFinite(r.reused) ? r.reused : 0;
    const read = Number.isFinite(r.prompt_read) ? r.prompt_read : promptTokens - reused;
    if (Number.isFinite(read) && read > 0 && Number.isFinite(r.prompt_ms) && r.prompt_ms > 0) {
      promptRead += read; promptMs += r.prompt_ms;
    }
  }
  if (!(tokens > 0 && decodeMs > 0)) return null;
  const rawTps = tokens / (decodeMs / 1000);
  if (!Number.isFinite(rawTps)) return null;
  const rawPromptTps = promptRead > 0 && promptMs > 0 ? promptRead / (promptMs / 1000) : NaN;
  return {
    tokens, decodeMs, tps: Number(rawTps.toFixed(1)),
    promptTps: Number.isFinite(rawPromptTps) ? Number(rawPromptTps.toFixed(1)) : null,
  };
}

/** Ask a local engine for its request history. Any failure is null: the caller keeps the stream's own estimate. */
export async function turnEngineSpeed({ baseUrl, key, since, attempts, fetcher = fetch, timeoutMs = 1500 } = {}) {
  if (!Number.isFinite(since) || !requestLimit(attempts)) return null;
  try {
    const parsed = new URL(baseUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    const ms = Number.isFinite(timeoutMs) && timeoutMs > 0 ? Math.floor(timeoutMs) : 1500;
    const res = await fetcher(`${parsed.origin}/metrics?requests=all`, {
      signal: AbortSignal.timeout(ms),
      headers: key ? { authorization: `Bearer ${key}` } : undefined,
    });
    if (!res?.ok) {
      res?.body?.cancel?.().catch(() => {});
      return null;
    }
    return sumEngineRequests((await res.json())?.requests, { since, attempts });
  } catch { return null; }
}
