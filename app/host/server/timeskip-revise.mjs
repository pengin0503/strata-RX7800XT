#!/usr/bin/env node
/**
 * One revision attempt for Time-skip, performed by the app's own assistant.
 *
 * Strata Control runs this as its `--revise-command`, with the candidate folder (an isolated copy of the user's work) as the working
 * directory, the request in STRATA_TIMESKIP_PROMPT and the attempt number in STRATA_TIMESKIP_ATTEMPT. It asks the host (which owns the
 * model and the Harness) for one agent turn inside that folder and returns when the turn ends. Exit 0 means "an attempt was made", not
 * "it helped": whether it helped is decided by the checks and, failing those, by the person.
 *
 * The host answers with a STREAM of one-line JSON messages (`beat`, `activity`, then `result` or `error`) and sends the first one at once.
 * A turn on a slow computer can take many minutes with nothing to say; an answer that sends no byte for five minutes is abandoned by
 * Node's fetch, which is how a Time-skip used to end with "The assistant could not be reached".
 */
const MAX_LINE_CHARS = 4 * 1024 * 1024;
const DEFAULT_IDLE_MS = 10 * 60_000;
const LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '::1', '[::1]']);

const base = process.env.STRATA_HOST_URL;
const secret = process.env.STRATA_INTERNAL_SECRET;
const prompt = process.env.STRATA_TIMESKIP_PROMPT ?? '';
const rawAttempt = Number(process.env.STRATA_TIMESKIP_ATTEMPT ?? 1);
const attempt = Number.isFinite(rawAttempt) && rawAttempt >= 1 ? Math.floor(rawAttempt) : 1;
const rawIdleMs = Number(process.env.STRATA_TIMESKIP_IDLE_MS ?? DEFAULT_IDLE_MS);
const idleMs = Number.isFinite(rawIdleMs) && rawIdleMs > 0 ? Math.min(rawIdleMs, 2_147_483_647) : DEFAULT_IDLE_MS;

if (!base || !secret || !prompt) {
  console.error('The revision step needs the Strata app to be running.');
  process.exit(2);
}

let endpoint;
try {
  endpoint = new URL('/api/internal/timeskip-revise', base);
  if (!/^https?:$/.test(endpoint.protocol) || !LOOPBACK_HOSTS.has(endpoint.hostname.toLowerCase())) {
    console.error('The revision step only connects to the local Strata host.');
    process.exit(2);
  }
} catch {
  console.error('The revision step needs a valid Strata host URL.');
  process.exit(2);
}

const controller = new AbortController();
let idleTimer = null;
let reader = null;
const abortStream = reason => {
  if (!controller.signal.aborted) controller.abort(reason);
  if (reader) void reader.cancel().catch(() => {});
};
const resetIdle = () => {
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => abortStream(new Error('stream idle timeout')), idleMs);
  idleTimer.unref?.();
};
const onSignal = () => abortStream(new Error('interrupted'));
process.once('SIGINT', onSignal);
process.once('SIGTERM', onSignal);

try {
  resetIdle();
  const res = await fetch(endpoint, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-strata-internal': secret },
    body: JSON.stringify({ cwd: process.cwd(), prompt, attempt }),
    signal: controller.signal,
  });
  if (!res.ok || !res.body) {
    const body = await res.json().catch(() => ({}));
    console.error(body.error ?? `The assistant could not make the change (HTTP ${res.status}).`);
    process.exit(1);
  }
  reader = res.body.getReader();
  if (controller.signal.aborted) throw controller.signal.reason ?? new Error('aborted');
  const decoder = new TextDecoder();
  let buffer = '';
  let result = null, failure = null;
  const take = line => {
    if (!line.trim()) return;
    let message;
    try { message = JSON.parse(line); } catch { return; }
    if (!message || typeof message !== 'object') return;
    if (message.type === 'result') result = String(message.text ?? '').trim();
    else if (message.type === 'error') failure = String(message.message ?? 'The assistant could not make the change.');
  };
  for (;;) {
    const { value, done } = await reader.read();
    if (controller.signal.aborted) throw controller.signal.reason ?? new Error('aborted');
    if (value) {
      resetIdle();
      buffer += decoder.decode(value, { stream: true });
      if (buffer.length > MAX_LINE_CHARS) {
        failure = 'The assistant response exceeded the maximum line size.';
        break;
      }
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';
      lines.forEach(take);
    }
    if (done) break;
  }
  if (controller.signal.aborted) throw controller.signal.reason ?? new Error('aborted');
  buffer += decoder.decode();
  if (!failure) take(buffer);
  if (failure) { console.error(failure); process.exit(1); }
  if (result === null) { console.error('The assistant stopped before it finished.'); process.exit(1); }
  console.log(result);
} catch (e) {
  console.error(`The assistant could not be reached: ${e?.message ?? e}`);
  process.exit(1);
} finally {
  clearTimeout(idleTimer);
  process.off('SIGINT', onSignal);
  process.off('SIGTERM', onSignal);
  try { await reader?.cancel(); } catch { /* already closed */ }
}
