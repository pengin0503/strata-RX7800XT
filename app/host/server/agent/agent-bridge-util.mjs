/**
 * Shared pure helpers, typed errors, Node 18 AbortSignal combinator,
 * safe JSON parsing, and Linux SIGTERM->SIGKILL runtime cleanup for agent-bridge.
 */
import { fileURLToPath } from 'node:url';

/**
 * Which provider a turn talks to. A route the app can forward (a local model, or an OpenAI-style server on this computer or network) goes
 * through the host's forwarding endpoint: always, so the endpoint can read whether a tool call could not run (TOOLCALL-B), and so the person's
 * Response settings can be added. `STRATA_AGENT_FORWARD=0` (a rollback; nobody needs it) goes back to forwarding only while a setting differs.
 * A cloud route is never forwarded.
 */
export function agentProvider(route, { budget = 0, sampling = null, forwardAlways = true } = {}) {
  if (!route || typeof route !== 'object') return '';
  return route.shaped && (forwardAlways || budget || sampling) ? route.shaped[budget] ?? route.route : route.route;
}

/** How often one turn asks the agent to carry on after a reply the length limit cut (each time in smaller pieces). */
export const MAX_RECOVERY_PROMPTS = 2;
/** Replies the agent started by itself (a background command finished) that ended while no page was attached, kept per chat until a page takes them (#6070 review). */
export const WOKEN_KEPT = 8;

/**
 * A failure the person can read. `message` is a plain sentence with the next step; `details` keeps the technical
 * text for the Details disclosure (experts), already free of secrets.
 */
export class AgentUnavailable extends Error {
  constructor(message, code = 'agent-unavailable', details = null) { super(message); this.name = 'AgentUnavailable'; this.code = code; this.details = details; }
}

/** The plain sentence for a raw agent failure text, whatever produced it. */
export function plainAgentFailure(raw) {
  const text = String(raw ?? '');
  if (/did not print its address|exited during start|could not start|ECONNREFUSED.*127\.0\.0\.1|refused the launch token|socket/i.test(text)) return 'The coding assistant could not start. Try again. If it keeps happening, close and reopen Strata.';
  if (/process stopped|lost the session stream|stream did not open|session stream/i.test(text)) return 'The coding assistant stopped unexpectedly, so this answer is incomplete. Send your message again.';
  if (/did not accept the message/i.test(text)) return 'The coding assistant did not take this message. Send it again in a moment.';
  return text;
}

/**
 * A failure thrown while a turn starts, as `{ message, details, code }` for the chat's error card. The agent's own errors read like
 * `session/create: tool-bash (...): waiting for shell ...` (a plugin chain that never started): never shown raw. The plain sentence
 * goes in `message`; the technical text goes in `details`, which the app shows only behind Details.
 */
export function plainTurnFailure(err) {
  const raw = String(err?.message ?? err ?? '');
  const details = typeof err?.details === 'string' && err.details ? err.details : raw;
  if (err instanceof AgentUnavailable) return { message: err.message, details, code: err.code ?? 'AGENT_ERROR' };
  if (err?.code === 'agent-preset/invalid' || /waiting for (shell|subprocess|ptcRuntime|workflowEngine|sandbox)|failed to import|did not activate/i.test(raw)) {
    return { message: 'The coding assistant is missing a part it needs, so it cannot work on files yet. Close and reopen Strata. If it keeps happening, reinstall Strata. Chatting without tools still works.', details, code: 'AGENT_INCOMPLETE' };
  }
  if (/^[a-z][a-z-]*\/[a-z][a-z-]*: /i.test(raw) || /^(gateway|rpc)\b/i.test(raw)) {
    return { message: 'The coding assistant could not start this message. Try again. If it keeps happening, close and reopen Strata.', details, code: err?.code ?? 'AGENT_ERROR' };
  }
  return { message: plainAgentFailure(raw), details, code: err?.code ?? 'AGENT_ERROR' };
}

/** The Harness's plugins start one after another: until they are all up, session/create answers "<plugin>: waiting for <service>". */
const STARTING_UP = /waiting for (shell|subprocess|ptcRuntime|workflowEngine|sandbox)/i;

/** A call to the agent's gateway that never got an answer (no connection, refused, dropped, timed out), as opposed to an answer that said no. */
export function agentUnreachable(e) {
  const code = e?.cause?.code ?? e?.code;
  return (e instanceof TypeError && /fetch failed/i.test(String(e.message))) || e?.name === 'AbortError' || e?.name === 'TimeoutError'
    || ['ECONNREFUSED', 'ECONNRESET', 'EPIPE', 'UND_ERR_SOCKET', 'UND_ERR_CONNECT_TIMEOUT', 'gateway/not-connected'].includes(code);
}

/**
 * Create a Harness session, waiting for its plugins to finish starting.
 */
export async function createSessionWhenReady(create, opts = {}) {
  const { readyMs = 60_000, retryMs = 1_500, onWait = () => {}, cancelled = () => false, now = Date.now } = opts ?? {};
  const ready = Number.isFinite(readyMs) && readyMs >= 0 ? readyMs : 60_000;
  const retry = Number.isFinite(retryMs) && retryMs > 0 ? retryMs : 1_500;
  const until = now() + ready;
  for (;;) {
    if (cancelled()) return null;
    try { return await create(); } catch (e) {
      const text = String(e?.message ?? e ?? '');
      if (!STARTING_UP.test(text)) throw e;
      if (now() >= until) throw new AgentUnavailable('The assistant could not start. Try again in a moment.', 'AGENT_NOT_READY', text);
      onWait();
      await new Promise(r => { const t = setTimeout(r, retry); t.unref?.(); });
      if (cancelled()) return null;
    }
  }
}

/** Attached pictures (data addresses) as the Harness's image prompt parts. */
export function imageParts(images) {
  return (Array.isArray(images) ? images : []).map(i => {
    const m = /^data:(image\/(?:png|jpeg|webp));base64,(.+)$/.exec(String(i?.url ?? ''));
    return m ? { type: 'image', mediaType: m[1], data: m[2], name: String(i?.name ?? 'Picture').slice(0, 120) } : null;
  }).filter(Boolean);
}

/** A timer that never keeps the process alive by itself. */
export const after = (ms, fn) => { const delay = Number.isFinite(ms) && ms >= 0 ? ms : 0; const t = setTimeout(fn, delay); t.unref?.(); return t; };

/** Node 18-compatible AbortSignal combiner (AbortSignal.any requires Node 20.3+) with listener cleanup. */
export function combineSignals(signals) {
  const list = (Array.isArray(signals) ? signals : []).filter(s => s && typeof s.addEventListener === 'function');
  if (list.length === 0) return { signal: new AbortController().signal, cleanup: () => {} };
  if (list.length === 1) return { signal: list[0], cleanup: () => {} };
  if (typeof AbortSignal !== 'undefined' && typeof AbortSignal.any === 'function') {
    return { signal: AbortSignal.any(list), cleanup: () => {} };
  }
  const ac = new AbortController();
  for (const s of list) {
    if (s.aborted) {
      ac.abort(s.reason);
      return { signal: ac.signal, cleanup: () => {} };
    }
  }
  const listeners = [];
  const cleanup = () => {
    for (const [s, fn] of listeners) {
      try { s.removeEventListener('abort', fn); } catch { /* ignore */ }
    }
    listeners.length = 0;
  };
  for (const s of list) {
    const onAbort = () => { cleanup(); ac.abort(s.reason); };
    s.addEventListener('abort', onAbort, { once: true });
    listeners.push([s, onAbort]);
  }
  return { signal: ac.signal, cleanup };
}

/** Safe JSON.parse that only returns a non-null plain object (protects against JSON.parse("null")/arrays/primitives). */
export function safeParseJsonObject(raw, fallback = null) {
  try {
    const parsed = JSON.parse(String(raw ?? ''));
    return parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : fallback;
  } catch {
    return fallback;
  }
}

export function beforeAbort(work, signal) {
  if (!signal) return Promise.resolve().then(() => work());
  if (signal.aborted) return Promise.reject(signal.reason ?? Object.assign(new Error('Aborted'), { name: 'AbortError' }));
  return new Promise((resolve, reject) => {
    const abort = () => reject(signal.reason ?? Object.assign(new Error('Aborted'), { name: 'AbortError' }));
    signal.addEventListener('abort', abort, { once: true });
    Promise.resolve().then(() => {
      signal.throwIfAborted?.();
      if (signal.aborted) throw (signal.reason ?? Object.assign(new Error('Aborted'), { name: 'AbortError' }));
      return work();
    }).then(resolve, reject).finally(() => signal.removeEventListener('abort', abort));
  });
}

/** The app's own host folder: never a place an answer's files can be (this file lives in <host>/server/agent). */
export const HOST_DIR = fileURLToPath(new URL('../..', import.meta.url));

export const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; };

/** Check whether a POSIX PID is still alive. */
function isPidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 1 || pid === process.pid) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return e?.code === 'EPERM';
  }
}

/**
 * Stop a Harness runtime cleanly and prevent Linux subprocess zombies via bounded SIGTERM -> SIGKILL escalation.
 */
export async function stopRuntimeCleanly(runtime, opts = {}) {
  if (!runtime) return;
  const { graceMs = 3000, log = () => {} } = opts ?? {};
  const grace = Number.isFinite(graceMs) && graceMs >= 0 ? graceMs : 3000;
  try { runtime.events?.close?.(); } catch { /* best effort */ }
  try { runtime.gw?.close?.(); } catch { /* best effort */ }
  const hp = runtime.hp;
  const pid = hp?.pid ?? null;
  if (hp && typeof hp.stop === 'function') {
    let waitTimer = null;
    try {
      const stopPromise = Promise.resolve()
        .then(() => hp.stop({ graceMs: grace }))
        .catch(e => { log(`agent · runtime stop error: ${e?.message ?? e}`); });
      await Promise.race([
        stopPromise,
        new Promise(r => { waitTimer = after(grace + 2500, r); }),
      ]);
    } finally {
      clearTimeout(waitTimer);
    }
  }
  if (process.platform !== 'win32' && isPidAlive(pid)) {
    try { process.kill(pid, 'SIGTERM'); } catch { /* already gone */ }
    const deadline = Date.now() + 500;
    while (Date.now() < deadline && isPidAlive(pid)) {
      await new Promise(r => { const t = setTimeout(r, 50); t.unref?.(); });
    }
    if (isPidAlive(pid)) {
      log(`agent · escalating SIGKILL to lingering Harness pid ${pid}`);
      try { process.kill(pid, 'SIGKILL'); } catch { /* already gone */ }
    }
  }
}

/** A goal that stopped by itself, in words. */
export function plainBlocker(reason) {
  if (!reason) return 'it could not go on.';
  if (reason.code === 'round-limit') return 'it worked for the most steps it was allowed. Type /goal clear, then start a new goal to go on.';
  return String(reason.message ?? 'it could not go on.');
}

/** What a goal run says when it ends. */
export function goalEnding(view) {
  if (!view || typeof view !== 'object') return '';
  if (view.phase === 'complete') return '\n\n*The goal is complete.*';
  if (view.phase === 'blocked') return `\n\n*The goal stopped: ${plainBlocker(view.blockedReason)}*`;
  if (view.phase === 'paused') return '\n\n*The goal is paused. Type /goal resume to go on.*';
  return '';
}

/** A goal request the Harness refused, as a sentence. */
export function plainGoalError(e) {
  const message = String(e?.message ?? e);
  if (/already|unfinished|current goal/i.test(message)) return 'This chat already has a goal that is not finished. Type /goal edit to change it, /goal clear to remove it, or /goal to see it.';
  if (/GOAL_NONE|no goal/i.test(message) || e?.code === 'goal-none') return 'There is no goal to continue. Start one with /goal followed by what you want done.';
  if (/objective/i.test(message)) return 'A goal needs a few words about what you want done, for example: /goal make every test pass.';
  return 'The goal could not be changed right now. Try again in a moment.';
}

/** The Harness session of a chat that existed before the agent did (or moved folders) knows nothing; carry a bounded summary including prior tool actions. */
export function withEarlierConversation(history, message) {
  if (!Array.isArray(history)) return message;
  const rows = history.filter(m => m && typeof m === 'object' && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string' && (m.content.trim() || (Array.isArray(m.agentTools) && m.agentTools.length))).slice(-12);
  if (!rows.length) return message;
  const text = rows.map(m => {
    const validTools = m.role === 'assistant' && Array.isArray(m.agentTools)
      ? m.agentTools.filter(t => t && typeof t === 'object' && t.name).slice(0, 8)
      : [];
    const toolsNote = validTools.length
      ? ` [tools: ${validTools.map(t => `${t.name}${t.preview ? ` ${String(t.preview).slice(0, 80)}` : ''} (${t.state ?? 'done'})`).join(', ')}]`
      : '';
    const body = m.content.length > 1500 ? `${m.content.slice(0, 1499)}…` : m.content;
    return `${m.role}:${toolsNote} ${body}`.replace(':  ', ': ');
  }).join('\n');
  return `Earlier in this conversation, before you were given tools:\n${text}\n\nCurrent message:\n${message}`;
}
