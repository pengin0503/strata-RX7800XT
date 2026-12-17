/**
 * Interactive bridge controls: questions, helper messaging/stop, steering, queueing,
 * mode switching, approvals, context fit & compaction, and update checkpointing.
 */
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { saveCheckpoint, workspaceState } from './update-checkpoint.mjs';
import { MODE_PRESETS, modeOf, localOutputBudget, compactionThreshold } from './profile.mjs';
import { ChildProjector } from './children.mjs';
import { buildAnswer } from './user-questions.mjs';
import { BASE_TOKENS, COUNT_ABOVE_CHARS, FIT_TEXT, countTokens, decideFit, fill } from './context-fit.mjs';
import { AgentUnavailable, after, beforeAbort, safeParseJsonObject, withEarlierConversation } from './agent-bridge-util.mjs';

const LIVE_HELPER_EVENTS = new Set(['turn/start', 'step/start', 'tool/call']);
const HELPER_ID_RE = /^[\w.:@-]{1,160}$/;
const HELPER_GONE_RE = /continuable|one-shot|not.*(found|live|open)|unavailable|closed|ended/i;
const COMPACT_NOT_FOUND_RE = /not.found|no such/i;
const COMPACTED_PREFIX_RE = /^Compacted/i;
const COMPACT_BUSY_RE = /active compaction|not idle/i;
const COMPACT_NOOP_RE = /useful summary|not smaller/i;

export function createBridgeControls(ctx) {
  const {
    allowWork, getRt, getStarting, sessionMap, chats, chat, plans, queues, queueView,
    pending, questions, onQueue, scheduleIdleReap, notifyIdle, interruptChild,
    applyMode, ensureRuntime, armWake, localInstances, log, sayKey,
    stop, close, root, checkpointDir, pauseMarker, helperStopMs, startTimeoutMs, controlRpcMs,
    getUpdatePaused, setUpdatePaused, getPreparation, setPreparation,
  } = ctx;

  async function answerQuestion({ chatId, callId, answers, skip = false }) {
    allowWork();
    const key = `${chatId}:${callId}`;
    const entry = questions.get(key);
    const rt = getRt();
    if (!entry || !rt?.hp.running) throw new AgentUnavailable('That question was already answered, or the assistant has gone on.', 'question-gone');
    const outcome = skip ? 'next' : buildAnswer(entry.items, answers);
    await rt.gw.answerEvent({ clientId: entry.clientId ?? rt.clientId, eventId: entry.eventId, outcome });
    questions.delete(key);
    if (pending.size === 0 && questions.size === 0) scheduleIdleReap();
    chats.get(chatId)?.turn?.announceQuestion?.({ type: 'agent-question-end', callId });
    return { ok: true, skipped: !!skip };
  }

  /** Follow a continuable helper that received a follow-up while its parent chat is idle (#6516). */
  function watchIdleHelper(c, runtime, parentSessionId, helperId) {
    c.idleHelpers ??= new Map();
    const existing = c.idleHelpers.get(helperId);
    if (existing && !existing.done) return existing;
    const prev = c.last?.agents?.find(a => a.id === helperId);
    const cp = new ChildProjector({ id: helperId, name: prev?.name ?? 'Helper', task: prev?.description ?? '' });
    if (Array.isArray(prev?.steps)) cp.steps = prev.steps.slice(-20);
    if (Array.isArray(prev?.replies)) cp.replies = prev.replies.slice(-50);
    cp.status = 'queued';
    cp.endedAt = null;
    const entry = { id: helperId, parentSessionId, cp, done: false, sawLiveEvent: false, close: null };
    c.idleHelpers.set(helperId, entry);
    if (c.idleHelpers.size > 32) {
      for (const [oldId, oldEntry] of c.idleHelpers) {
        if (c.idleHelpers.size <= 32) break;
        if (oldEntry.done) c.idleHelpers.delete(oldId);
      }
    }
    const syncLast = () => {
      if (!c.last) return;
      const snap = cp.agent();
      const list = Array.isArray(c.last.agents) ? c.last.agents : [];
      const at = list.findIndex(a => a.id === helperId);
      if (at >= 0) {
        const next = list.slice();
        next[at] = snap;
        c.last.agents = next;
      } else {
        c.last.agents = [...list, snap];
      }
    };
    syncLast();
    let stream = null;
    const handleItem = (item, replay = false) => {
      if (!item || typeof item !== 'object') return;
      if (item.type === 'snapshot') {
        for (const r of Array.isArray(item.records) ? item.records : []) if (r?.type === 'event' && r.event) handleItem({ type: 'event', event: r.event }, true);
        return;
      }
      if (!replay && (item.type === 'assistant-stream' || (item.type === 'event' && LIVE_HELPER_EVENTS.has(item.event?.type)))) {
        entry.sawLiveEvent = true;
      }
      cp.consume(item);
      syncLast();
      if (!replay && entry.sawLiveEvent && cp.finished) { entry.done = true; stream?.close?.(); scheduleIdleReap(); }
    };
    const finishIdle = () => { if (entry.done) return; entry.done = true; scheduleIdleReap(); };
    stream = typeof runtime.gw.openStream === 'function'
      ? runtime.gw.openStream('session/follow', {
          request: { address: { kind: 'subagent', parentSessionId, childSessionId: helperId, mode: 'continuable' }, assistantStream: true },
        }, {
          onItem: item => handleItem(item),
          onEnd: finishIdle,
          onError: finishIdle,
        })
      : runtime.gw.follow?.(helperId, item => handleItem(item), finishIdle);
    if (entry.done) {
      try { stream?.close?.(); } catch { /* already closed */ }
    }
    entry.close = () => { entry.done = true; stream?.close?.(); scheduleIdleReap(); };
    return entry;
  }

  async function messageHelper({ chatId, helperId, text, delivery = 'queue' }) {
    allowWork();
    const clean = String(text ?? '').trim().slice(0, 8000);
    if (!clean) throw new AgentUnavailable('Type a few words for the helper.', 'helper-empty');
    if (!HELPER_ID_RE.test(String(helperId ?? ''))) throw new AgentUnavailable('That helper is not known.', 'helper-unknown');
    const parent = sessionMap[chatId]?.sessionId;
    const rt = getRt();
    if (!parent || !rt?.hp.running) throw new AgentUnavailable('The assistant is not running in this chat, so it cannot pass a message on. Send a message in the chat first.', 'helper-idle');
    try {
      const receipt = await rt.gw.rpc('subagents/prompt', { request: { requestId: `helper-${randomUUID()}`, parentSessionId: parent, childSessionId: String(helperId), mode: 'continuable', delivery: delivery === 'steer' ? 'steer' : 'queue', content: [{ type: 'text', text: clean }] } });
      const c = chat(chatId);
      const liveChild = c.turn?.children.get(String(helperId));
      if (liveChild) {
        liveChild.guard.newInstruction();
        if (liveChild.done) {
          liveChild.done = false;
          liveChild.confirmedEnd = false;
          liveChild.cp.status = 'queued';
          liveChild.cp.endedAt = null;
          liveChild.emitRow?.(true);
          if (!liveChild.follow) liveChild.reattach?.();
        }
      } else if (typeof rt.gw.openStream === 'function' || typeof rt.gw.follow === 'function') {
        watchIdleHelper(c, rt, parent, String(helperId));
      }
      return { ok: true, messageId: receipt?.messageId ?? null, delivery: delivery === 'steer' ? 'steer' : 'queue' };
    } catch (e) {
      log(`agent · message for a helper refused: ${String(e?.message ?? e).slice(0, 200)}`);
      throw new AgentUnavailable(HELPER_GONE_RE.test(String(e?.message ?? '')) ? 'This helper cannot take a message any more. Ask the assistant in the chat to start a new one.' : 'The message could not be delivered right now. Try again in a moment.', 'helper-refused');
    }
  }

  async function stopHelper({ chatId, helperId }) {
    const c = chats.get(chatId);
    const id = String(helperId ?? '');
    const turn = c?.turn;
    const child = turn?.children.get(id);
    const rt = getRt();
    if (turn && child && !child.done && rt?.hp.running) {
      await turn.stopChild(child);
      return { ok: true };
    }
    const idle = c?.idleHelpers?.get(id);
    if (idle && !idle.done && rt?.hp.running) {
      await interruptChild(rt, idle.parentSessionId, id);
      idle.close?.();
      return { ok: true };
    }
    throw new AgentUnavailable('This helper has already finished or is no longer running.', 'helper-gone');
  }

  async function steerMessage({ chatId, text }) {
    allowWork();
    const turn = chats.get(chatId)?.turn;
    if (!turn?.live || turn.finished || turn.stopping || turn.advancing || typeof turn.steer !== 'function') {
      throw new AgentUnavailable('No running assistant can take this message right now.', 'steer-idle');
    }
    const clean = typeof text === 'string' ? text.trim() : '';
    if (!clean) throw new AgentUnavailable('Enter a message first.', 'steer-empty');
    return turn.steer(clean);
  }

  function queueMessage({ chatId, text }) {
    allowWork();
    const turn = chats.get(chatId)?.turn;
    if (!turn || !turn.goalRun || turn.stopping || turn.finished) throw new AgentUnavailable('No goal is running in this chat, so there is nothing to queue behind. Send the message as usual.', 'queue-idle');
    const clean = String(text ?? '').trim().slice(0, 8000);
    if (!clean) throw new AgentUnavailable('Type a few words to queue.', 'queue-empty');
    const list = queues.get(chatId) ?? [];
    if (list.length >= 20) throw new AgentUnavailable('Twenty messages are already waiting. Wait for some to be delivered.', 'queue-full');
    const item = { id: randomUUID(), text: clean, at: new Date().toISOString(), deliverAt: turn.plan ? 'step' : 'end' };
    list.push(item); queues.set(chatId, list);
    const message = { id: item.id, text: item.text, at: item.at, deliverAt: item.deliverAt };
    onQueue(chatId, queueView(chatId));
    turn.announceQueue?.({ type: 'queued-message', state: 'queued', message, queue: queueView(chatId) });
    return { message, queue: queueView(chatId) };
  }

  function cancelQueued({ chatId, id }) {
    const list = queues.get(chatId) ?? [];
    const at = list.findIndex(m => m.id === id);
    if (at < 0) throw new AgentUnavailable('That message was already sent or removed.', 'queue-gone');
    const [item] = list.splice(at, 1);
    if (!list.length) queues.delete(chatId);
    onQueue(chatId, queueView(chatId));
    chats.get(chatId)?.turn?.announceQueue?.({ type: 'queued-message', state: 'cancelled', message: { id: item.id, text: item.text, at: item.at, deliverAt: item.deliverAt }, queue: queueView(chatId) });
    return { queue: queueView(chatId) };
  }

  function takeQueue(chatId, { release = false } = {}) {
    const turn = chats.get(chatId)?.turn;
    const list = queueView(chatId);
    if (release && !turn && list.length) { queues.delete(chatId); onQueue(chatId, []); return { queue: [], released: list.map(({ id, text }) => ({ id, text })) }; }
    return { queue: list, released: [] };
  }

  async function setMode(chatId, mode) {
    const want = modeOf(mode);
    const c = chats.get(chatId);
    const sessionId = sessionMap[chatId]?.sessionId;
    const rt = getRt();
    if (!rt || !sessionId) return { applied: false, mode: want, reason: 'no session yet' };
    if (c?.turn && c.turn.mode === want) return { applied: true, mode: want, settled: 0 };
    await applyMode(rt, sessionId, want);
    let settled = 0;
    if (c?.turn) {
      c.turn.mode = want;
      c.turn.projector.policy = MODE_PRESETS[want].approval;
      if (want !== 'manual' && pending.size > 0) {
        const helpers = c.turn.children;
        const matched = [];
        for (const [key, entry] of pending) {
          if (entry.sessionId === sessionId || helpers?.has(entry.sessionId)) matched.push([key, entry]);
        }
        for (let i = 0; i < matched.length; i++) {
          const [key, entry] = matched[i];
          pending.delete(key);
          if (pending.size === 0 && questions.size === 0) scheduleIdleReap();
          try { await rt.gw.answerEvent({ clientId: entry.clientId ?? rt.clientId, eventId: entry.eventId, outcome: want === 'bypass' ? 'allowed-once' : 'rejected' }); settled++; } catch { /* already answered */ }
        }
      }
    }
    return { applied: true, mode: want, settled };
  }

  async function approve({ chatId, callId, decision }) {
    allowWork();
    const sessionId = sessionMap[chatId]?.sessionId;
    const callStr = String(callId ?? '');
    const sep = callStr.indexOf(':');
    const ownHelper = sep >= 0 && chats.get(chatId)?.turn?.children?.has(callStr.slice(0, sep));
    const key = ownHelper ? callStr : `${sessionId}:${callStr}`;
    let entry = sessionId ? pending.get(key) : null;
    for (let i = 0; !entry && sessionId && i < 40 && getRt()?.hp?.running; i++) {
      await new Promise(r => after(50, r));
      entry = pending.get(key);
    }
    if (!entry) throw new AgentUnavailable('That question is no longer waiting for an answer.', 'approval-gone');
    const rt = getRt();
    if (!rt?.hp.running) throw new AgentUnavailable('That question expired because the coding assistant restarted. Ask again.', 'approval-gone');
    pending.delete(key);
    if (pending.size === 0 && questions.size === 0) scheduleIdleReap();
    try {
      await rt.gw.answerEvent({ clientId: entry.clientId ?? rt.clientId, eventId: entry.eventId, outcome: decision === 'approve' ? 'allowed-once' : 'rejected' });
    } catch (e) {
      throw new AgentUnavailable('Your answer could not be delivered. Ask again.', 'approval-gone', e.message);
    }
    return { ok: true };
  }

  /** What the chat holds now and the model's window, as the context plugin measures them (null when it cannot be read). */
  async function contextOf(runtime, sessionId) {
    try {
      const r = await runtime.gw.rpc('commands/execute', { agentId: sessionId, line: '/strata-context', submittedAttachments: [] });
      if (r?.result?.kind !== 'success') return null;
      const v = safeParseJsonObject(r.result.text, null);
      if (!v) return null;
      const rawTok = typeof v.tokens === 'boolean' ? NaN : Number(v.tokens);
      const rawWin = typeof v.window === 'boolean' ? NaN : Number(v.window);
      return Number.isFinite(rawTok) && rawTok >= 0
        ? { tokens: Math.round(rawTok), window: Number.isFinite(rawWin) && rawWin > 0 ? Math.round(rawWin) : 0 }
        : null;
    } catch { return null; }
  }

  async function fitCheck({ runtime, route, sessionId, fresh, history, message }) {
    if (!route || typeof route !== 'object') return null;
    const inst = localInstances().find(i => i.id === route.instanceId);
    if (!inst || !Number.isFinite(route.contextWindow) || !(route.contextWindow > 0)) return null;
    const hist = Array.isArray(history) ? history : [];
    const msg = String(message ?? '');
    const carried = fresh && hist.length ? withEarlierConversation(hist, msg) : msg;
    if (carried.length < COUNT_ABOVE_CHARS) return null;
    const count = text => countTokens({ baseUrl: inst.baseUrl, key: inst.key, model: inst.modelId, text });
    let tokens = await count(carried);
    if (tokens == null) return null;
    const now = fresh ? null : await contextOf(runtime, sessionId);
    const window = Number.isFinite(now?.window) && now.window > 0 ? now.window : route.contextWindow;
    const pressure = now?.tokens ?? 0;
    const reply = localOutputBudget(window);
    const threshold = compactionThreshold(window, reply);
    let verdict = decideFit({ window, pressure, messageTokens: tokens, threshold });
    if (verdict.action === 'too-large' && carried !== message) {
      const alone = await count(message);
      if (alone != null) { tokens = alone; verdict = decideFit({ window, pressure, messageTokens: alone, threshold }); }
    }
    return { ...verdict, tokens, window, pressure };
  }

  async function compactChat(runtime, sessionId) {
    const before = await contextOf(runtime, sessionId);
    let result;
    try { result = (await runtime.gw.rpc('commands/execute', { agentId: sessionId, line: '/compact', submittedAttachments: [] }))?.result; }
    catch (e) { return { ok: false, reason: COMPACT_NOT_FOUND_RE.test(String(e.message)) ? 'nothing' : 'failed', before, text: String(e.message ?? e) }; }
    const text = String(result?.text ?? '');
    log('agent · compact: ' + (result?.kind ?? 'none') + ' ' + text.slice(0, 140));
    if (result?.kind === 'success' && COMPACTED_PREFIX_RE.test(text)) return { ok: true, before, after: await contextOf(runtime, sessionId) };
    if (result?.kind === 'success') return { ok: false, reason: 'nothing', before, text };
    if (COMPACT_BUSY_RE.test(text)) return { ok: false, reason: 'busy', before, text };
    const little = before && before.window > 0 && before.tokens - BASE_TOKENS < before.window * 0.25;
    return { ok: false, reason: little && COMPACT_NOOP_RE.test(text) ? 'nothing' : 'failed', before, text };
  }

  function summarizedNote(before, after, window) {
    const w = Number.isFinite(after?.window) && after.window > 0 ? after.window
      : Number.isFinite(before?.window) && before.window > 0 ? before.window
      : Number.isFinite(window) && window > 0 ? window : 0;
    const pct = v => {
      const t = typeof v?.tokens === 'boolean' ? NaN : Number(v?.tokens);
      return w > 0 && Number.isFinite(t) ? Math.max(0, Math.min(100, Math.round(100 * t / w))) : 0;
    };
    const known = w > 0 && before && after;
    const template = known ? FIT_TEXT.summarized : FIT_TEXT.summarizedShort;
    const values = known ? [pct(before), pct(after)] : [];
    return { type: 'delta', own: true, text: '\n\n' + fill(template, values), key: template, values, noteReason: 'compacted' };
  }

  async function compactCommand(options) {
    const { chatId, choice, signal } = options;
    const c = chat(chatId);
    const say = (template, values = []) => sayKey(options, template, values);
    if (c.turn || c.starting) return say(FIT_TEXT.compactBusy);
    const known = sessionMap[chatId]?.sessionId;
    if (!known) return say(FIT_TEXT.noChatYet);
    let runtime;
    try { ({ rt: runtime } = await ensureRuntime(choice, signal)); } catch { return say(FIT_TEXT.compactFailed); }
    const watched = !!c.wake;
    c.wake?.close(); c.wake = null;
    let done;
    c.holding = true;
    try { done = await compactChat(runtime, known); }
    finally { c.holding = false; notifyIdle(); if (watched && !c.turn && !c.starting && getRt() === runtime && !c.wake) armWake(c, runtime, known); }
    if (done.ok) {
      const note = summarizedNote(done.before, done.after, 0);
      return say(note.key, note.values);
    }
    if (done.reason === 'busy') return say(FIT_TEXT.compactBusy);
    if (done.reason === 'nothing') {
      const w = Number.isFinite(done.before?.window) && done.before.window > 0 ? done.before.window : 0;
      const t = Number.isFinite(done.before?.tokens) ? done.before.tokens : 0;
      const pct = w > 0 ? Math.max(0, Math.min(100, Math.round(100 * t / w))) : 0;
      return say(pct >= 60 ? FIT_TEXT.nothingFull : FIT_TEXT.nothingToSummarize, pct >= 60 ? [pct] : []);
    }
    return say(FIT_TEXT.compactFailed);
  }

  async function compactSession(runtime, sessionId) {
    try {
      const r = await runtime.gw.rpc('commands/execute', { agentId: sessionId, line: '/compact', submittedAttachments: [] });
      log(`agent · compact after a stopped turn: ${r?.result?.kind ?? 'done'} ${String(r?.result?.text ?? '').slice(0, 120)}`);
    } catch (e) { log(`agent · compact after a stopped turn failed: ${e.message}`); }
  }

  function prepareForUpdate() {
    const existing = getPreparation();
    if (existing) return existing.then(report => {
      if (!report?.checkpoint || !existsSync(report.checkpoint)) throw new Error('The saved update checkpoint is missing.');
      return report;
    });
    setUpdatePaused(true);
    const next = checkpointAndStop();
    setPreparation(next);
    return next;
  }

  async function resumeAfterUpdate() {
    if (!getUpdatePaused() && !getPreparation()) return { resumed: false };
    try { await getPreparation(); } catch { /* a stop that was never confirmed ends here too */ }
    setUpdatePaused(false);
    setPreparation(undefined);
    try { rmSync(pauseMarker, { force: true }); } catch (e) { log(`agent · the update pause marker could not be removed: ${e?.message ?? e}`); }
    log('agent · work resumed: the update did not restart Strata');
    return { resumed: true };
  }

  async function checkpointAndStop() {
    mkdirSync(checkpointDir, { recursive: true, mode: 0o700 });
    writeFileSync(pauseMarker, '', { mode: 0o600 });
    const targets = [...chats.values()];
    const turns = targets.map(c => ({ c, turn: c.turn, starting: c.starting }));
    const snapshot = () => turns.map(({ c, turn }) => ({
      chatId: c.id, sessionId: sessionMap[c.id]?.sessionId, cwd: c.wakeOptions?.workspacePath ?? sessionMap[c.id]?.cwd,
      plan: plans.get(c.id), queue: queueView(c.id), parent: turn?.updateSnapshot() ?? c.last ?? null,
    }));
    const before = structuredClone(snapshot());
    const folders = [...new Set(before.map(s => s.cwd).filter(Boolean))];
    const receipts = [];
    const gitState = () => Promise.all(folders.map(workspaceState));

    const safeTimeoutMs = (ms, fallback) => (Number.isFinite(ms) && ms > 0 ? Math.floor(ms) : fallback);
    const until = async (check, ms, reason) => {
      const end = Date.now() + safeTimeoutMs(ms, 10_000);
      while (!check()) {
        if (Date.now() >= end) throw new Error(reason);
        await new Promise(resolve => after(25, resolve));
      }
    };
    try {
      await saveCheckpoint(checkpointDir, 'before', { at: new Date().toISOString(), chats: before, workspaces: await gitState() });
      const acknowledged = new Set();
      for (;;) {
        const helpers = turns.flatMap(({ c, turn }) =>
          [...(turn?.children.values() ?? [])].filter(child => !acknowledged.has(child)).map(child => ({ c, turn, child })));
        if (!helpers.length) break;
        const results = await Promise.allSettled(helpers.map(async ({ c, turn, child }) => {
          const receipt = { chatId: c.id, helperId: child.id, confirmed: false };
          receipts.push(receipt);
          if (!child.done) await beforeAbort(() => turn.stopChild(child), AbortSignal.timeout(safeTimeoutMs(helperStopMs, 10_000)));
          await until(() => child.confirmedEnd, helperStopMs, 'Helper did not confirm its stop: ' + child.id);
          receipt.confirmed = true;
          acknowledged.add(child);
        }));
        const refused = results.filter(result => result.status === 'rejected');
        if (refused.length) throw new Error(refused.map(result => result.reason?.message ?? String(result.reason)).join(', '));
      }
      const parentStops = await Promise.allSettled(turns.map(async ({ c, turn, starting: wasStarting }) => {
        if (!turn && !wasStarting) return;
        const receipt = { chatId: c.id, confirmed: false };
        receipts.push(receipt);
        if (c.turn || c.starting) {
          const result = await beforeAbort(() => stop(c.id), AbortSignal.timeout(25_000));
          if (!result.stopped) throw new Error(result.reason ?? 'Parent did not confirm its stop: ' + c.id);
          if (turn?.prompted && !turn.cancelConfirmed && !turn.endObserved) throw new Error('Parent did not acknowledge cancellation: ' + c.id);
          receipt.ended = result.ended;
        }
        receipt.confirmed = true;
      }));
      const failedParents = parentStops.filter(result => result.status === 'rejected');
      if (failedParents.length) throw new Error(failedParents.map(result => result.reason?.message ?? String(result.reason)).join(', '));
      const starting = getStarting();
      if (starting) await beforeAbort(() => starting, AbortSignal.timeout(safeTimeoutMs(startTimeoutMs, 20_000)));
      await until(() => targets.every(c => !c.turn && !c.starting && !c.holding), controlRpcMs, 'An agent session is still busy.');
      for (const { turn } of turns) {
        if (turn && [...turn.children.values()].some(child => !acknowledged.has(child) || !child.confirmedEnd)) throw new Error('A helper has no confirmed end event.');
      }
      const harness = getRt()?.hp;
      await close();
      if (harness?.running || existsSync(join(root, 'harness.pid'))) throw new Error('The Harness process has no confirmed exit.');
      const checkpoint = await saveCheckpoint(checkpointDir, 'ready', { at: new Date().toISOString(), chats: snapshot(), workspaces: await gitState(), receipts });
      return { checkpoint, receipts };
    } catch (error) {
      const report = await saveCheckpoint(checkpointDir, 'incomplete', { receipts, error: error?.message ?? String(error), chats: snapshot() }).catch(() => 'checkpoint-failed');
      throw new Error(error.message + ' · ' + report);
    }
  }

  return {
    answerQuestion, watchIdleHelper, messageHelper, stopHelper,
    steerMessage, queueMessage, cancelQueued, takeQueue,
    setMode, approve, contextOf, fitCheck, compactChat, summarizedNote,
    compactCommand, compactSession, prepareForUpdate, resumeAfterUpdate, checkpointAndStop,
  };
}
