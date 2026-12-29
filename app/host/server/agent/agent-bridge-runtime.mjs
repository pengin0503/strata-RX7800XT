/**
 * Harness runtime lifecycle, profile building, session mapping, host event dispatch,
 * and idle reaping for agent-bridge.
 */
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { homedir, tmpdir } from 'node:os';
import { createHash, randomUUID } from 'node:crypto';
import { GatewayClient } from './gateway-client.mjs';
import { HarnessProcess, resolveHarness, redact, stopStaleAgent } from './harness-runtime.mjs';
import { buildProfile, routeFor } from './profile.mjs';
import { turnEngineSpeed } from './engine-speed.mjs';
import { parseQuestions } from './user-questions.mjs';
import {
  AgentUnavailable, plainAgentFailure, createSessionWhenReady,
  after, combineSignals, safeParseJsonObject, beforeAbort,
  HOST_DIR, stopRuntimeCleanly,
} from './agent-bridge-util.mjs';

const BUSY_WORDS = {
  tools: 'Another chat is still working, so your new Tools settings are not in use yet. Send your message again when that chat has finished.',
  optimizer: 'Another chat is still working, so the new Context Optimizer settings are not in use yet. Try again when it finishes.',
  models: 'Another chat is still working and the list of models changed. Try again when it finishes.',
};

const parseNonNegMs = (value, fallback) => {
  const n = Number(value);
  return Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
};

const throwIfAborted = signal => {
  if (!signal?.aborted) return;
  signal.throwIfAborted?.();
  throw (signal.reason ?? Object.assign(new Error('Aborted'), { name: 'AbortError' }));
};

export function createRuntimeManager(ctx) {
  const {
    dataDir, root, home, pauseMarker, componentsDir, bundledDir, gate,
    localInstances, connections, tools, defaultLocalId, skillsDir,
    proxyBase, searchMock, visualBrowser, cognitiveMemory, contextOptimizer,
    env, nodePath, log, idleMs, startRuntimeImpl, startTimeoutMs,
    sessionReadyMs, sessionRetryMs, restartWaitMs, controlRpcMs,
    chats, pending, questions,
    getUpdatePaused, getPreparation, allowWork,
  } = ctx;

  const resolvedControlRpcMs = Number.isFinite(controlRpcMs) && controlRpcMs > 0 ? Math.floor(controlRpcMs) : 15_000;

  const boundedRpc = (runtime, method, args, signal = null) => {
    const ac = new AbortController();
    const timer = after(resolvedControlRpcMs, () => ac.abort(Object.assign(new Error('RPC timed out'), { name: 'TimeoutError' })));
    const { signal: bounded, cleanup } = combineSignals(signal ? [signal, ac.signal] : [ac.signal]);
    return beforeAbort(() => runtime.gw.rpc(method, args, { signal: bounded }), bounded).finally(() => {
      clearTimeout(timer);
      cleanup();
    });
  };

  function trackerFolders() {
    const user = env.USERPROFILE ?? env.HOME ?? homedir();
    const forbid = [HOST_DIR, componentsDir, bundledDir].filter(Boolean);
    const exclude = [dataDir, tmpdir(), env.LOCALAPPDATA, env.APPDATA, env.ProgramData, env.ProgramFiles, env['ProgramFiles(x86)'], env.TEMP, env.TMP,
      join(user, 'AppData'), join(user, '.cache'), join(user, '.config'), join(user, '.local'), join(user, 'Library')].filter(Boolean);
    return { forbid, exclude };
  }

  const sessionsFile = join(root, 'sessions.json');
  let sessionMap = {};
  if (existsSync(sessionsFile)) {
    try { sessionMap = safeParseJsonObject(readFileSync(sessionsFile, 'utf8'), {}); } catch { sessionMap = {}; }
  }
  const persist = () => {
    const temp = `${sessionsFile}.${randomUUID()}.tmp`;
    try {
      mkdirSync(root, { recursive: true });
      writeFileSync(temp, JSON.stringify(sessionMap, null, 2));
      renameSync(temp, sessionsFile);
    } catch (error) {
      try { rmSync(temp, { force: true }); } catch { /* ignore */ }
      throw error;
    }
  };

  let rt = null;
  let generation = 0;
  let lastError = null;
  let starting = null;
  const idleWaiters = new Set();
  const chatOfSession = sessionId => Object.keys(sessionMap).find(id => sessionMap[id]?.sessionId === sessionId) ?? null;

  const resolvedIdleMs = idleMs !== undefined
    ? parseNonNegMs(idleMs, 0)
    : env.STRATA_AGENT_IDLE_MS !== undefined && env.STRATA_AGENT_IDLE_MS !== ''
      ? parseNonNegMs(env.STRATA_AGENT_IDLE_MS, 0)
      : 15 * 60_000;
  let idleReapTimer = null;
  const clearIdleReap = () => { if (idleReapTimer) { clearTimeout(idleReapTimer); idleReapTimer = null; } };
  const hasActiveWakeWatches = () => [...chats.values()].some(c => c.wake && c.wake.active !== false);
  const hasActiveIdleHelpers = () => [...chats.values()].some(c => c.idleHelpers && [...c.idleHelpers.values()].some(h => !h.done));

  function retireSession(c, sessionId) {
    if (sessionMap[c.id]?.sessionId !== sessionId) return;
    delete sessionMap[c.id];
    c.route = null;
    try { persist(); } catch (e) { log(`agent · could not save the retired session mapping: ${e.message}`); }
  }
  const interruptChild = (runtime, parentSessionId, childSessionId) =>
    boundedRpc(runtime, 'subagents/interruptByParent', { childSessionId, parentSessionId, mode: 'continuable' });
  const activeTurns = () => [...chats.values()].filter(c => c.turn).length;
  const busyChats = () => [...chats.values()].filter(c => c.turn || c.holding).length;

  function canReapRuntime() {
    return !!rt && !starting && !getPreparation()
      && busyChats() === 0
      && [...chats.values()].every(c => !c.starting)
      && pending.size === 0
      && questions.size === 0
      && !hasActiveWakeWatches()
      && !hasActiveIdleHelpers();
  }

  function scheduleIdleReap() {
    clearIdleReap();
    if (!(resolvedIdleMs > 0) || !rt) return;
    idleReapTimer = after(resolvedIdleMs, () => {
      idleReapTimer = null;
      if (!canReapRuntime()) {
        if (rt) scheduleIdleReap();
        return;
      }
      const old = rt;
      rt = null;
      log('agent · stopping idle Harness runtime to free memory');
      void stopRuntimeCleanly(old, { log }).catch(() => {});
    });
  }

  const notifyIdle = () => {
    if (busyChats() === 0) {
      for (const w of [...idleWaiters]) w();
      idleWaiters.clear();
      scheduleIdleReap();
    }
  };

  const waitIdle = (signal, ms, why = 'models') => new Promise((resolveIdle, rejectIdle) => {
    if (busyChats() === 0) return resolveIdle();
    if (signal?.aborted) return rejectIdle(signal.reason ?? Object.assign(new Error('aborted'), { name: 'AbortError' }));
    const waitMs = parseNonNegMs(ms, 30_000);
    const onAbort = () => {
      clearTimeout(timer);
      idleWaiters.delete(done);
      rejectIdle(signal.reason ?? Object.assign(new Error('aborted'), { name: 'AbortError' }));
    };
    const done = () => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      resolveIdle();
    };
    const timer = after(waitMs, () => {
      idleWaiters.delete(done);
      signal?.removeEventListener('abort', onAbort);
      rejectIdle(new AgentUnavailable(BUSY_WORDS[why] ?? BUSY_WORDS.models, 'agent-busy'));
    });
    idleWaiters.add(done);
    signal?.addEventListener('abort', onAbort, { once: true });
  });

  let shapeTargets = {};
  function buildProfileNow() {
    const toolSettings = tools();
    const optimizer = contextOptimizer();
    const candidate = harnessInfo();
    const efficiencyHook = !startRuntimeImpl && candidate.ok && candidate.strata?.capabilities.includes('local-efficiency') && env.STRATA_AGENT_EFFICIENCY !== '0'
      ? join(candidate.dir, 'strata', 'efficiency.mjs') : null;
    const profile = buildProfile({
      efficiencyHook,
      local: localInstances(), connections: connections(), gate, tools: toolSettings, skillsDir: skillsDir(),
      proxyBase, searchMock, defaultLocalId: defaultLocalId(), workingMemory: env.STRATA_AGENT_WORKING_MEMORY !== '0', contextOptimizer: optimizer,
      visualBrowser: typeof visualBrowser === 'function' ? visualBrowser() : visualBrowser,
      cognitiveMemory: typeof cognitiveMemory === 'function' ? cognitiveMemory() : cognitiveMemory,
    });
    profile.optimizerKey = optimizer?.enabled ? JSON.stringify(optimizer) : null;
    shapeTargets = profile.shapeTargets ?? {};
    profile.toolsKey = createHash('sha256').update(JSON.stringify(toolSettings ?? null, (key, value) => value instanceof Set ? [...value].sort() : value)).digest('hex').slice(0, 16);
    return profile;
  }
  const llmTarget = key => shapeTargets[key] ?? null;

  function harnessInfo() { return resolveHarness({ env, componentsDir, bundledDir }); }
  const harnessDir = () => { const h = harnessInfo(); return h.ok ? h.dir : null; };

  function status() {
    const h = harnessInfo();
    if (!h.ok) return { state: 'unavailable', reason: 'The coding assistant isn’t installed on this computer yet. Chat works without it.', detail: h.reason, code: 'component-missing', paused: getUpdatePaused() };
    const profile = buildProfileNow();
    return {
      state: rt?.hp?.running ? 'ready' : starting ? 'starting' : lastError ? 'error' : 'idle',
      reason: lastError ? plainAgentFailure(lastError) === lastError ? 'The coding assistant could not start. Try again.' : plainAgentFailure(lastError) : null,
      detail: lastError ?? null,
      harness: { version: h.version },
      runtime: rt?.hp?.running ? { pid: rt.hp.pid, generation: rt.generation } : null,
      routes: profile.routes.map(({ route, kind, modelId, name, contextWindow }) => ({ route, kind, modelId, name, contextWindow })),
      skippedServers: profile.mcpSkipped ?? [],
      activeTurns: activeTurns(),
      pendingApprovals: pending.size,
      paused: getUpdatePaused(),
    };
  }

  function onHostEvent(runtime, value) {
    if (!value || typeof value !== 'object') return;
    if (value.type === 'ready') { runtime.clientId = value.clientId; return; }
    if (value.type === 'waterfall' && value.event === 'approval/request') {
      const r = value.request && typeof value.request === 'object' ? value.request : {};
      if (!r.callId) return;
      pending.set(`${value.agentId}:${r.callId}`, { eventId: value.eventId, sessionId: value.agentId, callId: r.callId, tool: r.toolName, reason: r.reason ?? null, at: Date.now(), clientId: runtime.clientId });
      if (pending.size > 200) pending.delete(pending.keys().next().value);
    } else if (value.type === 'waterfall' && value.event === 'user-questions/request') {
      const r = value.request && typeof value.request === 'object' ? value.request : {};
      const chatId = chatOfSession(value.agentId) ?? [...chats.values()].find(c => c.turn?.children.has(value.agentId))?.id;
      const turn = chatId ? chats.get(chatId)?.turn : null;
      const helper = turn?.children.get(r.strataHelperId ?? value.agentId);
      const items = parseQuestions(r.questions);
      if (!turn || turn.finished || turn.stopping || turn.plan || !turn.announceQuestion || !items.length) {
        void runtime.gw.answerEvent({ clientId: runtime.clientId, eventId: value.eventId, outcome: 'next' }).catch(() => {});
      } else {
        const id = String(r.wait?.callId ?? value.eventId);
        const callId = helper ? `${helper.id}:${id}` : id;
        const agentName = helper?.cp.name;
        questions.set(`${chatId}:${callId}`, { chatId, eventId: value.eventId, sessionId: helper?.id ?? value.agentId, callId, items, agentName, at: Date.now(), clientId: runtime.clientId });
        if (questions.size > 200) questions.delete(questions.keys().next().value);
        turn.announceQuestion({ type: 'agent-question', callId, questions: items, agentName });
      }
    } else if (value.type === 'cancel') {
      for (const [k, v] of questions) if (v.eventId === value.eventId) { questions.delete(k); chats.get(v.chatId)?.turn?.announceQuestion?.({ type: 'agent-question-end', callId: v.callId }); }
      for (const [k, v] of pending) if (v.eventId === value.eventId) pending.delete(k);
      if (pending.size === 0 && questions.size === 0) scheduleIdleReap();
    }
  }

  async function startRuntime(profile) {
    const h = harnessInfo();
    if (!h.ok) throw new AgentUnavailable('The coding assistant isn’t installed on this computer yet. Chat works without it.', 'component-missing', h.reason);
    mkdirSync(root, { recursive: true });
    mkdirSync(home, { recursive: true });
    const stale = stopStaleAgent(join(root, 'harness.pid'));
    if (stale) log(`agent · stopped a leftover Harness process (pid ${stale}) from an earlier run`);
    const patchFile = join(root, `profile-${profile.signature}.patch.yml`);
    writeFileSync(patchFile, profile.patch);
    const workdir = join(root, 'run');
    const hp = new HarnessProcess({
      harness: h, home, patchFile, cwd: workdir, env: { ...profile.env, STRATA_UPDATE_PAUSE_FILE: pauseMarker }, nodePath, logFile: join(root, 'harness.log'), pidFile: join(root, 'harness.pid'),
      onExit: exit => {
        log(`agent · the Harness process exited (code ${exit.code})`);
        const exitingClientId = rt?.hp === hp ? rt.clientId : null;
        if (rt?.hp === hp) { lastError = 'The agent process stopped.'; rt = null; }
        for (const c of chats.values()) if (c.turn?.runtime.hp === hp) c.turn.abortFromRuntime('The agent process stopped before this turn finished.');
        if (exitingClientId) {
          for (const [k, v] of pending) if (v.clientId === exitingClientId) pending.delete(k);
          for (const [k, v] of questions) if (v.clientId === exitingClientId) questions.delete(k);
        }
      },
    });
    const info = await hp.start({ timeoutMs: startTimeoutMs });
    const gw = new GatewayClient({ baseUrl: info.baseUrl, token: info.token });
    const next = { hp, gw, profile, clientId: null, generation: ++generation, events: null };
    const connectAc = new AbortController();
    const connectTimer = after(resolvedControlRpcMs, () => connectAc.abort(Object.assign(new Error('Gateway connect timed out'), { name: 'TimeoutError' })));
    try {
      await gw.connect({ signal: connectAc.signal });
      next.events = gw.openStream('$events', {}, {
        onItem: value => onHostEvent(next, value),
        onError: e => log(`agent · event stream: ${redact(e.message, Object.values(profile.env))}`),
      });
    } catch (e) {
      await stopRuntimeCleanly(next, { log });
      throw e;
    } finally {
      clearTimeout(connectTimer);
    }
    rt = next;
    lastError = null;
    scheduleIdleReap();
    log(`agent · Harness ${h.version ?? ''} ready (pid ${hp.pid}, ${profile.routes.length} route(s))`);
    return next;
  }

  async function engineSpeedOf(route, projector) {
    const inst = localInstances().find(i => i.id === route.instanceId);
    if (!inst) return null;
    return turnEngineSpeed({ baseUrl: inst.baseUrl, key: inst.key, since: projector.startedAt, attempts: projector.streams.size, timeoutMs: 800 });
  }

  async function ensureRuntime(choice, signal) {
    for (;;) {
      allowWork();
      throwIfAborted(signal);
      if (starting) { await starting.catch(() => {}); continue; }
      const profile = buildProfileNow();
      const route = routeFor(profile, choice);
      if (!route) {
        throw new AgentUnavailable(choice?.connectionId
          ? 'This API model is no longer available. Choose another model in the chat picker.'
          : 'No local model is ready for the agent. Load a model in Models, or choose an API model.', 'model-unavailable');
      }
      const known = rt?.hp?.running && rt.profile?.toolsSignature === profile.toolsSignature && Array.isArray(rt.profile?.routes)
        && rt.profile.routes.some(r => r.route === route.route && r.modelId === route.modelId && r.fp === route.fp);
      if (known) return { rt, route };
      starting = (async () => {
        if (rt?.hp?.running) {
          const why = rt.profile.optimizerKey !== profile.optimizerKey ? 'optimizer' : rt.profile.toolsKey !== profile.toolsKey ? 'tools' : 'models';
          await waitIdle(signal, restartWaitMs, why);
          const old = rt; rt = null;
          await stopRuntimeCleanly(old, { log });
        }
        try {
          if (!startRuntimeImpl) return await startRuntime(profile);
          const made = await startRuntimeImpl(profile);
          made.generation ??= ++generation; rt = made; lastError = null;
          scheduleIdleReap();
          return made;
        } catch (e) {
          lastError = redact(String(e.message ?? e), Object.values(profile.env));
          throw e instanceof AgentUnavailable ? e : new AgentUnavailable(plainAgentFailure(lastError) === lastError ? 'The coding assistant could not start. Try again. If it keeps happening, close and reopen Strata.' : plainAgentFailure(lastError), 'agent-start-failed', lastError);
        }
      })();
      try { await starting; } finally { starting = null; }
    }
  }

  async function sessionFor(c, cwd, runtime, { vision, onWait = () => {}, signal } = {}) {
    let known = sessionMap[c.id];
    if (known && typeof cwd === 'string' && cwd && typeof known.cwd === 'string' && known.cwd && resolve(known.cwd) !== resolve(cwd)) { delete sessionMap[c.id]; persist(); known = null; }
    if (known && known.vision === false && vision === true) { delete sessionMap[c.id]; persist(); known = null; }
    if (known) {
      if (typeof vision === 'boolean' && known.vision !== vision) { sessionMap[c.id] = { ...known, vision }; persist(); }
      return { sessionId: known.sessionId, fresh: false };
    }
    const created = await createSessionWhenReady(() => boundedRpc(runtime, 'session/create', { request: { cwd } }, signal), { readyMs: sessionReadyMs, retryMs: sessionRetryMs, onWait, cancelled: () => signal?.aborted });
    throwIfAborted(signal);
    if (!created) return null;
    sessionMap[c.id] = { sessionId: created.sessionId, cwd, ...(typeof vision === 'boolean' ? { vision } : {}), createdAt: new Date().toISOString() };
    persist();
    return { sessionId: created.sessionId, fresh: true };
  }

  async function closeRuntime() {
    clearIdleReap();
    for (const w of [...idleWaiters]) w();
    idleWaiters.clear();
    pending.clear();
    questions.clear();
    const r = rt; rt = null;
    await stopRuntimeCleanly(r, { log });
  }

  return {
    boundedRpc, trackerFolders, sessionMap, persist,
    getRt: () => rt, getStarting: () => starting,
    retireSession, interruptChild, clearIdleReap, scheduleIdleReap, notifyIdle,
    llmTarget, harnessDir, status, engineSpeedOf, ensureRuntime, sessionFor, closeRuntime,
  };
}
