/**
 * The agent bridge: Strata chats as Harness sessions.
 *
 * Modularized into:
 *   - agent-bridge.mjs (core bridge API, mode/wake, turn runner, stop/attach/close)
 *   - agent-bridge-util.mjs (shared helpers, Node 18 AbortSignal combinator, Linux SIGTERM->SIGKILL cleanup)
 *   - agent-bridge-runtime.mjs (Harness runtime lifecycle, profile builder, session map, host events, idle reaper)
 *   - agent-bridge-turn-events.mjs (per-turn event loop, helper subagents, plan/research/recovery settlement)
 *   - agent-bridge-goals.mjs (goal & plan commands and controls)
 *   - agent-bridge-controls.mjs (questions, helpers, steering, queueing, mode, approvals, compaction, update checkpoint)
 */
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { StatusReporter } from './status.mjs';
import { MODE_PRESETS, modeOf, effortOf } from './profile.mjs';
import { TurnProjector, baselineItems } from './events.mjs';
import { nearestBudget } from './llm-shape.mjs';
import { DeliverableTracker, ActivityGroups, FolderClaims } from './deliverables.mjs';
import { SkillsUsed, skillInfoFrom } from './skills-used.mjs';
import { engineKeepsTurnAlive } from './engine-progress.mjs';
import { TurnGuard, GoalGuard, guardNote, GUARD_NOTES } from './turn-guard.mjs';
import { ProgressGuard } from './progress-guard.mjs';
import { requirementOf, StepEvidence } from './plan-brief.mjs';
import { cutNotice } from './reply-cut.mjs';
import { MarkerStore, endNote } from './tool-fix.mjs';
import { watchForWake } from './wake-watch.mjs';
import { FIT_TEXT, fill, grouped } from './context-fit.mjs';
import { PlanStore, parseSources } from './plan.mjs';
import {
  agentProvider, MAX_RECOVERY_PROMPTS, WOKEN_KEPT, AgentUnavailable,
  plainAgentFailure, plainTurnFailure, agentUnreachable, createSessionWhenReady,
  imageParts, after, combineSignals, beforeAbort,
  deferred, plainBlocker, goalEnding, plainGoalError, withEarlierConversation,
} from './agent-bridge-util.mjs';
import { createRuntimeManager } from './agent-bridge-runtime.mjs';
import { createGoalsAndPlans } from './agent-bridge-goals.mjs';
import { createBridgeControls } from './agent-bridge-controls.mjs';
import { createTurnOrchestrator } from './agent-bridge-turn-events.mjs';

const TOOL_RESET_FIX_STATES = new Set(['running', 'done', 'error']);
const TOOL_DONE_OR_ERROR_STATES = new Set(['done', 'error']);
const READ_ONLY_TOOL_NAMES = new Set(['read', 'read_image', 'glob', 'grep', 'web_fetch', 'web_search']);
const HY4_FLASH_RE = /^hy4-flash/i;
const INKLING_MINI_RE = /^inkling-2-mini/i;
const HY4_PROMOTE_LEVELS = new Set(['low', 'medium', 'minimal']);
const COMPACT_AFTER_REASONS = new Set(['searches', 'searches-failed', 'rewrites']);

function hasActiveChild(turn) {
  if (!turn || turn.children.size === 0) return false;
  for (const h of turn.children.values()) if (!h.done) return true;
  return false;
}

export {
  agentProvider, MAX_RECOVERY_PROMPTS, WOKEN_KEPT, AgentUnavailable,
  plainAgentFailure, plainTurnFailure, agentUnreachable, createSessionWhenReady,
  imageParts, plainBlocker, goalEnding, plainGoalError, withEarlierConversation,
};

export function createAgentBridge({ dataDir, componentsDir = null, bundledDir = null, gate = true, localInstances, connections, tools = () => undefined, defaultLocalId = () => null, skillsDir = () => null, onGoal = () => {}, onPlan = () => {}, onQueue = () => {}, onWake = () => {}, proxyBase = null, searchMock = null, visualBrowser = null, cognitiveMemory = null, expertSampling = () => null, engineProgress = () => null, engineGraceMs = 2 * 60 * 60_000, helperLimitMs = () => 0, contextOptimizer = () => null, stallMs = 4 * 60_000, stallToolMs = 20 * 60_000, env = process.env, nodePath = process.execPath, log = () => {}, liveMs = 90_000, idleMs = undefined, startRuntimeImpl = null, startTimeoutMs = 120_000, sessionReadyMs = 60_000, sessionRetryMs = 1_500, restartWaitMs = 120_000, controlRpcMs = 15_000, helperStopMs = 10_000 }) {
  const root = join(dataDir, 'agent');
  const home = join(root, 'home');
  const checkpointDir = join(root, 'update-checkpoints', randomUUID());
  const pauseMarker = join(checkpointDir, 'paused');
  let updatePaused = false;
  let preparation;
  function allowWork() {
    if (updatePaused) throw new AgentUnavailable('Agent work is paused for a Strata update. If no update is running, choose Resume agents in the chat toolbar, or restart Strata.', 'update-paused');
  }
  mkdirSync(root, { recursive: true });
  const folderClaims = new FolderClaims();
  const chats = new Map();
  const plans = new PlanStore(join(root, 'plans.json'));
  const queues = new Map();
  const queueView = chatId => (queues.get(chatId) ?? []).map(({ id, text, at, deliverAt }) => ({ id, text, at, deliverAt }));
  const pending = new Map();
  const questions = new Map();
  const MAX_RETAINED_LAST = 4;
  const lastLru = [];
  function evictLastPayload(last) {
    if (!last || last.evicted) return;
    last.content = '';
    last.reasoning = '';
    last.cards = [];
    last.followUps = [];
    last.closingNotes = [];
    last.evicted = true;
  }
  function noteRetainedLast(chatId) {
    const existing = lastLru.indexOf(chatId);
    if (existing >= 0) lastLru.splice(existing, 1);
    lastLru.push(chatId);
    while (lastLru.length > MAX_RETAINED_LAST) {
      const oldestId = lastLru.shift();
      const oldestChat = chats.get(oldestId);
      if (oldestChat && !oldestChat.turn) evictLastPayload(oldestChat.last);
    }
  }
  const chat = id => { let c = chats.get(id); if (!c) { c = { id, turn: null, route: null, routeGeneration: -1 }; chats.set(id, c); } return c; };

  const runtimeMgr = createRuntimeManager({
    dataDir, root, home, pauseMarker, componentsDir, bundledDir, gate,
    localInstances, connections, tools, defaultLocalId, skillsDir,
    proxyBase, searchMock, visualBrowser, cognitiveMemory, contextOptimizer,
    env, nodePath, log, idleMs, startRuntimeImpl, startTimeoutMs,
    sessionReadyMs, sessionRetryMs, restartWaitMs, controlRpcMs,
    chats, pending, questions,
    getUpdatePaused: () => updatePaused, getPreparation: () => preparation, allowWork,
  });
  const {
    boundedRpc, trackerFolders, sessionMap, persist, getRt, getStarting,
    retireSession, interruptChild, clearIdleReap, scheduleIdleReap, notifyIdle,
    llmTarget, harnessDir, status, engineSpeedOf, ensureRuntime, sessionFor, closeRuntime,
  } = runtimeMgr;

  const toolMarkers = new MarkerStore();
  const forwardAlways = env.STRATA_AGENT_FORWARD !== '0';
  const planBrief = env.STRATA_AGENT_PLAN_BRIEF === '1';
  const noteToolMarker = marker => toolMarkers.add(marker);

  function createUnrefTimeoutSignal(ms) {
    const ctrl = new AbortController();
    const safeMs = Number.isFinite(ms) && ms > 0 ? ms : 15_000;
    const timer = setTimeout(() => {
      const err = new Error(`Operation timed out after ${safeMs}ms`);
      err.name = 'TimeoutError';
      ctrl.abort(err);
    }, safeMs);
    timer.unref?.();
    return { signal: ctrl.signal, cleanup() { clearTimeout(timer); } };
  }

  async function applyMode(runtime, sessionId, mode, signal) {
    const preset = MODE_PRESETS[mode];
    if (!preset) throw new AgentUnavailable(`Unknown agent mode: ${mode}`, 'mode-unavailable');
    const want = preset.key;
    const read = async () => {
      const r = await boundedRpc(runtime, 'session/projections', { request: { sessionId, keys: ['permissions'] } }, signal);
      return r?.values?.permissions?.currentValue ?? null;
    };
    try {
      if (await read() !== want) {
        const done = await boundedRpc(runtime, 'commands/execute', { agentId: sessionId, line: '/permission ' + want, submittedAttachments: [] }, signal);
        if (done?.result?.kind !== 'success') throw new Error(done?.result?.text ?? 'the agent did not recognise the command');
        const now = await read();
        if (now !== want) throw new Error(`the session reports "${now}" instead of "${want}"`);
      }
    } catch (e) {
      if (agentUnreachable(e)) {
        const why = [e?.message, e?.cause?.code ?? e?.code].filter(Boolean).join(' / ');
        log(`agent · session ${sessionId}: the agent did not answer while the chat's mode was set (${why}); nothing ran`);
        throw new AgentUnavailable('The assistant could not start. Try again in a moment.', 'agent-unreachable', why);
      }
      throw new AgentUnavailable(`Strata could not set this chat to ${MODE_PRESETS[mode].name} mode, so nothing ran. Try again.`, 'mode-unavailable', e.message);
    }
    if (mode === 'manual' && !runtime.gateChecked) {
      try {
        const probe = await boundedRpc(runtime, 'commands/execute', { agentId: sessionId, line: '/strata-gate', submittedAttachments: [] }, signal);
        if (probe?.result?.kind !== 'success' || !String(probe.result.text ?? '').includes('strata-gate active')) throw new Error('the approval gate is not loaded');
        runtime.gateChecked = true;
      } catch (e) {
        throw new AgentUnavailable('Strata could not make sure the coding assistant asks before changing anything, so nothing ran. Close and reopen Strata, then try again.', 'mode-unavailable', e.message);
      }
    }
  }

  async function runTurn(options) {
    allowWork();
    const c = chat(options.chatId);
    if (c.turn || c.starting) throw new AgentUnavailable('This chat is still working. Stop it or wait for it to finish.', 'turn-active');
    clearIdleReap();
    c.starting = true; c.startAbort = new AbortController(); c.startFinished = deferred();
    c.wake?.close(); c.wake = null;
    if (c.last) { evictLastPayload(c.last); const li = lastLru.indexOf(c.id); if (li >= 0) lastLru.splice(li, 1); }
    c.wakeOptions = { workspacePath: options.workspacePath, choice: options.choice ?? null, mode: options.mode ?? null, thinking: options.thinking ?? null, thinkingBudget: options.thinkingBudget ?? 0 };
    try { return await runTurnInner(c, options); }
    catch (e) {
      if (!c.startAbort.signal.aborted) throw e;
      options.onFrame({ type: 'done', finishReason: 'aborted', cancelled: true, usageSource: 'unavailable' });
      return { cancelled: true };
    } finally {
      c.starting = false;
      c.startAbort = null;
      if (c.holding) { c.holding = false; notifyIdle(); } else scheduleIdleReap();
      c.startFinished.resolve();
    }
  }

  async function startWakeTurn(c, seq) {
    if (updatePaused || c.turn || c.starting || !c.wakeOptions) return;
    clearIdleReap();
    c.starting = true; c.startAbort = new AbortController(); c.startFinished = deferred();
    try { await runTurnInner(c, { ...c.wakeOptions, chatId: c.id, message: '', onFrame: () => {}, requestId: `wake-${randomUUID()}`, adopt: { seq } }); }
    catch (e) { log(`agent · a turn the agent started by itself could not be followed: ${e?.message ?? e}`); }
    finally {
      c.starting = false;
      c.startAbort = null;
      if (c.holding) { c.holding = false; notifyIdle(); } else scheduleIdleReap();
      c.startFinished.resolve();
    }
  }
  function armWake(c, runtime, sessionId, after) {
    c.wake?.close();
    if (updatePaused) return;
    const watch = watchForWake({ gw: runtime.gw, sessionId, after, onWake: seq => { c.wake = null; void startWakeTurn(c, seq); }, onClose: () => { if (c.wake === watch) { c.wake = null; scheduleIdleReap(); } } });
    c.wake = watch;
  }

  const goalsApi = createGoalsAndPlans({
    allowWork, boundedRpc, getRt, sessionMap, persist, chats, plans,
    tools, onGoal, onPlan, planBrief, runTurn,
  });
  const { startGoal, pauseGoal, goalObject, goalState, goalControl, goalCommand, sayKey, planCommand, researchCommand, planState, setPlanBriefing, planControl, planGoal, reopenPlan, skipStep, resetSession } = goalsApi;

  const controlsApi = createBridgeControls({
    allowWork, getRt, getStarting, sessionMap, chats, chat, plans, queues, queueView,
    pending, questions, onQueue, scheduleIdleReap, notifyIdle, interruptChild,
    applyMode, ensureRuntime, armWake, localInstances, log, sayKey,
    stop, close, root, checkpointDir, pauseMarker, helperStopMs, startTimeoutMs, controlRpcMs,
    getUpdatePaused: () => updatePaused, setUpdatePaused: v => { updatePaused = v; },
    getPreparation: () => preparation, setPreparation: v => { preparation = v; },
  });
  const { answerQuestion, messageHelper, stopHelper, steerMessage, queueMessage, cancelQueued, takeQueue, setMode, approve, fitCheck, compactChat, summarizedNote, compactCommand, compactSession, prepareForUpdate, resumeAfterUpdate } = controlsApi;

  async function runTurnInner(c, { chatId, message, workspacePath, choice = null, mode = null, history = [], onFrame, requestId = `req-${randomUUID()}`, signal, goal = null, thinking = null, thinkingBudget = 0, images = [], planTask = null, planRun = null, researchTopic = null, adopt = null }) {
    const subscribers = new Set();
    const subscriberCleanups = new Set();
    let singleSubscriber = null;
    const addSubscriber = fn => {
      subscribers.add(fn);
      singleSubscriber = subscribers.size === 1 ? fn : null;
    };
    const removeSubscriber = fn => {
      if (!subscribers.delete(fn)) return;
      singleSubscriber = subscribers.size === 1 ? subscribers.values().next().value : null;
    };
    if (!adopt && !signal?.aborted) addSubscriber(onFrame);
    const isAttached = () => subscribers.size > 0;
    let hideDeltas = !!researchTopic;
    if (signal && !adopt) {
      const removeInitial = () => {
        signal.removeEventListener('abort', onInitialAbort);
        subscriberCleanups.delete(removeInitial);
      };
      const onInitialAbort = () => { removeSubscriber(onFrame); subscriberCleanups.delete(removeInitial); };
      signal.addEventListener('abort', onInitialAbort, { once: true });
      subscriberCleanups.add(removeInitial);
    }
    const cleanupSubscribers = () => {
      for (const fn of subscriberCleanups) { try { fn(); } catch { /* ignore */ } }
      subscriberCleanups.clear();
      subscribers.clear();
      singleSubscriber = null;
    };
    const written = { all: '', step: '', reasoning: '' };
    const progress = new ProgressGuard();
    let finalAnswer = false;
    const fix = { texts: new Set(), since: Date.now(), count: 0, waiting: false, ended: null };
    let recoveryPrompts = 0;
    let terminal = null;
    let guard = null;
    const toPage = (page, frame) => { try { page(frame); } catch { removeSubscriber(page); } };
    const raw = frame => {
      if (frame.type === 'done' || frame.type === 'error') terminal = frame;
      const n = subscribers.size;
      if (n === 0) return;
      if (n === 1 && singleSubscriber !== null) { toPage(singleSubscriber, frame); return; }
      for (const page of [...subscribers]) toPage(page, frame);
    };
    const tracker = new DeliverableTracker(workspacePath, { ...trackerFolders(), claims: folderClaims, owner: chatId });
    let toolsRan = false;
    try { tracker.snapshot(); } catch { /* a folder that cannot be read has no deliverables */ }
    const groups = new ActivityGroups({ emit: raw });
    const skills = new SkillsUsed({ emit: raw, info: skillInfoFrom(skillsDir()) });
    const emit = frame => {
      if (frame.type === 'reasoning' && frame.text && written.reasoning.length < 2_000_000) written.reasoning += frame.text;
      if (frame.type === 'delta' && !frame.own) { if (written.all.length < 4_000_000) written.all += frame.text; if (written.step.length < 2_000_000) written.step += frame.text; if (guard) trip(guard.text(frame.text)); if (hideDeltas) return; }
      if (frame.own) { const { own, ...rest } = frame; frame = rest; }
      if (frame.type === 'delta' && frame.text) groups.text();
      if (frame.type === 'agent-tool' && frame.tool) {
        fix.since = Date.now();
        if (TOOL_RESET_FIX_STATES.has(frame.tool.state)) fix.count = 0;
        if (TOOL_DONE_OR_ERROR_STATES.has(frame.tool.state) && !READ_ONLY_TOOL_NAMES.has(frame.tool.name)) toolsRan = true;
        let made = null;
        if (frame.tool.state === 'done' && (frame.tool.name === 'write' || frame.tool.name === 'edit')) { try { made = tracker.check(frame.tool.args?.file_path ?? frame.tool.args?.path, { explicit: true }); } catch { made = null; } }
        raw(frame);
        if (made) raw(made);
        if (guard) trip(guard.card(frame.tool));
        groups.card(frame.tool, made);
        skills.card(frame.tool);
        return;
      }
      raw(frame);
    };
    const reporter = new StatusReporter({ emit });

    emit({ type: 'queued', requestId });
    reporter.set({ phase: 'starting', code: 'starting', text: 'Starting…' });
    const setupTimeout = createUnrefTimeoutSignal((Number(startTimeoutMs) || 120_000) + (Number(sessionReadyMs) || 60_000) + (Number(controlRpcMs) || 15_000));
    const setupCombo = combineSignals([c.startAbort.signal, setupTimeout.signal]);
    const readyCombo = combineSignals(signal ? [setupCombo.signal, signal] : [setupCombo.signal]);
    const setupSignal = setupCombo.signal;
    const readySignal = readyCombo.signal;
    const cleanupSetup = () => { readyCombo.cleanup(); setupCombo.cleanup(); setupTimeout.cleanup(); };
    let runtime, route, made;
    try {
      ({ rt: runtime, route } = await beforeAbort(() => ensureRuntime(choice, readySignal), readySignal));
      setupSignal.throwIfAborted();
      c.holding = true;
      made = await beforeAbort(() => sessionFor(c, workspacePath, runtime, {
        vision: route.vision,
        signal: setupSignal,
        onWait: () => reporter.set({ phase: 'starting', code: 'assistant-starting', text: 'Starting the assistant…' }),
      }), setupSignal);
    } catch (err) {
      cleanupSetup();
      cleanupSubscribers();
      throw err;
    }
    const { sessionId, fresh } = made ?? {};
    const cancelled = () => { reporter.clear(); emit({ type: 'done', finishReason: 'aborted', cancelled: true, tokensIn: null, tokensOut: null, usageSource: 'unavailable', durationMs: 0, model: route.name, contextMax: route.contextWindow }); cleanupSetup(); cleanupSubscribers(); return { cancelled: true }; };
    if (!made) return cancelled();

    let appliedMode;
    try {
      const isHy4Route = route.kind === 'local' && (HY4_FLASH_RE.test(String(route.modelId ?? '')) || route.arch === 'hy4flash');
      const isInklingRoute = route.kind === 'local' && (INKLING_MINI_RE.test(String(route.modelId ?? '')) || route.arch === 'inkling2_loop');
      const rawLevel = effortOf(thinking ?? (isHy4Route ? 'High' : isInklingRoute ? 'Low' : 'Medium'));
      const level = (isHy4Route && HY4_PROMOTE_LEVELS.has(rawLevel) ? 'high' : rawLevel);
      const budget = level === 'off' ? 0 : nearestBudget(thinkingBudget);
      const sampling = proxyBase && route.shaped ? expertSampling() : null;
      const provider = agentProvider(route, { budget, sampling, forwardAlways });
      const wanted = `${provider}/${route.modelId}/${level ?? ''}/${route.vision ? 'v' : ''}`;
      if (c.route !== wanted || c.routeGeneration !== runtime.generation || c.vision !== !!route.vision) {
        const select = effort => boundedRpc(runtime, 'session/selectModel', { request: { sessionId, provider, model: route.modelId, ...(effort ? { reasoningEffort: effort } : {}) } }, setupSignal);
        try {
          try { await select(level); } catch (e) { if (!level || e.code === 'session/not-found' || agentUnreachable(e)) throw e; await select(null); }
        } catch (e) {
          if (e.code === 'session/not-found') { delete sessionMap[c.id]; persist(); }
          throw new AgentUnavailable(`The coding assistant could not use ${route.name}. Pick the model again and retry.`, 'model-unavailable', e.message);
        }
        c.route = wanted; c.routeGeneration = runtime.generation; c.vision = !!route.vision;
      }

      appliedMode = planTask ? 'plan' : modeOf(mode);
      if (!adopt) await applyMode(runtime, sessionId, appliedMode, setupSignal);
      setupSignal.throwIfAborted();

      if (!goal && !adopt && route.kind === 'local') {
        const fit = await beforeAbort(() => fitCheck({ runtime, route, sessionId, fresh, history, message }).catch(() => null), setupSignal);
        if (fit?.action === 'too-large') {
          reporter.clear();
          const values = [grouped(fit.tokens), grouped(fit.window)];
          const text = fill(FIT_TEXT.tooLarge, values);
          emit({ type: 'error', message: text, key: FIT_TEXT.tooLarge, values, code: 'CONTEXT_MESSAGE_TOO_LARGE', tokens: fit.tokens, window: fit.window });
          cleanupSubscribers();
          return { error: text };
        }
        if (fit?.action === 'summarize') {
          reporter.set({ phase: 'compacting', code: 'compacting', text: FIT_TEXT.summarizing, key: FIT_TEXT.summarizing, values: [] });
          const done = await beforeAbort(() => compactChat(runtime, sessionId), setupSignal);
          reporter.clear();
          if (done.ok) emit(summarizedNote(done.before, done.after, fit.window));
        }
      }
      setupSignal.throwIfAborted();
      allowWork();
    } catch (err) {
      cleanupSubscribers();
      throw err;
    } finally {
      cleanupSetup();
    }

    const projector = new TurnProjector({ policy: MODE_PRESETS[appliedMode].approval, window: route.contextWindow, catchUp: true });
    guard = goal ? new GoalGuard() : new TurnGuard({ plan: !!planTask });
    projector.onStatus = update => { if (update.phase === 'waiting' && !turn?.parentOpen && hasActiveChild(turn)) return; reporter.set(update); };
    const turn = {
      sessionId, projector, route, runtime, requestId, live: !!adopt, lastSeq: adopt ? adopt.seq - 1 : -1,
      ended: deferred(), follow: null, snapshot: deferred(), finished: false, prompted: false, stopBeforePrompt: false,
      abortFromRuntime: reason => finishTurn(reason), finish: failure => finishTurn(failure),
      children: new Map(), subagentCalls: new Map(), parentOpen: false, stopping: false, settleTimer: null, mode: appliedMode,
      pendingSteers: new Map(), steerAdmissions: new Set(), followUps: [],
      plan: null, advancing: false, goalRun: false, lastActivity: Date.now(), heard: Date.now(), engineMark: null, watchdog: null,
      research: researchTopic ? { phase: 'gather', nudged: false, waitingStart: false } : null, wake: !!adopt, fix,
    };
    c.turn = turn; c.holding = false;
    turn.updateSnapshot = () => {
      const helpers = [];
      for (const child of turn.children.values()) helpers.push(child.cp.agent());
      return {
        sessionId, requestId, mode: appliedMode, finished: turn.finished, stopping: turn.stopping,
        text: written.all, reasoning: written.reasoning,
        followUps: turn.followUps, helpers,
      };
    };
    function showFollowUp(entry) {
      if (entry.shown) return;
      entry.shown = true;
      entry.message.at = new Date().toISOString();
      progress.newInstruction();
      turn.followUps.push(entry.message);
      if (turn.followUps.length > 200) turn.followUps.splice(0, turn.followUps.length - 200);
      emit({ type: 'agent-follow-up', message: entry.message });
    }
    if (adopt) { log(`agent · ${chatId}: the agent started a turn by itself (a background job finished); following it as ${requestId}`); onWake(chatId, requestId); }
    if (workspacePath) folderClaims.begin(workspacePath, chatId);

    const knownChildren = new Map();
    const orch = createTurnOrchestrator({
      chatId, sessionId, workspacePath, runtime, turn, projector, reporter, progress,
      written, fix, emit, finishTurn, trip, showFollowUp, knownChildren,
      chats, plans, queues, queueView, pending, questions, toolMarkers,
      boundedRpc, interruptChild, goalObject, onGoal, onPlan, onQueue,
      planTask, planBrief, researchTopic, helperStopMs, log,
      getUpdatePaused: () => updatePaused,
      getHideDeltas: () => hideDeltas, setHideDeltas: v => { hideDeltas = v; },
      getFinalAnswer: () => finalAnswer, setFinalAnswer: v => { finalAnswer = v; },
      getRecoveryPrompts: () => recoveryPrompts, incRecoveryPrompts: () => { recoveryPrompts += 1; },
      requestId,
    });
    const { handle, rowFrame, emitRow, finishChild, settlePlan, startStep, publishPlan, currentStep, goalGet, announceGoal } = orch;

    turn.reattach = ({ onFrame, signal: again }) => {
      if (again?.aborted) return;
      let alive = true;
      const newcomer = frame => { if (!alive) return; try { onFrame(frame); } catch { alive = false; } };
      newcomer({ type: 'start', model: route.name, contextMax: route.contextWindow, demo: false, remoteModel: route.kind === 'api', agent: true, mode: appliedMode, sessionId, requestId, skills: [], resumed: true, ...(planTask ? { planning: true } : {}) });
      newcomer({ type: 'resync', content: hideDeltas ? '' : written.all, reasoning: written.reasoning });
      for (const message of turn.followUps) newcomer({ type: 'agent-follow-up', message });
      for (const t of projector.tools.values()) if (t.card) newcomer({ type: 'agent-tool', tool: t.card });
      for (const child of turn.children.values()) {
        newcomer(rowFrame(child));
        for (const entry of child.cp.tools.values()) if (entry.asked) newcomer({ type: 'agent-tool', tool: entry.card });
      }
      for (const q of questions.values()) if (q.chatId === chatId) newcomer({ type: 'agent-question', callId: q.callId, questions: q.items, agentName: q.agentName });
      if (!alive || again?.aborted) return;
      addSubscriber(onFrame);
      if (again) {
        const removeAgain = () => {
          again.removeEventListener('abort', onAgainAbort);
          subscriberCleanups.delete(removeAgain);
        };
        const onAgainAbort = () => { removeSubscriber(onFrame); subscriberCleanups.delete(removeAgain); };
        again.addEventListener('abort', onAgainAbort, { once: true });
        subscriberCleanups.add(removeAgain);
      }
    };

    const safeStallMs = Number.isFinite(stallMs) && stallMs > 0 ? stallMs : 4 * 60_000;
    const safeStallToolMs = Number.isFinite(stallToolMs) && stallToolMs > 0 ? stallToolMs : 20 * 60_000;
    const safeLiveMs = Number.isFinite(liveMs) && liveMs > 0 ? liveMs : 90_000;
    turn.watchdog = setInterval(() => {
      if (turn.finished || turn.stopping) return;
      const now = Date.now();
      const helperLimit = Number(helperLimitMs()) || 0;
      if (helperLimit > 0 && turn.children.size > 0) {
        for (const h of turn.children.values()) {
          if (h.done || h.limitHit || h.cp.status !== 'working' || !h.cp.workStartedAt || now - h.cp.workStartedAt < helperLimit) continue;
          h.limitHit = true; h.cp.limitReached = true;
          void Promise.resolve(turn.stopChild?.(h)).catch(e => log(`agent · helper limit: ${e?.message ?? e}`));
        }
      }
      if (questions.size > 0) {
        for (const q of questions.values()) {
          if (q.chatId === chatId) { turn.lastActivity = now; return; }
        }
      }
      let toolRunning = false;
      for (const x of projector.tools.values()) {
        if (x.card?.state === 'running' || x.card?.state === 'proposed') { toolRunning = true; break; }
      }
      if (!toolRunning && pending.size > 0 && hasPendingFor(chatId)) toolRunning = true;
      const limit = toolRunning ? safeStallToolMs : safeStallMs;
      const endStalled = sinceMs => {
        turn.stalledFor = Math.max(0, Math.round(sinceMs / 1000));
        turn.stopping = true;
        void boundedRpc(runtime, 'session/cancel', { request: { sessionId } }).catch(() => {});
        for (const h of turn.children.values()) if (!h.done) void interruptChild(runtime, sessionId, h.id).catch(() => {});
        retireSession(c, sessionId);
        const mins = Math.max(1, Math.round(turn.stalledFor / 60));
        void turn.finish(`The assistant stopped answering for ${mins > 1 ? mins + ' minutes' : 'a minute'}, so I ended this turn. Anything it already finished is kept. Send your message again to go on.`);
      };
      if (!turn.live && turn.promptedAt && now - turn.promptedAt >= safeLiveMs) {
        log(`agent · ${chatId}: this turn never became live ${Math.round((now - turn.promptedAt) / 1000)} s after the prompt was accepted (session ${sessionId}); ending it`);
        endStalled(now - turn.promptedAt);
        return;
      }
      if (turn.route?.kind === 'local') {
        let mark = null;
        try { mark = engineProgress(turn.route.instanceId); } catch { /* no progress known */ }
        if (engineKeepsTurnAlive(turn, mark, { graceMs: engineGraceMs })) return;
      }
      if (now - turn.lastActivity < limit) return;
      endStalled(now - turn.lastActivity);
    }, Math.min(15_000, Math.max(200, Math.floor(safeStallMs / 4))));
    turn.watchdog.unref?.();

    async function finishTurn(failure) {
      if (turn.finished) return;
      turn.finished = true;
      turn.snapshot.resolve();
      for (const [k, v] of questions) if (v.chatId === chatId) { questions.delete(k); emit({ type: 'agent-question-end', callId: v.callId }); }
      for (const [k, v] of pending) if (v.sessionId === sessionId) pending.delete(k);
      clearTimeout(turn.settleTimer); turn.settleTimer = null;
      clearTimeout(turn.stopDeadline); turn.stopDeadline = null;
      clearInterval(turn.watchdog); turn.watchdog = null;
      if (turn.follow) { turn.follow.close(); turn.follow = null; }
      for (const child of turn.children.values()) {
        if (child.follow) { child.follow.close(); child.follow = null; }
        if (child.rowPending && child.done) emitRow(child, true);
        clearTimeout(child.flush);
        child.flush = null;
        clearTimeout(child.stopDeadline);
        child.stopDeadline = null;
        if (!child.done) finishChild(child, { kind: 'interrupted' });
      }
      if (turn.stopping && !failure) projector.ended = turn.guard ? { kind: 'completed' } : { kind: 'aborted', reason: { kind: 'user' } };
      reporter.clear();
      const extra = [];
      try { if (toolsRan) for (const d of tracker.sweep()) { emit(d); groups.addFile(d); } } catch { /* never blocks the end of a turn */ }
      if (workspacePath) folderClaims.end(workspacePath, chatId);
      groups.end();
      if (researchTopic && !failure && !turn.stopping) { const sources = parseSources(written.all); if (sources.length) extra.push({ type: 'research', topic: researchTopic, sources }); }
      try { extra.push(...settlePlan(failure)); } catch { /* a plan frame must never break the end of a turn */ }
      let noteReason = turn.guard ?? null;
      if (fix.ended && !noteReason && !failure) {
        noteReason = fix.ended;
        if (noteReason === 'tool-calls') extra.push(endNote());
      }
      const cutEnd = !failure && !turn.stopping && projector.ended?.kind === 'max-tokens';
      if (cutEnd && !noteReason) {
        const note = cutNotice({ ...projector.cut(), retrying: false });
        extra.push({ type: 'delta', own: true, text: `\n\n${note.text}`, key: note.key, values: note.values, noteReason: 'cut' });
      }
      const emptyCompletion = projector.ended?.kind === 'error' && projector.ended.error?.code === 'EMPTY_RESPONSE';
      if (!noteReason && !cutEnd && guard && !failure && !turn.stopping && !turn.goalRun && !emptyCompletion) {
        noteReason = guard.silent({ ended: projector.ended, wrote: finalAnswer, acted: projector.tools.size > 0 });
      }
      if (noteReason && !extra.some(f => f.type === 'plan' && f.event === 'proposed')) { const note = guardNote(noteReason); if (note) extra.push(note); }
      for (const f of extra) emit(f);
      const engine = !failure && route.kind === 'local' ? await engineSpeedOf(route, projector).catch(() => null) : null;
      const frames = failure ? [{ type: 'error', message: plainAgentFailure(failure), details: failure, code: 'AGENT_STOPPED' }] : projector.finish({ model: route.name, contextMax: route.contextWindow, engine });
      if (!failure && emptyCompletion && !turn.stopping) {
        const key = GUARD_NOTES[projector.tools.size > 0 ? 'work-only' : 'empty'];
        Object.assign(frames.at(-1), { message: key, key, details: projector.ended.error.message });
      }
      if (noteReason && frames.at(-1)?.type === 'done') frames.at(-1).noteReason = noteReason;
      for (let i = 0; i < frames.length - 1; i++) emit(frames[i]);
      if (turn.goalRun && isAttached()) {
        const left = queueView(chatId);
        if (left.length) { queues.delete(chatId); onQueue(chatId, []); emit({ type: 'queued-release', messages: left.map(({ id, text }) => ({ id, text })) }); }
      }
      if (frames.length > 0) emit(frames[frames.length - 1]);
      const wasAttached = isAttached();
      cleanupSubscribers();
      c.turn = null;
      const cards = [];
      for (const t of projector.tools.values()) if (t.card) cards.push(t.card);
      const agents = [];
      for (const child of turn.children.values()) agents.push(child.cp.agent());
      const closingNotes = [];
      for (let i = 0; i < extra.length; i++) {
        const f = extra[i];
        if (f.type === 'delta' && f.own) { const { own, ...rest } = f; closingNotes.push(rest); }
      }
      c.last = { wake: !!adopt, taken: wasAttached, replayed: false, evicted: false, requestId, sessionId, mode: appliedMode, model: route.name, contextMax: route.contextWindow, remoteModel: route.kind === 'api', content: hideDeltas ? '' : written.all.slice(0, 4_000_000), reasoning: written.reasoning, cards, agents, followUps: turn.followUps, closingNotes, terminal };
      if (c.last.wake && !c.last.taken) {
        const nextWoken = [];
        const prevWoken = c.woken;
        if (Array.isArray(prevWoken)) {
          for (let i = 0; i < prevWoken.length; i++) if (!prevWoken[i].taken) nextWoken.push(prevWoken[i]);
        }
        nextWoken.push(c.last);
        if (nextWoken.length > WOKEN_KEPT) nextWoken.splice(0, nextWoken.length - WOKEN_KEPT);
        c.woken = nextWoken;
      }
      noteRetainedLast(chatId);
      turn.ended.resolve({ reason: projector.ended, failure: failure ?? null });
      if (!failure && !turn.stopping && !goal && !planTask && !researchTopic && getRt() === runtime) armWake(c, runtime, sessionId, turn.lastSeq);
      notifyIdle();
      if (COMPACT_AFTER_REASONS.has(noteReason)) void Promise.resolve(compactSession(runtime, sessionId)).catch(() => {});
    }

    emit({ type: 'start', model: route.name, contextMax: route.contextWindow, demo: false, remoteModel: route.kind === 'api', agent: true, mode: appliedMode, sessionId, requestId, skills: [], ...(planTask ? { planning: true } : {}) });

    turn.follow = runtime.gw.openStream('session/follow', { request: { address: { kind: 'session', sessionId }, assistantStream: true } }, {
      onItem: item => {
        if (item.type === 'snapshot') {
          for (const record of item.records ?? []) {
            if (record.type === 'event' && record.event.type === 'subagent/catalog') {
              const entry = record.event.data;
              if (entry?.childId) {
                knownChildren.set(entry.childId, entry);
                if (knownChildren.size > 200) knownChildren.delete(knownChildren.keys().next().value);
              }
            }
          }
          if (turn.lastSeq < 0) turn.lastSeq = item.cursor;
          else for (const r of item.records ?? []) if (r.type === 'event' && r.event.seq > turn.lastSeq) handle({ type: 'event', event: r.event });
          if (adopt && !turn.caughtUp) { turn.caughtUp = true; for (const b of baselineItems(item.assistantStream)) handle(b); }
          turn.snapshot.resolve();
          return;
        }
        handle(item);
      },
      onEnd: () => loseSessionStream('stream closed'),
      onError: e => loseSessionStream(e?.message ?? String(e)),
    });

    function loseSessionStream(message) {
      if (turn.finished) return;
      if (turn.prompted) {
        retireSession(c, sessionId);
        void boundedRpc(runtime, 'session/cancel', { request: { sessionId } }).catch(() => {});
        for (const child of turn.children.values()) if (!child.done) void interruptChild(runtime, sessionId, child.id).catch(() => {});
      }
      void finishTurn(`The agent lost the session stream: ${message}`);
    }

    function trip(reason) {
      if (!reason || turn.guard || turn.finished || turn.stopping) return;
      turn.guard = reason;
      log(`agent · turn guard: ${reason} (searches ${guard?.searches ?? 0}, failed in a row ${guard?.failedInARow ?? 0}, plan rewrites ${guard?.rewrites ?? 0})`);
      void stop(chatId).catch(() => {});
    }

    const snapshotTimer = {};
    await Promise.race([turn.snapshot.promise, new Promise((_, rej) => { snapshotTimer.t = after(20_000, () => rej(new Error('the session stream did not open'))); })])
      .catch(e => finishTurn(e?.message ?? String(e)))
      .finally(() => clearTimeout(snapshotTimer.t));
    if (turn.finished) return { error: true };
    if (turn.stopBeforePrompt) { projector.ended = { kind: 'aborted', reason: { kind: 'user' } }; await finishTurn(null); return { cancelled: true }; }

    if (updatePaused) { await finishTurn(null); return { cancelled: true }; }
    turn.prompted = true;
    if (goal) {
      turn.live = true; turn.goalRun = true;
      try {
        if (planRun) {
          const plan = plans.get(chatId);
          if (!plan || plan.id !== planRun.planId) throw new AgentUnavailable('That plan is no longer there. Ask for a new one with /plan.', 'plan-gone');
          turn.plan = { id: plan.id, once: !!planRun.once };
          const at = currentStep(plan);
          if (at < 0) throw new AgentUnavailable('Every step of this plan is already done.', 'plan-done');
          const recheck = planBrief && goal.action === 'resume' && (await goalGet())?.phase === 'complete';
          if (goal.action === 'resume' && plan.goalStarted && !recheck) {
            if (planBrief) turn.plan.evidence = new StepEvidence(workspacePath, requirementOf(plan.steps[at]));
            plans.update(chatId, p => { p.state = 'running'; p.steps[at].state = 'running'; });
            await startGoal(runtime, sessionId, goal);
            emit(publishPlan('step', plans.get(chatId)));
          } else await startStep(plan, at);
        } else {
          await startGoal(runtime, sessionId, goal);
        }
      } catch (e) { await finishTurn(e instanceof AgentUnavailable ? e.message : plainGoalError(e)); return { error: true }; }
      reporter.set({ phase: 'waiting', code: 'reading-prompt', text: 'Reading your message…' });
      void Promise.resolve(announceGoal()).catch(() => {});
    } else if (adopt) {
      // Harness already started this turn; events are replayed from the opening event.
    } else {
      let prompt = message;
      if (fresh && history.length) prompt = withEarlierConversation(history, message);
      fix.texts.add(prompt); fix.since = Date.now();
      try {
        await Promise.race([
          boundedRpc(runtime, 'session/prompt', { request: { requestId, sessionId, mode: 'queue', content: images && images.length ? [{ type: 'text', text: prompt }, ...imageParts(images)] : [{ type: 'text', text: prompt }] } }),
          turn.ended.promise,
        ]);
      } catch (e) {
        if (!turn.live && !turn.finished) {
          if (agentUnreachable(e)) {
            retireSession(c, sessionId);
            void boundedRpc(runtime, 'session/cancel', { request: { sessionId } }).catch(() => {});
          }
          await finishTurn(`The agent did not accept the message: ${e.message}`);
          return { error: true };
        }
      }
    }
    if (!goal && !adopt) reporter.set({ phase: 'waiting', code: 'reading-prompt', text: 'Reading your message…' });
    turn.promptedAt = Date.now();

    let onGoneAbort = null;
    const gone = signal?.aborted
      ? Promise.resolve('detached')
      : new Promise(r => {
          if (!signal) return;
          onGoneAbort = () => r('detached');
          signal.addEventListener('abort', onGoneAbort, { once: true });
        });
    const outcome = await Promise.race([turn.ended.promise, gone]);
    if (signal && onGoneAbort) signal.removeEventListener('abort', onGoneAbort);
    if (outcome === 'detached') return { detached: true, sessionId, ended: turn.ended.promise.then(r => ({ ...r, tokensOut: projector.tokensOut })) };
    return { sessionId, reason: outcome.reason, error: !!outcome.failure, tokensIn: projector.tokensIn, tokensOut: projector.tokensOut };
  }

  async function stop(chatId, { waitMs = 20_000 } = {}) {
    const c = chats.get(chatId);
    const turn = c?.turn;
    if (!turn && c?.starting) {
      const finished = c.startFinished.promise;
      if (c.holding && sessionMap[chatId]?.sessionId) retireSession(c, sessionMap[chatId].sessionId);
      c.startAbort.abort();
      await finished;
      return { stopped: true, ended: 'cancelled-before-start', ms: 0 };
    }
    const rt = getRt();
    if (!turn || !rt) return { stopped: false, reason: 'no active turn' };
    const t0 = Date.now();
    if (!turn.stopDeadline && !turn.finished) {
      turn.stopping = true;
      if (!turn.prompted) {
        turn.stopBeforePrompt = true;
        await turn.finish(null);
      } else {
        const runtime = rt;
        const cancel = () => boundedRpc(runtime, 'session/cancel', { request: { sessionId: turn.sessionId } })
          .then(() => { turn.cancelConfirmed = true; turn.pendingSteers.clear(); }).catch(() => {});
        turn.stopDeadline = after(waitMs, () => {
          retireSession(c, turn.sessionId);
          void cancel();
          void turn.finish('The assistant did not confirm that it stopped. Your partial answer is kept. You can send another message.');
        });
        const pauseTimeout = createUnrefTimeoutSignal(Math.min(Number(waitMs) || 20_000, Number(controlRpcMs) || 15_000, 3000));
        void (async () => {
          try {
            await beforeAbort(() => pauseGoal(runtime, turn.sessionId, chatId, pauseTimeout.signal), pauseTimeout.signal).catch(() => {});
          } finally {
            pauseTimeout.cleanup();
          }
          if (turn.finished) return;
          if (turn.children.size > 0) {
            const stopTasks = [];
            for (const h of turn.children.values()) if (!h.done) stopTasks.push(turn.stopChild?.(h));
            if (stopTasks.length > 0) await Promise.allSettled(stopTasks);
          }
          if (turn.steerAdmissions.size > 0) await Promise.allSettled(turn.steerAdmissions);
          if (turn.finished) return;
          await cancel();
          if (!turn.finished && !turn.parentOpen && !turn.pendingSteers.size && turn.live && !hasActiveChild(turn)) {
            clearTimeout(turn.settleTimer);
            turn.settleTimer = after(300, () => {
              if (!turn.finished && !turn.parentOpen && !hasActiveChild(turn)) void turn.finish(null);
            });
          }
        })().catch(e => log(`agent · stop: ${e?.message ?? e}`));
      }
    }
    const result = await turn.ended.promise;
    if (result.failure) return { stopped: false, ended: 'unconfirmed', reason: result.failure, ms: Date.now() - t0 };
    return { stopped: true, ended: result.reason?.kind ?? 'unknown', ms: Date.now() - t0 };
  }

  function turnOf(chatId) {
    const t = chats.get(chatId)?.turn;
    if (!t || t.finished) return null;
    return { chatId, sessionId: t.sessionId, requestId: t.requestId, mode: t.mode, stopping: !!t.stopping, wake: t.wake, pending: pendingFor(chatId) };
  }
  function wokenTurns() {
    const out = [];
    for (const [chatId, c] of chats) {
      if (c.turn || !c.woken) continue;
      for (let i = 0; i < c.woken.length; i++) {
        const w = c.woken[i];
        if (!w.taken) out.push({ chatId, requestId: w.requestId });
      }
    }
    return out;
  }
  function runningTurns() {
    const out = [];
    for (const chatId of chats.keys()) {
      const info = turnOf(chatId);
      if (info) out.push(info);
    }
    return out;
  }

  function attach({ chatId, requestId = null, onFrame, signal }) {
    const c = chats.get(chatId);
    const turn = c?.turn;
    if (turn && !turn.finished && typeof turn.reattach === 'function') {
      if (requestId && turn.requestId !== requestId) return null;
      turn.reattach({ onFrame, signal });
      return { ended: turn.ended.promise.then(() => undefined), live: true };
    }
    let last = null;
    if (requestId && c) {
      if (c.last && c.last.requestId === requestId && !c.last.evicted && !c.last.replayed) {
        last = c.last;
      } else if (Array.isArray(c.woken)) {
        for (let i = 0; i < c.woken.length; i++) {
          const w = c.woken[i];
          if (w && w.requestId === requestId && !w.evicted && !w.replayed) { last = w; break; }
        }
      }
    }
    if (!last) return null;
    last.taken = true;
    last.replayed = true;
    if (c.woken) c.woken = c.woken.filter(w => !w.taken);
    onFrame({ type: 'start', model: last.model, contextMax: last.contextMax, demo: false, remoteModel: last.remoteModel, agent: true, mode: last.mode, sessionId: last.sessionId, requestId: last.requestId, skills: [], resumed: true });
    onFrame({ type: 'resync', content: last.content, reasoning: last.reasoning });
    for (const message of last.followUps ?? []) onFrame({ type: 'agent-follow-up', message });
    for (const card of last.cards) onFrame({ type: 'agent-tool', tool: card });
    for (const agent of last.agents ?? []) onFrame({ type: 'agent', agent });
    for (const frame of last.closingNotes ?? []) onFrame(frame);
    if (last.terminal) onFrame(last.terminal);
    if (!c?.turn) {
      evictLastPayload(last);
      const li = lastLru.indexOf(chatId);
      if (li >= 0) lastLru.splice(li, 1);
    }
    return { ended: Promise.resolve(), live: false };
  }

  function hasPendingFor(chatId) {
    if (pending.size === 0) return false;
    const sessionId = sessionMap[chatId]?.sessionId;
    const helpers = chats.get(chatId)?.turn?.children;
    if (!sessionId && (!helpers || helpers.size === 0)) return false;
    for (const p of pending.values()) {
      if (p.sessionId === sessionId || helpers?.has(p.sessionId)) return true;
    }
    return false;
  }

  function pendingFor(chatId) {
    if (pending.size === 0) return [];
    const sessionId = sessionMap[chatId]?.sessionId;
    const helpers = chats.get(chatId)?.turn?.children;
    if (!sessionId && (!helpers || helpers.size === 0)) return [];
    const out = [];
    for (const p of pending.values()) {
      if (p.sessionId === sessionId) out.push({ callId: p.callId, tool: p.tool, reason: p.reason, at: p.at });
      else if (helpers?.has(p.sessionId)) out.push({ callId: `${p.sessionId}:${p.callId}`, tool: p.tool, reason: p.reason, at: p.at });
    }
    return out;
  }

  function pendingAll() {
    if (pending.size === 0) return [];
    const bySession = new Map();
    for (const p of pending.values()) {
      let bucket = bySession.get(p.sessionId);
      if (!bucket) { bucket = []; bySession.set(p.sessionId, bucket); }
      bucket.push(p);
    }
    const out = [];
    for (const chatId in sessionMap) {
      if (!Object.prototype.hasOwnProperty.call(sessionMap, chatId)) continue;
      const rec = sessionMap[chatId];
      const sessionId = rec?.sessionId;
      const helpers = chats.get(chatId)?.turn?.children;
      let items = null;
      const direct = sessionId ? bySession.get(sessionId) : null;
      if (direct) {
        items = new Array(direct.length);
        for (let i = 0; i < direct.length; i++) {
          const p = direct[i];
          items[i] = { callId: p.callId, tool: p.tool, reason: p.reason, at: p.at };
        }
      }
      if (helpers && helpers.size > 0) {
        for (const helperId of helpers.keys()) {
          const hBucket = bySession.get(helperId);
          if (!hBucket) continue;
          if (items === null) items = [];
          for (let i = 0; i < hBucket.length; i++) {
            const p = hBucket[i];
            items.push({ callId: `${p.sessionId}:${p.callId}`, tool: p.tool, reason: p.reason, at: p.at });
          }
        }
      }
      if (items && items.length > 0) out.push({ chatId, folder: rec?.cwd ?? null, pending: items });
    }
    return out;
  }

  async function close() {
    for (const c of chats.values()) {
      c.wake?.close(); c.wake = null;
      if (c.idleHelpers) {
        for (const h of c.idleHelpers.values()) h.close?.();
        c.idleHelpers.clear();
      }
    }
    await closeRuntime();
  }

  function forget(chatId) {
    const c = chats.get(chatId);
    if (c?.turn) return;
    c?.wake?.close();
    if (c?.idleHelpers) {
      for (const h of c.idleHelpers.values()) h.close?.();
      c.idleHelpers.clear();
    }
    const li = lastLru.indexOf(chatId);
    if (li >= 0) lastLru.splice(li, 1);
    delete sessionMap[chatId];
    chats.delete(chatId);
    persist();
    scheduleIdleReap();
  }

  function helperState(chatId, helperId) {
    const c = chats.get(chatId);
    return c?.turn?.children.get(helperId)?.cp.agent()
      ?? c?.idleHelpers?.get(helperId)?.cp.agent()
      ?? c?.last?.agents?.find(a => a.id === helperId)
      ?? null;
  }

  return { prepareForUpdate, resumeAfterUpdate, compactCommand, messageHelper, stopHelper, helperState, answerQuestion, goalState, goalControl, harnessDir, status, turnOf, runningTurns, wokenTurns, attach, runTurn, goalCommand, planCommand, researchCommand, llmTarget, noteToolMarker, setPlanBriefing, resetSession, reopenPlan, skipStep, planGoal, planControl, planState, steerMessage, queueMessage, cancelQueued, takeQueue, forget, approve, setMode, stop, pendingFor, pendingAll, close, sessionOf: chatId => sessionMap[chatId]?.sessionId ?? null, workingFolder: chatId => sessionMap[chatId]?.cwd ?? null, isRunning: chatId => !!chats.get(chatId)?.turn, _debug: () => ({ rt: getRt(), sessionMap, chats }) };
}
