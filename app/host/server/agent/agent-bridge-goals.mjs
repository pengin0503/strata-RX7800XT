/**
 * Goals and plans commands/controls for agent-bridge.
 */
import { randomUUID } from 'node:crypto';
import { modeOf } from './profile.mjs';
import { requirementOf } from './plan-brief.mjs';
import { fill } from './context-fit.mjs';
import { planPrompt, parsePoints, planAsPrompt, editedSteps, planView, researchPrompt } from './plan.mjs';
import { AgentUnavailable, plainBlocker, plainGoalError } from './agent-bridge-util.mjs';

export function createGoalsAndPlans(ctx) {
  const {
    allowWork, boundedRpc, getRt, sessionMap, persist, chats, plans,
    tools, onGoal, onPlan, planBrief, runTurn,
  } = ctx;

  /** Create or resume the chat's goal; the Harness's goal driver then runs the rounds by itself. */
  async function startGoal(runtime, sessionId, goal) {
    if (!goal || typeof goal !== 'object') return;
    if (goal.action === 'create') {
      const maxRounds = Number.isFinite(goal.maxRounds) && goal.maxRounds > 0 ? Math.floor(goal.maxRounds) : null;
      const request = { objective: String(goal.objective ?? ''), ...(maxRounds ? { maxGoalRounds: maxRounds } : {}) };
      await boundedRpc(runtime, 'goals/create', { agentId: sessionId, request });
      return;
    }
    const current = await boundedRpc(runtime, 'goals/get', { agentId: sessionId });
    if (!current) throw new AgentUnavailable('There is no goal to continue. Start one with /goal followed by what you want done.', 'goal-none');
    await boundedRpc(runtime, 'goals/resume', { agentId: sessionId, ref: { id: current.id, revision: current.revision } });
  }

  async function pauseGoal(runtime, sessionId, chatId = null, signal = null) {
    try {
      const current = await boundedRpc(runtime, 'goals/get', { agentId: sessionId }, signal);
      if (current && current.phase === 'active') {
        await boundedRpc(runtime, 'goals/pause', { agentId: sessionId, ref: { id: current.id, revision: current.revision } }, signal);
        if (chatId) onGoal(chatId, goalObject(await boundedRpc(runtime, 'goals/get', { agentId: sessionId }, signal).catch(() => undefined), chatId));
      }
    } catch { /* no goal service, or nothing to pause */ }
  }

  /** The goal as the page and the goal bar see it (notes-split-agent3.md), or null. */
  function goalObject(view, chatId = null) {
    if (!view || typeof view !== 'object' || Array.isArray(view)) return null;
    let phase = ['active', 'paused', 'complete', 'blocked'].includes(view.phase) ? view.phase : 'blocked';
    const plan = chatId ? plans.get(chatId) : null;
    const running = plan && plan.goalStarted && ['running', 'paused'].includes(plan.state) && Array.isArray(plan.steps) ? plan : null;
    const at = running ? running.steps.findIndex(x => x && x.state !== 'done' && x.state !== 'skipped') : -1;
    const step = running && at >= 0 ? { index: at + 1, total: running.steps.length, text: running.steps[at]?.text ?? '' } : null;
    if (planBrief && running?.state === 'paused' && at >= 0 && phase === 'complete' && requirementOf(running.steps[at])) phase = 'paused';
    const round = Number.isFinite(view.roundsStarted) && view.roundsStarted >= 0 ? Math.floor(view.roundsStarted) : 0;
    const maxRounds = Number.isFinite(view.maxGoalRounds) && view.maxGoalRounds > 0 ? Math.floor(view.maxGoalRounds) : null;
    return { objective: step ? running.title : String(view.objective ?? ''), ...(step ? { step } : {}), phase, round, maxRounds, ...(phase === 'blocked' ? { blocked: plainBlocker(view.blockedReason) } : {}) };
  }

  /** The goal of a chat now, from the Harness (null: none, or the agent is not running). */
  async function goalState(chatId) {
    const known = sessionMap[chatId]?.sessionId;
    const rt = getRt();
    if (!known || !rt?.hp?.running) return null;
    return goalObject(await boundedRpc(rt, 'goals/get', { agentId: known }).catch(() => undefined), chatId);
  }

  /** Pause, edit or remove the goal from the goal bar. Instant; resume runs rounds and goes through the chat stream. */
  async function goalControl({ chatId, action, text } = {}) {
    allowWork();
    const known = sessionMap[chatId]?.sessionId;
    const rt = getRt();
    if (!known || !rt?.hp?.running) throw new AgentUnavailable('There is no goal in this chat yet.', 'goal-none');
    const current = await boundedRpc(rt, 'goals/get', { agentId: known }).catch(() => undefined);
    if (!current) throw new AgentUnavailable('There is no goal in this chat yet.', 'goal-none');
    const ref = { id: current.id, revision: current.revision };
    try {
      if (action === 'pause') { if (current.phase === 'active') await boundedRpc(rt, 'goals/pause', { agentId: known, ref }); }
      else if (action === 'clear') await boundedRpc(rt, 'goals/clear', { agentId: known, ref });
      else if (action === 'edit') {
        const objective = String(text ?? '').replace(/\0/g, '').trim().slice(0, 4000);
        if (!objective) throw new AgentUnavailable('A goal needs a few words about what you want done.', 'goal-text');
        await boundedRpc(rt, 'goals/edit', { agentId: known, ref, request: { objective } });
      } else throw new AgentUnavailable('That goal action is not known.', 'goal-action');
    } catch (e) { throw e instanceof AgentUnavailable ? e : new AgentUnavailable(plainGoalError(e), 'goal-failed', e.message); }
    if (action === 'clear') { const plan = plans.get(chatId); if (plan && ['running', 'paused'].includes(plan.state)) { plans.update(chatId, p => { p.state = 'stopped'; for (const st of p.steps ?? []) if (st?.state === 'running') st.state = 'pending'; }); onPlan(chatId, 'stopped', planView(plans.get(chatId))); } }
    const goal = action === 'clear' ? null : goalObject(await boundedRpc(rt, 'goals/get', { agentId: known }).catch(() => undefined), chatId);
    onGoal(chatId, goal);
    return { goal };
  }

  /** The goal's state in plain words. */
  function describeGoal(view) {
    if (!view || typeof view !== 'object' || Array.isArray(view)) return 'No goal is set. Start one with /goal followed by what you want done.';
    const what = `"${String(view.objective ?? '')}"`;
    if (view.phase === 'active') return `Working on the goal ${what}.`;
    if (view.phase === 'paused') return `The goal ${what} is paused. Type /goal resume to go on.`;
    if (view.phase === 'complete') return `The goal ${what} is complete.`;
    return `The goal ${what} stopped: ${plainBlocker(view.blockedReason)}`;
  }

  async function goalCommand(options = {}) {
    const { chatId, line, onFrame } = options ?? {};
    const text = String(line ?? '').replace(/\0/g, '').trim();
    const verb = text.split(/\s+/)[0]?.toLowerCase() ?? '';
    const rest = text.slice(verb.length).trim();
    const say = reply => {
      onFrame({ type: 'queued', requestId: `goal-${randomUUID()}` });
      onFrame({ type: 'start', model: '', contextMax: 0, demo: false, remoteModel: false, agent: true, mode: modeOf(options.mode), skills: [] });
      onFrame({ type: 'delta', text: reply });
      onFrame({ type: 'done', finishReason: 'stop', tokensIn: null, tokensOut: null, usageSource: 'unavailable', durationMs: 0 });
      return { goal: true };
    };
    if (tools()?.off?.has('goals')) return say('Goals are turned off. You can turn them back on in Settings, Tools.');
    const known = sessionMap[chatId]?.sessionId;
    const quick = ['', 'clear', 'pause', 'edit', 'complete'].includes(verb) || (verb === 'status');
    const runtime = getRt();
    if (quick) {
      if (!known || !runtime?.hp?.running) return say(verb === '' || verb === 'status' ? describeGoal(null) : 'There is no goal in this chat yet.');
      const current = await boundedRpc(runtime, 'goals/get', { agentId: known }).catch(() => undefined);
      const ref = current ? { id: current.id, revision: current.revision } : null;
      try {
        if (verb === '' || verb === 'status') return say(describeGoal(current));
        if (!ref) return say('There is no goal in this chat yet.');
        if (verb === 'clear') { await boundedRpc(runtime, 'goals/clear', { agentId: known, ref }); return say('The goal is cleared.'); }
        if (verb === 'pause') {
          if (current.phase === 'active') await boundedRpc(runtime, 'goals/pause', { agentId: known, ref });
          return say(describeGoal(await boundedRpc(runtime, 'goals/get', { agentId: known }).catch(() => undefined)));
        }
        if (verb === 'complete') { await boundedRpc(runtime, 'goals/complete', { agentId: known, ref }); return say('The goal is marked complete.'); }
        if (verb === 'edit') {
          const objective = rest.slice(0, 4000);
          if (!objective) return say('Type /goal edit followed by the new wording of the goal.');
          await boundedRpc(runtime, 'goals/edit', { agentId: known, ref, request: { objective } });
          return say(`The goal now reads: "${objective}".`);
        }
      } catch (e) { return say(plainGoalError(e)); }
    }
    if (verb === 'resume') {
      const plan = plans.get(chatId);
      const goalPlan = plan && plan.goalStarted && plan.state === 'paused' ? { planId: plan.id } : null;
      return runTurn({ ...options, goal: { action: 'resume' }, ...(goalPlan ? { planRun: goalPlan } : {}) });
    }
    const points = parsePoints(text, planBrief);
    if (points) {
      const plan = plans.create(chatId, { title: points.title, steps: points.steps, request: text, source: 'goal', state: 'approved' });
      onPlan(chatId, 'approved', planView(plan));
      return runTurn({ ...options, goal: { action: 'create', objective: text }, planRun: { planId: plan.id } });
    }
    return runTurn({ ...options, goal: { action: 'create', objective: text } });
  }

  /** A short answer in the chat that the page translates (the sentence is in the interface catalog, "values" fill its slots). */
  function sayKey(options, template, values = []) {
    const { onFrame } = options;
    onFrame({ type: 'queued', requestId: 'compact-' + randomUUID() });
    onFrame({ type: 'start', model: '', contextMax: 0, demo: false, remoteModel: false, agent: true, mode: modeOf(options.mode), skills: [] });
    onFrame({ type: 'delta', text: fill(template, values), key: template, values });
    onFrame({ type: 'done', finishReason: 'stop', tokensIn: null, tokensOut: null, usageSource: 'unavailable', durationMs: 0 });
    return { compact: true };
  }

  /** A short answer in the chat (no model): the same frames a turn sends. */
  function sayOnce(options, reply) {
    const { onFrame } = options;
    onFrame({ type: 'queued', requestId: `plan-${randomUUID()}` });
    onFrame({ type: 'start', model: '', contextMax: 0, demo: false, remoteModel: false, agent: true, mode: modeOf(options.mode), skills: [] });
    onFrame({ type: 'delta', text: reply });
    onFrame({ type: 'done', finishReason: 'stop', tokensIn: null, tokensOut: null, usageSource: 'unavailable', durationMs: 0 });
    return { plan: true };
  }

  async function planCommand(options) {
    const task = String(options.line ?? '').trim();
    if (!task) {
      const open = plans.get(options.chatId);
      return sayOnce(options, open && ['proposed', 'approved'].includes(open.state)
        ? 'A plan is waiting for you above. Approve it, edit it or reject it, or type /plan followed by something else to make a new one.'
        : 'Type /plan followed by what you want done, for example: /plan build a small pagoda page. I will look around and write a plan; nothing changes until you approve it.');
    }
    return runTurn({ ...options, message: planPrompt(task, planBrief), planTask: task, mode: 'plan' });
  }

  async function researchCommand(options) {
    const topic = String(options.line ?? '').trim();
    if (!topic) return sayOnce(options, 'Type /research followed by what you want to know, for example: /research how do heat pumps compare with gas boilers. I will search the web, read the pages and answer with sources.');
    if (tools()?.off?.has('search')) return sayOnce(options, 'Research needs web search, which is turned off. Turn it on in Settings, Tools (DuckDuckGo needs no key), then try again.');
    return runTurn({ ...options, message: researchPrompt(topic), researchTopic: topic });
  }

  const planGone = () => new AgentUnavailable('There is no plan waiting in this chat. Ask for one with /plan followed by what you want done.', 'plan-gone');
  function planOf(chatId, planId) {
    const plan = plans.get(chatId);
    if (!plan || (planId && plan.id !== planId)) throw planGone();
    return plan;
  }
  const mustBeOpen = plan => { if (plan.state !== 'proposed' && plan.state !== 'approved') throw new AgentUnavailable('This plan has already been used. Ask for a new one with /plan.', 'plan-used'); };

  function setPlanBriefing(chatId, text) { plans.update(chatId, p => { p.briefing = String(text ?? '').replace(/\0/g, '').slice(0, 600); }); }

  const planState = chatId => planView(plans.get(chatId));

  function planControl({ chatId, planId, action, steps, title } = {}) {
    const plan = planOf(chatId, planId);
    if (action === 'edit') {
      mustBeOpen(plan);
      const next = editedSteps(steps, plan.steps, planBrief);
      const t = String(title ?? '').replace(/\0/g, '').replace(/\s+/g, ' ').trim().slice(0, 80);
      plans.update(chatId, p => { p.steps = next; if (t) p.title = t; p.state = 'proposed'; });
      onPlan(chatId, 'edited', planView(plans.get(chatId)));
      return { plan: planView(plans.get(chatId)) };
    }
    if (action === 'approve') {
      mustBeOpen(plan);
      plans.update(chatId, p => { p.state = 'approved'; });
      const approved = plans.get(chatId);
      onPlan(chatId, 'approved', planView(approved));
      return { plan: planView(approved), prompt: planAsPrompt(approved) };
    }
    if (action === 'reject') {
      mustBeOpen(plan);
      plans.update(chatId, p => { p.state = 'rejected'; });
      onPlan(chatId, 'rejected', planView(plans.get(chatId)));
      return { plan: planView(plans.get(chatId)) };
    }
    throw new AgentUnavailable('That plan action is not known.', 'plan-action');
  }

  async function planGoal(options) {
    const { chatId, planId } = options;
    let plan;
    try { plan = planOf(chatId, planId); } catch (e) { return sayOnce(options, e.message); }
    if (modeOf(options.mode) === 'plan') return sayOnce(options, 'Plan mode only looks, so it cannot carry out a plan. Switch this chat to Manual or Bypass, then start it again.');
    if (plan.state === 'paused' && plan.goalStarted) return goalCommand({ ...options, line: 'resume' });
    try { mustBeOpen(plan); } catch (e) { return sayOnce(options, e.message); }
    if (tools()?.off?.has('goals')) return sayOnce(options, 'Goals are turned off. You can turn them back on in Settings, Tools.');
    plans.update(chatId, p => { p.state = 'approved'; });
    onPlan(chatId, 'approved', planView(plans.get(chatId)));
    return runTurn({ ...options, goal: { action: 'create', objective: plan.title }, planRun: { planId: plan.id, once: options.once === true } });
  }

  function reopenPlan(chatId) { const p = plans.get(chatId); if (p && p.state === 'paused') { plans.update(chatId, x => { x.state = 'approved'; }); onPlan(chatId, 'approved', planView(plans.get(chatId))); } }

  function skipStep(chatId, index, note) {
    const updated = plans.update(chatId, p => {
      const st = Number.isInteger(index) && index >= 0 && Array.isArray(p.steps) ? p.steps[index] : null;
      if (st) { st.state = 'skipped'; st.summary = String(note ?? 'Skipped.').replace(/\0/g, '').slice(0, 140); }
      if (p.state === 'paused') p.state = 'approved';
    });
    if (updated) onPlan(chatId, 'step', planView(updated));
  }

  function resetSession(chatId) {
    if (chats.get(chatId)?.turn || chats.get(chatId)?.starting) throw new AgentUnavailable('This chat is still working.', 'turn-active');
    const c = chats.get(chatId); c?.wake?.close(); if (c) c.wake = null;
    delete sessionMap[chatId]; persist();
  }

  return {
    startGoal, pauseGoal, goalObject, goalState, goalControl, describeGoal, goalCommand,
    sayKey, sayOnce, planCommand, researchCommand, planOf, planState, setPlanBriefing,
    planControl, planGoal, reopenPlan, skipStep, resetSession,
  };
}
