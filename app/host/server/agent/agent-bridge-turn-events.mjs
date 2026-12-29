/**
 * Per-turn event handling, helper subagent orchestration, plan advancement,
 * research/toolfix/cut recovery, and settlement for agent-bridge.
 */
import { randomUUID } from 'node:crypto';
import { parseArguments as parseArgs } from './events.mjs';
import { ChildProjector } from './children.mjs';
import { GUARD_NOTES } from './turn-guard.mjs';
import { ProgressGuard } from './progress-guard.mjs';
import { requirementOf, StepEvidence } from './plan-brief.mjs';
import { cutNotice, cutNudge } from './reply-cut.mjs';
import { MAX_TOOL_FIXES, FIXING_STATUS, correctionText } from './tool-fix.mjs';
import { parsePlan, stepObjective, stepLine, stepSummary, planView, researchWritePrompt, RESEARCH_NUDGE } from './plan.mjs';
import { MAX_RECOVERY_PROMPTS, after, goalEnding, plainGoalError } from './agent-bridge-util.mjs';

const SUBAGENT_TOOL_NAMES = new Set(['subagent', 'subagent_fork', 'send_message']);
const STARTED_SUBAGENT_RE = /started subagent ([0-9a-f-]{36})/i;
const WHITESPACE_RUN_RE = /\s+/g;
const BLANK_LINE_SPLIT_RE = /\n\s*\n/;
const BG_SUBAGENT_MARKER = 'Background subagent';

export function createTurnOrchestrator(tctx) {
  const {
    chatId, sessionId, workspacePath, runtime, turn, projector, reporter, progress,
    written, fix, emit, finishTurn, trip, showFollowUp, knownChildren,
    chats, plans, queues, queueView, pending, questions, toolMarkers,
    boundedRpc, interruptChild, goalObject, onGoal, onPlan, onQueue,
    planTask, planBrief, researchTopic, helperStopMs, log,
    getUpdatePaused, getHideDeltas, setHideDeltas,
    getFinalAnswer, setFinalAnswer, getRecoveryPrompts, incRecoveryPrompts,
    requestId,
  } = tctx;

  function hasActiveChild() {
    if (turn.children.size === 0) return false;
    for (const child of turn.children.values()) if (!child.done) return true;
    return false;
  }

  function handle(item) {
    if (!item || typeof item !== 'object' || turn.finished) return;
    if (item.type === 'event') {
      const e = item.event;
      if (!e || typeof e !== 'object') return;
      if (Number.isFinite(e.seq)) {
        if (e.seq <= turn.lastSeq) return;
        turn.lastSeq = e.seq;
      }
      if (!turn.live) {
        if (e.type === 'user/message' && e.data?.source?.rpcId === requestId) { turn.live = true; turn.lastActivity = turn.heard = Date.now(); }
        return;
      }
    } else if (!turn.live) return;
    turn.lastActivity = Date.now();
    turn.heard = turn.lastActivity;
    const frames = projector.consume(item);
    for (let i = 0; i < frames.length; i++) emit(frames[i]);
    if (item.type === 'event') {
      const event = item.event;
      if (event.type === 'assistant/message') {
        let isFinal = false;
        if (!getHideDeltas()) {
          const blocks = Array.isArray(event.data?.message?.content) ? event.data.message.content : null;
          if (blocks) {
            let hasToolCall = false;
            let hasText = false;
            for (let i = 0; i < blocks.length; i++) {
              const block = blocks[i];
              if (block?.type === 'tool-call') { hasToolCall = true; break; }
              if (!hasText && block?.type === 'text' && typeof block.text === 'string' && block.text.trim()) hasText = true;
            }
            isFinal = !hasToolCall && hasText;
          }
        }
        setFinalAnswer(isFinal);
      } else if (event.type === 'turn/start') setFinalAnswer(false);
      turn.plan?.evidence?.observe(event);
      watchParent(event);
      const stalled = progress.observe(event);
      if (stalled && !hasActiveChild()) trip(stalled);
    } else if (item.type === 'assistant-stream' && !hasActiveChild()) {
      trip(progress.observeStream(item.frame));
    }
  }

  // -- helper agents ---------------------------------------------------------------------------------------

  const rowFrame = child => ({ type: 'agent', agent: child.cp.agent() });
  const emitRow = (child, force = false) => {
    const now = Date.now();
    if (!force && now - child.lastRow < 400) { child.rowPending = true; return; }
    child.lastRow = now; child.rowPending = false;
    emit(rowFrame(child));
    if (!turn.parentOpen && turn.children.size > 0) {
      let working = 0;
      for (const h of turn.children.values()) if (!h.done) working++;
      if (working) reporter.set({ phase: 'helpers', code: 'helpers', text: `Helpers are working (${working})…`, key: 'Helpers are working ({0})…', values: [working], args: { n: working } });
    }
  };

  function finishChild(child, reason) {
    if (child.done) return;
    if (reason) for (const frame of child.cp.consume({ type: 'event', event: { type: 'turn/end', data: { reason } } }).frames) emit(frame);
    child.done = true;
    child.endedAt = Date.now();
    child.stopTask = null;
    clearTimeout(child.stopDeadline);
    child.stopDeadline = null;
    clearTimeout(child.flush);
    child.flush = null;
    for (const [key, entry] of pending) if (entry.sessionId === child.id) pending.delete(key);
    for (const [key, entry] of questions) if (entry.sessionId === child.id) {
      questions.delete(key);
      emit({ type: 'agent-question-end', callId: entry.callId });
    }
    emitRow(child, true);
    if (!turn.finished) armSettle();
  }

  function loseChild(child, message) {
    child.follow?.close();
    child.follow = null;
    if (turn.finished || child.done) return;
    child.noticed = true;
    if (!child.stopTask) void interruptChild(runtime, sessionId, child.id).catch(() => {});
    finishChild(child, { kind: 'error', error: { message } });
  }

  turn.stopChild = child => {
    if (child.done) return Promise.resolve();
    if (child.stopTask) return child.stopTask;
    child.stopDeadline = after(helperStopMs, () => loseChild(child, 'The helper did not confirm that it stopped.'));
    child.stopTask = interruptChild(runtime, sessionId, child.id).catch(e => {
      if (child.done) return;
      clearTimeout(child.stopDeadline);
      child.stopTask = null;
      if (child.limitHit) loseChild(child, 'The helper did not confirm that it stopped.');
      throw e;
    });
    return child.stopTask;
  };

  function armChildFlush(child) {
    clearTimeout(child.flush);
    child.flush = after(500, function tick() {
      if (turn.finished || child.done) { child.flush = null; return; }
      if (child.rowPending) emitRow(child, true);
      if (!turn.finished && !child.done) child.flush = after(500, tick);
      else child.flush = null;
    });
  }

  function openChild(d) {
    if (!d || typeof d !== 'object') return;
    const id = d.childId;
    if (!id) return;
    const existing = turn.children.get(id);
    if (existing) {
      if ((d.mode ?? existing.mode) === 'continuable' && existing.done) {
        existing.done = false;
        existing.confirmedEnd = false;
        existing.cp.status = 'queued';
        existing.cp.endedAt = null;
        existing.guard.newInstruction();
        emitRow(existing, true);
        armChildFlush(existing);
        if (!existing.follow) existing.reattach?.();
      }
      return;
    }
    const mode = d.mode ?? 'unknown';
    const cp = new ChildProjector({ id, name: d.label || 'Helper' });
    const child = { id, mode, cp, guard: new ProgressGuard(), follow: null, noticed: false, done: false, lastRow: 0, rowPending: false, endedAt: 0, lastSeq: -1, emitRow: null, reattach: null, flush: null };
    turn.children.set(id, child);
    emitRow(child, true);
    const fold = (item, replay = false) => {
      if (turn.finished || !item || typeof item !== 'object') return;
      if (item.type === 'event' && item.event && Number.isInteger(item.event.seq)) {
        if (item.event.seq <= child.lastSeq) return;
        child.lastSeq = item.event.seq;
      }
      turn.lastActivity = turn.heard = Date.now();
      if (item.type === 'event' && item.event?.type === 'turn/end' && child.rowPending) emitRow(child, true);
      const { frames, row } = cp.consume(item);
      for (const f of frames) emit(f);
      if (item.type === 'event' && item.event?.type === 'turn/end') { child.confirmedEnd = true; finishChild(child); return; }
      if (child.done && !cp.finished) {
        child.confirmedEnd = false;
        child.done = false;
        child.noticed = false;
        child.limitHit = false;
        child.guard = new ProgressGuard();
        clearTimeout(turn.settleTimer);
        armChildFlush(child);
      }
      if (!replay && !child.done && !child.stopTask && !turn.stopping) {
        const reason = item.type === 'event' ? child.guard.observe(item.event)
          : item.type === 'assistant-stream' ? child.guard.observeStream(item.frame) : null;
        if (reason) {
          cp.progressStop = GUARD_NOTES[reason];
          log(`agent · helper guard: ${reason}`);
          void turn.stopChild(child).catch(e => loseChild(child, e.message));
        }
      }
      if (row) emitRow(child);
    };
    const attachFollow = () => {
      child.follow?.close();
      child.follow = runtime.gw.openStream('session/follow', {
        request: { address: { kind: 'subagent', parentSessionId: sessionId, childSessionId: id, mode: child.mode }, assistantStream: true },
      }, {
        onItem: item => {
          if (item?.type === 'snapshot') { for (const r of Array.isArray(item.records) ? item.records : []) if (r?.type === 'event' && r.event) fold({ type: 'event', event: r.event }, true); return; }
          fold(item);
        },
        onEnd: () => loseChild(child, 'Lost contact with this helper.'),
        onError: e => { log(`agent · helper stream ended: ${e.message}`); loseChild(child, 'Lost contact with this helper.'); },
      });
    };
    child.emitRow = (force = false) => emitRow(child, force);
    child.reattach = attachFollow;
    attachFollow();
    armChildFlush(child);
  }

  function watchParent(e) {
    const d = e.data ?? {};
    switch (e.type) {
      case 'turn/start':
        turn.endObserved = false;
        turn.parentOpen = true;
        if (turn.research) turn.research.waitingStart = false;
        turn.cutWaiting = false;
        fix.waiting = false;
        clearTimeout(turn.settleTimer);
        if (turn.stopping) void boundedRpc(runtime, 'session/cancel', { request: { sessionId } }).catch(() => {});
        break;
      case 'turn/end':
        turn.endObserved = true;
        turn.parentOpen = false;
        armSettle();
        break;
      case 'step/start':
        if (!turn.parentOpen) { turn.parentOpen = true; clearTimeout(turn.settleTimer); }
        break;
      case 'tool/call':
        if (SUBAGENT_TOOL_NAMES.has(d.name)) {
          turn.subagentCalls.set(d.callId, parseArgs(d.arguments));
          if (turn.subagentCalls.size > 200) turn.subagentCalls.delete(turn.subagentCalls.keys().next().value);
        }
        break;
      case 'subagent/catalog':
        if (d.childId) {
          knownChildren.set(d.childId, d);
          if (knownChildren.size > 200) knownChildren.delete(knownChildren.keys().next().value);
        }
        openChild(d);
        break;
      case 'tool/result': {
        const callId = d.message?.toolCallId;
        const call = callId ? turn.subagentCalls.get(callId) : undefined;
        if (!call) break;
        turn.subagentCalls.delete(callId);
        if (call.agent_id && !d.message?.isError) {
          const target = knownChildren.get(call.agent_id);
          if (target?.mode === 'continuable') openChild(target);
        }
        const parts = Array.isArray(d.message?.content) ? d.message.content : null;
        let text = '';
        if (parts) {
          for (let i = 0; i < parts.length; i++) {
            if (i > 0) text += ' ';
            text += parts[i]?.text ?? '';
          }
        }
        const started = STARTED_SUBAGENT_RE.exec(text);
        const child = started ? turn.children.get(started[1]) : null;
        if (child) { child.cp.task = String(call.prompt ?? call.description ?? '').replace(WHITESPACE_RUN_RE, ' ').trim().slice(0, 140); emitRow(child, true); }
        break;
      }
      case 'user/message': {
        const id = d.source?.rpcId;
        const followUp = turn.pendingSteers.get(id);
        if (followUp) {
          turn.pendingSteers.delete(id);
          fix.texts.add(followUp.message.text);
          fix.since = Date.now();
          if (turn.plan?.evidence) {
            const evidence = turn.plan.evidence;
            const changedCheck = evidence.correct(followUp.message.text);
            const plan = plans.get(chatId);
            const at = plan && currentStep(plan);
            if (plan?.id === turn.plan.id && at >= 0) plans.update(chatId, p => {
              const step = p.steps?.[at];
              if (!step) return;
              step.correction = followUp.message.text.slice(0, 600);
              if (changedCheck) step.verificationDirection = step.correction;
              step.verification = evidence.requirement;
            });
          }
          showFollowUp(followUp);
          if (!turn.parentOpen) armSettle();
        }
        if (d.source?.kind === 'goal' && Number.isInteger(d.source.round)) { turn.goalRound = d.source.round; void announceGoal(); }
      }
      // falls through
      case 'agent/inbox/spliced': {
        if (e.type === 'agent/inbox/spliced') fix.since = Date.now();
        if (turn.children.size === 0) break;
        let hasUnnoticed = false;
        for (const child of turn.children.values()) { if (!child.noticed) { hasUnnoticed = true; break; } }
        if (!hasUnnoticed) break;
        let hit = '';
        try { hit = JSON.stringify(d) ?? ''; } catch { hit = ''; }
        if (!hit.includes(BG_SUBAGENT_MARKER)) break;
        for (const child of turn.children.values()) if (!child.noticed && hit.includes(child.id)) child.noticed = true;
        break;
      }
      default:
        break;
    }
  }

  // -- plans and goal steps ----------------------------------------------------------------------------------

  const planFrame = (event, plan, extra = {}) => ({ type: 'plan', event, plan: planView(plan), ...extra });
  const publishPlan = (event, plan) => { onPlan(chatId, event, planView(plan)); return planFrame(event, plan); };
  const stepFrame = (plan, index) => {
    const st = plan.steps[index];
    return { type: 'plan-step', planId: plan.id, stepId: st.id, index: index + 1, total: plan.steps.length, state: st.state, text: st.text, summary: st.summary ?? null, line: stepLine(index, plan.steps.length, st.text, st.state === 'running' ? 'started' : st.state) };
  };
  const currentStep = plan => (Array.isArray(plan?.steps) ? plan.steps.findIndex(x => x && x.state !== 'done' && x.state !== 'skipped') : -1);

  function settlePlan(failure) {
    if (planTask) {
      if (failure || (turn.stopping && !turn.guard)) return [];
      const parsed = parsePlan(written.all, planTask, planBrief);
      if (!parsed) return [];
      const plan = plans.create(chatId, { title: parsed.title, steps: parsed.steps, request: planTask, ...(turn.guard ? { caution: GUARD_NOTES[turn.guard] } : {}) });
      return [publishPlan('proposed', plan)];
    }
    const run = turn.plan;
    if (!run) return [];
    const plan = plans.get(chatId);
    if (!plan || plan.id !== run.id) return [];
    if (plan.state !== 'running') return [];
    const out = [];
    const at = currentStep(plan);
    plans.update(chatId, p => {
      if (at < 0) { p.state = 'done'; return; }
      p.steps[at].state = 'pending';
      p.state = 'paused';
    });
    const updated = plans.get(chatId);
    if (!updated) return out;
    if (at >= 0 && updated.steps?.[at]) out.push(stepFrame(updated, at));
    out.push(publishPlan(updated.state === 'done' ? 'done' : 'paused', updated));
    return out;
  }

  async function startStep(plan, index) {
    if (getUpdatePaused() || !plan || !Array.isArray(plan.steps) || index < 0 || index >= plan.steps.length) return;
    plans.update(chatId, p => { p.state = 'running'; p.goalStarted = true; if (p.steps?.[index]) p.steps[index].state = 'running'; });
    const now = plans.get(chatId);
    if (!now || !now.steps?.[index]) return;
    if (planBrief) turn.plan.evidence = new StepEvidence(workspacePath, requirementOf(now.steps[index]));
    const objective = stepObjective(now, index, planBrief);
    await boundedRpc(runtime, 'goals/create', { agentId: sessionId, request: { objective } });
    if (turn.finished || turn.stopping) return;
    written.step = ''; written.stepAt = Date.now();
    emit(stepFrame(now, index));
    emit(publishPlan('step', now));
    const st = now.steps[index];
    reporter.set({ phase: 'goal', code: 'goal-step', text: stepLine(index, now.steps.length, st.text, 'started'), key: '{0}', values: [st.text], args: { step: index + 1, steps: now.steps.length } });
  }

  async function advancePlan() {
    if (getUpdatePaused()) return false;
    const run = turn.plan;
    const plan = plans.get(chatId);
    if (!run || !plan || plan.id !== run.id) return false;
    const at = currentStep(plan);
    if (at < 0) return false;
    const evidence = run.evidence;
    if (evidence?.requirement && !evidence.receipt) {
      const message = evidence.requirement.invalid
        ? 'This plan step still needs a valid read verification rule.'
        : typeof evidence.requirement.line === 'string'
          ? 'The plan step is paused until the required line is verified with Read.'
          : 'The plan step is paused until the corrected file is verified with Read.';
      emit({ type: 'delta', own: true, text: '\n\n' + message + '\n', key: message });
      for (const frame of settlePlan(null)) emit(frame);
      return false;
    }
    const cards = [];
    const minCalledAt = (written.stepAt ?? 0) - 50;
    for (const x of projector.tools.values()) {
      if (x.calledAt >= minCalledAt && x.card?.state === 'done') cards.push(x.card);
    }
    const summary = evidence?.receipt
      ? 'Verified ' + evidence.receipt.path + (evidence.receipt.line === undefined ? ' with Read.' : ' at line ' + evidence.receipt.line + '.')
      : stepSummary(cards, String(written.step ?? '').split(BLANK_LINE_SPLIT_RE).filter(Boolean).at(-1) ?? String(written.step ?? ''));
    plans.update(chatId, p => {
      const step = p.steps[at];
      step.state = 'done';
      step.summary = summary;
      if (evidence?.receipt) step.evidence = evidence.receipt;
    });
    const now = plans.get(chatId);
    emit(stepFrame(now, at));
    emit({ type: 'delta', own: true, text: `\n\n${stepLine(at, now.steps.length, now.steps[at].text, 'done')}\n` });
    const next = currentStep(now);
    emit(publishPlan(next < 0 ? 'done' : 'step', next < 0 ? (plans.update(chatId, p => { p.state = 'done'; }), plans.get(chatId)) : now));
    await deliverQueued(at + 1);
    if (turn.stopping || turn.finished) return true;
    if (next < 0) return false;
    if (run.once) { plans.update(chatId, p => { p.state = 'approved'; }); emit(publishPlan('step', plans.get(chatId))); return false; }
    await startStep(plans.get(chatId), next);
    void announceGoal();
    return true;
  }

  async function deliverQueued(afterStep) {
    const list = queues.get(chatId) ?? [];
    while (list.length && !getUpdatePaused() && !turn.stopping && !turn.finished) {
      const item = list.shift();
      if (!list.length) queues.delete(chatId);
      onQueue(chatId, queueView(chatId));
      emit({ type: 'queued-message', state: 'delivered', message: { id: item.id, text: item.text, at: item.at, deliverAt: item.deliverAt }, afterStep, queue: queueView(chatId) });
      fix.texts.add(item.text); fix.since = Date.now();
      try { await runtime.gw.rpc('session/prompt', { request: { requestId: `queued-${randomUUID()}`, sessionId, mode: 'queue', content: [{ type: 'text', text: item.text }] } }); }
      catch { emit({ type: 'queued-release', messages: [{ id: item.id, text: item.text }] }); continue; }
      const t0 = Date.now();
      while (!turn.parentOpen && Date.now() - t0 < 4000 && !turn.finished && !turn.stopping) await new Promise(r => after(50, r));
      while (turn.parentOpen && !turn.finished && !turn.stopping) await new Promise(r => after(100, r));
    }
  }

  function armSettle() {
    if (getUpdatePaused() && !turn.stopping) return;
    clearTimeout(turn.settleTimer);
    if (turn.finished) return;
    turn.settleTimer = after(turn.stopping ? 1200 : turn.children.size ? 600 : 0, async () => {
      try {
        if (turn.finished || turn.parentOpen || turn.advancing || (getUpdatePaused() && !turn.stopping)) return;
        if (turn.steerAdmissions.size || turn.pendingSteers.size) { armSettle(); return; }
        if (hasActiveChild()) return;
        if (!turn.stopping) {
          if (turn.children.size > 0) {
            const now = Date.now();
            for (const c of turn.children.values()) {
              if (!c.noticed && now - c.endedAt < 8000) { armSettle(); return; }
            }
          }
          const current = await goalGet();
          if (turn.finished || turn.parentOpen || hasActiveChild()) return;
          if (turn.pendingSteers.size) { armSettle(); return; }
          if (current && current.phase === 'active' && current.activation === 'armed') { turn.settleTimer = after(700, armSettle); return; }
          if (fix.waiting) { turn.settleTimer = after(300, armSettle); return; }
          if (!turn.goalRun && !turn.stopping && projector.ended?.kind === 'completed') {
            const others = [];
            for (const x of chats.values()) {
              const t = x.turn;
              if (t && t !== turn && !t.finished && t.fix) others.push({ texts: t.fix.texts, since: t.fix.since });
            }
            const got = toolMarkers.take({ texts: fix.texts, since: fix.since }, others);
            if (got?.ambiguous) log(`agent · ${chatId}: a tool-call marker fits more than one running chat; acted on by none (${got.ambiguous.key})`);
            else if (got?.marker) {
              const m = got.marker;
              const what = [...(m.rejected ?? []).map(r => `rejected ${String(r?.name ?? '?').slice(0, 40)}`), ...(m.unread ? [`unread ${m.unread.reason ?? '?'}`] : [])].join(', ');
              if (fix.count >= MAX_TOOL_FIXES || getRecoveryPrompts() >= MAX_RECOVERY_PROMPTS) {
                fix.ended = fix.count >= MAX_TOOL_FIXES && !projector.tools.size ? 'tool-calls' : 'recovery-limit';
                log(`agent · ${chatId}: tool call could not run (${what}); recovery limit reached, ending the turn`);
                finishTurn(null);
                return;
              } else {
                fix.count += 1; incRecoveryPrompts();
                const text = correctionText(m);
                log(`agent · ${chatId}: tool call could not run (${what}); correction ${fix.count} of ${MAX_TOOL_FIXES}`);
                reporter.set({ phase: 'waiting', code: 'fixing-tool-call', text: FIXING_STATUS, key: FIXING_STATUS, values: [], urgent: true });
                fix.texts.add(text); fix.since = Date.now(); fix.waiting = true;
                try { await runtime.gw.rpc('session/prompt', { request: { requestId: `toolfix-${randomUUID()}`, sessionId, mode: 'queue', content: [{ type: 'text', text }] } }); }
                catch { fix.waiting = false; finishTurn(null); return; }
                turn.settleTimer = after(500, armSettle);
                return;
              }
            }
          }
          if (turn.cutWaiting) { turn.settleTimer = after(300, armSettle); return; }
          if (projector.ended?.kind === 'max-tokens' && !turn.goalRun && !turn.stopping && getRecoveryPrompts() < MAX_RECOVERY_PROMPTS) {
            const cut = projector.cut();
            if (!cut.calls.length && !getFinalAnswer()) { finishTurn(null); return; }
            incRecoveryPrompts();
            const note = cutNotice({ ...cut, retrying: true });
            emit({ type: 'delta', own: true, text: `\n\n${note.text}\n\n`, key: note.key, values: note.values, noteReason: 'cut' });
            for (const f of projector.clearCut()) emit(f);
            turn.cutWaiting = true;
            const nudge = cutNudge(cut);
            fix.texts.add(nudge); fix.since = Date.now();
            try { await runtime.gw.rpc('session/prompt', { request: { requestId: `cut-${randomUUID()}`, sessionId, mode: 'queue', content: [{ type: 'text', text: nudge }] } }); }
            catch { turn.cutWaiting = false; finishTurn(null); return; }
            turn.settleTimer = after(500, armSettle);
            return;
          }
          if (turn.research && !turn.stopping) {
            const r = turn.research;
            if (r.waitingStart) { turn.settleTimer = after(300, armSettle); return; }
            let opened = 0;
            for (const x of projector.tools.values()) if (x.card?.name === 'web_fetch' && x.card.state === 'done' && !/This page shows almost no text without JavaScript/.test(String(x.card.result ?? ''))) opened++;
            const prompt = r.phase === 'write' ? null : (opened < 2 && !r.nudged) ? RESEARCH_NUDGE : researchWritePrompt(researchTopic);
            if (prompt) {
              if (prompt !== RESEARCH_NUDGE) { r.phase = 'write'; setHideDeltas(false); written.all = ''; reporter.set({ phase: 'waiting', code: 'research-writing', text: 'Writing the answer…', key: 'Writing the answer…', values: [], args: {} }); } else r.nudged = true;
              r.waitingStart = true;
              fix.texts.add(prompt); fix.since = Date.now();
              try { await runtime.gw.rpc('session/prompt', { request: { requestId: `research-${randomUUID()}`, sessionId, mode: 'queue', content: [{ type: 'text', text: prompt }] } }); }
              catch { r.waitingStart = false; setHideDeltas(false); finishTurn(null); return; }
              turn.settleTimer = after(500, armSettle);
              return;
            }
          }
          if (turn.plan && current && current.phase === 'complete' && !turn.advancing) {
            turn.advancing = true;
            let more = false;
            try { more = await advancePlan(); } catch (e) { emit({ type: 'delta', own: true, text: `\n\nThe plan stopped: ${plainGoalError(e)}\n` }); }
            finally { turn.advancing = false; }
            if (more && !turn.finished && !turn.stopping) { turn.settleTimer = after(700, armSettle); return; }
          }
          if (turn.goalRun && current && (!turn.plan?.evidence?.requirement || turn.plan.evidence.receipt || current.phase !== 'complete')) {
            const line = goalEnding(current); if (line) emit({ type: 'delta', text: line });
          }
          if (turn.goalRun) await announceGoal(true);
        }
        await finishTurn(null);
      } catch (err) {
        log(`agent · settle error: ${err?.message ?? err}`);
        await Promise.resolve(finishTurn(err?.message ?? 'Internal turn error')).catch(e => log(`agent · finishTurn error: ${e?.message ?? e}`));
      }
    });
  }

  const goalGet = () => boundedRpc(runtime, 'goals/get', { agentId: sessionId }).catch(() => undefined);

  async function announceGoal(final = false) {
    const view = await goalGet();
    if (turn.finished && !final) return;
    const goal = goalObject(view, chatId);
    emit({ type: 'goal', goal });
    onGoal(chatId, goal);
    if (!final && goal && goal.phase === 'active' && turn.goalRound) reporter.set({ phase: 'goal', code: 'goal-step', text: 'Working on the goal…', args: { round: turn.goalRound, max: goal.maxRounds } });
  }

  turn.announceGoal = announceGoal;
  turn.announceQueue = frame => emit(frame);
  turn.announceQuestion = frame => emit(frame);
  turn.steer = async text => {
    const id = `steer-${randomUUID()}`;
    const entry = { message: { id, text, at: new Date().toISOString() }, shown: false };
    turn.pendingSteers.set(id, entry);
    const admission = boundedRpc(runtime, 'session/prompt', {
      request: { requestId: id, sessionId, mode: 'steer', content: [{ type: 'text', text }] },
    });
    turn.steerAdmissions.add(admission);
    try {
      await admission;
      showFollowUp(entry);
    } catch (error) {
      if (!turn.pendingSteers.delete(id)) return { ok: true, message: entry.message };
      throw error;
    } finally {
      turn.steerAdmissions.delete(admission);
      if (!turn.parentOpen) armSettle();
    }
    return { ok: true, message: entry.message };
  };

  return {
    handle, rowFrame, emitRow, finishChild, loseChild, openChild,
    settlePlan, startStep, publishPlan, currentStep, goalGet, announceGoal,
  };
}
