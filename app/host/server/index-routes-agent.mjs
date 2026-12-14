/**
 * Agent API routes (`/api/agent/*`, `/api/chat/attach`, `/api/chat/stop`)
 * and OpenAI/Anthropic-compatible `/v1/*` inference routes for the Strata host.
 */
import { helperLimitMin } from './agent/children.mjs';
import { contextOptimizerSettings, probeContextOptimizer, savedContextOptimizer } from './agent/context-optimizer.mjs';
import { setCompactionChoice, compactionNumber } from './agent/profile.mjs';
import { buildTitleMessages, cleanGeneratedTitle } from './chat-title.mjs';
import { keepStreamAlive } from './stream-beat.mjs';
import { nativeGateway } from './native-gateway.mjs';
import { nativeModelEntries } from './native-models.mjs';
import { validChatId } from './chat-store.mjs';
import { createLlmProxy, samplingFromExpert } from './agent/llm-shape.mjs';
import { busyHelper, recordFor, validHelperId } from './chat-helper-records.mjs';
import { systemLocale as defaultSystemLocale } from './region.mjs';
import { createShellNotifier, DEFAULT_PORT, parsePortNotice, readShellPrefs, writeShellPrefs as defaultWriteShellPrefs } from './shell-prefs.mjs';
import { InvalidJsonError, error, json, uid } from './util.mjs';
import { readJsonObject, safeResEnd, safeSseWrite } from './index-static.mjs';

export function createAgentAndOpenAiRoutes(ctx) {
  const {
    WORKSPACE,
    store,
    hub,
    native,
    agent,
    agentTools,
    modelProviders,
    models,
    serving,
    runtimeState,
    compactionView,
    optimizerSettings,
    helperRecords,
    chatFolders,
    savedChat,
    chatHelperRow,
    runTurn,
    clientName,
    trialByChat,
    stopTrial,
    state,
    appUi = null,
    runtimeModels = null,
  } = ctx;

  const llmProxy = ctx.llmProxy ?? createLlmProxy({
    targetOf: key => agent.llmTarget(key),
    samplingNow: () => samplingFromExpert(store.get().expert),
    onMarker: marker => agent.noteToolMarker(marker),
  });
  const shellNotifier = ctx.shellNotifier !== undefined ? ctx.shellNotifier : createShellNotifier();
  const systemLocale = ctx.systemLocale ?? defaultSystemLocale;
  const writeShellPrefs = ctx.writeShellPrefs ?? defaultWriteShellPrefs;
  const shellState = ctx.shellState ?? (() => {
    const saved = readShellPrefs();
    const desktop = !!shellNotifier;
    const rawPort = Number(process.env.STRATA_PORT);
    return {
      desktop,
      tray: desktop && process.platform !== 'linux',
      port: Number.isInteger(rawPort) && rawPort > 0 && rawPort <= 65535 ? rawPort : DEFAULT_PORT,
      defaultPort: DEFAULT_PORT,
      pinnedPort: saved.port || null,
      minimizeToTray: saved.tray,
      autoStart: saved.autoStart === true,
      portNotice: parsePortNotice(process.env.STRATA_PORT_NOTICE),
    };
  });

  async function handleAgentApi(req, res, path, method, url) {
  // --- agent --------------------------------------------------------------
  if (path === '/api/agent/status' && method === 'GET') return json(res, 200, agent.status());
  // A chat the person deleted in the app: drop its Harness session and the host's entry for it, so the two registries
  // do not grow with every chat of every day (the app's memory climbed until the WebView2 renderer OOMed).
  if (path === '/api/agent/chat/forget' && method === 'POST') {
    const body = await readJsonObject(req);
    if (typeof body.chatId !== 'string' || !body.chatId) return error(res, 400, 'chatId is required');
    agent.forget(body.chatId);
    return json(res, 200, { ok: true });
  }
  // When the assistant summarises an old part of a chat (Settings -> Chat). null puts a name back to automatic;
  // the running assistant picks the new number up on its next message (it is part of the profile's signature).
  if (path === '/api/agent/context-optimizer' || path === '/api/agent/context-optimizer/test') {
    if (!['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(req.socket?.remoteAddress)) {
      return error(res, 403, 'Open the local Strata app to manage Context Optimizer.');
    }
    if (path === '/api/agent/context-optimizer' && method === 'GET') return json(res, 200, optimizerSettings());
    if (method !== 'POST') return error(res, 405, 'Method not allowed.');
    const body = await readJsonObject(req, 4096);
    let config;
    try { config = contextOptimizerSettings(body); }
    catch (e) { return error(res, 400, e.message); }
    if (path.endsWith('/test')) {
      if (!config.baseUrl || !config.model) return error(res, 400, 'Enter a local server address and model ID to test.');
      const start = performance.now();
      const signal = new AbortController();
      const onClose = () => signal.abort();
      res.once('close', onClose);
      let ok;
      try { ok = await probeContextOptimizer(config, signal.signal); }
      finally { res.off('close', onClose); }
      if (res.destroyed) return;
      return json(res, 200, { ok, durationMs: Math.round(performance.now() - start) });
    }
    store.update({ agentChat: { ...(store.get().agentChat ?? {}), contextOptimizer: config } });
    return json(res, 200, config);
  }
  if (path === '/api/agent/compaction' && method === 'GET') return json(res, 200, compactionView());
  if (path === '/api/agent/helper-limit' && method === 'GET') return json(res, 200, { helperLimitMin: helperLimitMin(store.get().agentChat?.helperLimitMin) });
  if (path === '/api/agent/helper-limit' && method === 'POST') {
    const body = await readJsonObject(req);
    const value = body?.helperLimitMin ?? null;
    if (value !== null && helperLimitMin(value) === null) return error(res, 400, 'helperLimitMin is 30, 60 or 120 (minutes), or null for Off.');
    store.update({ agentChat: { ...(store.get().agentChat ?? {}), helperLimitMin: helperLimitMin(value) } });
    return json(res, 200, { helperLimitMin: helperLimitMin(value) });
  }
  if (path === '/api/agent/compaction' && method === 'POST') {
    const body = await readJsonObject(req);
    const saved = store.get().agentChat ?? {};
    const next = { ...saved };
    for (const [name, min, max] of [['thresholdRatio', 0.1, 0.99], ['headroomFraction', 0, 0.5]]) {
      if (!Object.hasOwn(body, name)) continue;
      if (body[name] === null) { next[name] = null; continue; }
      const value = compactionNumber(body[name], min, max);
      if (value === null) return error(res, 400, `${name} is a fraction between ${min} and ${max}, or null for automatic.`);
      next[name] = value;
    }
    store.update({ agentChat: next });
    setCompactionChoice(next);
    return json(res, 200, compactionView());
  }
  // The assistant's model requests, with the person's Response settings added (llm-shape.mjs). This computer only.
  const llmRoute = /^\/api\/internal\/agent-llm\/([A-Za-z0-9_.~-]+)(\/.*)$/.exec(path);
  if (llmRoute) { llmProxy(req, res, llmRoute[1], llmRoute[2] + (url.search ?? '')); return undefined; }
  // The goal bar (notes-split-agent3.md): the state, and the instant actions. Resume runs rounds, so it is a chat stream with {goalAction:'resume'}.
  if (path === '/api/goal' && method === 'GET') {
    try { return json(res, 200, { goal: await agent.goalState(url.searchParams.get('chatId') ?? '') }); } catch (e) { return error(res, 400, e.message); }
  }
  const goalAct = /^\/api\/goal\/(pause|edit|clear)$/.exec(path);
  if (goalAct && method === 'POST') {
    const body = await readJsonObject(req);
    try { return json(res, 200, await agent.goalControl({ chatId: String(body.chatId ?? body.sessionId ?? ''), action: goalAct[1], text: body.text })); } catch (e) { return error(res, 400, e.message); }
  }
  // Plans (notes-split-agent6.md): the plan of a chat, and the instant actions. "Start as goal" streams, so it is /api/plan/start-goal below.
  if (path === '/api/plan' && method === 'GET') return json(res, 200, { plan: agent.planState(url.searchParams.get('sessionId') ?? url.searchParams.get('chatId') ?? '') });
  const planAct = /^\/api\/plan\/(approve|edit|reject)$/.exec(path);
  if (planAct && method === 'POST') {
    const body = await readJsonObject(req);
    try { return json(res, 200, agent.planControl({ chatId: String(body.sessionId ?? body.chatId ?? ''), planId: typeof body.planId === 'string' ? body.planId : null, action: planAct[1], steps: body.steps, title: body.title })); }
    catch (e) { return error(res, e.code === 'plan-gone' || e.code === 'plan-used' ? 409 : 400, e.message); }
  }
  if (path === '/api/chat/pause-for-update' && method === 'POST') {
    try { return json(res, 200, await agent.prepareForUpdate()); }
    catch (e) { return error(res, 409, e.message); }
  }
  // Lift a pause nobody followed with an update (#7099). While "Update Strata" runs, the job itself resumes or keeps the pause when it ends.
  if (path === '/api/chat/resume-after-update' && method === 'POST') {
    if (native.state()?.jobs?.some?.(j => j.kind === 'update-strata' && j.state === 'running')) return error(res, 409, 'A Strata update is running. Agent work resumes when it ends, unless the app restarts.');
    try { return json(res, 200, await agent.resumeAfterUpdate()); }
    catch (e) { return error(res, 500, e.message); }
  }
  // A follow-up for the live parent on the same Harness session.
  if (path === '/api/chat/steer' && method === 'POST') {
    const { sessionId, message } = await readJsonObject(req);
    if (!validChatId(sessionId)) return error(res, 400, 'That is not a chat id.');
    try { return json(res, 200, await agent.steerMessage({ chatId: sessionId, text: message })); }
    catch (e) { return error(res, e.code === 'steer-idle' ? 409 : e.code === 'steer-empty' ? 400 : 502, e.message); }
  }
  // Messages typed while a goal runs: queued (shown as queued), taken back, or listed.
  if (path === '/api/chat/queue' && method === 'GET') return json(res, 200, agent.takeQueue(url.searchParams.get('sessionId') ?? '', { release: url.searchParams.get('release') === '1' }));
  if (path === '/api/chat/queue' && method === 'POST') {
    const body = await readJsonObject(req);
    try { return json(res, 200, agent.queueMessage({ chatId: String(body.sessionId ?? ''), text: body.message })); }
    catch (e) { return error(res, e.code === 'queue-idle' ? 409 : 400, e.message); }
  }
  // The person's answer to a question the agent asked, or a skip (#4244).
  if (path === '/api/chat/answer' && method === 'POST') {
    const body = await readJsonObject(req);
    try { return json(res, 200, await agent.answerQuestion({ chatId: String(body.sessionId ?? ''), callId: String(body.callId ?? ''), answers: body.answers, skip: body.skip === true })); }
    catch (e) { return error(res, e.code === 'question-gone' ? 409 : 400, e.message); }
  }
  if (path === '/api/chat/helpers' && method === 'GET') {
    const sessionId = url.searchParams.get('sessionId');
    if (!validChatId(sessionId)) return error(res, 400, 'That is not a chat id.');
    return json(res, 200, helperRecords.read(sessionId));
  }
  if (path === '/api/chat/helpers' && method === 'POST') {
    const { sessionId, action, helperIds } = await readJsonObject(req);
    if (!validChatId(sessionId) || !['archive', 'restore'].includes(action) ||
        !Array.isArray(helperIds) || !helperIds.length || !helperIds.every(validHelperId)) {
      return error(res, 400, 'Choose the helpers you want to update.');
    }
    const saved = await savedChat(sessionId);
    const records = helperRecords.read(sessionId);
    const ids = [...new Set(helperIds)].filter(id => {
      if (action === 'restore') return recordFor(records, id)?.archived;
      const row = chatHelperRow(sessionId, id, saved);
      return row && !busyHelper(row);
    });
    if (!ids.length && action === 'restore') return json(res, 200, records);
    if (!ids.length) return error(res, 409, 'No helpers could be updated. A helper that is still running must finish or be stopped first.');
    return json(res, 200, helperRecords.archive(sessionId, ids, action === 'archive'));
  }
  // A message for one helper (#4749). A receipt means the Harness accepted it for delivery.
  if (path === '/api/chat/helper' && method === 'POST') {
    const { sessionId, helperId, message, delivery } = await readJsonObject(req);
    if (!validChatId(sessionId) || !validHelperId(helperId)) return error(res, 400, 'That helper is not known.');
    if (recordFor(helperRecords.read(sessionId), helperId)?.archived &&
        !(agent.isRunning(sessionId) && busyHelper(agent.helperState(sessionId, helperId)))) {
      return error(res, 409, 'Restore this helper before sending it a message.');
    }
    const text = typeof message === 'string' ? message.trim().slice(0, 8000) : '';
    let receipt;
    try { receipt = await agent.messageHelper({ chatId: sessionId, helperId, text, delivery }); }
    catch (e) { return error(res, e.code === 'helper-idle' || e.code === 'helper-refused' ? 409 : 400, e.message); }
    try {
      return json(res, 200, { ...receipt, message: helperRecords.message(sessionId, helperId, receipt, text) });
    } catch (err) {
      // The helper already has the message. Returning a delivery error would invite a duplicate.
      console.warn('[strata] Could not save helper message history:', err.code);
      return json(res, 200, { ...receipt, historySaved: false });
    }
  }
  if (path === '/api/chat/helper/stop' && method === 'POST') {
    const body = await readJsonObject(req);
    try { return json(res, 200, await agent.stopHelper({ chatId: String(body.sessionId ?? ''), helperId: body.helperId })); }
    catch (e) { return error(res, e.code === 'helper-gone' ? 409 : 400, e.message); }
  }
  if (path === '/api/chat/helper/window' && method === 'POST') {
    const { sessionId, helperId, name } = await readJsonObject(req);
    if (!validChatId(sessionId) || !validHelperId(helperId)) return error(res, 400, 'That helper is not known.');
    if (!appUi?.openHelper) return error(res, 502, 'Desktop helper window is unavailable.');
    try { return json(res, 200, await appUi.openHelper(sessionId, helperId, String(name ?? '').slice(0, 80))); }
    catch (e) { return error(res, 502, e.message); }
  }
  if (path === '/api/chat/helper/state' && method === 'GET') {
    const sessionId = url.searchParams.get('sessionId') ?? '';
    const helperId = url.searchParams.get('helperId') ?? '';
    if (!validChatId(sessionId) || !validHelperId(helperId)) return error(res, 400, 'That helper is not known.');
    const recent = agent.helperState(sessionId, helperId);
    const active = agent.isRunning(sessionId);
    if (recent && active) return json(res, 200, { agent: recent, active });
    return json(res, 200, { agent: chatHelperRow(sessionId, helperId, await savedChat(sessionId)), active });
  }
  if (path === '/api/chat/queue/cancel' && method === 'POST') {
    const body = await readJsonObject(req);
    try { return json(res, 200, agent.cancelQueued({ chatId: String(body.sessionId ?? ''), id: String(body.id ?? '') })); }
    catch (e) { return error(res, e.code === 'queue-gone' ? 409 : 400, e.message); }
  }
  if (path === '/api/agent/tools' && method === 'GET') return json(res, 200, agentTools.view());
  if (path === '/api/agent/tools' && method === 'PUT') {
    try { return json(res, 200, agentTools.update(await readJsonObject(req))); } catch (e) { return error(res, 400, e.message); }
  }
  if (path === '/api/agent/tools/custom' && method === 'POST') {
    try { return json(res, 200, agentTools.addCustom(await readJsonObject(req))); } catch (e) { return error(res, 400, e.message); }
  }
  const customToolRoute = /^\/api\/agent\/tools\/custom\/([A-Za-z0-9_-]+)$/.exec(path);
  if (customToolRoute && method === 'PATCH') {
    try { return json(res, 200, agentTools.editCustom(customToolRoute[1], await readJsonObject(req))); } catch (e) { return error(res, 400, e.message); }
  }
  if (customToolRoute && method === 'DELETE') {
    try { return json(res, 200, agentTools.removeCustom(customToolRoute[1])); } catch (e) { return error(res, 400, e.message); }
  }
  if (path === '/api/agent/pending' && method === 'GET') {
    const params = url?.searchParams ?? new URL(req.url || '/', 'http://x').searchParams;
    // No chat named: every chat with an approval waiting (the task board lists them without opening each chat).
    if (!params.has('chatId')) return json(res, 200, { chats: agent.pendingAll() });
    return json(res, 200, { pending: agent.pendingFor(params.get('chatId') ?? '') });
  }
  /* Approve / Deny a tool the agent asked about. The answer reaches the Harness approval for exactly
     that chat and call; a stale or foreign id is refused. */
  if (path === '/api/chat/approval' && method === 'POST') {
    const b = await readJsonObject(req);
    if (typeof b.sessionId !== 'string' || typeof b.toolId !== 'string' || !['approve', 'deny'].includes(b.decision)) return error(res, 400, 'sessionId, toolId and decision (approve or deny) are required');
    try { return json(res, 200, await agent.approve({ chatId: b.sessionId, callId: b.toolId, decision: b.decision })); }
    catch (e) { return error(res, e.code === 'approval-gone' ? 409 : 400, e.message); }
  }
  /* The desktop shell's own choices (#3402, #3477): the port it asks for, the tray, and a desktop notification through the shell. */
  if (path === '/api/locale' && method === 'GET') return json(res, 200, systemLocale());
  if (path === '/api/shell' && method === 'GET') return json(res, 200, shellState());
  if (path === '/api/shell/prefs' && method === 'POST') {
    const b = await readJsonObject(req);
    try { writeShellPrefs(b); } catch (e) { return error(res, 400, e.message); }
    if ('autoStart' in (b ?? {}) && shellNotifier) void shellNotifier.setAutoStart(b.autoStart === true).catch(() => {});
    return json(res, 200, shellState());
  }
  if (path === '/api/shell/notify' && method === 'POST') {
    const b = await readJsonObject(req);
    if (!shellNotifier || typeof b.title !== 'string') return json(res, 200, { shown: false });
    try { return json(res, 200, await shellNotifier.notify({ title: b.title, body: String(b.body ?? '') })); } catch { return json(res, 200, { shown: false }); }
  }
  if (path === '/api/shell/title' && method === 'POST') {
    const b = await readJsonObject(req);
    if (!shellNotifier || typeof b.title !== 'string') return json(res, 200, { updated: false });
    try { return json(res, 200, await shellNotifier.setTitle(b.title)); } catch { return json(res, 200, { updated: false }); }
  }
  /* The person changed the chat's mode while a turn runs: it applies to the next tool call, goal and helpers included. */
  if (path === '/api/chat/mode' && method === 'POST') {
    const b = await readJsonObject(req);
    if (typeof b.sessionId !== 'string' || !['manual', 'plan', 'bypass'].includes(b.mode)) return error(res, 400, 'sessionId and mode (manual, plan or bypass) are required');
    try { return json(res, 200, await agent.setMode(b.sessionId, b.mode)); } catch (e) { return error(res, e.code === 'mode-unavailable' ? 409 : 502, e.message); }
  }
  if (path === '/api/chat/title' && method === 'POST') {
    const b = await readJsonObject(req);
    const prompt = String(b?.prompt ?? '').trim();
    if (!prompt) return error(res, 400, 'prompt is required');
    const answer = String(b?.answer ?? '').trim();
    const messages = buildTitleMessages(prompt, answer);
    let instance = null;
    if (native.hasLive() || b?.nativeModelId) {
      try { instance = native.resolveInstance(b?.nativeModelId ?? native.state().defaultId); } catch { instance = null; }
    }
    if (instance) {
      try {
        const r = await fetch(`http://127.0.0.1:${instance.port}/v1/chat/completions`, {
          method: 'POST',
          headers: { 'content-type': 'application/json', authorization: `Bearer ${instance.key}` },
          signal: AbortSignal.timeout(10000),
          body: JSON.stringify({ model: instance.apiModelId, messages, temperature: 0.2, reasoning_effort: 'none', max_tokens: 24, stream: false }),
        });
        if (!r.ok) return json(res, 200, { title: null });
        const payload = await r.json().catch(() => null);
        const content = payload?.choices?.[0]?.message?.content ?? '';
        return json(res, 200, { title: cleanGeneratedTitle(content) });
      } catch {
        return json(res, 200, { title: null });
      }
    }
    if (b?.remoteModel?.connectionId && b?.remoteModel?.modelId) {
      try {
        let collected = '';
        await modelProviders.stream({
          selection: b.remoteModel,
          message: messages[1].content,
          history: [],
          thinking: 'off',
          systemPrompt: messages[0].content,
          signal: AbortSignal.timeout(10000),
          onFrame: frame => { if (frame.type === 'delta' && typeof frame.text === 'string') collected += frame.text; },
        });
        return json(res, 200, { title: cleanGeneratedTitle(collected) });
      } catch {
        return json(res, 200, { title: null });
      }
    }
    return json(res, 200, { title: null });
  }
  /* A page that has just loaded asks which chats have a turn running (a reload does not stop a turn), and takes one over again: the catch-up
     of what was said while no page was there, then the live frames, as on /api/chat/stream. A turn that ended while the page was away
     (the page names it by requestId) is sent once, whole. 404 when there is nothing to take over. */
  if (path === '/api/chat/active' && method === 'GET') return json(res, 200, { turns: agent.runningTurns(), woken: agent.wokenTurns() });
  if (path === '/api/chat/attach' && method === 'POST') {
    const b = await readJsonObject(req);
    if (typeof b.sessionId !== 'string' || !b.sessionId) return error(res, 400, 'sessionId is required');
    const controller = new AbortController();
    const onClose = () => { if (!res.writableEnded) controller.abort(); };
    res.on('close', onClose);
    let started = false;
    const write = frame => {
      if (res.writableEnded || res.destroyed) return;
      if (!started) { started = true; res.writeHead(200, { 'content-type': 'application/x-ndjson; charset=utf-8', 'cache-control': 'no-cache, no-transform', connection: 'keep-alive' }); keepStreamAlive(res); }
      safeSseWrite(res, `${JSON.stringify(frame)}\n`);
    };
    const attached = agent.attach({ chatId: b.sessionId, requestId: typeof b.requestId === 'string' ? b.requestId : null, onFrame: write, signal: controller.signal });
    if (!attached) { res.off('close', onClose); return error(res, 404, 'There is no turn to take over.', { code: 'no-turn' }); }
    let onAbort = null;
    try {
      await Promise.race([
        attached.ended,
        controller.signal.aborted
          ? Promise.resolve()
          : new Promise(r => { onAbort = r; controller.signal.addEventListener('abort', r, { once: true }); }),
      ]);
    } finally {
      if (onAbort) controller.signal.removeEventListener('abort', onAbort);
      res.off('close', onClose);
    }
    safeResEnd(res);
    return undefined;
  }
  /* Stop one chat's turn. Resolves once the turn has really ended, not when the cancel was admitted. */
  if (path === '/api/chat/stop' && method === 'POST') {
    const b = await readJsonObject(req);
    if (typeof b.sessionId !== 'string') return error(res, 400, 'sessionId is required');
    // A Time-skip trial of this chat is stopped by the same Stop button (and cleans up its copies).
    const trialId = trialByChat.get(b.sessionId);
    if (trialId) return json(res, 200, { stopped: await stopTrial(trialId), ended: 'time-skip' });
    try { return json(res, 200, await agent.stop(b.sessionId)); } catch (e) { return error(res, 502, e.message); }
  }


    return false;
  }

/* -------------------------------------------------- OpenAI-compatible API --- */

/** The /v1 refusal of a page of another site while no API key is set (wording approved by the coordinator 11-16). */
const V1_FOREIGN_PAGE = 'Other websites can\'t use this API while no API key is set. Set an API key in Serving to allow it.';
/** `via`: the listener the request came in on: 'app' (this app's own port), 'share' (LAN sharing) or 'tunnel' (#5661: MCP tools only on 'app'). */
async function openai(req, res, path, method, via) {
  if (!serving.authorized(req)) return error(res, 401, 'Invalid API key');
  // Without an API key, a web page of another site may not use the model (serving.mjs v1OriginRefused; strata serve has the same rule).
  if (serving.v1OriginRefused(req, via)) return error(res, 403, V1_FOREIGN_PAGE);
  try {
    return await routeInference(req, res, path, method, via);
  } catch (err) {
    if (!(err instanceof InvalidJsonError)) throw err;
    if (res.headersSent) { safeResEnd(res); return undefined; }
    const message = 'Invalid JSON in request body';
    const detail = { type: 'invalid_request_error', message };
    if (path === '/v1/messages') return json(res, 400, { type: 'error', error: detail });
    return json(res, 400, { error: { ...detail, param: null, code: 'invalid_json' } });
  }
}

async function routeInference(req, res, path, method, via) {
  // Formatting a native snapshot also formats its jobs, hardware and
  // catalog. One snapshot is enough to select and answer the route.
  const snapshot = native.state();
  if (snapshot.instances.length) {
    if (path === '/v1/models' && method === 'GET') return json(res, 200, { object: 'list', data: nativeModelEntries(snapshot.instances) });
    if (method === 'POST' && ['/v1/chat/completions', '/v1/messages', '/v1/responses'].includes(path)) {
      if (store.get().serving?.pauseServing) return error(res, 503, 'New API requests are paused.');
      if (path === '/v1/responses' && !snapshot.capabilities.responses) return error(res, 501, 'Update the native Strata installation to use the Responses API.');
      return nativeGateway({
        req, res, path, body: await readJsonObject(req, 12 * 1024 * 1024), control: native, serving,
        mcpAllowed: model => serving.mcpToolsAllowed(req, via, model),
      });
    }
  }
  if(path==='/v1/responses'&&method==='POST')return error(res,503,'Load a native Strata model to use the Responses API.');

  if (path === '/v1/models' && method === 'GET') {
    const runtime=runtimeState();
    return json(res,200,{object:'list',data:(Array.isArray(runtime?.instances)?runtime.instances:[]).map(i=>{const ms=Date.parse(i.loadedAt);return {id:i.apiModelId,object:'model',created:Number.isFinite(ms)?Math.floor(ms/1000):Math.floor(Date.now()/1000),owned_by:'strata',meta:{label:i.family,context:i.memory?.context,instanceId:i.id,gpuIds:i.gpuIds,mode:runtime.mode}};})});
  }

  if ((path === '/v1/chat/completions' || path === '/v1/messages') && method === 'POST') {
    if (store.get().serving?.pauseServing) return error(res, 503, 'New API requests are paused. Resume them in Serving.');
    const body = await readJsonObject(req);
    const client = clientName(req);
    const anthropic = path === '/v1/messages';
    // An API client can say which workspace it is acting for; without it, a
    // skill narrowed to one project does not fire.
    const workspaceId = typeof body.workspaceId === 'string' ? body.workspaceId : null;

    const rawMessages = Array.isArray(body.messages) ? body.messages.filter(m => m && typeof m === 'object') : [];
    const messages = anthropic
      ? [
          ...(body.system ? [{ role: 'system', content: body.system }] : []),
          ...rawMessages,
        ]
      : rawMessages;
    const last = [...messages].reverse().find((m) => m.role === 'user');
    const text =
      typeof last?.content === 'string'
        ? last.content
        : Array.isArray(last?.content)
          ? last.content.map((c) => (typeof c?.text === 'string' ? c.text : '')).join(' ')
          : '';

    if (!text) return error(res, 400, 'No user message found');

    const rt = runtimeState();
    let loaded;
    try {
      if (runtimeModels?.resolve) {
        loaded = runtimeModels.resolve(body.model);
      } else {
        const list = Array.isArray(rt?.instances) ? rt.instances : [];
        if (!list.length) throw new Error('No model is loaded.');
        loaded = !body.model ? list[0] : list.find(i => i.apiModelId === body.model || i.id === body.model || i.family === body.model);
        if (!loaded) throw new Error(`Model "${body.model}" is not loaded.`);
      }
    } catch (err) {
      return error(res, 409, err.message);
    }
    loaded = { ...loaded, id: loaded.apiModelId };

    const id = uid('chatcmpl');
    const created = Math.floor(Date.now() / 1000);
    const wantsStream = body.stream === true;
    const started = Date.now();
    const controller = new AbortController();
    const onClose = () => { if (!res.writableEnded) controller.abort(); };
    res.on('close', onClose);

    if (!wantsStream) {
      let out = '';
      let usage = { tokensIn: null, tokensOut: null };
      let result;
      try {
        result = await runTurn({
          message: text,
          runtimeModelId: loaded.apiModelId,
          history: messages.slice(0, -1),
          onFrame: (frame) => {
            if (frame?.type === 'delta' && typeof frame.text === 'string') out += frame.text;
            if (frame?.type === 'done') usage = { tokensIn: frame.tokensIn, tokensOut: frame.tokensOut };
          },
          client,
          req,
          workspaceId,
          signal: controller.signal,
        });
      } finally {
        res.off('close', onClose);
      }
      if (res.destroyed || res.writableEnded) return undefined;
      if (result?.error) return error(res, 500, result.error);
      return anthropic
        ? json(res, 200, {
            id,
            type: 'message',
            role: 'assistant',
            model: loaded.id,
            content: [{ type: 'text', text: out }],
            usage: { input_tokens: usage.tokensIn, output_tokens: usage.tokensOut },
          })
        : json(res, 200, {
            id,
            object: 'chat.completion',
            created,
            model: loaded.id,
            choices: [{ index: 0, message: { role: 'assistant', content: out }, finish_reason: 'stop' }],
            usage: { prompt_tokens: usage.tokensIn, completion_tokens: usage.tokensOut, total_tokens: Number.isFinite(usage.tokensIn) && Number.isFinite(usage.tokensOut) ? usage.tokensIn + usage.tokensOut : null },
          });
    }

    res.writeHead(200, {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-cache, no-transform',
      connection: 'keep-alive',
    });
    const write = (payload) => safeSseWrite(res, `data: ${JSON.stringify(payload)}\n\n`);

    try {
      if (!anthropic) {
        write({ id, object: 'chat.completion.chunk', created, model: loaded.id, choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }] });
      } else {
        safeSseWrite(res, `event: message_start\ndata: ${JSON.stringify({ type: 'message_start', message: { id, role: 'assistant', model: loaded.id } })}\n\n`);
      }

      await runTurn({
        message: text,
        runtimeModelId: loaded.apiModelId,
        history: messages.slice(0, -1),
        workspaceId,
        onFrame: (frame) => {
          if (res.writableEnded || res.destroyed || !frame) return;
          if (frame.type === 'delta') {
            if (anthropic) {
              safeSseWrite(res, `event: content_block_delta\ndata: ${JSON.stringify({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: frame.text } })}\n\n`);
            } else {
              write({ id, object: 'chat.completion.chunk', created, model: loaded.id, choices: [{ index: 0, delta: { content: frame.text }, finish_reason: null }] });
            }
          }
          if (frame.type === 'done' && !anthropic) {
            write({ id, object: 'chat.completion.chunk', created, model: loaded.id, choices: [{ index: 0, delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: frame.tokensIn, completion_tokens: frame.tokensOut } });
          }
          if (frame.type === 'error') {
            if (anthropic) safeSseWrite(res, `event: error\ndata: ${JSON.stringify({ type: 'error', error: { type: 'api_error', message: frame.message } })}\n\n`);
            else write({ error: { message: frame.message, type: 'server_error' } });
          }
        },
        signal: controller.signal,
        client,
        req,
      });

      if (!res.writableEnded && !res.destroyed) {
        if (anthropic) {
          safeSseWrite(res, `event: message_stop\ndata: ${JSON.stringify({ type: 'message_stop' })}\n\n`);
        } else {
          safeSseWrite(res, 'data: [DONE]\n\n');
        }
      }
    } finally {
      res.off('close', onClose);
      safeResEnd(res);
    }
    void started;
    return undefined;
  }

  return error(res, 404, `No route for ${method} ${path}`);
}


  return { handleAgentApi, openai };
}
