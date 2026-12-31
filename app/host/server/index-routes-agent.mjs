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
import { nativeModelEntries, lazyModelEntries, lazyTargets } from './native-models.mjs';
import { validChatId } from './chat-store.mjs';
import { createLlmProxy, samplingFromExpert } from './agent/llm-shape.mjs';
import { busyHelper, recordFor, validHelperId } from './chat-helper-records.mjs';
import { systemLocale as defaultSystemLocale } from './region.mjs';
import { createShellNotifier, DEFAULT_PORT, parsePortNotice, readShellPrefs, writeShellPrefs as defaultWriteShellPrefs } from './shell-prefs.mjs';
import { InvalidJsonError, error, json, uid } from './util.mjs';
import { readJsonObject, safeResEnd, safeSseWrite } from './index-static.mjs';

const LOOPBACK_REMOTE_ADDRESSES = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1']);
const COMPACTION_FIELDS = Object.freeze([
  Object.freeze(['thresholdRatio', 0.1, 0.99]),
  Object.freeze(['headroomFraction', 0, 0.5]),
]);
const HELPER_ACTIONS = new Set(['archive', 'restore']);
const APPROVAL_DECISIONS = new Set(['approve', 'deny']);
const CHAT_MODES = new Set(['manual', 'plan', 'bypass']);
const NATIVE_V1_POST_PATHS = new Set(['/v1/chat/completions', '/v1/messages', '/v1/responses']);

const INTERNAL_AGENT_LLM_RE = /^\/api\/internal\/agent-llm\/([A-Za-z0-9_.~-]+)(\/.*)$/;
const CUSTOM_TOOL_ROUTE_RE = /^\/api\/agent\/tools\/custom\/([A-Za-z0-9_-]+)$/;

const NDJSON_STREAM_HEADERS = Object.freeze({
  'content-type': 'application/x-ndjson; charset=utf-8',
  'cache-control': 'no-cache, no-transform',
  connection: 'keep-alive',
});
const SSE_STREAM_HEADERS = Object.freeze({
  'content-type': 'text/event-stream; charset=utf-8',
  'cache-control': 'no-cache, no-transform',
  connection: 'keep-alive',
});
const OPENAI_CHUNK_SUFFIX = '},"finish_reason":null}]}\n\n';
const OPENAI_DONE_CHUNK = 'data: [DONE]\n\n';
const ANTHROPIC_DELTA_PREFIX = 'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":';
const ANTHROPIC_DELTA_SUFFIX = '}}\n\n';
const ANTHROPIC_MESSAGE_STOP_CHUNK = 'event: message_stop\ndata: {"type":"message_stop"}\n\n';

/** The /v1 refusal of a page of another site while no API key is set (wording approved by the coordinator 11-16). */
const V1_FOREIGN_PAGE = 'Other websites can\'t use this API while no API key is set. Set an API key in Serving to allow it.';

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
      ...(appUi?.mode === 'window' && process.platform === 'linux' ? { startMinimized: saved.startMinimized === true } : {}),
      portNotice: parsePortNotice(process.env.STRATA_PORT_NOTICE),
    };
  });

  const handleGoalAction = (action) => async (req, res) => {
    const body = await readJsonObject(req);
    try { return json(res, 200, await agent.goalControl({ chatId: String(body.chatId ?? body.sessionId ?? ''), action, text: body.text })); }
    catch (e) { return error(res, 400, e.message); }
  };

  const handlePlanAction = (action) => async (req, res) => {
    const body = await readJsonObject(req);
    try { return json(res, 200, agent.planControl({ chatId: String(body.sessionId ?? body.chatId ?? ''), planId: typeof body.planId === 'string' ? body.planId : null, action, steps: body.steps, title: body.title })); }
    catch (e) { return error(res, e.code === 'plan-gone' || e.code === 'plan-used' ? 409 : 400, e.message); }
  };

  // O(1) exact route dispatch table built once at startup (preserves all routes, methods, status codes, and headers).
  const exactRoutes = new Map([
    ['GET /api/agent/status', (_req, res) => json(res, 200, agent.status())],
    // A chat the person deleted in the app: drop its Harness session and the host's entry for it, so the two registries
    // do not grow with every chat of every day (the app's memory climbed until the WebView2 renderer OOMed).
    ['POST /api/agent/chat/forget', async (req, res) => {
      const body = await readJsonObject(req);
      if (typeof body.chatId !== 'string' || !body.chatId) return error(res, 400, 'chatId is required');
      agent.forget(body.chatId);
      return json(res, 200, { ok: true });
    }],
    ['GET /api/agent/compaction', (_req, res) => json(res, 200, compactionView())],
    ['GET /api/agent/helper-limit', (_req, res) => json(res, 200, { helperLimitMin: helperLimitMin(store.get().agentChat?.helperLimitMin) })],
    ['POST /api/agent/helper-limit', async (req, res) => {
      const body = await readJsonObject(req);
      const value = body?.helperLimitMin ?? null;
      const normalized = helperLimitMin(value);
      if (value !== null && normalized === null) return error(res, 400, 'helperLimitMin is 30, 60 or 120 (minutes), or null for Off.');
      store.update({ agentChat: { ...(store.get().agentChat ?? {}), helperLimitMin: normalized } });
      return json(res, 200, { helperLimitMin: normalized });
    }],
    ['POST /api/agent/compaction', async (req, res) => {
      const body = await readJsonObject(req);
      const saved = store.get().agentChat ?? {};
      const next = { ...saved };
      for (const [name, min, max] of COMPACTION_FIELDS) {
        if (!Object.hasOwn(body, name)) continue;
        if (body[name] === null) { next[name] = null; continue; }
        const value = compactionNumber(body[name], min, max);
        if (value === null) return error(res, 400, `${name} is a fraction between ${min} and ${max}, or null for automatic.`);
        next[name] = value;
      }
      store.update({ agentChat: next });
      setCompactionChoice(next);
      return json(res, 200, compactionView());
    }],
    // The goal bar (notes-split-agent3.md): the state, and the instant actions. Resume runs rounds, so it is a chat stream with {goalAction:'resume'}.
    ['GET /api/goal', async (_req, res, url) => {
      try { return json(res, 200, { goal: await agent.goalState(url.searchParams.get('chatId') ?? '') }); }
      catch (e) { return error(res, 400, e.message); }
    }],
    ['POST /api/goal/pause', handleGoalAction('pause')],
    ['POST /api/goal/edit', handleGoalAction('edit')],
    ['POST /api/goal/clear', handleGoalAction('clear')],
    // Plans (notes-split-agent6.md): the plan of a chat, and the instant actions. "Start as goal" streams, so it is /api/plan/start-goal below.
    ['GET /api/plan', (_req, res, url) => json(res, 200, { plan: agent.planState(url.searchParams.get('sessionId') ?? url.searchParams.get('chatId') ?? '') })],
    ['POST /api/plan/approve', handlePlanAction('approve')],
    ['POST /api/plan/edit', handlePlanAction('edit')],
    ['POST /api/plan/reject', handlePlanAction('reject')],
    ['POST /api/chat/pause-for-update', async (_req, res) => {
      try { return json(res, 200, await agent.prepareForUpdate()); }
      catch (e) { return error(res, 409, e.message); }
    }],
    // Lift a pause nobody followed with an update (#7099). While "Update Strata" runs, the job itself resumes or keeps the pause when it ends.
    ['POST /api/chat/resume-after-update', async (_req, res) => {
      if (native.state()?.jobs?.some?.(j => j.kind === 'update-strata' && j.state === 'running')) return error(res, 409, 'A Strata update is running. Agent work resumes when it ends, unless the app restarts.');
      try { return json(res, 200, await agent.resumeAfterUpdate()); }
      catch (e) { return error(res, 500, e.message); }
    }],
    // A follow-up for the live parent on the same Harness session.
    ['POST /api/chat/steer', async (req, res) => {
      const { sessionId, message } = await readJsonObject(req);
      if (!validChatId(sessionId)) return error(res, 400, 'That is not a chat id.');
      try { return json(res, 200, await agent.steerMessage({ chatId: sessionId, text: message })); }
      catch (e) { return error(res, e.code === 'steer-idle' ? 409 : e.code === 'steer-empty' ? 400 : 502, e.message); }
    }],
    // Messages typed while a goal runs: queued (shown as queued), taken back, or listed.
    ['GET /api/chat/queue', (_req, res, url) => json(res, 200, agent.takeQueue(url.searchParams.get('sessionId') ?? '', { release: url.searchParams.get('release') === '1' }))],
    ['POST /api/chat/queue', async (req, res) => {
      const body = await readJsonObject(req);
      try { return json(res, 200, agent.queueMessage({ chatId: String(body.sessionId ?? ''), text: body.message })); }
      catch (e) { return error(res, e.code === 'queue-idle' ? 409 : 400, e.message); }
    }],
    // The person's answer to a question the agent asked, or a skip (#4244).
    ['POST /api/chat/answer', async (req, res) => {
      const body = await readJsonObject(req);
      try { return json(res, 200, await agent.answerQuestion({ chatId: String(body.sessionId ?? ''), callId: String(body.callId ?? ''), answers: body.answers, skip: body.skip === true })); }
      catch (e) { return error(res, e.code === 'question-gone' ? 409 : 400, e.message); }
    }],
    ['GET /api/chat/helpers', (_req, res, url) => {
      const sessionId = url.searchParams.get('sessionId');
      if (!validChatId(sessionId)) return error(res, 400, 'That is not a chat id.');
      return json(res, 200, helperRecords.read(sessionId));
    }],
    ['POST /api/chat/helpers', async (req, res) => {
      const { sessionId, action, helperIds } = await readJsonObject(req);
      if (!validChatId(sessionId) || !HELPER_ACTIONS.has(action) ||
          !Array.isArray(helperIds) || !helperIds.length || !helperIds.every(validHelperId)) {
        return error(res, 400, 'Choose the helpers you want to update.');
      }
      const saved = action === 'archive' ? await savedChat(sessionId) : null;
      const records = helperRecords.read(sessionId);
      const ids = [];
      const seen = new Set();
      for (const id of helperIds) {
        if (seen.has(id)) continue;
        seen.add(id);
        if (action === 'restore') {
          if (recordFor(records, id)?.archived) ids.push(id);
        } else {
          const row = chatHelperRow(sessionId, id, saved);
          if (row && !busyHelper(row)) ids.push(id);
        }
      }
      if (!ids.length && action === 'restore') return json(res, 200, records);
      if (!ids.length) return error(res, 409, 'No helpers could be updated. A helper that is still running must finish or be stopped first.');
      return json(res, 200, helperRecords.archive(sessionId, ids, action === 'archive'));
    }],
    // A message for one helper (#4749). A receipt means the Harness accepted it for delivery.
    ['POST /api/chat/helper', async (req, res) => {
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
    }],
    ['POST /api/chat/helper/stop', async (req, res) => {
      const body = await readJsonObject(req);
      try { return json(res, 200, await agent.stopHelper({ chatId: String(body.sessionId ?? ''), helperId: body.helperId })); }
      catch (e) { return error(res, e.code === 'helper-gone' ? 409 : 400, e.message); }
    }],
    ['POST /api/shell/monitor-window', async (_req, res) => {
      try { return json(res, 200, await appUi?.openMonitorWindow?.() ?? { opened: false }); }
      catch (e) { return error(res, 502, e.message); }
    }],
    ['POST /api/chat/helper/window', async (req, res) => {
      const { sessionId, helperId, name } = await readJsonObject(req);
      if (!validChatId(sessionId) || !validHelperId(helperId)) return error(res, 400, 'That helper is not known.');
      if (!appUi?.openHelper) return error(res, 502, 'Desktop helper window is unavailable.');
      try { return json(res, 200, await appUi.openHelper(sessionId, helperId, String(name ?? '').slice(0, 80))); }
      catch (e) { return error(res, 502, e.message); }
    }],
    ['GET /api/chat/helper/state', async (_req, res, url) => {
      const sessionId = url.searchParams.get('sessionId') ?? '';
      const helperId = url.searchParams.get('helperId') ?? '';
      if (!validChatId(sessionId) || !validHelperId(helperId)) return error(res, 400, 'That helper is not known.');
      const recent = agent.helperState(sessionId, helperId);
      const active = agent.isRunning(sessionId);
      if (recent && active) return json(res, 200, { agent: recent, active });
      return json(res, 200, { agent: chatHelperRow(sessionId, helperId, await savedChat(sessionId)), active });
    }],
    ['POST /api/chat/queue/cancel', async (req, res) => {
      const body = await readJsonObject(req);
      try { return json(res, 200, agent.cancelQueued({ chatId: String(body.sessionId ?? ''), id: String(body.id ?? '') })); }
      catch (e) { return error(res, e.code === 'queue-gone' ? 409 : 400, e.message); }
    }],
    ['GET /api/agent/tools', (_req, res) => json(res, 200, agentTools.view())],
    ['PUT /api/agent/tools', async (req, res) => {
      try { return json(res, 200, agentTools.update(await readJsonObject(req))); }
      catch (e) { return error(res, 400, e.message); }
    }],
    ['POST /api/agent/tools/custom', async (req, res) => {
      try { return json(res, 200, agentTools.addCustom(await readJsonObject(req))); }
      catch (e) { return error(res, 400, e.message); }
    }],
    ['GET /api/agent/pending', (req, res, url) => {
      const params = url?.searchParams ?? new URL(req.url || '/', 'http://x').searchParams;
      // No chat named: every chat with an approval waiting (the task board lists them without opening each chat).
      if (!params.has('chatId')) return json(res, 200, { chats: agent.pendingAll() });
      return json(res, 200, { pending: agent.pendingFor(params.get('chatId') ?? '') });
    }],
    /* Approve / Deny a tool the agent asked about. The answer reaches the Harness approval for exactly
       that chat and call; a stale or foreign id is refused. */
    ['POST /api/chat/approval', async (req, res) => {
      const b = await readJsonObject(req);
      if (typeof b.sessionId !== 'string' || typeof b.toolId !== 'string' || !APPROVAL_DECISIONS.has(b.decision)) return error(res, 400, 'sessionId, toolId and decision (approve or deny) are required');
      try { return json(res, 200, await agent.approve({ chatId: b.sessionId, callId: b.toolId, decision: b.decision })); }
      catch (e) { return error(res, e.code === 'approval-gone' ? 409 : 400, e.message); }
    }],
    /* The desktop shell's own choices (#3402, #3477): the port it asks for, the tray, and a desktop notification through the shell. */
    ['GET /api/locale', (_req, res) => json(res, 200, systemLocale())],
    ['GET /api/shell', (_req, res) => json(res, 200, shellState())],
    ['POST /api/shell/prefs', async (req, res) => {
      const b = await readJsonObject(req);
      try { writeShellPrefs(b); } catch (e) { return error(res, 400, e.message); }
      if ('autoStart' in (b ?? {}) && shellNotifier) void shellNotifier.setAutoStart(b.autoStart === true).catch(() => {});
      return json(res, 200, shellState());
    }],
    ['POST /api/shell/notify', async (req, res) => {
      const b = await readJsonObject(req);
      if (!shellNotifier || typeof b.title !== 'string') return json(res, 200, { shown: false });
      try { return json(res, 200, await shellNotifier.notify({ title: b.title, body: String(b.body ?? '') })); }
      catch { return json(res, 200, { shown: false }); }
    }],
    ['POST /api/shell/title', async (req, res) => {
      const b = await readJsonObject(req);
      if (!shellNotifier || typeof b.title !== 'string') return json(res, 200, { updated: false });
      try { return json(res, 200, await shellNotifier.setTitle(b.title)); }
      catch { return json(res, 200, { updated: false }); }
    }],
    /* The person changed the chat's mode while a turn runs: it applies to the next tool call, goal and helpers included. */
    ['POST /api/chat/mode', async (req, res) => {
      const b = await readJsonObject(req);
      if (typeof b.sessionId !== 'string' || !CHAT_MODES.has(b.mode)) return error(res, 400, 'sessionId and mode (manual, plan or bypass) are required');
      try { return json(res, 200, await agent.setMode(b.sessionId, b.mode)); }
      catch (e) { return error(res, e.code === 'mode-unavailable' ? 409 : 502, e.message); }
    }],
    ['POST /api/chat/title', async (req, res) => {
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
          const parts = [];
          await modelProviders.stream({
            selection: b.remoteModel,
            message: messages[1].content,
            history: [],
            thinking: 'off',
            systemPrompt: messages[0].content,
            signal: AbortSignal.timeout(10000),
            onFrame: frame => { if (frame.type === 'delta' && typeof frame.text === 'string') parts.push(frame.text); },
          });
          return json(res, 200, { title: cleanGeneratedTitle(parts.join('')) });
        } catch {
          return json(res, 200, { title: null });
        }
      }
      return json(res, 200, { title: null });
    }],
    /* A page that has just loaded asks which chats have a turn running (a reload does not stop a turn), and takes one over again: the catch-up
       of what was said while no page was there, then the live frames, as on /api/chat/stream. A turn that ended while the page was away
       (the page names it by requestId) is sent once, whole. 404 when there is nothing to take over. */
    ['GET /api/chat/active', (_req, res) => json(res, 200, { turns: agent.runningTurns(), woken: agent.wokenTurns() })],
    ['POST /api/chat/attach', async (req, res) => {
      const b = await readJsonObject(req);
      if (typeof b.sessionId !== 'string' || !b.sessionId) return error(res, 400, 'sessionId is required');
      const controller = new AbortController();
      const onClose = () => { if (!res.writableEnded) controller.abort(); };
      res.on('close', onClose);
      if (res.destroyed || res.closed) onClose();
      let started = false;
      let stopBeat = null;
      const write = frame => {
        if (res.writableEnded || res.destroyed) return;
        if (!started) { started = true; res.writeHead(200, NDJSON_STREAM_HEADERS); stopBeat = keepStreamAlive(res); }
        safeSseWrite(res, `${JSON.stringify(frame)}\n`);
      };
      const attached = agent.attach({ chatId: b.sessionId, requestId: typeof b.requestId === 'string' ? b.requestId : null, onFrame: write, signal: controller.signal });
      if (!attached) { res.off('close', onClose); return error(res, 404, 'There is no turn to take over.', { code: 'no-turn' }); }
      const endedSafe = Promise.resolve(attached.ended).catch(() => {});
      let onAbort = null;
      try {
        await Promise.race([
          endedSafe,
          controller.signal.aborted
            ? Promise.resolve()
            : new Promise(r => { onAbort = r; controller.signal.addEventListener('abort', r, { once: true }); }),
        ]);
      } finally {
        stopBeat?.();
        if (onAbort) controller.signal.removeEventListener('abort', onAbort);
        res.off('close', onClose);
      }
      safeResEnd(res);
      return undefined;
    }],
    /* Stop one chat's turn. Resolves once the turn has really ended, not when the cancel was admitted. */
    ['POST /api/chat/stop', async (req, res) => {
      const b = await readJsonObject(req);
      if (typeof b.sessionId !== 'string') return error(res, 400, 'sessionId is required');
      // A Time-skip trial of this chat is stopped by the same Stop button (and cleans up its copies).
      const trialId = trialByChat.get(b.sessionId);
      if (trialId) return json(res, 200, { stopped: await stopTrial(trialId), ended: 'time-skip' });
      try { return json(res, 200, await agent.stop(b.sessionId)); }
      catch (e) { return error(res, 502, e.message); }
    }],
  ]);

  async function handleAgentApi(req, res, path, method, url) {
    // When the assistant summarises an old part of a chat (Settings -> Chat). null puts a name back to automatic;
    // the running assistant picks the new number up on its next message (it is part of the profile's signature).
    if (path === '/api/agent/context-optimizer' || path === '/api/agent/context-optimizer/test') {
      if (!LOOPBACK_REMOTE_ADDRESSES.has(req.socket?.remoteAddress)) {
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

    const exact = exactRoutes.get(`${method} ${path}`);
    if (exact) return await exact(req, res, url);

    // The assistant's model requests, with the person's Response settings added (llm-shape.mjs). This computer only.
    if (path.startsWith('/api/internal/agent-llm/')) {
      const llmRoute = INTERNAL_AGENT_LLM_RE.exec(path);
      if (llmRoute) { await llmProxy(req, res, llmRoute[1], llmRoute[2] + (url.search ?? '')); return undefined; }
    }

    if ((method === 'PATCH' || method === 'DELETE') && path.startsWith('/api/agent/tools/custom/')) {
      const customToolRoute = CUSTOM_TOOL_ROUTE_RE.exec(path);
      if (customToolRoute) {
        if (method === 'PATCH') {
          try { return json(res, 200, agentTools.editCustom(customToolRoute[1], await readJsonObject(req))); }
          catch (e) { return error(res, 400, e.message); }
        }
        try { return json(res, 200, agentTools.removeCustom(customToolRoute[1])); }
        catch (e) { return error(res, 400, e.message); }
      }
    }

    return false;
  }

  /* -------------------------------------------------- OpenAI-compatible API --- */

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
    const listing = path === '/v1/models' && method === 'GET';
    const inference = method === 'POST' && NATIVE_V1_POST_PATHS.has(path);
    if (inference && store.get().serving?.pauseServing) return error(res, 503, 'New API requests are paused.');
    const lazy = listing || inference ? await native.discoverLazyModels?.() ?? [] : [];
    const snapshot = native.state();
    const active = snapshot.instances.length > 0;
    // A running legacy engine keeps ownership of its API. Its load must not
    // be displaced by an unrelated client's first request.
    if (active || (lazy.length && !runtimeState().instances?.length)) {
      if (listing) {
        const live = nativeModelEntries(snapshot.instances);
        const pending = lazyModelEntries(lazy, new Set(live.map(m => m.id)));
        return json(res, 200, { object: 'list', data: [...live, ...pending] });
      }
      if (inference) {
        if (path === '/v1/responses' && !snapshot.capabilities.responses) return error(res, 501, 'Update the native Strata installation to use the Responses API.');
        const body = await readJsonObject(req, 12 * 1024 * 1024);
        if (lazy.length) {
          const asked = body.model;
          if (asked !== undefined && (typeof asked !== 'string' || !asked.trim())) return error(res, 400, 'Choose a model ID.');
          const live = snapshot.instances.filter(i => i.status === 'ready');
          const alreadyLoaded = live.some(i => !asked || i.apiModelId === asked || i.id === asked || i.aliases?.includes(asked));
          const matches = alreadyLoaded ? [] : lazyTargets(lazy, asked);
          if (matches.length > 1) return error(res, 400, 'Choose an exact installed model ID.');
          if (matches.length) {
            if (live.length) return error(res, 409, 'Unload the running model before switching models.');
            try {
              const instance = await native.ensureLazyLoaded(matches[0].model);
              body.model = instance.id;
            } catch {
              return error(res, 503, 'Automatic model load failed. Check the model in Strata.');
            }
            if (res.destroyed || res.writableEnded) return;
            if (store.get().serving?.pauseServing) return error(res, 503, 'New API requests are paused.');
          } else if (!active) {
            return json(res, 404, { error: { message: 'Choose an installed model from /v1/models.', type: 'invalid_request_error', param: 'model', code: 'model_not_found' } });
          }
        }
        return nativeGateway({
          req, res, path, body, control: native, serving,
          mcpAllowed: model => serving.mcpToolsAllowed(req, via, model),
        });
      }
    }
    if (path === '/v1/responses' && method === 'POST') return error(res, 503, 'Load a native Strata model to use the Responses API.');

    if (path === '/v1/models' && method === 'GET') {
      const runtime = runtimeState();
      const nowSec = Math.floor(Date.now() / 1000);
      return json(res, 200, {
        object: 'list',
        data: (Array.isArray(runtime?.instances) ? runtime.instances : []).map(i => {
          const ms = Date.parse(i.loadedAt);
          return { id: i.apiModelId, object: 'model', created: Number.isFinite(ms) ? Math.floor(ms / 1000) : nowSec, owned_by: 'strata', meta: { label: i.family, context: i.memory?.context, instanceId: i.id, gpuIds: i.gpuIds, mode: runtime.mode } };
        }),
      });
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
      const messages = anthropic && body.system
        ? [{ role: 'system', content: body.system }, ...rawMessages]
        : rawMessages;
      let last = undefined;
      for (let i = messages.length - 1; i >= 0; i--) {
        if (messages[i].role === 'user') { last = messages[i]; break; }
      }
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
        const outParts = [];
        let usage = { tokensIn: null, tokensOut: null };
        let result;
        try {
          result = await runTurn({
            message: text,
            runtimeModelId: loaded.apiModelId,
            history: messages.slice(0, -1),
            onFrame: (frame) => {
              if (frame?.type === 'delta' && typeof frame.text === 'string') outParts.push(frame.text);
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
        const out = outParts.join('');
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

      res.writeHead(200, SSE_STREAM_HEADERS);
      const write = (payload) => safeSseWrite(res, `data: ${JSON.stringify(payload)}\n\n`);
      // Pre-serialize invariant chunk envelope once per stream to avoid per-token object + JSON tree overhead.
      const openaiChunkPrefix = anthropic
        ? ''
        : `data: {"id":${JSON.stringify(id)},"object":"chat.completion.chunk","created":${created},"model":${JSON.stringify(loaded.id)},"choices":[{"index":0,"delta":{"content":`;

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
                if (frame.text !== undefined) {
                  safeSseWrite(res, `${ANTHROPIC_DELTA_PREFIX}${JSON.stringify(frame.text)}${ANTHROPIC_DELTA_SUFFIX}`);
                } else {
                  safeSseWrite(res, `event: content_block_delta\ndata: ${JSON.stringify({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: frame.text } })}\n\n`);
                }
              } else if (frame.text !== undefined) {
                safeSseWrite(res, `${openaiChunkPrefix}${JSON.stringify(frame.text)}${OPENAI_CHUNK_SUFFIX}`);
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
            safeSseWrite(res, ANTHROPIC_MESSAGE_STOP_CHUNK);
          } else {
            safeSseWrite(res, OPENAI_DONE_CHUNK);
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
