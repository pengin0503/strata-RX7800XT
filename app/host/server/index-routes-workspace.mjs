/**
 * Workspace, Time-skip, Tuning, Tasks, and Skills API routes for the Strata host.
 */
import { cpSync, createWriteStream, existsSync, lstatSync, mkdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { pipeline } from 'node:stream/promises';
import { randomBytes } from 'node:crypto';
import { basename, dirname, isAbsolute, join, resolve, sep } from 'node:path';
import { chooseFolder, chooserUnavailable, typedFolder } from './folder-dialog.mjs';
import { validateTask } from './tasks.mjs';
import { skillEdit } from './skill-edits.mjs';
import { SKILLS_REMOVED, archiveSkillFolder, parseSkillFile, skillSlug, writeCreatedSkill } from './skill-files.mjs';
import { chatRootOf, openFile, resolveChatFile, previewFile, rawFile, fileResponseHeaders } from './chat-files.mjs';
import { measureFolder, timeskipRevisionMessage, imageTypeOf } from './timeskip.mjs';
import { prepareOversized } from './oversize.mjs';
import { error, json, readRaw, sameSecret, uid } from './util.mjs';
import { isPathInsideRoot, readJsonObject, safeDecodeURIComponent, safeParseJsonObject, safeResEnd, safeSseWrite, streamFileToResponse } from './index-static.mjs';

const WEEK_RE = /week/i;
const HOUR_RE = /hour/i;
const JSON_FENCE_RE = /^```(?:json)?\s*|\s*```$/g;
const TASK_ROUTE_RE = /^\/api\/tasks\/([^/]+)(?:\/(run|stop))?$/;
const SKILL_ID_ROUTE_RE = /^\/api\/skills\/([^/]+)$/;
const SKILL_ID_PREFIX_RE = /^(?:my|ws)-/;
const UPLOAD_ID_ROUTE_RE = /^\/api\/chat\/upload\/([0-9a-f-]{36})$/;
const LEADING_TILDE_RE = /^~/;

const TIMESKIP_IMAGE_CSP = "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:";
const NDJSON_NO_KEEPALIVE_HEADERS = Object.freeze({
  'content-type': 'application/x-ndjson; charset=utf-8',
  'cache-control': 'no-cache, no-transform',
});
const BEAT_NDJSON_LINE = '{"type":"beat"}\n';
const WORKSPACE_FILE_PREVIEW_LIMIT = 200 * 1024;

export function createWorkspaceApiRoutes(ctx) {
  const {
    ROOT,
    PORT,
    WORKSPACE,
    insideApp,
    hub,
    store,
    models,
    native,
    agent,
    supervisor,
    modelProviders,
    visionProbe,
    tuning,
    forkTs,
    timeskip,
    tasks,
    chatFolders,
    chatRoot,
    chatAttachments,
    uploads,
    nativeDrops,
    userRules,
    workspaceIndexManager,
    cognitiveMemoryStore,
    runTurn,
    skills,
    syncAgentSkills,
    workspaceListing,
    saveWorkspaces,
    CREATED_SKILLS,
    TIMESKIP_REVISE,
    INTERNAL_SECRET,
    timeskipChoices,
    TIMESKIP_CHOICE_CAP,
    trials,
    trialByChat,
    trialActivity,
    watchTrial,
    stopTrial,
    state,
  } = ctx;

  const resolvedRoot = resolve(ROOT);
  const resolvedRootPrefix = resolvedRoot.endsWith(sep) ? resolvedRoot : resolvedRoot + sep;
  const isInsideResolvedRoot = (dir) => {
    const resolvedDir = resolve(dir);
    return resolvedDir === resolvedRoot || resolvedDir.startsWith(resolvedRootPrefix);
  };

  // O(1) exact route dispatch tables built once at startup (preserves all routes, methods, status codes, and headers).
  const exactRoutes = new Map([
    // Host-owned recurring prompts. Creating a draft never enables a schedule.
    // ------------------------------------------------------------------- Tuning
    ['POST /api/tune/plan', async (req, res) => {
      const body = await readJsonObject(req);
      const result = await tuning.plan({
        engine: String(body.engine ?? '').trim(),
        backend: String(body.backend ?? '').trim(),
        model: body.model ? String(body.model) : undefined,
        objective: body.objective, trials: body.trials, repeats: body.repeats,
      });
      if (!result.ok) return error(res, result.code === 2 ? 400 : 502, result.error);
      return json(res, 200, { plan: result.plan });
    }],
    ['GET /api/tune/engine', (_req, res) => {
      const status = supervisor.status();
      return json(res, 200, {
        available: false,   // the host starts no engine binary of its own (no llama-server)
        path: null,
        backend: status?.backend ?? null,
        running: Boolean(status?.running),
      });
    }],
    ['GET /api/tune/jobs', (_req, res) => json(res, 200, { jobs: tuning.jobs(), stateDir: tuning.stateDir() })],
    ['GET /api/tune/job', (_req, res, url) => {
      const job = tuning.job(url.searchParams.get('id'));
      if (!job) return error(res, 404, 'No such tuning job.');
      return json(res, 200, { job });
    }],

    // ---------------------------------------------------------------- Time-skip
    ['GET /api/timeskip', (_req, res) => json(res, 200, { runs: [...forkTs.list(), ...timeskip.list()], stateDir: timeskip.stateDir() })],
    ['GET /api/timeskip/status', (_req, res, url) => {
      const id = url.searchParams.get('id');
      if (id && forkTs.has(id)) return json(res, 200, { run: forkTs.status(id) });
      const run = id ? timeskip.status(id) : null;
      if (!run) return error(res, 404, 'No such Time-skip run.');
      return json(res, 200, { run: { ...run, activity: trialActivity(run) } });
    }],
    ['POST /api/timeskip/start', async (req, res) => {
      const body = await readJsonObject(req);
      const workspaceId = typeof body.workspaceId === 'string' ? body.workspaceId : null;
      const workspace = String(body.workspace ?? '').trim() || ((workspaceId ? state.workspaces.find(w => w.id === workspaceId)?.path : null) ?? WORKSPACE);
      const prompt = String(body.prompt ?? '').trim().slice(0, 4000);
      if (body.legacy !== true) {
        if (!prompt) return error(res, 400, 'Say what you want made or improved after /time-skip.');
        if (!existsSync(workspace)) return error(res, 400, 'Time-skip works on a folder of your own. Choose a folder for this chat, then try again.');
        const cwd = chatFolders.get(typeof body.sessionId === 'string' ? body.sessionId : '') ?? workspace;
        if (isInsideResolvedRoot(cwd)) return error(res, 400, 'Time-skip works on a folder of your own. Choose a workspace folder for this chat, then try again.');
        if (measureFolder(cwd).tooBig) return error(res, 400, 'This folder is too big to try a change on a copy. Open a smaller folder for this chat, then try again.');
        let choice, slots = 1;
        if (body.remoteModel?.connectionId && body.remoteModel?.modelId) {
          choice = { connectionId: String(body.remoteModel.connectionId), modelId: String(body.remoteModel.modelId) };
          const own = modelProviders.withSecrets().find(c => c.id === choice.connectionId);
          if (own && own.protocol === 'openai-chat') await visionProbe.check(own, choice.modelId);
          slots = Number(body.slots) >= 1 ? Math.floor(Number(body.slots)) : 1;
        } else {
          try { const inst = native.resolveInstance(native.state().defaultId); choice = { instanceId: inst.id }; slots = inst.metrics?.live?.slots?.length || inst.parallel || 1; }
          catch { return error(res, 503, 'Load a model first, then try Time-skip again.'); }
        }
        const chatId = typeof body.sessionId === 'string' && body.sessionId ? body.sessionId : null;
        if (chatId && forkTs.byChat(chatId)) return error(res, 409, 'A Time-skip is already running in this chat.');
        const run = forkTs.start({ prompt, workspace: cwd, chatId, choice, thinking: typeof body.thinking === 'string' ? body.thinking : 'Low', slots });
        return json(res, 200, { run, simulated: false });
      }
      const reviseCommand = body.useAgent === false ? null : TIMESKIP_REVISE;
      // The folder of the app itself is never a person's work: "Keep the update" would write into the installation.
      if (isInsideResolvedRoot(workspace)) return error(res, 400, 'Time-skip works on a folder of your own. Choose a workspace folder for this chat, then try again.');
      // A trial copies the folder (twice), so a huge folder is refused in plain words instead of filling the disk.
      if (existsSync(workspace)) {
        const size = measureFolder(workspace);
        if (size.tooBig) return error(res, 400, 'This folder is too big to try a change on a copy. Open a smaller folder for this chat, then try again.');
      }
      const result = await timeskip.startDetached({
        workspace, prompt,
        attempts: body.attempts ?? 1,
        reviseCommand,
        extraEnv: { STRATA_HOST_URL: `http://127.0.0.1:${PORT}`, STRATA_INTERNAL_SECRET: INTERNAL_SECRET },
      });
      if (!result.ok) return error(res, result.code === 2 ? 400 : 502, result.error);
      const chatId = typeof body.sessionId === 'string' && body.sessionId ? body.sessionId : null;
      trials.set(result.run.id, { chatId, turnChat: null, controller: null, step: null, lastSent: '' });
      if (chatId) trialByChat.set(chatId, result.run.id);
      watchTrial(result.run.id);
      if (body.remoteModel?.connectionId && body.remoteModel?.modelId) {
        timeskipChoices.set(result.run.id, { connectionId: String(body.remoteModel.connectionId), modelId: String(body.remoteModel.modelId) });
        // The revision step reads this while the job works. Without a bound the map kept one entry for every trial this
        // app ever started - never read again, never dropped. A Map iterates in insertion order, so the oldest goes first.
        if (timeskipChoices.size > TIMESKIP_CHOICE_CAP) timeskipChoices.delete(timeskipChoices.keys().next().value);
      }
      return json(res, 200, { run: { ...result.run, activity: trialActivity(result.run) }, simulated: false });
    }],
    ['GET /api/timeskip/files', (_req, res, url) => {
      const fid = url.searchParams.get('id');
      const found = forkTs.has(fid) ? forkTs.files(fid) : timeskip.files(fid);
      if (!found) return error(res, 404, 'No such Time-skip run.');
      return json(res, 200, found);
    }],
    /* One picture of a run, original or updated, for the Compare view. Only pictures inside the run's own folders; served as an image and nothing else. */
    ['GET /api/timeskip/file', (req, res, url) => {
      const iid = url.searchParams.get('id');
      const found = forkTs.has(iid) ? (() => { const p = forkTs.image(iid, url.searchParams.get('path'), url.searchParams.get('version')); return p ? { path: p, type: imageTypeOf(p) } : null; })() : timeskip.image(iid, url.searchParams.get('path'), url.searchParams.get('version'));
      if (!found) return error(res, 404, 'No such picture in this Time-skip run.');
      streamFileToResponse(req, res, found.path, { status: 200, headers: { 'content-type': found.type, 'cache-control': 'private, max-age=300', 'x-content-type-options': 'nosniff', 'content-security-policy': TIMESKIP_IMAGE_CSP } });
      return undefined;
    }],
    ['POST /api/timeskip/stop', async (req, res) => {
      const body = await readJsonObject(req);
      const id = String(body.id ?? '');
      if (forkTs.has(id)) return json(res, 200, { stopped: await forkTs.stop(id) });
      return json(res, 200, { stopped: await stopTrial(id) });
    }],
    // One revision attempt for a job this host started: the app's assistant works inside the candidate folder.
    ['POST /api/internal/timeskip-revise', async (req, res) => {
      if (!sameSecret(req.headers['x-strata-internal'], INTERNAL_SECRET)) return error(res, 403, 'Not allowed.');
      const body = await readJsonObject(req);
      const cwd = String(body.cwd ?? '');
      // Only the job's own candidate folders may be worked in.
      const root = resolve(timeskip.stateDir());
      const resolvedCwd = cwd ? resolve(cwd) : '';
      if (!cwd || cwd.includes('\0') || resolvedCwd === root || !isPathInsideRoot(cwd, root)) return error(res, 400, 'That folder is not part of a Time-skip run.');
      const runId = resolvedCwd.slice(root.length + 1).split(sep)[0];
      const chosen = timeskipChoices.get(runId) ?? (() => { try { return { instanceId: native.resolveInstance(native.state().defaultId).id }; } catch { return null; } })();
      if (!chosen) return error(res, 503, 'Load a model first, then try Time-skip again.');
      const chatId = `timeskip:${randomBytes(6).toString('hex')}`;
      // The answer is a stream that starts at once and carries a beat every 15 s: a turn on a slow computer can run for many minutes with
      // nothing to say, and a caller that hears no byte for five minutes gives up (that was "The assistant could not be reached").
      res.writeHead(200, NDJSON_NO_KEEPALIVE_HEADERS);
      const write = frame => { safeSseWrite(res, `${JSON.stringify(frame)}\n`); };
      safeSseWrite(res, BEAT_NDJSON_LINE);
      const beat = setInterval(() => safeSseWrite(res, BEAT_NDJSON_LINE), 15_000);
      beat.unref?.();
      const controller = new AbortController();
      const trial = trials.get(runId);
      if (trial) { trial.turnChat = chatId; trial.controller = controller; }
      const onClose = () => { clearInterval(beat); if (!res.writableEnded) { controller.abort(); void agent.stop(chatId).catch(() => {}); } };
      res.on('close', onClose);
      const textParts = [];
      let failure = null;
      try {
        await agent.runTurn({ chatId, message: timeskipRevisionMessage(String(body.prompt ?? '')), workspacePath: cwd, choice: chosen, mode: 'bypass', thinking: 'low', history: [], signal: controller.signal, onFrame: frame => {
          if (frame.type === 'delta' && frame.text) textParts.push(frame.text);
          else if (frame.type === 'error') failure = frame.message;
          else if (frame.type === 'status' && trial) {
            // the assistant's own current step (what it is writing or running) rides along with the job's phase
            trial.step = frame.phase === 'idle' ? null : { code: frame.code, text: frame.text, args: frame.args };
          }
        } });
      } catch (e) { failure = failure ?? (e?.message ?? String(e)); } finally { res.off('close', onClose); clearInterval(beat); if (trial) trial.step = null; try { agent.forget(chatId); } catch {} }
      if (controller.signal.aborted) failure = failure ?? 'The trial was stopped.';
      write(failure ? { type: 'error', message: failure } : { type: 'result', text: textParts.join('').slice(-600) });
      safeResEnd(res);
      return undefined;
    }],
    ['POST /api/timeskip/apply', async (req, res) => {
      const body = await readJsonObject(req);
      const idStr = String(body.id ?? '');
      if (forkTs.has(idStr)) {
        try { return json(res, 200, { apply: forkTs.apply({ id: idStr, which: body.which === 'a' ? 'a' : 'b', restore: Boolean(body.restore) }) }); }
        catch (e) { return error(res, 400, e.message); }
      }
      const result = await timeskip.apply({
        id: body.id, workspace: body.workspace ?? null,
        dryRun: Boolean(body.dryRun), restore: Boolean(body.restore), attempt: body.attempt ?? null,
      });
      if (!result.ok) {
        // A concurrent user edit is a conflict the caller must see, not a server error to retry.
        return json(res, result.conflict ? 409 : 400, { error: result.error, conflict: Boolean(result.conflict) });
      }
      return json(res, 200, { apply: result.apply });
    }],
    ['GET /api/tasks', (_req, res) => json(res, 200, { tasks: tasks.list() })],
    ['POST /api/tasks/draft', async (req, res) => {
      const body = await readJsonObject(req);
      const description = String(body.description ?? '').trim().slice(0, 12000);
      if (!description) return error(res, 400, 'Describe the task first.');
      let draft = { title: description.slice(0, 70), prompt: description, frequency: WEEK_RE.test(description) ? 'weekly' : HOUR_RE.test(description) ? 'hourly' : 'daily', at: '09:00', weekday: 1, timeZone: body.timeZone ?? 'UTC', enabled: true };
      if (models.REAL) {
        const textParts = [];
        let failure = null;
        const draftCtrl = new AbortController();
        const draftTimer = setTimeout(() => { const err = new Error('Task drafting timed out.'); err.name = 'TimeoutError'; draftCtrl.abort(err); }, 120000);
        draftTimer.unref?.();
        const onDraftClose = () => { if (!res.writableEnded) draftCtrl.abort(); };
        res.on('close', onDraftClose);
        try {
          await runTurn({ message: 'Draft a recurring prompt task from the description below. Return only JSON with title (short), prompt (self-contained; text reasoning only, no file, web, email or external tools), frequency (hourly/daily/weekdays/weekly), at (HH:MM), weekday (0 Sunday to 6 Saturday). Do not claim to execute it. Description: ' + description, signal: draftCtrl.signal, client: 'Task drafting', onFrame: frame => { if (frame.type === 'delta' && frame.text) textParts.push(frame.text); if (frame.type === 'error') failure = frame.message; } });
        } finally {
          clearTimeout(draftTimer);
          res.off('close', onDraftClose);
        }
        if (res.writableEnded || res.destroyed) return undefined;
        if (failure) return error(res, 400, failure);
        const parsedDraft = safeParseJsonObject(textParts.join('').replace(JSON_FENCE_RE, '').trim());
        if (!parsedDraft) return error(res, 400, 'The model did not return a usable draft. Try again or set up manually.');
        draft = { ...draft, ...parsedDraft, timeZone: body.timeZone ?? 'UTC', enabled: true };
      }
      try { return json(res, 200, { draft: validateTask(draft), demo: !models.REAL }); }
      catch (e) { return error(res, 400, e.message); }
    }],
    ['POST /api/tasks', async (req, res) => {
      try { return json(res, 201, tasks.put(await readJsonObject(req))); }
      catch (e) { return error(res, 400, e.message); }
    }],
    // --- skills / workspace -------------------------------------------------
    ['GET /api/skills', (_req, res) => {
      const known = new Map();
      for (const s of state.skillState) known.set(s.id, s);
      state.skillState = skills().map((s) => {
        const before = known.get(s.id);
        return before
          ? { ...s, enabled: before.enabled, onlyIn: before.onlyIn ?? null, useCount: before.useCount, lastUsedAt: before.lastUsedAt }
          : { ...s, onlyIn: null, useCount: 0, lastUsedAt: null };
      });
      syncAgentSkills();
      return json(res, 200, state.skillState);
    }],
    // A skill written in the app: a name, what it is for, and the instructions. Saved as a folder the agent can read; no restart.
    ['POST /api/skills', async (req, res) => {
      const body = await readJsonObject(req);
      try {
        const name = String(body.name ?? '').trim().slice(0, 80);
        const instructions = String(body.body ?? '').trim();
        if (!name) throw new Error('Give the skill a name.');
        if (!instructions) throw new Error('Write the instructions the assistant should follow.');
        const onlyIn = body.onlyIn || null;
        if (onlyIn !== null && !state.workspaces.some(w => w.id === onlyIn)) throw new Error('Choose an available workspace.');
        // Keep the creation options with the skill, including its workspace scope.
        const triggers = body.triggers === undefined ? [] : skillEdit({ triggers: body.triggers }).triggers;
        const id = writeCreatedSkill(CREATED_SKILLS, { name, description: String(body.description ?? '').trim().slice(0, 400), body: instructions.slice(0, 40000) });
        const newId = `my-${id}`, off = body.enabled === false;
        if (off || onlyIn !== null || triggers.length) {
          const saved = store.get();
          store.update({
            ...(off || onlyIn !== null ? { skillPreferences: { ...saved.skillPreferences, [newId]: { enabled: !off, onlyIn } } } : {}),
            ...(triggers.length ? { skillEdits: { ...saved.skillEdits, [newId]: { ...saved.skillEdits?.[newId], triggers } } } : {}),
          });
        }
        const before = new Map();
        for (const s of state.skillState) before.set(s.id, s);
        state.skillState = skills().map(s => {
          const existing = before.get(s.id);
          if (existing) return { ...s, enabled: existing.enabled, onlyIn: existing.onlyIn ?? null, useCount: existing.useCount, lastUsedAt: existing.lastUsedAt };
          return { ...s, enabled: s.id === newId ? !off : s.enabled, onlyIn: s.id === newId ? onlyIn : null, useCount: 0, lastUsedAt: null };
        });
        syncAgentSkills();
        hub.send('skills', state.skillState);
        return json(res, 201, { id: newId, skills: state.skillState });
      } catch (e) { return error(res, 400, e.message); }
    }],
    ['POST /api/skills/add', async (req, res) => {
      try {
        // The dialog is the normal path; a typed `path` in the body stands in where none exists.
        const typed = await typedFolder((await readJsonObject(req)).path, { isAbsolute });
        const picked = typed ? { path: typed } : await chooseFolder('Choose a skill folder (it should contain SKILL.md)');
        if (picked.unavailable) { const u = chooserUnavailable(picked); return error(res, 501, u.message, { code: u.code }); }
        if (picked.cancelled) return json(res, 200, { cancelled: true });
        const chosen = picked.path;
        const base = basename(chosen);
        const mdPath = join(chosen, 'SKILL.md');
        if (!existsSync(mdPath)) {
          return error(res, 400, `That folder has no SKILL.md, so there is nothing for the model to read. A skill folder holds a SKILL.md with its instructions.`);
        }
        const skillsRoot = join(WORKSPACE, 'skills');
        const dest = join(skillsRoot, base);
        if (!base || base === '.' || base === '..' || !isPathInsideRoot(dest, skillsRoot)) {
          return error(res, 400, 'That skill folder name is not valid.');
        }
        if (existsSync(dest)) {
          return error(res, 400, `A skill called "${base}" is already in this workspace. Rename the folder, or remove the existing one first.`);
        }
        mkdirSync(skillsRoot, { recursive: true });
        cpSync(chosen, dest, { recursive: true, filter: s => { try { return !lstatSync(s).isSymbolicLink(); } catch { return false; } } });
        return json(res, 200, { added: base });
      } catch (e) {
        // Dismissing the dialog is { cancelled: true } above; anything thrown here is a real problem.
        return error(res, 400, e.message);
      }
    }],
    // The person's own rules for every answer (#5084). A save names the revision it read; another window's newer save is never overwritten.
    ['GET /api/rules', (_req, res) => json(res, 200, userRules.read())],
    ['PUT /api/rules', async (req, res) => {
      const body = await readJsonObject(req);
      try { return json(res, 200, userRules.write(body.text, body.revision)); }
      catch (e) { return error(res, e.status ?? 400, e.message, e.code ? { code: e.code } : {}); }
    }],
    // The folder a chat works in, and opening its files by path (notes-split-agent8.md).
    ['GET /api/chat/folder', (_req, res, url) => {
      const id = url.searchParams.get('sessionId') ?? '';
      return json(res, 200, { folder: chatFolders.info(id), default: state.workspaces[0]?.path ?? WORKSPACE });
    }],
    ['POST /api/chat/folder', async (req, res) => {
      const body = await readJsonObject(req);
      const id = String(body.sessionId ?? '');
      if (!id) return error(res, 400, 'sessionId is required');
      if (agent.isRunning(id)) return error(res, 409, 'This chat is still working. Stop it or wait for it to finish, then choose the folder.');
      if (body.path === null || body.path === '') { chatFolders.clear(id); return json(res, 200, { folder: null }); }
      try { return json(res, 200, { folder: chatFolders.set(id, body.path) }); }
      catch (e) { return error(res, 400, e.message); }
    }],
    ['POST /api/files/open', async (req, res) => {
      const body = await readJsonObject(req);
      try { return json(res, 200, openFile(chatRoot(String(body.sessionId ?? '')), body.path, String(body.how ?? 'app'))); }
      catch (e) { return error(res, e.code === 'outside' ? 403 : 400, e.message); }
    }],
    /* Files and pictures dropped or pasted into a chat: multipart, a JSON data address, or raw bytes. A picture comes back with an id the next message names (imageIds). */
    ['POST /api/chat/upload', async (req, res, url) => {
      const sid = url.searchParams.get('sessionId') ?? '';
      if (!sid) return error(res, 400, 'sessionId is required');
      try { const body = await readRaw(req); return json(res, 200, { files: uploads.accept(sid, { body, contentType: req.headers['content-type'], name: url.searchParams.get('name') }) }); }
      catch (e) { return error(res, (e?.code === 'too-big' || e?.code === 'payload-too-large') ? 413 : 400, e.message); }
    }],
    ['GET /api/files/preview', (_req, res, url) => {
      const sid = url.searchParams.get('sessionId') ?? '';
      try { return json(res, 200, previewFile(chatRoot(sid), url.searchParams.get('path'), sid)); }
      catch (e) { return error(res, e.code === 'outside' ? 403 : 400, e.message); }
    }],
    ['GET /api/files/raw', (_req, res, url) => {
      try { const f = rawFile(chatRoot(url.searchParams.get('sessionId') ?? ''), url.searchParams.get('path')); res.writeHead(200, fileResponseHeaders(f.mime, f.bytes.length)); res.end(f.bytes); return undefined; }
      catch (e) { return error(res, e.code === 'outside' ? 403 : 400, e.message); }
    }],
    /* A message too large for the model's window, made small enough to send: its text as a file in the chat's folder, or a shortened preview (oversize.mjs). */
    ['POST /api/chat/oversize', async (req, res) => {
      const body = await readJsonObject(req, 12 * 1024 * 1024);
      const text = String(body.text ?? '');
      if (!text.trim()) return error(res, 400, 'text is required');
      let instance = null;
      try { instance = native.resolveInstance(body.nativeModelId ?? native.state().defaultId); } catch { /* no local model: the length alone decides */ }
      try { return json(res, 200, await prepareOversized({ mode: body.mode === 'file' ? 'file' : 'preview', text, root: chatRoot(String(body.sessionId ?? '')), instance })); }
      catch (e) { return error(res, 400, 'The message could not be prepared. Try a shorter message.'); }
    }],
    /* "Attach as context": the file is named in the next message of the chat, so the assistant reads it again. */
    ['GET /api/chat/attachments', (_req, res, url) => json(res, 200, { files: chatAttachments.list(url.searchParams.get('sessionId') ?? '') })],
    ['POST /api/chat/attachments', async (req, res) => {
      const body = await readJsonObject(req); const id = String(body.sessionId ?? '');
      try { const file = resolveChatFile(chatRoot(id), body.path); return json(res, 200, { files: body.remove === true ? chatAttachments.remove(id, file) : chatAttachments.add(id, file) }); }
      catch (e) { return error(res, e.code === 'outside' ? 403 : 400, e.message); }
    }],
    ['GET /api/files/path', (_req, res, url) => {
      try { const p = resolveChatFile(chatRoot(url.searchParams.get('sessionId') ?? ''), url.searchParams.get('path')); return json(res, 200, { path: p }); }
      catch (e) { return error(res, e.code === 'outside' ? 403 : 400, e.message); }
    }],
    ['GET /api/workspaces', (_req, res) => json(res, 200, { workspaces: state.workspaces })],
    ['POST /api/workspaces', async (req, res) => {
      const body = await readJsonObject(req);
      const rawPath = String(body.path ?? '').trim();
      if (!rawPath || rawPath.includes('\0')) return error(res, 400, 'Choose a folder first.');
      const target = resolve(rawPath.replace(LEADING_TILDE_RE, store.HOME));
      let st;
      try { st = statSync(target); }
      catch { return error(res, 400, "That folder doesn't exist."); }
      if (!st.isDirectory()) return error(res, 400, "That's a file, not a folder.");
      if (state.workspaces.some((w) => w.path === target)) {
        return error(res, 400, 'That folder is already in your workspaces.');
      }
      const ws = {
        id: `ws_${Math.random().toString(36).slice(2, 8)}`,
        name: basename(target) || target,
        path: target,
      };
      state.workspaces = [...state.workspaces, ws];
      saveWorkspaces();
      return json(res, 200, ws);
    }],
    ['POST /api/workspaces/pick', async (req, res) => {
      try {
        const typed = await typedFolder((await readJsonObject(req)).path, { isAbsolute });
        const picked = typed ? { path: typed } : await chooseFolder('Choose a folder for Strata');
        if (picked.unavailable) { const u = chooserUnavailable(picked); return error(res, 501, u.message, { code: u.code }); }
        if (picked.cancelled) return json(res, 200, { cancelled: true });
        return json(res, 200, { path: picked.path });
      } catch (e) {
        return error(res, 400, e.message);
      }
    }],
  ]);

  const exactAnyMethodRoutes = new Map([
    ['/api/workspace', (_req, res, url) => {
      const root = url.searchParams.get('root');
      const found = root ? state.workspaces.find((w) => w.id === root) : null;
      // A stale id from a saved session falls back to the primary root rather than
      // erroring, so a removed folder cannot break the app.
      return json(res, 200, workspaceListing(found?.path ?? WORKSPACE));
    }],
    ['/api/workspace/file', (_req, res, url) => {
      const rootId = url.searchParams.get('root');
      const rel = url.searchParams.get('path') ?? '';
      const root = (rootId ? state.workspaces.find((w) => w.id === rootId)?.path : null) ?? WORKSPACE;
      if (rel.includes('\0')) return error(res, 400, 'Invalid file path.');
      const target = resolve(root, rel);
      // A relative path (or symlink) may not escape its workspace.
      if (!isPathInsideRoot(target, root)) {
        return error(res, 400, 'That file is outside the workspace.');
      }
      let st;
      try { st = statSync(target); }
      catch { return error(res, 404, "That file doesn't exist any more."); }
      if (!st.isFile()) return error(res, 400, "That's a folder, not a file.");
      if (st.size > WORKSPACE_FILE_PREVIEW_LIMIT) {
        return json(res, 200, { path: rel, tooLarge: true, sizeKb: st.size / 1024, text: '' });
      }
      let text = '';
      try { text = readFileSync(target, 'utf8'); }
      catch { return json(res, 200, { path: rel, binary: true, sizeKb: st.size / 1024, text: '' }); }
      // A NUL byte in the first block is the usual signal for a binary file.
      if (text.slice(0, 1024).includes('\u0000')) {
        return json(res, 200, { path: rel, binary: true, sizeKb: st.size / 1024, text: '' });
      }
      return json(res, 200, { path: rel, text, sizeKb: st.size / 1024, updatedAt: st.mtime.toISOString() });
    }],
  ]);

  return async function handleWorkspaceApi(req, res, path, method, url) {
    const exact = exactRoutes.get(`${method} ${path}`) ?? exactAnyMethodRoutes.get(path);
    if (exact) return await exact(req, res, url);

    if (path.startsWith('/api/tasks/')) {
      const taskRoute = TASK_ROUTE_RE.exec(path);
      if (taskRoute) {
        const decodedTask = safeDecodeURIComponent(taskRoute[1]);
        if (!decodedTask.ok || !decodedTask.value) return error(res, 400, 'Invalid task id.');
        const id = decodedTask.value, action = taskRoute[2];
        const task = tasks.list().find(t => t.id === id);
        if (!task) return error(res, 404, 'Task not found.');
        try {
          if (method === 'PATCH' && !action) return json(res, 200, tasks.put(await readJsonObject(req), id));
          if (method === 'DELETE' && !action) return json(res, 200, tasks.remove(id));
          if (method === 'POST' && action === 'run') {
            if (task.archived) return error(res, 400, 'Restore this task first.');
            void Promise.resolve(tasks.execute(id)).catch(err => console.error('[strata] task execute:', err));
            return json(res, 202, { accepted: true });
          }
          if (method === 'POST' && action === 'stop') { tasks.stop(id); return json(res, 200, { stopped: true }); }
        } catch (e) { return error(res, 400, e.message); }
      }
    }

    if ((method === 'DELETE' || method === 'PATCH') && path.startsWith('/api/skills/')) {
      const skillMatch = SKILL_ID_ROUTE_RE.exec(path);
      if (skillMatch) {
        const decodedSkill = safeDecodeURIComponent(skillMatch[1]);
        if (!decodedSkill.ok) return error(res, 400, 'Invalid skill id.');
        const skillId = decodedSkill.value;
        if (method === 'DELETE') {
          const skill = state.skillState.find(s => s.id === skillId);
          if (!skill) return error(res, 404, 'Skill not found.');
          const saved = store.get();
          const nextRemoved = Array.isArray(saved.removedSkills) ? [...saved.removedSkills] : [];
          if (skill.source === 'bundled') {
            if (!nextRemoved.includes(skill.id)) nextRemoved.push(skill.id);
          } else {
            const baseDir = skill.source === 'created' ? CREATED_SKILLS : skill.source === 'workspace' ? join(WORKSPACE, 'skills') : null;
            if (!baseDir) return error(res, 400, 'Only skills you added or wrote can be removed from this page.');
            const slug = skill.id.replace(SKILL_ID_PREFIX_RE, '');
            const targetDir = slug ? resolve(baseDir, slug) : '';
            const allowedRoot = resolve(baseDir);
            if (!slug || !targetDir || dirname(targetDir) !== allowedRoot) return error(res, 400, 'That skill folder cannot be removed safely.');
            if (existsSync(targetDir)) archiveSkillFolder(targetDir, join(store.DATA_DIR, SKILLS_REMOVED));
          }
          const nextPrefs = { ...(saved.skillPreferences ?? {}) };
          delete nextPrefs[skill.id];
          const nextEdits = { ...(saved.skillEdits ?? {}) };
          delete nextEdits[skill.id];
          store.update({ skillPreferences: nextPrefs, skillEdits: nextEdits, removedSkills: nextRemoved });
          state.skillState = state.skillState.filter(s => s.id !== skill.id);
          syncAgentSkills();
          hub.send('skills', state.skillState);
          return json(res, 200, state.skillState);
        }
        const body = await readJsonObject(req);
        const skillIdx = state.skillState.findIndex(s => s.id === skillId);
        if (skillIdx < 0) return json(res, 404, { error: 'Skill not found.' });
        let edit;
        try { edit = skillEdit(body); } catch (err) { return json(res, 400, { error: err.message }); }
        if (body.onlyIn != null && !state.workspaces.some(w => w.id === body.onlyIn)) return json(res, 400, { error: 'Choose an available workspace.' });
        const cur = state.skillState[skillIdx];
        const nextSkills = state.skillState.slice();
        nextSkills[skillIdx] = {
          ...cur,
          ...edit,
          enabled: body.enabled === undefined ? cur.enabled : !!body.enabled,
          // null clears the narrowing; a workspace id restricts to it.
          onlyIn: body.onlyIn === undefined ? (cur.onlyIn ?? null) : (body.onlyIn || null),
        };
        state.skillState = nextSkills;
        const skillPreferences = {};
        for (const s of state.skillState) skillPreferences[s.id] = { enabled: s.enabled, onlyIn: s.onlyIn };
        const savedEdits = store.get().skillEdits;
        store.update({ skillPreferences, skillEdits: { ...savedEdits, [skillId]: { ...savedEdits?.[skillId], ...edit } } });
        syncAgentSkills();
        hub.send('skills', state.skillState);
        return json(res, 200, state.skillState);
      }
    }

    if (method === 'GET' && path.startsWith('/api/chat/upload/')) {
      const uploadGet = UPLOAD_ID_ROUTE_RE.exec(path);
      if (uploadGet) {
        const img = uploads.image(uploadGet[1]);
        if (!img) return error(res, 404, 'That picture is no longer available.');
        res.writeHead(200, fileResponseHeaders(img.type, img.bytes.length));
        res.end(img.bytes);
        return undefined;
      }
    }

    if ((method === 'PATCH' || method === 'DELETE') && path.startsWith('/api/workspaces/')) {
      const decodedWs = safeDecodeURIComponent(path.slice('/api/workspaces/'.length));
      if (!decodedWs.ok || !decodedWs.value || decodedWs.value.includes('/')) return error(res, 400, 'Invalid workspace id.');
      const id = decodedWs.value;
      if (method === 'PATCH') {
        /* A workspace's name is only what the sidebar shows; its folder stays. */
        const body = await readJsonObject(req);
        const name = String(body.name ?? '').trim().slice(0, 80);
        if (!name) return error(res, 400, 'Type a name for this workspace.');
        const at = state.workspaces.findIndex(w => w.id === id);
        if (at < 0) return error(res, 404, 'That workspace is not in your list.');
        const next = state.workspaces.slice();
        next[at] = { ...next[at], name };
        state.workspaces = next;
        saveWorkspaces();
        return json(res, 200, state.workspaces[at]);
      }
      if (id === state.workspaces[0]?.id) {
        return error(res, 400, 'The first workspace cannot be removed.');
      }
      let removed = null;
      const kept = [];
      for (const w of state.workspaces) {
        if (w.id === id) { if (!removed) removed = w; }
        else kept.push(w);
      }
      state.workspaces = kept;
      saveWorkspaces();
      if (removed?.path && !kept.some((w) => w.path === removed.path)) {
        try { workspaceIndexManager.removeWorkspace(removed.path); } catch { /* best effort */ }
        try { cognitiveMemoryStore.forgetWorkspace?.(removed.path); } catch { /* best effort */ }
      }
      return json(res, 200, { ok: true });
    }

    return false;
  };
}
