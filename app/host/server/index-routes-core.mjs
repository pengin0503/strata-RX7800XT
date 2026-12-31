/**
 * Core API routes for the Strata host:
 * fonts, chats, SSE events, visual browser, cognitive memory, native engine/control,
 * health, setup, hardware, models, runtime, image models, engine, serving, and monitor.
 */
import { createWriteStream, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, statfsSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { randomUUID } from 'node:crypto';
import { Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { dirname, isAbsolute, join, resolve, sep } from 'node:path';
import { systemFonts } from './fonts.mjs';
import { openArtifact } from './artifacts.mjs';
import { saveSnapshot } from './snapshot.mjs';
import { migrateSetup } from './setup.mjs';
import { storeFailure } from './chat-store.mjs';
import { indexChat, removeChatIndex, searchChatIndex, syncChatIndex } from './chat-search.mjs';
import { benchmarkFilename, normalizeBenchmarkReport, sanitizeBenchmarkForCard } from './benchmark-card.mjs';
import { browseLocalModels, inspectLocalModelAsync } from './local-models.mjs';
import { CONTEXT_TOKENS, VARIANTS, localModels, variant } from './catalog.mjs';
import { checkUpdates, checkComponentUpdates, engineFirstRun } from './updates.mjs';
import { appVersionToShow } from './app-version.mjs';
import { nativeUnloadPlan } from './storage-check.mjs';
import { systemLocale } from './region.mjs';
import { readShellPrefs, writeShellPrefs } from './shell-prefs.mjs';
import { componentsDirectory } from './control-runtime.mjs';
import { listEngines, changeEngine } from './engine-library.mjs';
import { forbidden as acquisitionForbidden } from './acquisition.mjs';
import { executeVisualBrowserTool } from './visual-browser-tools.mjs';
import { chooseFolder, chooserUnavailable, typedFolder } from './folder-dialog.mjs';
import { fileResponseHeaders } from './chat-files.mjs';
import { InvalidJsonError, PayloadTooLargeError, error, json, readRaw, sameSecret } from './util.mjs';
import { isPathInsideRoot, readJsonObject, safeDecodeURIComponent, safeParseJsonObject, responseLifetime } from './index-static.mjs';
import { previewDesktopModel } from './desktop-model-picker.mjs';
import { modelLoadLog } from './model-load-log.mjs';
import { createGlimmerLauncher } from './glimmer-launcher.mjs';

const READ_ONLY_METHODS = new Set(['GET', 'OPTIONS']);
const ACTIVE_REQUEST_STATES = new Set(['queued', 'generating']);
const ENGINE_JOB_KINDS = new Set(['update-engine', 'install-engine-file']);

const CHATS_ROUTE_RE = /^\/api\/chats(?:\/([^/]+))?$/;
const DIGITS_ONLY_RE = /^\d+$/;
const VISUAL_BROWSER_STAGE_RE = /^\/api\/visual-browser\/stage\/([a-f0-9]{16,64})$/;
const BEARER_PREFIX_RE = /^Bearer\s+/i;
const DESKTOP_LOG_RE = /^desktop-.*\.log$/;
const ISO_COLON_DOT_RE = /[:.]/g;
const LOCAL_MODEL_EXT_RE = /\.(gguf|strata|mix1?)$/i;
const TUNE_PRESET_RE = /^\/api\/native\/tune\/presets\/([0-9a-f]{8,32})\/(apply|rename|delete|undo)$/;
const NATIVE_OP_DISMISS_RE = /^\/api\/native\/operations\/([a-z0-9-]+)\/dismiss$/;
const NATIVE_OP_CANCEL_RE = /^\/api\/native\/operations\/([a-z0-9-]+)\/cancel$/;
const NATIVE_INSTANCE_RE = /^\/api\/native\/instances\/([a-z0-9-]+)\/(unload|default)$/;
const NATIVE_SETTINGS_RE = /^\/api\/native\/models\/([a-z0-9_.-]+)\/settings$/;
const NATIVE_SETTINGS_FILE_RE = /^\/api\/native\/models\/([a-z0-9_.-]+)\/settings-file$/;
const NATIVE_CONFLICT_RE = /Finish|Unload|running|current operation/;
const MODEL_PROVIDER_ID_RE = /^\/api\/model-providers\/([a-zA-Z0-9-]+)$/;
const APP_DROP_ID_RE = /^\/api\/app\/drop\/([0-9a-f-]{36})$/;
const UNSAFE_FILENAME_RE = /[^A-Za-z0-9._-]/g;
const MULTI_DOT_RE = /\.{2,}/g;
const LEADING_DOTS_RE = /^\.+/;
const ENGINE_ARCHIVE_EXT_RE = /\.(tar\.gz|tgz|tar\.xz|zip)$/i;
const CTRL_CHARS_RE = /[\x00-\x1f\x7f]/g;
const IMAGE_MODEL_ACTION_RE = /^\/api\/image-models\/(q4|q5|q6|q8)\/(install|cancel)$/;
const MEDIA_JOB_CANCEL_RE = /^\/api\/media\/([a-z0-9-]+)\/cancel$/;
const RUNTIME_ACTION_RE = /^\/api\/runtime\/([^/]+)\/(unload|default)$/;
const MODEL_ROUTE_RE = /^\/api\/models\/([^/]+)(?:\/(install|cancel|load))?$/;
const SERVING_CANCEL_RE = /^\/api\/serving\/requests\/([^/]+)\/cancel$/;

const STAGE_PAGE_CSP = "sandbox allow-scripts allow-forms; default-src 'none'; img-src data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'";

export function createCoreApiRoutes(ctx) {
  const {
    HERE,
    ROOT,
    DIST,
    PORT,
    HOST,
    WORKSPACE,
    hub,
    store,
    chatStore,
    historyDb,
    uiResume,
    trackChatSave,
    helperRecords,
    modelProviders,
    withPictureAnswers,
    imageModels,
    mediaIntegration,
    control,
    appUi,
    appVersion,
    appUpdater,
    shellNotifier,
    shellState,
    native,
    agent,
    agentTools,
    visualBrowser,
    visualBrowserToken,
    activeVisualTurns,
    cognitiveMemoryToken,
    cognitiveMemoryStore,
    workspaceIndexManager,
    executeCognitiveMemoryTool,
    hardware,
    models,
    engine,
    monitor,
    serving,
    supervisor,
    runtimeModels,
    runtimeState,
    setupState,
    currentBackend,
    detectBackend,
    localShare,
    cloudflare,
    connector,
    chatFolders,
    nativeDrops,
    shutdown,
    state,
  } = ctx;
  const glimmerLauncher = createGlimmerLauncher({ dataDir: store?.DATA_DIR, rootDir: typeof ROOT === 'string' && ROOT ? resolve(ROOT, '..', '..') : process.cwd(), modelProviders });

  // Build the SQLite search index from the authoritative chat files at start.
  // Bounded so a large history does not delay the first HTTP response; saves
  // while the host runs keep the index current incrementally.
  let historyIndexReady = Promise.resolve();
  try {
    historyIndexReady = syncChatIndex(historyDb, chatStore, { limit: 64 }).catch(err => {console.warn('[strata] Chat history search index start-up sync failed:', err?.code);return null;});
    // Continue bounded batches between event-loop turns instead of leaving
    // every conversation beyond the startup cap permanently unsearchable.
    // A corrupt/unreadable entry must not create an endless retry loop.
    void historyIndexReady.then(async result=>{
      while(result&&(result.pending||result.stalePending)&&(result.indexed||result.removed)){
        await new Promise(resolve=>setImmediate(resolve));
        result=await syncChatIndex(historyDb,chatStore,{limit:64});
      }
    }).catch(err=>console.warn('[strata] Chat history search continuation failed:',err?.code));
  }
  catch (err) { console.warn('[strata] Chat history search index start-up sync failed:', err?.code); }

  const resolvedDefaultWorkspace = resolve(WORKSPACE);

  const resolveKnownWorkspace = (wsId, wsPath) => {
    if (wsId) return state.workspaces.find(w => w.id === wsId)?.path ?? WORKSPACE;
    if (typeof wsPath === 'string' && wsPath.trim()) {
      if (wsPath.includes('\0')) return null;
      const target = resolve(wsPath.trim());
      if (isPathInsideRoot(target, resolvedDefaultWorkspace)) return target;
      for (const w of state.workspaces) {
        if (isPathInsideRoot(target, resolve(w.path))) return target;
      }
      return null;
    }
    return WORKSPACE;
  };

  // The shell (and nothing else) holds the secret that lets it end the host or tell it which window is in use.
  const fromShell = (req) => {
    const token = process.env.STRATA_SHUTDOWN_TOKEN ?? '';
    return token.length >= 32 && sameSecret(req.headers['x-strata-shutdown'], token);
  };

  const nativeExactRoutes = new Map([
    ['GET /api/native', async (_req, res, url) => json(res, 200, await native.refresh(url.searchParams.get('refresh') === '1'))],
    ['PATCH /api/native', async (req, res) => json(res, 200, await native.configure(await readJsonObject(req)))],
    ['GET /api/native/ram-reserve', (_req, res) => json(res, 200, native.ramReserve())],
    ['POST /api/native/ram-reserve', async (req, res) => json(res, 200, native.saveRamReserve((await readJsonObject(req))?.gib))],
    ['GET /api/native/model-port', (_req, res) => json(res, 200, native.modelPort())],
    ['POST /api/native/model-port', async (req, res) => json(res, 200, native.saveModelPort((await readJsonObject(req))?.port ?? null))],
    ['GET /api/native/prompt-cache-spread', (_req, res) => json(res, 200, native.promptCacheSpread())],
    ['POST /api/native/prompt-cache-spread', async (req, res) => json(res, 200, native.savePromptCacheSpread((await readJsonObject(req))?.enabled ?? null))],
    ['GET /api/native/auto-load', (_req, res) => json(res, 200, native.autoLoad())],
    ['POST /api/native/auto-load', async (req, res) => json(res, 200, native.saveAutoLoad((await readJsonObject(req))?.enabled === true))],
    ['POST /api/native/directory', async (req, res) => json(res, 200, native.setDownloadDirectory((await readJsonObject(req)).directory))],
    /* Settings > Storage > Models folder: pick (or type) a folder, say what it means, then start the choice. Copying is Control's (strata models move). */
    ['POST /api/native/models-folder/plan', async (req, res) => {
      const typed = await typedFolder((await readJsonObject(req)).path, { isAbsolute });
      const picked = typed ? { path: typed } : await chooseFolder('Choose a folder for your models');
      if (picked.unavailable) { const u = chooserUnavailable(picked); return error(res, 501, u.message, { code: u.code }); }
      if (picked.cancelled) return json(res, 200, { cancelled: true });
      return json(res, 200, { plan: await native.planModelsFolder(picked.path) });
    }],
    ['POST /api/native/models-folder/start', async (req, res) => {
      const body = await readJsonObject(req);
      const result = await native.startModelsFolder({ folder: body.path, choice: body.choice, stopRunning: body.stopRunning === true });
      return json(res, result.id ? 202 : 200, result);
    }],
    ['GET /api/native/models-folder/interrupted', async (_req, res) => json(res, 200, { interrupted: await native.interruptedMove() })],
    ['POST /api/native/models-folder/resume', async (req, res) => {
      const body = await readJsonObject(req);
      return json(res, 202, await native.finishInterruptedMove({ stopRunning: body.stopRunning === true }));
    }],
    ['POST /api/native/models-folder/leave', async (_req, res) => json(res, 200, await native.leaveInterruptedMove())],
    ['POST /api/native/plan', async (req, res) => json(res, 200, await native.plan(await readJsonObject(req)))],
    ['POST /api/native/operations', async (req, res) => {
      if (state.storageChanging) return error(res, 409, 'Wait for the model folder check to finish.');
      const body = await readJsonObject(req);
      return json(res, 202, native.operation(body.kind, body.args));
    }],
    ['POST /api/native/engine-restart/dismiss', (_req, res) => json(res, 200, native.dismissRestart())],
    ['GET /api/native/logs', (_req, res) => json(res, 200, { logs: native.logs() })],
    ['POST /api/native/logs/save', (_req, res) => {
      /* Diagnostics to a file: the engine messages the app kept, failed operations, and the tail of each model's server log under Control.
         Written to the user's Downloads folder (the window cannot save a download); the path is returned to show. */
      const NL = '\n';
      const nowIso = new Date().toISOString();
      const snap = native.state();
      const lines = [`Strata diagnostics ${nowIso}`, `Version ${snap.version ?? 'unknown'}`, '', '== Engine messages =='];
      for (const l of native.logs()) lines.push(`${l.at} ${l.instanceId}: ${l.line}`);
      lines.push('', '== Operations ==');
      for (const j of snap.jobs) lines.push(`${j.startedAt} ${j.kind} ${j.state}${j.error ? `: ${j.error}` : ''}${j.details ? `${NL}  ${j.details}` : ''}`);
      try {
        const logs = join(dirname(componentsDirectory()), 'logs');
        const names = readdirSync(logs).filter(n => DESKTOP_LOG_RE.test(n)).sort();
        const crashAll = [];
        const runsAll = [];
        for (const n of names) {
          if (n.startsWith('desktop-crash-')) crashAll.push(n);
          else runsAll.push(n);
        }
        const crash = crashAll.slice(-3).reverse();
        const runs = runsAll.slice(-2).reverse();
        lines.push('', `== Desktop shell: window crash logs (${crash.length} newest) ==`);
        for (const n of crash) lines.push('', `-- ${n}`, readFileSync(join(logs, n), 'utf8'));
        lines.push('', `== Desktop shell: last lines of the newest ${runs.length} run logs ==`);
        for (const n of runs) lines.push('', `-- ${n}`, ...readFileSync(join(logs, n), 'utf8').split(NL).slice(-300));
      } catch { /* no desktop logs (not the Linux app, or no crash) */ }
      try {
        const runtime = process.env.STRATA_RUNTIME_DIR ?? join(dirname(componentsDirectory()), 'runtime');
        for (const name of readdirSync(runtime)) {
          if (name.endsWith('.server.log')) lines.push('', `== ${name} (last lines) ==`, ...readFileSync(join(runtime, name), 'utf8').split(NL).slice(-200));
        }
      } catch { /* no server logs yet */ }
      const folder = join(process.env.USERPROFILE ?? process.env.HOME ?? homedir(), 'Downloads');
      mkdirSync(folder, { recursive: true });
      const file = join(folder, `strata-diagnostics-${nowIso.replace(ISO_COLON_DOT_RE, '-').slice(0, 19)}.txt`);
      writeFileSync(file, lines.join(NL), 'utf8');
      return json(res, 200, { path: file });
    }],
    ['POST /api/native/local/preview', async (req, res) => {
      /* "Use a local GGUF": pick (or type) the folder or file (.gguf / .strata), and Control says what is in it. Nothing is copied or changed. */
      const {signal,cleanup}=responseLifetime(res);
      let target;
      try {
        const body=await readJsonObject(req);
        target=body.path;
        signal.throwIfAborted();
        const typed = await typedFolder(body.path, { isAbsolute, fileType: LOCAL_MODEL_EXT_RE });
        const picked = typed ? { path: typed } : await chooseFolder('Choose the folder that holds your GGUF files');
        signal.throwIfAborted();
        if (picked.unavailable) { const u = chooserUnavailable(picked); return error(res, 501, u.message, { code: u.code }); }
        if (picked.cancelled) return json(res, 200, { cancelled: true });
        signal.throwIfAborted();
        target = picked.path;
        const inspect = file => native.localPreview(file);
        const result = body.native === true
          ? { path: picked.path, preview: await inspect(picked.path) }
          : await previewDesktopModel(picked.path, inspect,{signal});
        signal.throwIfAborted();
        const issues = result.preview?.issues;
        if (issues?.length) modelLoadLog(store?.DATA_DIR, 'preview', picked.path, issues.join('\n'));
        return json(res, 200, result);
      } catch (err) {
        if(signal.aborted)return;
        modelLoadLog(store?.DATA_DIR, 'preview', target, err);
        throw err;
      }finally{cleanup();}
    }],
    ['GET /api/native/benchmark', (_req, res) => json(res, 200, native.benchmarkReport())],
    ['GET /api/benchmark/card', (req, res, url) => {
      if (!req.headers['x-strata-client']) return error(res, 403, 'Not allowed.');
      const report = normalizeBenchmarkReport(native.benchmarkReport());
      if (!report) return json(res, 200, { report: null, card: null, filename: 'Strata-Benchmark.png' });
      const opts = {
        showGpu: url.searchParams.get('showGpu') !== '0',
        showCpu: url.searchParams.get('showCpu') !== '0',
        showRam: url.searchParams.get('showRam') !== '0',
      };
      return json(res, 200, { report, card: sanitizeBenchmarkForCard(report, opts), filename: benchmarkFilename(report) });
    }],
    /* The auto-tuner's saved tunings (Strata Control's presets, shared with the Terminal). Starting a tune or a re-check is POST /api/native/operations with kind autotune / recheck. */
    ['GET /api/native/tune/status', async (_req, res, url) => json(res, 200, await native.tuneStatus({ model: url.searchParams.get('model'), resourceProfile: url.searchParams.get('resourceProfile') || undefined, vision: url.searchParams.get('vision') || undefined }))],
    ['GET /api/native/tune/effective', async (_req, res, url) => json(res, 200, await native.tuneEffective({ model: url.searchParams.get('model'), resourceProfile: url.searchParams.get('resourceProfile') || undefined, vision: url.searchParams.get('vision') || undefined }))],
    ['POST /api/native/tune/off', async (req, res) => { const body = await readJsonObject(req); return json(res, 200, await native.tuneOff({ model: body.model, resourceProfile: body.resourceProfile, vision: body.vision })); }],
    ['GET /api/native/tune/presets', async (_req, res) => json(res, 200, await native.tunePresets.list())],
    ['POST /api/native/tune/undo', async (req, res) => { const body = await readJsonObject(req); return json(res, 200, await native.tunePresets.undoFor({ model: body.model, resourceProfile: body.resourceProfile, vision: body.vision })); }],
  ]);

  const handleEngineChange = (action) => async (req, res) => {
    const { status, body } = await changeEngine(control, action, await readJsonObject(req), { modelsRunning: () => native.state().instances.length > 0 });
    if (status === 200) Promise.resolve(native.refresh?.(true)).catch(() => { /* the next poll reads it */ });
    return json(res, status, body);
  };

  // O(1) exact route dispatch tables built once at startup (preserves all routes, methods, status codes, and headers).
  const exactRoutes = new Map([
    ['POST /api/internal/memory/call', async (req, res) => {
      const supplied = String(req.headers.authorization ?? '').replace(BEARER_PREFIX_RE, '').trim();
      if (!sameSecret(supplied, cognitiveMemoryToken)) return error(res, 401, 'Unauthorized memory call.');
      const body = await readJsonObject(req);
      const turnCtx = (body.sessionId && activeVisualTurns.get(body.sessionId))
        ?? (state.latestVisualChatId && activeVisualTurns.get(state.latestVisualChatId))
        ?? { workspacePath: WORKSPACE };
      try {
        const out = executeCognitiveMemoryTool(String(body.name ?? ''), body.args ?? {}, turnCtx.workspacePath);
        return json(res, 200, out);
      } catch (e) {
        return error(res, 400, e.message ?? 'Memory tool failed.');
      }
    }],
    ['GET /api/memory', (_req, res, url) => {
      const wsPath = resolveKnownWorkspace(url.searchParams.get('workspaceId'), url.searchParams.get('workspacePath'));
      if (!wsPath) return error(res, 403, 'That folder is not in your workspaces.');
      const query = url.searchParams.get('query') ?? '';
      const rawLimit = Number(url.searchParams.get('limit'));
      const trimmedQuery = query.trim();
      const limit = Number.isFinite(rawLimit) && rawLimit > 0 ? Math.min(500, Math.floor(rawLimit)) : (trimmedQuery ? 20 : 50);
      const items = trimmedQuery
        ? cognitiveMemoryStore.recall({ query, workspacePath: wsPath, limit, touch: false })
        : cognitiveMemoryStore.list({ workspacePath: wsPath, includeAllWorkspaces: url.searchParams.get('all') === '1', limit });
      return json(res, 200, { memories: items });
    }],
    ['POST /api/memory', async (req, res) => {
      const body = await readJsonObject(req);
      const wsPath = resolveKnownWorkspace(body.workspaceId, body.workspacePath);
      if (!wsPath) return error(res, 403, 'That folder is not in your workspaces.');
      try {
        const out = cognitiveMemoryStore.remember({
          title: body.title,
          content: body.content,
          kind: body.kind ?? 'convention',
          scope: body.scope ?? 'workspace',
          workspacePath: wsPath,
          tags: body.tags ?? [],
          citedFiles: body.citedFiles ?? [],
          source: 'user',
        });
        return json(res, 201, out);
      } catch (e) {
        return error(res, 400, e.message ?? 'Could not save memory.');
      }
    }],
    ['POST /api/workspace-search', async (req, res) => {
      const body = await readJsonObject(req);
      const wsPath = resolveKnownWorkspace(body.workspaceId, body.workspacePath);
      if (!wsPath) return error(res, 403, 'That folder is not in your workspaces.');
      try {
        const out = workspaceIndexManager.searchWorkspace({
          workspacePath: wsPath,
          query: body.query,
          pathFilter: body.pathFilter ?? null,
          limit: body.limit ?? 8,
          blockedFolders: agentTools.profileView().blockedFolders ?? [],
        });
        return json(res, 200, out);
      } catch (e) {
        return error(res, 400, e.message ?? 'Workspace search failed.');
      }
    }],
    ['GET /api/model-providers', (_req, res) => json(res, 200, withPictureAnswers(modelProviders.list()))],
    ['POST /api/model-providers/discover', async (req, res) => {
      const body = await readJsonObject(req);
      const controller = new AbortController();
      const onClose = () => { if (!res.writableEnded) controller.abort(); };
      res.on('close', onClose);
      try { return json(res, 200, await modelProviders.discover(body, controller.signal)); }
      catch (err) {
        if (res.writableEnded || res.destroyed) return undefined;
        return error(res, 400, err?.name === 'TimeoutError' ? 'The model API timed out. Check the address and try again.' : (err?.message ?? 'Discovery failed.'));
      } finally {
        res.off('close', onClose);
      }
    }],
    ['POST /api/model-providers', async (req, res) => {
      try { return json(res, 200, withPictureAnswers(modelProviders.save(await readJsonObject(req)))); }
      catch (err) { return error(res, 400, err.message); }
    }],
    // --- Muse Glimmer 1.5-30B (RX 7800 XT local GPU server: DFlash-2 + 256K Q8_0 + LoRAs) ---------
    ['GET /api/glimmer/status', async (_req, res) => {
      try { return json(res, 200, await glimmerLauncher.status()); }
      catch (err) { return error(res, 500, err?.message ?? 'Glimmer status failed.'); }
    }],
    ['POST /api/glimmer/start', async (req, res) => {
      try { return json(res, 200, await glimmerLauncher.start(await readJsonObject(req))); }
      catch (err) { return error(res, 400, err?.message ?? 'Failed to start Muse Glimmer.'); }
    }],
    ['POST /api/glimmer/register', async (req, res) => {
      try {
        const { managedPid } = await readJsonObject(req);
        return json(res, 200, await glimmerLauncher.register(managedPid));
      } catch (err) { return error(res, 409, err?.message ?? 'Glimmer register failed.'); }
    }],
    ['POST /api/glimmer/cancel', async (req, res) => {
      try {
        const { id } = await readJsonObject(req);
        return json(res, 200, await glimmerLauncher.cancel(id));
      } catch (err) { return error(res, 409, err?.message ?? 'Glimmer cancel failed.'); }
    }],
    ['POST /api/glimmer/stop', async (_req, res) => {
      try { return json(res, 200, await glimmerLauncher.stop()); }
      catch (err) { return error(res, 400, err?.message ?? 'Failed to stop Muse Glimmer.'); }
    }],
    ['POST /api/glimmer/lora', async (req, res) => {
      try {
        const body = await readJsonObject(req);
        if (body.index === '' || body.index === null || body.scale === '' || body.scale === null)
          return error(res, 400, 'LoRA index and scale must be numeric.');
        const index = Number(body.index ?? 0);
        const scale = Number(body.scale ?? 1.0);
        if (!Number.isInteger(index) || index < 0) return error(res, 400, 'LoRA index must be a non-negative integer.');
        if (!Number.isFinite(scale) || scale < 0 || scale > 2) return error(res, 400, 'LoRA scale must be between 0 and 2.');
        return json(res, 200, await glimmerLauncher.updateLoraScale(index, scale));
      } catch (err) { return error(res, 400, err?.message ?? 'Failed to update LoRA scale.'); }
    }],
    ['POST /api/artifacts/open', async (req, res) => {
      const body = await readJsonObject(req, 30 * 1024 * 1024);
      try { return json(res, 200, await openArtifact(body, { examplesDir: join(ROOT, 'public', 'examples'), previewsDir: join(store.HOME, 'previews') })); }
      catch (e) { if (e?.status === 400) return error(res, 400, e.message); throw e; }
    }],
    // --- Strata Control: what the installed app runs on, and what it will not do ---------------------
    ['GET /api/control/status', async (_req, res) => {
      const engineInfo = control ? await control.engine().catch(e => ({ usable: false, notice: e.message })) : null;
      // the first start copies the engine that came with the app (about a minute): say so instead of "no engine"
      if (engineInfo && !engineInfo.usable && !state.bundledEngineSettled) engineInfo.notice = 'The engine that came with the app is being set up. This takes a minute the first time.';
      const shapeEngines = Array.isArray(engineInfo?.shapes)
        ? engineInfo.shapes.map(s => ({ shape: s.shape, component: s.component, usable: s.usable === true, version: s.engine?.version ?? null, backend: s.engine?.backend ?? null }))
        : [];
      const anyUsableEngine = Boolean(engineInfo?.usable) || shapeEngines.some(s => s.usable);
      return json(res, 200, {
        packaged: process.env.STRATA_PACKAGED === '1',
        control: control ? { dir: control.control.dir, python: control.control.python, version: control.version, bundle: control.control.bundle } : null,
        engine: engineInfo,
        shapeEngines,
        anyUsableEngine,
        engineSetup: !state.bundledEngineSettled,
        componentsDir: componentsDirectory(),
        acquisition: { forbidden: acquisitionForbidden(), env: process.env.STRATA_NO_ACQUIRE ?? null },
      });
    }],
    // Which window the person is using: the page shows "Quit Strata" in browser mode only.
    ['GET /api/app/mode', (_req, res) => json(res, 200, appUi.state())],
    ['POST /api/app/quit', (req, res) => {
      if (!req.headers['x-strata-client']) return error(res, 403, 'Not allowed.');
      const verdict = appUi.quit();
      return verdict.ok ? json(res, verdict.status, { stopping: true }) : error(res, verdict.status, verdict.error);
    }],
    // The shell: the window process registers its updater; or the window could not run and everything moves to a browser tab.
    ['POST /api/control/ui', async (req, res) => {
      if (!fromShell(req)) return error(res, 403, 'Not allowed.');
      const body = await readJsonObject(req);
      try {
        if (body.bridge) appUi.setBridge(body.bridge);
        if (body.mode === 'browser') return json(res, 200, await appUi.switchToBrowser({ url: `http://127.0.0.1:${PORT}/`, reason: body.reason, notice: typeof body.notice === 'string' ? body.notice.slice(0, 300) : '', openPage: body.open !== false }));
        if (body.open === true) return json(res, 200, { ...appUi.state(), opened: await appUi.openPage(`http://127.0.0.1:${PORT}/`) });
        return json(res, 200, appUi.state());
      } catch (err) { return error(res, 400, err.message); }
    }],
    // The shell asks for a clean stop (engines this app started are stopped through Control) before it ends the process.
    ['POST /api/control/shutdown', (req, res) => {
      if (!fromShell(req)) return error(res, 403, 'Not allowed.');
      json(res, 202, { stopping: true });
      setImmediate(() => void shutdown());
      return;
    }],
    // Files dropped on the app window (Linux, macOS): the shell hands over the paths, the page fetches each file once (native-drop.mjs).
    ['POST /api/app/drop', async (req, res) => {
      if (!fromShell(req)) return error(res, 403, 'Not allowed.');
      try { return json(res, 200, { files: await nativeDrops.add((await readJsonObject(req)).paths) }); }
      catch (err) { return error(res, 400, err.message); }
    }],
    ['GET /api/setup', (_req, res) => json(res, 200, setupState())],
    ['GET /api/engine/first-run', async (_req, res) => {
      if (!control?.updateCheck) return json(res, 200, { status: 'unavailable', gpus: [] });
      const info = await engineFirstRun({ control, gpus: hardware.cachedHardware()?.gpus ?? [] });
      try { let at = componentsDirectory(); while (at && !existsSync(at) && dirname(at) !== at) at = dirname(at); const f = statfsSync(at); const freeBytes = Number(f.bavail) * Number(f.bsize); if (Number.isFinite(freeBytes) && freeBytes >= 0) info.freeBytes = freeBytes; } catch { /* unknown: no warning */ }
      return json(res, 200, info);
    }],
    ['GET /api/engines', async (_req, res) => {
      const { status, body } = await listEngines(control);
      return json(res, status, body);
    }],
    ['POST /api/engines/use', handleEngineChange('use')],
    ['POST /api/engines/remove', handleEngineChange('remove')],
    ['GET /api/engine/job', (_req, res) => {
      // The newest engine download / file install, read without waiting for the native snapshot to connect (the first-run card needs it before that).
      const jobs = native.state().jobs;
      let job = null;
      for (let i = jobs.length - 1; i >= 0; i--) {
        if (ENGINE_JOB_KINDS.has(jobs[i].kind)) { job = jobs[i]; break; }
      }
      return json(res, 200, { job });
    }],
    ['POST /api/engine/from-file', async (req, res) => {
      // The person chose an engine package in the page (the offline path). The bytes come here; Control checks and installs them.
      const rawName = String(req.headers['x-file-name'] ?? 'engine.tar.gz').replace(UNSAFE_FILENAME_RE, '_').replace(MULTI_DOT_RE, '_').slice(-120);
      const name = rawName.replace(LEADING_DOTS_RE, '') || 'engine.tar.gz';
      if (!ENGINE_ARCHIVE_EXT_RE.test(name)) return error(res, 400, 'This is not a Strata engine package. Choose the .tar.gz or .zip file from the release page.');
      const folder = join(store.DATA_DIR, 'incoming-engine');
      mkdirSync(folder, { recursive: true, mode: 0o700 });
      const target = join(folder, `${Date.now()}-${randomUUID().slice(0, 8)}-${name}`);
      const MAX_ENGINE_UPLOAD_BYTES = 4 * 1024 * 1024 * 1024;
      let received = 0;
      const limiter = new Transform({
        transform(chunk, _enc, cb) {
          received += chunk.length;
          if (received > MAX_ENGINE_UPLOAD_BYTES) cb(new PayloadTooLargeError('Engine package exceeds maximum allowed size.'));
          else cb(null, chunk);
        },
      });
      try {
        await pipeline(req, limiter, createWriteStream(target, { mode: 0o600 }));
        return json(res, 202, native.operation('install-engine-file', { path: target }));
      } catch (err) {
        try { rmSync(target, { force: true }); } catch { /* best effort */ }
        if (err instanceof PayloadTooLargeError || err?.code === 'payload-too-large') {
          return error(res, 413, err.message);
        }
        throw err;
      }
    }],
    ['GET /api/updates/check', async (_req, res) => {
      if (control?.updateCheck) return json(res, 200, await checkComponentUpdates({ control, appUpdater, appVersion: process.env.STRATA_APP_VERSION || null }));
      const ns = native.state();
      return json(res, 200, await checkUpdates({ appVersion: appVersionToShow(setupState().app.version, ns.version), engineVersion: ns.available ? (ns.installed?.engine?.version ?? null) : (await engine.config()).engine.version }));
    }],
    ['POST /api/setup/step', async (req, res) => {
      const body = await readJsonObject(req);
      const s = store.get();
      const step = Math.max(1, Math.min(4, migrateSetup({ step: body.step, flowVersion: body.flowVersion }).step));
      const safeChoices = body.choices && typeof body.choices === 'object' && !Array.isArray(body.choices) ? body.choices : {};
      const prevHistory = Array.isArray(s.setup.history) ? s.setup.history : [];
      store.update({
        setup: { ...s.setup, flowVersion: 2, complete: false, step, dismissed: !!body.dismissed, choices: { ...s.setup.choices, ...safeChoices }, history: [...prevHistory, { step, at: new Date().toISOString() }].slice(-50) },
      });
      const next = setupState();
      hub.send('setup', next);
      return json(res, 200, next);
    }],
    ['POST /api/setup/complete', (_req, res) => {
      const s = store.get();
      if (!models.library().loaded && !native.hasLive()) return error(res, 409, 'Load a model before completing setup.');
      store.update({ setup: { ...s.setup, dismissed: false, complete: true, flowVersion: 2, step: 4, completedAt: new Date().toISOString() } });
      const next = setupState();
      hub.send('setup', next);
      return json(res, 200, next);
    }],
    // --- models -------------------------------------------------------------
    ['GET /api/local-models/browse', (_req, res, url) => {
      const shortcuts = [{ name: 'Model directory', path: store.MODELS_DIR }, { name: 'Home', path: process.env.USERPROFILE ?? process.env.HOME }].filter(s => s.path);
      try { return json(res, 200, { ...browseLocalModels(url.searchParams.get('directory')??store.MODELS_DIR,{offset:Number(url.searchParams.get('offset')??0),query:url.searchParams.get('query')??''}), shortcuts }); }
      catch (err) { return error(res, 400, err.message); }
    }],
    ['POST /api/local-models/inspect', async (req, res) => {
      const {signal,cleanup}=responseLifetime(res);
      try { const body = await readJsonObject(req); const preview=await inspectLocalModelAsync(body.path,{signal}); signal.throwIfAborted(); return json(res, 200, preview); }
      catch (err) { if(!signal.aborted)return error(res, 400, err.message); }finally{cleanup();}
    }],
    ['POST /api/local-models', async (req, res) => {
      const {signal,cleanup}=responseLifetime(res);
      try {
        const body=await readJsonObject(req);
        signal.throwIfAborted();
        if (state.storageChanging) return error(res, 409, 'Wait for the model folder check to finish.');
        const preview=await inspectLocalModelAsync(body.path,{signal});
        signal.throwIfAborted();
        if(state.storageChanging)return error(res,409,'Wait for the model folder check to finish.');
        const previous=variant(preview.variant.id);
        if (body.name !== undefined) {
          if (typeof body.name !== 'string' || !body.name.trim() || body.name.length > 160) return error(res, 400, 'Enter a display name up to 160 characters.');
          preview.variant.name = body.name.replace(CTRL_CHARS_RE, ' ').trim();
          if (!preview.variant.name) return error(res, 400, 'Enter a display name.');
          preview.variant.label = `${preview.variant.name} · ${preview.variant.quant}`;
        }
        if (previous && runtimeModels.hasVariant(previous.id) && JSON.stringify(previous.local) !== JSON.stringify(preview.variant.local)) return error(res, 409, 'Unload this local model before replacing its file reference.');
        localModels.add(preview);
        return json(res, 200, { library: runtimeModels.libraryState(models.localModelAdded()), variantId: preview.variant.id });
      } catch (err) { if(!signal.aborted)return error(res, 400, err.message); }finally{cleanup();}
    }],
    ['POST /api/storage/models-directory', async (req, res) => {
      const body = await readJsonObject(req);
      let directory;
      try { directory = store.validateModelsDirectory(body.directory); }
      catch (err) { return error(res, 400, err.message); }
      const changed = directory !== store.MODELS_DIR;
      const instances = runtimeState().instances;
      const nativeSnap = native.state();
      if (state.storageChanging || state.modelOperations || models.directoryBusy() || imageModels.busy() || nativeSnap.jobs.some(j => j.state === 'running')) return error(res, 409, 'Finish or cancel model downloads and loading before changing the folder.');
      if (serving.state().requests.some(r => ACTIVE_REQUEST_STATES.has(r.state))) return error(res, 409, 'Finish or cancel model requests before changing the folder.');
      if (changed && instances.length && body.unload !== true) return error(res, 409, 'Unload the current models before changing the folder.');
      const nativePlan = nativeUnloadPlan({ changed, unload: body.unload, instances: nativeSnap.instances });
      if (nativePlan.refuse) return error(res, 409, nativePlan.refuse);
      for (const id of nativePlan.ids) await native.unload(id);
      state.storageChanging = true;
      try {
        if (changed) {
          if (models.REAL) await models.unload();
          else for (const instance of instances) runtimeModels.unload(instance.id);
          store.changeModelsDirectory(directory);
          engine.markStopped(); monitor.idle('Model directory changed');
        }
        models.init(hub);
        const images = await imageModels.rescan(changed);
        const hw = await hardware.detect({ force: true });
        const library = runtimeModels.libraryState(models.library());
        hub.send('models', library); hub.send('setup', setupState()); hub.send('engine', await engine.config());
        return json(res, 200, { library, imageModels: images, runtime: runtimeState(), hardware: hw, setup: setupState() });
      } catch (err) { return error(res, 400, err.message); }
      finally { state.storageChanging = false; hub.send('models', models.library()); hub.send('setup', setupState()); }
    }],
    ['GET /api/image-models', (_req, res) => json(res, 200, imageModels.library())],
    ['PATCH /api/image-models', async (req, res) => {
      const body = await readJsonObject(req);
      return json(res, 200, imageModels.select(body.selected));
    }],
    ['POST /api/image-models/apply', (_req, res) => json(res, 200, imageModels.apply())],
    ['GET /api/media/config', (_req, res) => mediaIntegration?.enabled
      ? json(res, 200, mediaIntegration.catalog())
      : error(res, 404, 'Media integration is disabled.')],
    ['GET /api/media/jobs', (_req, res) => mediaIntegration?.enabled
      ? json(res, 200, mediaIntegration.snapshot())
      : error(res, 404, 'Media integration is disabled.')],
    ['POST /api/media/start', async (req, res) => {
      if (!mediaIntegration?.enabled) return error(res, 404, 'Media integration is disabled.');
      const body = await readJsonObject(req);
      const result = await mediaIntegration.start(body);
      return json(res, result.ok ? 200 : 400, result);
    }],
    ['GET /api/media/models', (_req, res) => {
      if (!mediaIntegration?.enabled) return error(res, 404, 'Media integration is disabled.');
      const c = mediaIntegration.catalog();
      return json(res, 200, {
        enabled: c.enabled, models: c.models, backends: c.backends,
        rxCapMib: c.rxCapMib, rtxCapMib: c.rtxCapMib, ramMib: c.ramMib,
        diskFreeMib: c.diskFreeMib, swapBytes: c.swapBytes,
        downloadEnabled: c.downloadEnabled,
        verifiedAt: c.verifiedAt, verifiedSources: c.verifiedSources,
        downloadStates: c.downloadStates,
      });
    }],
    ['POST /api/media/models/check-fit', async (req, res) => {
      if (!mediaIntegration?.enabled) return error(res, 404, 'Media integration is disabled.');
      const body = await readJsonObject(req);
      const { swapBytes: _ignoreSwap, diskFreeMib: _ignoreDisk, ...safeBody } = body ?? {};
      return json(res, 200, mediaIntegration.checkFit(safeBody));
    }],
    ['POST /api/media/download-state', async (req, res) => {
      if (!mediaIntegration?.enabled) return error(res, 404, 'Media integration is disabled.');
      const body = await readJsonObject(req);
      const result = mediaIntegration.setDownloadState(body.modelId, body.quant ?? '', body);
      return json(res, result.ok ? 200 : 400, result);
    }],
    ['GET /api/runtime', (_req, res) => json(res, 200, runtimeState())],
    ['POST /api/runtime/plan', async (req, res) => json(res, 200, runtimeModels.plan(await readJsonObject(req)))],
    ['POST /api/runtime/load', async (req, res) => {
      const body = await readJsonObject(req);
      const checked = await engine.validate({ ...body.config, variantId: body.variantId });
      if (state.storageChanging) return error(res, 409, 'Wait for the model folder check to finish.');
      if (!checked.ok) return error(res, 400, checked.issues.filter(i => i.level === 'error').map(i => i.message).join(' '));
      if (models.REAL) return error(res, 409, 'This native host supports one model on automatic GPU placement.');
      try {
        const plan = runtimeModels.plan(body);
        if (!plan.allowed) return error(res, 409, 'This model does not fit the selected setup.');
        for (const instance of native.state().instances) await native.unload(instance.id);
        return json(res, 200, runtimeModels.load(body));
      } catch (err) { return error(res, 409, err.message); }
    }],
    ['GET /api/models', (_req, res) => json(res, 200, runtimeModels.libraryState(models.library()))],
    ['POST /api/models/unload', async (_req, res) => {
      const defaultId = !models.REAL ? runtimeModels.state().defaultId : null;
      if (defaultId) { runtimeModels.unload(defaultId); return json(res, 200, runtimeModels.libraryState(models.library())); }
      const lib = await models.unload({ onPhase: () => monitor.idle('Model unloaded') });
      engine.markStopped();
      hub.send('engine', await engine.config());
      return json(res, 200, runtimeModels.libraryState(lib));
    }],
    // --- engine -------------------------------------------------------------
    ['GET /api/engine', async (_req, res) => json(res, 200, await engine.config())],
    ['PATCH /api/engine', async (req, res) => {
      const body = await readJsonObject(req);
      const checked = await engine.validate(body);
      if (!checked.ok) return error(res, 400, checked.issues.filter(i => i.level === 'error').map(i => i.message).join(' '));
      const cfg = await engine.patch(body);
      if (body.beginner?.contextLength) {
        monitor.setContextMax(CONTEXT_TOKENS[body.beginner.contextLength] ?? 32768);
      }
      return json(res, 200, cfg);
    }],
    ['POST /api/engine/restart', async (_req, res) => {
      monitor.idle('Engine restarting');
      const cfg = await engine.restart();
      monitor.setModel(store.get().loaded);
      return json(res, 200, cfg);
    }],
    ['POST /api/engine/reset', async (_req, res) => json(res, 200, await engine.reset())],
    ['POST /api/engine/validate', async (req, res) => {
      const body = await readJsonObject(req);
      return json(res, 200, await engine.validate(body ?? {}));
    }],
    ['GET /api/engine/status', (_req, res) => json(res, 200, supervisor.status())],
    ['GET /api/engine/logs', (_req, res, url) => {
      const rawLimit = Number(url.searchParams.get('limit') ?? 200);
      const limit = Number.isFinite(rawLimit) && rawLimit > 0 ? Math.min(5000, Math.floor(rawLimit)) : 200;
      return json(res, 200, {
        logs: supervisor.logs(limit),
        status: supervisor.status(),
      });
    }],
    ['POST /api/engine/stop', async (_req, res) => {
      const status = await supervisor.stop();
      store.update({ loaded: null });
      monitor.idle('Model unloaded');
      engine.markStopped();
      hub.send('engine', await engine.config());
      hub.send('models', models.library());
      return json(res, 200, status);
    }],
    ['GET /api/engine/export', async (_req, res) => json(res, 200, await engine.exportConfig())],
    // --- serving ------------------------------------------------------------
    ['GET /api/serving/tunnel', async (_req, res) => json(res, 200, await cloudflare.inspect())],
    ['POST /api/serving/tunnel', async (req, res) => {
      try {
        const body = await readJsonObject(req);
        if (body.action === 'stop') await cloudflare.stop();
        else if (body.action === 'start') await cloudflare.start(body);
        else if (body.action === 'prepare') await cloudflare.prepare();
        else throw new Error('Unknown tunnel action.');
        return json(res, 200, serving.state());
      } catch (e) { return error(res, 400, e.message); }
    }],
    ['POST /api/monitor/snapshot', async (req, res) => {
      try { const body = await readJsonObject(req, 25 * 1024 * 1024); return json(res, 200, await saveSnapshot(body.data)); }
      catch (e) { return error(res, 400, e.message); }
    }],
    ['POST /api/serving/share', async (req, res) => {
      try {
        const body = await readJsonObject(req);
        if (body.enabled === true) await localShare.start();
        else await localShare.stop();
        return json(res, 200, serving.state());
      } catch (e) { return error(res, 400, e.message); }
    }],
    ['GET /api/serving', (_req, res) => json(res, 200, serving.state())],
    ['PATCH /api/serving', async (req, res) => {
      const body = await readJsonObject(req);
      return json(res, 200, serving.patch(body));
    }],
  ]);

  const exactAnyMethodRoutes = new Map([
    ['/api/events', (_req, res, url) => hub.add(res, { monitorDelta: url.searchParams.get('monitor') === 'delta' })],
    ['/api/health', (_req, res) => json(res, 200, {
      ok: true,
      uptimeSec: Math.round(process.uptime()),
      backend: currentBackend(),
      engine: supervisor.status(),
      clients: hub.size,
    })],
    ['/api/hardware', async (_req, res, url) => {
      const force = url.searchParams.get('reprobe') === '1';
      const hw = await hardware.detect({ force });
      if (force) monitor.init(hub, hw);
      return json(res, 200, hw);
    }],
    ['/api/monitor', (_req, res, url) => {
      monitor.watch();
      if (url.searchParams.get('drives') === '1') monitor.watchDrives();
      if (url.searchParams.get('monitor') === 'delta') return json(res, 200, hub.monitorSnapshot(monitor.snapshot()));
      return json(res, 200, monitor.snapshot());
    }],
  ]);

  const handleCoreApi = async function handleCoreApi(req, res, path, method, url) {
    if (path === '/api/fonts' && method === 'GET') return json(res, 200, await systemFonts());

    // --- SQLite conversation history fast search (upstream v0.2.45) ----------
    if (path === '/api/chats/search' && method === 'GET') {
      if (!req.headers['x-strata-client']) return error(res, 403, 'Not allowed.');
      const q = url.searchParams.get('q') ?? '';
      const limit = url.searchParams.get('limit');
      await historyIndexReady;
      return json(res, 200, { results: searchChatIndex(historyDb, q, { limit: limit ? Number(limit) : undefined, allowId: id=>chatStore.has(id) }) });
    }

    // --- persistent UI resume journal (Web UI R4): unsent drafts and location.
    if (path === '/api/ui-resume') {
      if (req.headers['x-strata-client'] !== 'ui') return error(res, 403, 'Not allowed.');
      if (method !== 'GET' && method !== 'PUT') return error(res, 405, 'Method not allowed.');
      const profile = req.headers['x-strata-window'];
      try {
        const edit = method === 'PUT' ? JSON.parse((await readRaw(req, 400 * 1024)).toString('utf8') || 'null') : undefined;
        return json(res, 200, uiResume(profile, edit));
      } catch (e) {
        const failure = (e instanceof SyntaxError || e instanceof InvalidJsonError)
          ? { status: 400, message: 'The request must be JSON.', code: 'bad-json' }
          : storeFailure(e);
        return error(res, failure.status, failure.message, { code: failure.code });
      }
    }

    // --- chats: one file each in the data folder -----------------------------
    // Not held back by a model folder move: saving a chat has nothing to do with the models. A page must name itself (x-strata-client), which
    // a web page from another site cannot do without the browser asking the host first.
    if (path === '/api/chats' || path.startsWith('/api/chats/')) {
      const chatsRoute = CHATS_ROUTE_RE.exec(path);
      if (chatsRoute) {
        if (!req.headers['x-strata-client']) return error(res, 403, 'Not allowed.');
        let id = null;
        if (chatsRoute[1]) {
          const decodedId = safeDecodeURIComponent(chatsRoute[1]);
          if (!decodedId.ok) return error(res, 400, 'That is not a chat id.', { code: 'bad-id' });
          id = decodedId.value;
        }
        const from = typeof req.headers['x-strata-window'] === 'string' ? req.headers['x-strata-window'].slice(0, 64) : null;
        try {
          if (!id && method === 'GET') return json(res, 200, chatStore.list());
          if (id === 'import' && method === 'POST') {
            const result = await trackChatSave(async () => {
              const body = safeParseJsonObject((await readRaw(req, 512 * 1024 * 1024)).toString('utf8') || '{}');
              if (!body) throw new InvalidJsonError('Body must be a JSON object');
              return chatStore.importMany(body.sessions);
            });
            for (const imported of result.imported) {
              const text = await chatStore.read(imported);
              if (text) indexChat(historyDb, imported, text,{sourceIdentity:chatStore.identity(imported)});
            }
            for (const imported of result.imported) hub.send('chats', { id: imported, rev: chatStore.rev(imported), from });
            return json(res, 200, result);
          }
          if (id && method === 'GET') {
            const text = await chatStore.read(id);
            if (text === null) return error(res, 404, 'No such chat.', { code: 'not-found' });
            const buf = Buffer.from(text, 'utf8');
            res.writeHead(200, { 'content-type': 'application/json; charset=utf-8', 'content-length': buf.byteLength, 'cache-control': 'no-store' });
            res.end(buf);
            return undefined;
          }
          if (id && method === 'PUT') {
            const saved = await trackChatSave(async () => {
              const text = (await readRaw(req, 256 * 1024 * 1024)).toString('utf8');
              const base = req.headers['x-strata-base-rev'];
              const saveMode = req.headers['x-strata-save-mode'];
              return chatStore.save(id, text, { baseRev: typeof base === 'string' && DIGITS_ONLY_RE.test(base) ? Number(base) : null, durable: saveMode !== 'checkpoint',returnIndexText:true });
            });
            try {
              const text=saved.indexText;
              if(text&&chatStore.rev(id)===saved.rev)indexChat(historyDb,id,text,{sourceIdentity:chatStore.identity(id)});
            } catch (indexErr) { console.warn('[strata] Chat search index update failed:', indexErr?.code); }
            hub.send('chats', { id, rev: saved.rev, from });
            return json(res, 200, saved);
          }
          if (id && method === 'DELETE') {
            const removed = await trackChatSave(() => chatStore.remove(id));
            removeChatIndex(historyDb, id);
            try { helperRecords.forget(id); } catch (err) { console.warn('[strata] Could not remove helper history:', err.code); }
            void Promise.resolve().then(() => agent.forget(id)).catch(() => { /* best-effort cleanup */ });
            hub.send('chats', { id, deleted: true, from });
            return json(res, 200, removed);
          }
        } catch (e) {
          const failure = (e instanceof PayloadTooLargeError || e?.code === 'payload-too-large') ? { status: 413, message: e.message || 'Request body too large.', code: 'payload-too-large' } : (e instanceof SyntaxError || e instanceof InvalidJsonError) ? { status: 400, message: e.message || 'The request must be JSON.', code: 'bad-json' } : storeFailure(e);
          return error(res, failure.status, failure.message, { code: failure.code });
        }
        return error(res, 405, 'Method not allowed.');
      }
    }

    if (state.storageChanging && !READ_ONLY_METHODS.has(method)) return error(res, 409, 'Wait for the model folder check to finish.');

    const exact = exactRoutes.get(`${method} ${path}`) ?? exactAnyMethodRoutes.get(path);
    if (exact) return await exact(req, res, url);

    if (path.startsWith('/api/visual-browser')) {
      if (method === 'GET' && path.startsWith('/api/visual-browser/stage/')) {
        const stageMatch = VISUAL_BROWSER_STAGE_RE.exec(path);
        if (stageMatch) {
          const page = visualBrowser.getStagePage(stageMatch[1]);
          if (!page) return error(res, 404, 'No staged preview page.');
          const htmlBuf = Buffer.from(page.html, 'utf8');
          res.writeHead(200, {
            'content-type': 'text/html; charset=utf-8',
            'content-length': htmlBuf.byteLength,
            'cache-control': 'no-store',
            'content-security-policy': STAGE_PAGE_CSP,
            'cross-origin-opener-policy': 'same-origin',
            'referrer-policy': 'no-referrer',
          });
          res.end(htmlBuf);
          return undefined;
        }
      }
      if (path === '/api/visual-browser/state' && method === 'GET') {
        const sid = url.searchParams.get('sessionId') || '';
        return json(res, 200, { state: sid ? visualBrowser.getState(sid) : null, available: visualBrowser.available() });
      }
      if (path === '/api/visual-browser/viewport' && method === 'POST') {
        const body = await readJsonObject(req);
        const sid = String(body.sessionId ?? '').trim();
        if (!sid) return error(res, 400, 'Missing sessionId.');
        const out = await visualBrowser.setViewport(sid, { preset: body.preset ?? 'desktop' });
        return json(res, 200, { state: visualBrowser.getState(sid), snapshot: out.snapshot });
      }
      if (path === '/api/visual-browser/close' && method === 'POST') {
        const body = await readJsonObject(req);
        const sid = String(body.sessionId ?? '').trim();
        await visualBrowser.close(sid || null);
        return json(res, 200, { closed: true });
      }
      if (path === '/api/visual-browser/call' && method === 'POST') {
        const supplied = String(req.headers.authorization ?? '').replace(BEARER_PREFIX_RE, '').trim();
        if (!sameSecret(supplied, visualBrowserToken)) return error(res, 401, 'Unauthorized visual browser call.');
        const body = await readJsonObject(req);
        const turnCtx = (body.sessionId && activeVisualTurns.get(body.sessionId))
          ?? (state.latestVisualChatId && activeVisualTurns.get(state.latestVisualChatId))
          ?? { sessionId: body.sessionId || state.latestVisualChatId || 'default', workspacePath: WORKSPACE, mode: 'manual', history: [], vision: false };
        try {
          const out = await executeVisualBrowserTool(visualBrowser, {
            sessionId: turnCtx.sessionId,
            name: body.name,
            args: body.args ?? {},
            workspacePath: turnCtx.workspacePath,
            mode: turnCtx.mode,
            history: turnCtx.history,
          });
          return json(res, 200, {
            text: out?.text ?? 'Done.',
            frame: out?.llmFrame ?? out?.frame ?? null,
            includeImage: turnCtx.vision === true && body.name === 'browser_inspect_design',
          });
        } catch (e) {
          return error(res, 400, e.message ?? 'Visual browser tool failed.');
        }
      }
    }

    if (path.startsWith('/api/native')) {
      try {
        const nativeExact = nativeExactRoutes.get(`${method} ${path}`);
        if (nativeExact) return await nativeExact(req, res, url);

        if (method === 'POST' && path.startsWith('/api/native/tune/presets/')) {
          const tunePreset = TUNE_PRESET_RE.exec(path);
          if (tunePreset) return json(res, 200, await native.tunePresets.action(tunePreset[2], tunePreset[1], await readJsonObject(req)));
        }
        if (method === 'POST' && path.startsWith('/api/native/operations/')) {
          const dismissal = NATIVE_OP_DISMISS_RE.exec(path);
          if (dismissal) return json(res, 200, native.dismissJob(dismissal[1]));
          const nativeOperation = NATIVE_OP_CANCEL_RE.exec(path);
          if (nativeOperation) return json(res, 200, await native.cancel(nativeOperation[1]));
        }
        if (method === 'POST' && path.startsWith('/api/native/instances/')) {
          const nativeInstance = NATIVE_INSTANCE_RE.exec(path);
          if (nativeInstance) return json(res, 200, nativeInstance[2] === 'unload' ? await native.unload(nativeInstance[1]) : native.setDefault(nativeInstance[1]));
        }
        if (path.startsWith('/api/native/models/')) {
          if (method === 'GET' || method === 'PATCH') {
            const nativeSettings = NATIVE_SETTINGS_RE.exec(path);
            /* Expert mode shows what will actually run: the saved tuning's values come with the settings (null when none applies or unreadable). */
            if (nativeSettings && method === 'GET') {
              const settings = native.settings(nativeSettings[1]);
              let tuned = null;
              try {
                const t = await native.tuneEffective({ model: nativeSettings[1], resourceProfile: url.searchParams.get('resourceProfile') || undefined, vision: url.searchParams.get('vision') || undefined });
                tuned = t.applied ? t : null;
              } catch { tuned = null; }
              return json(res, 200, { ...settings, tuned, hints: await native.settingsHints?.(nativeSettings[1]) });
            }
            if (nativeSettings && method === 'PATCH') return json(res, 200, native.save(nativeSettings[1], await readJsonObject(req)));
          }
          if (method === 'GET' || method === 'POST') {
            const nativeSettingsFile = NATIVE_SETTINGS_FILE_RE.exec(path);
            if (nativeSettingsFile && method === 'GET') return json(res, 200, native.settingsFile(nativeSettingsFile[1]));
            if (nativeSettingsFile && method === 'POST') return json(res, 200, await native.openSettingsFile(nativeSettingsFile[1]));
          }
        }

        // Credentials are handled only on the host. Responses and events expose a key-set flag.
        return error(res, 404, 'Unknown native control action.');
      } catch (e) {
        const msg = String(e?.message ?? e ?? 'Native control failed.');
        return error(res, NATIVE_CONFLICT_RE.test(msg) ? 409 : 400, msg, { ...(e?.code && typeof e.code === 'string' ? { code: e.code } : {}), ...(e?.details ? { details: String(e.details) } : {}) });
      }
    }

    if (method === 'DELETE' && path.startsWith('/api/memory/')) {
      const decodedMem = safeDecodeURIComponent(path.slice('/api/memory/'.length));
      if (!decodedMem.ok || !decodedMem.value) return error(res, 400, 'Invalid memory id.');
      try {
        const out = cognitiveMemoryStore.forget({ id: decodedMem.value });
        return json(res, 200, out);
      } catch (err) {
        return error(res, 400, err?.message ?? 'Failed to forget memory.');
      }
    }

    if (method === 'DELETE' && path.startsWith('/api/model-providers/')) {
      const providerMatch = MODEL_PROVIDER_ID_RE.exec(path);
      if (providerMatch) return json(res, 200, withPictureAnswers(modelProviders.remove(providerMatch[1])));
    }

    if (method === 'GET' && path.startsWith('/api/app/drop/')) {
      const dropGet = APP_DROP_ID_RE.exec(path);
      if (dropGet) {
        const file = nativeDrops.take(dropGet[1]);
        if (!file) return error(res, 404, 'That file is no longer available. Drop it again.');
        res.writeHead(200, fileResponseHeaders(file.type, file.bytes.length));
        res.end(file.bytes);
        return undefined;
      }
    }

    if (method === 'POST' && path.startsWith('/api/image-models/')) {
      const imageMatch = IMAGE_MODEL_ACTION_RE.exec(path);
      if (imageMatch) {
        const [, id, action] = imageMatch;
        return json(res, 200, action === 'install' ? imageModels.install(id) : await imageModels.cancel(id));
      }
    }

    if (method === 'POST' && path.startsWith('/api/media/')) {
      const mediaMatch = MEDIA_JOB_CANCEL_RE.exec(path);
      if (mediaMatch) {
        if (!mediaIntegration?.enabled) return error(res, 404, 'Media integration is disabled.');
        const cancelled = mediaIntegration.cancel(mediaMatch[1]);
        return json(res, cancelled.ok ? 200 : 409, cancelled);
      }
    }

    if (method === 'POST' && path.startsWith('/api/runtime/')) {
      const runtimeMatch = RUNTIME_ACTION_RE.exec(path);
      if (runtimeMatch) {
        const [, id, action] = runtimeMatch;
        runtimeState();
        if (models.REAL && action === 'unload') {
          const instance = runtimeModels.state().instances.find(i => i.id === id);
          if (!instance) return error(res, 404, 'This model is no longer loaded.');
          if (serving.state().requests.some(r => r.instanceId === id && ACTIVE_REQUEST_STATES.has(r.state))) return error(res, 409, 'Finish or cancel this model’s requests first.');
          await models.unload(); engine.markStopped(); hub.send('engine', await engine.config()); runtimeState();
          return json(res, 200, runtimeState());
        }
        try { return json(res, 200, action === 'unload' ? runtimeModels.unload(id) : runtimeModels.setDefault(id)); }
        catch (err) { return error(res, 409, err.message); }
      }
    }

    if (path.startsWith('/api/models/')) {
      const modelMatch = MODEL_ROUTE_RE.exec(path);
      if (modelMatch) {
        const [, id, action] = modelMatch;
        if (method === 'DELETE') {
          if (runtimeModels.hasVariant(id)) return error(res, 409, 'Unload every instance of this model before deleting its files.');
          return json(res, 200, runtimeModels.libraryState(models.remove(id)));
        }
        if (method === 'POST' && action === 'install') {
          try { return json(res, 200, runtimeModels.libraryState(await models.install(id))); }
          catch (err) { return error(res, err.status ?? 500, err.message); }
        }
        if (method === 'POST' && action === 'cancel') return json(res, 200, runtimeModels.libraryState(models.cancel(id)));
        if (method === 'POST' && action === 'load') {
          const hw = await hardware.detect();
          if (state.storageChanging) return error(res, 409, 'Wait for the model folder check to finish.');
          if (!models.REAL) {
            const config = { beginner: store.get().beginner, expert: engine.params(), extra: store.get().configExtra ?? {} };
            const gpuIds = config.expert.find(p => p.id === 'gpu.layers')?.value === 'CPU only' ? [] : hw.gpus.map(g => g.id ?? `${g.vendor}:${g.index}`);
            try {
              const choice = { variantId: id, gpuIds, config, executionMode: 'single' };
              const plan = runtimeModels.plan(choice);
              if (!plan.allowed) throw new Error('This model does not fit the selected setup.');
              for (const instance of native.state().instances) await native.unload(instance.id);
              runtimeModels.load(choice);
            } catch (err) { return error(res, 409, err.message); }
            await monitor.setModel(id); engine.markRunning(hw.accelerator.backend); hub.send('engine', await engine.config());
            return json(res, 200, runtimeModels.libraryState(models.library()));
          }
          // Strata's own engine only: 0.2.14 started a llama.cpp llama-server here (an imported GGUF, the starter list) in the real-engine mode
          return error(res, 409, 'Strata runs models only on its own engine, so this model can\'t load here. Open Models and choose a model there, or use "Use a local GGUF…" for a file you already have.');
        }
      }
    }

    if (method === 'POST' && path.startsWith('/api/serving/requests/')) {
      const cancelMatch = SERVING_CANCEL_RE.exec(path);
      if (cancelMatch) return json(res, 200, serving.cancel(cancelMatch[1]));
    }

    return false;
  };
  handleCoreApi.stopGlimmer = () => glimmerLauncher.stop();
  return handleCoreApi;
}
