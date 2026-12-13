/**
 * Core API routes for the Strata host:
 * fonts, chats, SSE events, visual browser, cognitive memory, native engine/control,
 * health, setup, hardware, models, runtime, image models, engine, serving, and monitor.
 */
import { createWriteStream, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, statfsSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { pipeline } from 'node:stream/promises';
import { dirname, isAbsolute, join, resolve, sep } from 'node:path';
import { systemFonts } from './fonts.mjs';
import { openArtifact } from './artifacts.mjs';
import { saveSnapshot } from './snapshot.mjs';
import { migrateSetup } from './setup.mjs';
import { storeFailure } from './chat-store.mjs';
import { browseLocalModels, inspectLocalModel } from './local-models.mjs';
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
import { InvalidJsonError, error, json, readRaw, sameSecret } from './util.mjs';
import { isPathInsideRoot, readJsonObject, safeDecodeURIComponent, safeParseJsonObject } from './index-static.mjs';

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
    trackChatSave,
    helperRecords,
    modelProviders,
    withPictureAnswers,
    imageModels,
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

  return async function handleCoreApi(req, res, path, method, url) {
  if(path==='/api/fonts'&&method==='GET')return json(res,200,await systemFonts());
  // --- chats: one file each in the data folder -----------------------------
  // Not held back by a model folder move: saving a chat has nothing to do with the models. A page must name itself (x-strata-client), which
  // a web page from another site cannot do without the browser asking the host first.
  const chatsRoute = /^\/api\/chats(?:\/([^/]+))?$/.exec(path);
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
        for (const imported of result.imported) hub.send('chats', { id: imported, rev: chatStore.rev(imported), from });
        return json(res, 200, result);
      }
      if (id && method === 'GET') {
        const text = await chatStore.read(id);
        if (text === null) return error(res, 404, 'No such chat.', { code: 'not-found' });
        res.writeHead(200, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(text), 'cache-control': 'no-store' });
        res.end(text);
        return undefined;
      }
      if (id && method === 'PUT') {
        const saved = await trackChatSave(async () => {
          const text = (await readRaw(req, 256 * 1024 * 1024)).toString('utf8');
          const base = req.headers['x-strata-base-rev'];
          const saveMode = req.headers['x-strata-save-mode'];
          return chatStore.save(id, text, { baseRev: typeof base === 'string' && /^\d+$/.test(base) ? Number(base) : null, durable: saveMode !== 'checkpoint' });
        });
        hub.send('chats', { id, rev: saved.rev, from });
        return json(res, 200, saved);
      }
      if (id && method === 'DELETE') {
        const removed = await trackChatSave(() => chatStore.remove(id));
        try { helperRecords.forget(id); } catch (err) { console.warn('[strata] Could not remove helper history:', err.code); }
        void Promise.resolve().then(() => agent.forget(id)).catch(() => { /* best-effort cleanup */ });
        hub.send('chats', { id, deleted: true, from });
        return json(res, 200, removed);
      }
    } catch (e) {
      const failure = (e instanceof SyntaxError || e instanceof InvalidJsonError) ? { status: 400, message: e.message || 'The request must be JSON.', code: 'bad-json' } : storeFailure(e);
      return error(res, failure.status, failure.message, { code: failure.code });
    }
    return error(res, 405, 'Method not allowed.');
  }
  if (state.storageChanging && !['GET', 'OPTIONS'].includes(method)) return error(res, 409, 'Wait for the model folder check to finish.');
  // --- events -------------------------------------------------------------
  if (path === '/api/events') return hub.add(res);
  if (path.startsWith('/api/visual-browser')) {
    const stageMatch = /^\/api\/visual-browser\/stage\/([a-f0-9]{16,64})$/.exec(path);
    if (stageMatch && method === 'GET') {
      const page = visualBrowser.getStagePage(stageMatch[1]);
      if (!page) return error(res, 404, 'No staged preview page.');
      const htmlBuf = Buffer.from(page.html, 'utf8');
      res.writeHead(200, {
        'content-type': 'text/html; charset=utf-8',
        'content-length': htmlBuf.byteLength,
        'cache-control': 'no-store',
        'content-security-policy': "sandbox allow-scripts allow-forms; default-src 'none'; img-src data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'",
        'cross-origin-opener-policy': 'same-origin',
        'referrer-policy': 'no-referrer',
      });
      res.end(htmlBuf);
      return undefined;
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
      const supplied = String(req.headers.authorization ?? '').replace(/^Bearer\s+/i, '').trim();
      if (!sameSecret(supplied, visualBrowserToken)) return error(res, 401, 'Unauthorized visual browser call.');
      const body = await readJsonObject(req);
      const ctx = (body.sessionId && activeVisualTurns.get(body.sessionId))
        ?? (state.latestVisualChatId && activeVisualTurns.get(state.latestVisualChatId))
        ?? { sessionId: body.sessionId || state.latestVisualChatId || 'default', workspacePath: WORKSPACE, mode: 'manual', history: [], vision: false };
      try {
        const out = await executeVisualBrowserTool(visualBrowser, {
          sessionId: ctx.sessionId,
          name: body.name,
          args: body.args ?? {},
          workspacePath: ctx.workspacePath,
          mode: ctx.mode,
          history: ctx.history,
        });
        return json(res, 200, {
          text: out?.text ?? 'Done.',
          frame: out?.llmFrame ?? out?.frame ?? null,
          includeImage: ctx.vision === true && body.name === 'browser_inspect_design',
        });
      } catch (e) {
        return error(res, 400, e.message ?? 'Visual browser tool failed.');
      }
    }
  }
  if (path === '/api/internal/memory/call' && method === 'POST') {
    const supplied = String(req.headers.authorization ?? '').replace(/^Bearer\s+/i, '').trim();
    if (!sameSecret(supplied, cognitiveMemoryToken)) return error(res, 401, 'Unauthorized memory call.');
    const body = await readJsonObject(req);
    const ctx = (body.sessionId && activeVisualTurns.get(body.sessionId))
      ?? (state.latestVisualChatId && activeVisualTurns.get(state.latestVisualChatId))
      ?? { workspacePath: WORKSPACE };
    try {
      const out = executeCognitiveMemoryTool(String(body.name ?? ''), body.args ?? {}, ctx.workspacePath);
      return json(res, 200, out);
    } catch (e) {
      return error(res, 400, e.message ?? 'Memory tool failed.');
    }
  }
  const resolveKnownWorkspace = (wsId, wsPath) => {
    if (wsId) return state.workspaces.find(w => w.id === wsId)?.path ?? WORKSPACE;
    if (typeof wsPath === 'string' && wsPath.trim()) {
      if (wsPath.includes('\0')) return null;
      const target = resolve(wsPath.trim());
      const allowed = [resolve(WORKSPACE), ...state.workspaces.map(w => resolve(w.path))];
      if (allowed.some(base => isPathInsideRoot(target, base))) return target;
      return null;
    }
    return WORKSPACE;
  };
  if (path === '/api/memory' && method === 'GET') {
    const wsPath = resolveKnownWorkspace(url.searchParams.get('workspaceId'), url.searchParams.get('workspacePath'));
    if (!wsPath) return error(res, 403, 'That folder is not in your workspaces.');
    const query = url.searchParams.get('query') ?? '';
    const rawLimit = Number(url.searchParams.get('limit'));
    const limit = Number.isFinite(rawLimit) && rawLimit > 0 ? Math.min(500, Math.floor(rawLimit)) : (query.trim() ? 20 : 50);
    const items = query.trim()
      ? cognitiveMemoryStore.recall({ query, workspacePath: wsPath, limit, touch: false })
      : cognitiveMemoryStore.list({ workspacePath: wsPath, includeAllWorkspaces: url.searchParams.get('all') === '1', limit });
    return json(res, 200, { memories: items });
  }
  if (path === '/api/memory' && method === 'POST') {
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
  }
  if (path.startsWith('/api/memory/') && method === 'DELETE') {
    const decodedMem = safeDecodeURIComponent(path.slice('/api/memory/'.length));
    if (!decodedMem.ok || !decodedMem.value) return error(res, 400, 'Invalid memory id.');
    const memId = decodedMem.value;
    const out = cognitiveMemoryStore.forget({ id: memId });
    return json(res, 200, out);
  }
  if (path === '/api/workspace-search' && method === 'POST') {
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
  }
  if(path.startsWith('/api/native')){try{
  if(path==='/api/native'&&method==='GET')return json(res,200,await native.refresh(url.searchParams.get('refresh')==='1'));
  if(path==='/api/native'&&method==='PATCH')return json(res,200,await native.configure(await readJsonObject(req)));
  if(path==='/api/native/ram-reserve'&&method==='GET')return json(res,200,native.ramReserve());
  if(path==='/api/native/ram-reserve'&&method==='POST')return json(res,200,native.saveRamReserve((await readJsonObject(req))?.gib));
  if(path==='/api/native/model-port'&&method==='GET')return json(res,200,native.modelPort());
  if(path==='/api/native/model-port'&&method==='POST')return json(res,200,native.saveModelPort((await readJsonObject(req))?.port??null));
  if(path==='/api/native/prompt-cache-spread'&&method==='GET')return json(res,200,native.promptCacheSpread());
  if(path==='/api/native/prompt-cache-spread'&&method==='POST')return json(res,200,native.savePromptCacheSpread((await readJsonObject(req))?.enabled??null));
  if(path==='/api/native/auto-load'&&method==='GET')return json(res,200,native.autoLoad());
  if(path==='/api/native/auto-load'&&method==='POST')return json(res,200,native.saveAutoLoad((await readJsonObject(req))?.enabled===true));
  if(path==='/api/native/directory'&&method==='POST')return json(res,200,native.setDownloadDirectory((await readJsonObject(req)).directory));
  /* Settings > Storage > Models folder: pick (or type) a folder, say what it means, then start the choice. Copying is Control's (strata models move). */
  if(path==='/api/native/models-folder/plan'&&method==='POST'){
   const typed=await typedFolder((await readJsonObject(req)).path,{isAbsolute});
   const picked=typed?{path:typed}:await chooseFolder('Choose a folder for your models');
   if(picked.unavailable){const u=chooserUnavailable(picked);return error(res,501,u.message,{code:u.code});}
   if(picked.cancelled)return json(res,200,{cancelled:true});
   return json(res,200,{plan:await native.planModelsFolder(picked.path)});}
  if(path==='/api/native/models-folder/start'&&method==='POST'){const body=await readJsonObject(req);const result=await native.startModelsFolder({folder:body.path,choice:body.choice,stopRunning:body.stopRunning===true});return json(res,result.id?202:200,result);}
  if(path==='/api/native/models-folder/interrupted'&&method==='GET')return json(res,200,{interrupted:await native.interruptedMove()});
  if(path==='/api/native/models-folder/resume'&&method==='POST'){const body=await readJsonObject(req);return json(res,202,await native.finishInterruptedMove({stopRunning:body.stopRunning===true}));}
  if(path==='/api/native/models-folder/leave'&&method==='POST')return json(res,200,await native.leaveInterruptedMove());
  if(path==='/api/native/plan'&&method==='POST')return json(res,200,await native.plan(await readJsonObject(req)));
  if(path==='/api/native/operations'&&method==='POST'){if(state.storageChanging)return error(res,409,'Wait for the model folder check to finish.');const body=await readJsonObject(req);return json(res,202,native.operation(body.kind,body.args));}
  if(path==='/api/native/engine-restart/dismiss'&&method==='POST')return json(res,200,native.dismissRestart());
  if(path==='/api/native/logs'&&method==='GET')return json(res,200,{logs:native.logs()});
  if(path==='/api/native/logs/save'&&method==='POST'){
   /* Diagnostics to a file: the engine messages the app kept, failed operations, and the tail of each model's server log under Control.
      Written to the user's Downloads folder (the window cannot save a download); the path is returned to show. */
   const NL=String.fromCharCode(10);
   const lines=[`Strata diagnostics ${new Date().toISOString()}`,`Version ${native.state().version??'unknown'}`,'','== Engine messages =='];
   for(const l of native.logs())lines.push(`${l.at} ${l.instanceId}: ${l.line}`);
   lines.push('','== Operations ==');for(const j of native.state().jobs)lines.push(`${j.startedAt} ${j.kind} ${j.state}${j.error?`: ${j.error}`:''}${j.details?`${NL}  ${j.details}`:''}`);
   try{const logs=join(dirname(componentsDirectory()),'logs');const names=readdirSync(logs).filter(n=>/^desktop-.*\.log$/.test(n)).sort();const crash=names.filter(n=>n.startsWith('desktop-crash-')).slice(-3).reverse();const runs=names.filter(n=>!n.startsWith('desktop-crash-')).slice(-2).reverse();lines.push('',`== Desktop shell: window crash logs (${crash.length} newest) ==`);for(const n of crash)lines.push('',`-- ${n}`,readFileSync(join(logs,n),'utf8'));lines.push('',`== Desktop shell: last lines of the newest ${runs.length} run logs ==`);for(const n of runs)lines.push('',`-- ${n}`,...readFileSync(join(logs,n),'utf8').split(NL).slice(-300));}catch{/* no desktop logs (not the Linux app, or no crash) */}
   try{const runtime=process.env.STRATA_RUNTIME_DIR??join(dirname(componentsDirectory()),'runtime');for(const name of readdirSync(runtime).filter(n=>n.endsWith('.server.log'))){lines.push('',`== ${name} (last lines) ==`,...readFileSync(join(runtime,name),'utf8').split(NL).slice(-200));}}catch{/* no server logs yet */}
   const folder=join(process.env.USERPROFILE??process.env.HOME??homedir(),'Downloads');mkdirSync(folder,{recursive:true});
   const file=join(folder,`strata-diagnostics-${new Date().toISOString().replace(/[:.]/g,'-').slice(0,19)}.txt`);writeFileSync(file,lines.join(NL),'utf8');
   return json(res,200,{path:file});}
  if(path==='/api/native/local/preview'&&method==='POST'){
   /* "Use a local GGUF": pick (or type) the folder or file (.gguf / .strata), and Control says what is in it. Nothing is copied or changed. */
   const typed=await typedFolder((await readJsonObject(req)).path,{isAbsolute,fileType:/\.(gguf|strata)$/i});
   const picked=typed?{path:typed}:await chooseFolder('Choose the folder that holds your GGUF files');
   if(picked.unavailable){const u=chooserUnavailable(picked);return error(res,501,u.message,{code:u.code});};
   if(picked.cancelled)return json(res,200,{cancelled:true});
   return json(res,200,{path:picked.path,preview:await native.localPreview(picked.path)});}
  if(path==='/api/native/benchmark'&&method==='GET')return json(res,200,native.benchmarkReport());
  /* The auto-tuner's saved tunings (Strata Control's presets, shared with the Terminal). Starting a tune or a re-check is POST /api/native/operations with kind autotune / recheck. */
  if(path==='/api/native/tune/status'&&method==='GET')return json(res,200,await native.tuneStatus({model:url.searchParams.get('model'),resourceProfile:url.searchParams.get('resourceProfile')||undefined,vision:url.searchParams.get('vision')||undefined}));
  if(path==='/api/native/tune/effective'&&method==='GET')return json(res,200,await native.tuneEffective({model:url.searchParams.get('model'),resourceProfile:url.searchParams.get('resourceProfile')||undefined,vision:url.searchParams.get('vision')||undefined}));
  if(path==='/api/native/tune/off'&&method==='POST'){const body=await readJsonObject(req);return json(res,200,await native.tuneOff({model:body.model,resourceProfile:body.resourceProfile,vision:body.vision}));}
  if(path==='/api/native/tune/presets'&&method==='GET')return json(res,200,await native.tunePresets.list());
  if(path==='/api/native/tune/undo'&&method==='POST'){const body=await readJsonObject(req);return json(res,200,await native.tunePresets.undoFor({model:body.model,resourceProfile:body.resourceProfile,vision:body.vision}));}
  const tunePreset=/^\/api\/native\/tune\/presets\/([0-9a-f]{8,32})\/(apply|rename|delete|undo)$/.exec(path);
  if(tunePreset&&method==='POST')return json(res,200,await native.tunePresets.action(tunePreset[2],tunePreset[1],await readJsonObject(req)));
  const nativeOperation=/^\/api\/native\/operations\/([a-z0-9-]+)\/cancel$/.exec(path);
  if(nativeOperation&&method==='POST')return json(res,200,await native.cancel(nativeOperation[1]));
  const nativeInstance=/^\/api\/native\/instances\/([a-z0-9-]+)\/(unload|default)$/.exec(path);
  if(nativeInstance&&method==='POST')return json(res,200,nativeInstance[2]==='unload'?await native.unload(nativeInstance[1]):native.setDefault(nativeInstance[1]));
  const nativeSettings=/^\/api\/native\/models\/([a-z0-9_.-]+)\/settings$/.exec(path);
  /* Expert mode shows what will actually run: the saved tuning's values come with the settings (null when none applies or unreadable). */
  if(nativeSettings&&method==='GET'){const settings=native.settings(nativeSettings[1]);let tuned=null;try{const t=await native.tuneEffective({model:nativeSettings[1],resourceProfile:url.searchParams.get('resourceProfile')||undefined,vision:url.searchParams.get('vision')||undefined});tuned=t.applied?t:null;}catch{tuned=null;}return json(res,200,{...settings,tuned,hints:await native.settingsHints?.(nativeSettings[1])});}
  if(nativeSettings&&method==='PATCH')return json(res,200,native.save(nativeSettings[1],await readJsonObject(req)));
  const nativeSettingsFile=/^\/api\/native\/models\/([a-z0-9_.-]+)\/settings-file$/.exec(path);
  if(nativeSettingsFile&&method==='GET')return json(res,200,native.settingsFile(nativeSettingsFile[1]));
  if(nativeSettingsFile&&method==='POST')return json(res,200,await native.openSettingsFile(nativeSettingsFile[1]));

  // Credentials are handled only on the host. Responses and events expose a key-set flag.
  return error(res,404,'Unknown native control action.');}catch(e){const msg=String(e?.message??e??'Native control failed.');return error(res,/Finish|Unload|running|current operation/.test(msg)?409:400,msg,{...(e?.code&&typeof e.code==='string'?{code:e.code}:{}),...(e?.details?{details:String(e.details)}:{})});}}

  if (path === '/api/model-providers' && method === 'GET') return json(res, 200, withPictureAnswers(modelProviders.list()));
  if (path === '/api/model-providers/discover' && method === 'POST') {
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
  }
  if (path === '/api/model-providers' && method === 'POST') {
    try { return json(res, 200, withPictureAnswers(modelProviders.save(await readJsonObject(req)))); }
    catch (err) { return error(res, 400, err.message); }
  }
  const providerMatch = /^\/api\/model-providers\/([a-zA-Z0-9-]+)$/.exec(path);
  if (providerMatch && method === 'DELETE') return json(res, 200, withPictureAnswers(modelProviders.remove(providerMatch[1])));

  if(path === '/api/artifacts/open' && method === 'POST') {
    const body=await readJsonObject(req, 30*1024*1024);
    try { return json(res,200,await openArtifact(body,{examplesDir:join(ROOT,'public','examples'),previewsDir:join(store.HOME,'previews')})); }
    catch (e) { if (e?.status === 400) return error(res, 400, e.message); throw e; }
  }


  // --- health / setup -----------------------------------------------------
  if (path === '/api/health') {
    return json(res, 200, {
      ok: true,
      uptimeSec: Math.round(process.uptime()),
      backend: currentBackend(),
      engine: supervisor.status(),
      clients: hub.size,
    });
  }

  // --- Strata Control: what the installed app runs on, and what it will not do ---------------------
  if (path === '/api/control/status' && method === 'GET') {
    const engine = control ? await control.engine().catch(e => ({ usable: false, notice: e.message })) : null;
    // the first start copies the engine that came with the app (about a minute): say so instead of "no engine"
    if (engine && !engine.usable && !state.bundledEngineSettled) engine.notice = 'The engine that came with the app is being set up. This takes a minute the first time.';
    const shapeEngines = Array.isArray(engine?.shapes)
      ? engine.shapes.map(s => ({ shape: s.shape, component: s.component, usable: s.usable === true, version: s.engine?.version ?? null, backend: s.engine?.backend ?? null }))
      : [];
    const anyUsableEngine = Boolean(engine?.usable) || shapeEngines.some(s => s.usable);
    return json(res, 200, {
      packaged: process.env.STRATA_PACKAGED === '1',
      control: control ? { dir: control.control.dir, python: control.control.python, version: control.version, bundle: control.control.bundle } : null,   // control.control: the Control in use now (a first-run update can switch it)
      engine,
      shapeEngines,
      anyUsableEngine,
      engineSetup: !state.bundledEngineSettled,
      componentsDir: componentsDirectory(),
      acquisition: { forbidden: acquisitionForbidden(), env: process.env.STRATA_NO_ACQUIRE ?? null },
    });
  }
  // The shell (and nothing else) holds the secret that lets it end the host or tell it which window is in use.
  const fromShell = () => {
    const token = process.env.STRATA_SHUTDOWN_TOKEN ?? '';
    return token.length >= 32 && sameSecret(req.headers['x-strata-shutdown'], token);
  };
  // Which window the person is using: the page shows "Quit Strata" in browser mode only.
  if (path === '/api/app/mode' && method === 'GET') return json(res, 200, appUi.state());
  if (path === '/api/app/quit' && method === 'POST') {
    // A web page cannot send this header without the browser asking the host first, and the host refuses pages that are not local (above).
    if (!req.headers['x-strata-client']) return error(res, 403, 'Not allowed.');
    const verdict = appUi.quit();
    return verdict.ok ? json(res, verdict.status, { stopping: true }) : error(res, verdict.status, verdict.error);
  }
  // The shell: the window process registers its updater; or the window could not run and everything moves to a browser tab.
  if (path === '/api/control/ui' && method === 'POST') {
    if (!fromShell()) return error(res, 403, 'Not allowed.');
    const body = await readJsonObject(req);
    try {
      if (body.bridge) appUi.setBridge(body.bridge);
      if (body.mode === 'browser') return json(res, 200, await appUi.switchToBrowser({ url: `http://127.0.0.1:${PORT}/`, reason: body.reason, notice: typeof body.notice === 'string' ? body.notice.slice(0, 300) : '', openPage: body.open !== false }));
      if (body.open === true) return json(res, 200, { ...appUi.state(), opened: await appUi.openPage(`http://127.0.0.1:${PORT}/`) });
      return json(res, 200, appUi.state());
    } catch (err) { return error(res, 400, err.message); }
  }
  // The shell asks for a clean stop (engines this app started are stopped through Control) before it ends the process.
  if (path === '/api/control/shutdown' && method === 'POST') {
    if (!fromShell()) return error(res, 403, 'Not allowed.');
    json(res, 202, { stopping: true });
    setImmediate(() => void shutdown());
    return;
  }

  // Files dropped on the app window (Linux, macOS): the shell hands over the paths, the page fetches each file once (native-drop.mjs).
  if (path === '/api/app/drop' && method === 'POST') {
    if (!fromShell()) return error(res, 403, 'Not allowed.');
    try { return json(res, 200, { files: await nativeDrops.add((await readJsonObject(req)).paths) }); } catch (err) { return error(res, 400, err.message); }
  }
  const dropGet = /^\/api\/app\/drop\/([0-9a-f-]{36})$/.exec(path);
  if (dropGet && method === 'GET') {
    const file = nativeDrops.take(dropGet[1]);
    if (!file) return error(res, 404, 'That file is no longer available. Drop it again.');
    res.writeHead(200, fileResponseHeaders(file.type, file.bytes.length)); res.end(file.bytes); return undefined;
  }

  if (path === '/api/setup' && method === 'GET') return json(res, 200, setupState());
  if (path === '/api/engine/first-run' && method === 'GET') {
    if (!control?.updateCheck) return json(res, 200, { status: 'unavailable', gpus: [] });
    const info = await engineFirstRun({ control, gpus: hardware.cachedHardware()?.gpus ?? [] });
    try { let at = componentsDirectory(); while (at && !existsSync(at) && dirname(at) !== at) at = dirname(at); const f = statfsSync(at); const freeBytes = Number(f.bavail) * Number(f.bsize); if (Number.isFinite(freeBytes) && freeBytes >= 0) info.freeBytes = freeBytes; } catch { /* unknown: no warning */ }
    return json(res, 200, info);
  }
  if (path === '/api/engines' && method === 'GET') {
    const { status, body } = await listEngines(control);
    return json(res, status, body);
  }
  if ((path === '/api/engines/use' || path === '/api/engines/remove') && method === 'POST') {
    const { status, body } = await changeEngine(control, path.endsWith('/use') ? 'use' : 'remove', await readJsonObject(req), { modelsRunning: () => native.state().instances.length > 0 });
    if (status === 200) Promise.resolve(native.refresh?.(true)).catch(() => { /* the next poll reads it */ });
    return json(res, status, body);
  }
  if (path === '/api/engine/job' && method === 'GET') {
    // The newest engine download / file install, read without waiting for the native snapshot to connect (the first-run card needs it before that).
    const kinds = ['update-engine', 'install-engine-file'];
    return json(res, 200, { job: native.state().jobs.filter(j => kinds.includes(j.kind)).slice(-1)[0] ?? null });
  }
  if (path === '/api/engine/from-file' && method === 'POST') {
    // The person chose an engine package in the page (the offline path). The bytes come here; Control checks and installs them.
    const rawName = String(req.headers['x-file-name'] ?? 'engine.tar.gz').replace(/[^A-Za-z0-9._-]/g, '_').replace(/\.{2,}/g, '_').slice(-120);
    const name = rawName.replace(/^\.+/, '') || 'engine.tar.gz';
    if (!/\.(tar\.gz|tgz|tar\.xz|zip)$/i.test(name)) return error(res, 400, 'This is not a Strata engine package. Choose the .tar.gz or .zip file from the release page.');
    const folder = join(store.DATA_DIR, 'incoming-engine');
    mkdirSync(folder, { recursive: true, mode: 0o700 });
    const target = join(folder, name);
    try {
      await pipeline(req, createWriteStream(target, { mode: 0o600 }));
      return json(res, 202, native.operation('install-engine-file', { path: target }));
    } catch (err) {
      try { rmSync(target, { force: true }); } catch { /* best effort */ }
      throw err;
    }
  }
  if (path === '/api/updates/check' && method === 'GET' && control?.updateCheck) return json(res, 200, await checkComponentUpdates({ control, appUpdater, appVersion: process.env.STRATA_APP_VERSION || null }));
  if (path === '/api/updates/check' && method === 'GET') return json(res, 200, await checkUpdates({ appVersion:appVersionToShow(setupState().app.version,native.state().version), engineVersion:native.state().available?(native.state().installed?.engine?.version??null):(await engine.config()).engine.version }));

  if (path === '/api/setup/step' && method === 'POST') {
    const body = await readJsonObject(req);
    const s = store.get();
    const step = Math.max(1, Math.min(4, migrateSetup({ step: body.step, flowVersion: body.flowVersion }).step));
    store.update({
      setup: { ...s.setup, flowVersion: 2, complete: false, step, dismissed: !!body.dismissed, choices: { ...s.setup.choices, ...body.choices }, history: [...(s.setup.history ?? []), { step, at: new Date().toISOString() }] },
    });
    const next = setupState();
    hub.send('setup', next);
    return json(res, 200, next);
  }

  if (path === '/api/setup/complete' && method === 'POST') {
    const s = store.get();
    if (!models.library().loaded&&!native.hasLive()) return error(res, 409, 'Load a model before completing setup.');
    store.update({ setup: { ...s.setup, dismissed: false, complete: true, flowVersion: 2, step: 4, completedAt: new Date().toISOString() } });
    const next = setupState();
    hub.send('setup', next);
    return json(res, 200, next);
  }

  // --- hardware -----------------------------------------------------------
  if (path === '/api/hardware') {
    const force = url.searchParams.get('reprobe') === '1';
    const hw = await hardware.detect({ force });
    if (force) monitor.init(hub, hw);
    return json(res, 200, hw);
  }

  // --- models -------------------------------------------------------------
  if (path === '/api/local-models/browse' && method === 'GET') {
    const shortcuts = [{name:'Model directory',path:store.MODELS_DIR},{name:'Home',path:process.env.USERPROFILE??process.env.HOME}].filter(s=>s.path);
    try { return json(res, 200, { ...browseLocalModels(url.searchParams.get('directory') ?? store.MODELS_DIR), shortcuts }); }
    catch (err) { return error(res, 400, err.message); }
  }
  if (path === '/api/local-models/inspect' && method === 'POST') {
    try { const body=await readJsonObject(req); return json(res,200,inspectLocalModel(body.path)); }
    catch (err) { return error(res,400,err.message); }
  }
  if (path === '/api/local-models' && method === 'POST') {
    const body=await readJsonObject(req);
    if(state.storageChanging)return error(res,409,'Wait for the model folder check to finish.');
    try {
      const preview=inspectLocalModel(body.path),previous=variant(preview.variant.id);
      if(body.name!==undefined){if(typeof body.name!=='string'||!body.name.trim()||body.name.length>160)return error(res,400,'Enter a display name up to 160 characters.');preview.variant.name=body.name.replace(/[\x00-\x1f\x7f]/g,' ').trim();if(!preview.variant.name)return error(res,400,'Enter a display name.');preview.variant.label=`${preview.variant.name} · ${preview.variant.quant}`;}
      if(previous && runtimeModels.hasVariant(previous.id) && JSON.stringify(previous.local)!==JSON.stringify(preview.variant.local))return error(res,409,'Unload this local model before replacing its file reference.');
      localModels.add(preview);
      return json(res,200,{library:runtimeModels.libraryState(models.localModelAdded()),variantId:preview.variant.id});
    } catch (err) { return error(res,400,err.message); }
  }
  if (path === '/api/storage/models-directory' && method === 'POST') {
    const body = await readJsonObject(req);
    let directory;
    try { directory = store.validateModelsDirectory(body.directory); }
    catch (err) { return error(res, 400, err.message); }
    const changed = directory !== store.MODELS_DIR;
    const instances = runtimeState().instances;
    if (state.storageChanging || state.modelOperations || models.directoryBusy() || imageModels.busy()||native.state().jobs.some(j=>j.state==='running')) return error(res, 409, 'Finish or cancel model downloads and loading before changing the folder.');
    if (serving.state().requests.some(r => ['queued', 'generating'].includes(r.state))) return error(res, 409, 'Finish or cancel model requests before changing the folder.');
    if (changed && instances.length && body.unload !== true) return error(res, 409, 'Unload the current models before changing the folder.');
    const nativePlan=nativeUnloadPlan({changed,unload:body.unload,instances:native.state().instances});
    if(nativePlan.refuse)return error(res,409,nativePlan.refuse);
    for(const id of nativePlan.ids)await native.unload(id);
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
  }
  if (path === '/api/image-models' && method === 'GET') return json(res, 200, imageModels.library());
  if (path === '/api/image-models' && method === 'PATCH') {
    const body = await readJsonObject(req);
    return json(res, 200, imageModels.select(body.selected));
  }
  if (path === '/api/image-models/apply' && method === 'POST') return json(res, 200, imageModels.apply());
  const imageMatch = /^\/api\/image-models\/(q4|q5|q6|q8)\/(install|cancel)$/.exec(path);
  if (imageMatch && method === 'POST') {
    const [, id, action] = imageMatch;
    return json(res, 200, action === 'install' ? imageModels.install(id) : await imageModels.cancel(id));
  }
  if(path==='/api/runtime' && method==='GET')return json(res,200,runtimeState());
  if(path==='/api/runtime/plan' && method==='POST')return json(res,200,runtimeModels.plan(await readJsonObject(req)));
  if(path==='/api/runtime/load' && method==='POST'){
    const body=await readJsonObject(req);const checked=await engine.validate({...body.config,variantId:body.variantId});
    if(state.storageChanging)return error(res,409,'Wait for the model folder check to finish.');
    if(!checked.ok)return error(res,400,checked.issues.filter(i=>i.level==='error').map(i=>i.message).join(' '));
    if(models.REAL)return error(res,409,'This native host supports one model on automatic GPU placement.');
    try{const plan=runtimeModels.plan(body);if(!plan.allowed)return error(res,409,'This model does not fit the selected setup.');for(const instance of native.state().instances)await native.unload(instance.id);return json(res,200,runtimeModels.load(body));}catch(err){return error(res,409,err.message);}
  }
  const runtimeMatch=/^\/api\/runtime\/([^/]+)\/(unload|default)$/.exec(path);
  if(runtimeMatch && method==='POST'){
    const [,id,action]=runtimeMatch;runtimeState();
    if(models.REAL && action==='unload'){
      const instance=runtimeModels.state().instances.find(i=>i.id===id);
      if(!instance)return error(res,404,'This model is no longer loaded.');
      if(serving.state().requests.some(r=>r.instanceId===id && ['queued','generating'].includes(r.state)))return error(res,409,'Finish or cancel this model’s requests first.');
      await models.unload();engine.markStopped();hub.send('engine',await engine.config());runtimeState();return json(res,200,runtimeState());
    }
    try{return json(res,200,action==='unload'?runtimeModels.unload(id):runtimeModels.setDefault(id));}
    catch(err){return error(res,409,err.message);}
  }
  if (path === '/api/models' && method === 'GET') return json(res, 200, runtimeModels.libraryState(models.library()));

  const modelMatch = /^\/api\/models\/([^/]+)(?:\/(install|cancel|load))?$/.exec(path);
  if (modelMatch) {
    const [, id, action] = modelMatch;
    if (method === 'DELETE') {if(runtimeModels.hasVariant(id))return error(res,409,'Unload every instance of this model before deleting its files.');return json(res, 200, runtimeModels.libraryState(models.remove(id)));}
    if (method === 'POST' && action === 'install') { try { return json(res, 200, runtimeModels.libraryState(await models.install(id))); } catch (err) { return error(res, err.status ?? 500, err.message); } }
    if (method === 'POST' && action === 'cancel') return json(res, 200, runtimeModels.libraryState(models.cancel(id)));
    if (method === 'POST' && action === 'load') {
      const hw = await hardware.detect();
      if(state.storageChanging)return error(res,409,'Wait for the model folder check to finish.');
      if(!models.REAL){
        const config={beginner:store.get().beginner,expert:engine.params(),extra:store.get().configExtra??{}};
        const gpuIds=config.expert.find(p=>p.id==='gpu.layers')?.value==='CPU only'?[]:hw.gpus.map(g=>g.id??`${g.vendor}:${g.index}`);
        try{const choice={variantId:id,gpuIds,config,executionMode:'single'};const plan=runtimeModels.plan(choice);if(!plan.allowed)throw new Error('This model does not fit the selected setup.');for(const instance of native.state().instances)await native.unload(instance.id);runtimeModels.load(choice);}
        catch(err){return error(res,409,err.message);}
        await monitor.setModel(id);engine.markRunning(hw.accelerator.backend);hub.send('engine',await engine.config());
        return json(res,200,runtimeModels.libraryState(models.library()));
      }
      // Strata's own engine only: 0.2.14 started a llama.cpp llama-server here (an imported GGUF, the starter list) in the real-engine mode
      return error(res,409,'Strata runs models only on its own engine, so this model can\'t load here. Open Models and choose a model there, or use "Use a local GGUF…" for a file you already have.');
    }
  }

  if (path === '/api/models/unload' && method === 'POST') {
    if(!models.REAL && runtimeModels.state().defaultId){runtimeModels.unload(runtimeModels.state().defaultId);return json(res,200,runtimeModels.libraryState(models.library()));}
    const lib = await models.unload({ onPhase: () => monitor.idle('Model unloaded') });
    engine.markStopped();
    hub.send('engine', await engine.config());
    return json(res, 200, runtimeModels.libraryState(lib));
  }

  // --- engine -------------------------------------------------------------
  if (path === '/api/engine' && method === 'GET') return json(res, 200, await engine.config());
  if (path === '/api/engine' && method === 'PATCH') {
    const body = await readJsonObject(req);
    const checked = await engine.validate(body);
    if (!checked.ok) return error(res, 400, checked.issues.filter(i => i.level === 'error').map(i => i.message).join(' '));
    const cfg = await engine.patch(body);
    if (body.beginner?.contextLength) {
      monitor.setContextMax(CONTEXT_TOKENS[body.beginner.contextLength] ?? 32768);
    }
    return json(res, 200, cfg);
  }
  if (path === '/api/engine/restart' && method === 'POST') {
    monitor.idle('Engine restarting');
    const cfg = await engine.restart();
    monitor.setModel(store.get().loaded);
    return json(res, 200, cfg);
  }
  if (path === '/api/engine/reset' && method === 'POST') return json(res, 200, await engine.reset());
  if (path === '/api/engine/validate' && method === 'POST') {
    const body = await readJsonObject(req);
    return json(res, 200, await engine.validate(body ?? {}));
  }
  if (path === '/api/engine/status' && method === 'GET') return json(res, 200, supervisor.status());
  if (path === '/api/engine/logs' && method === 'GET') {
    const rawLimit = Number(url.searchParams.get('limit') ?? 200);
    const limit = Number.isFinite(rawLimit) && rawLimit > 0 ? Math.min(5000, Math.floor(rawLimit)) : 200;
    return json(res, 200, {
      logs: supervisor.logs(limit),
      status: supervisor.status(),
    });
  }
  if (path === '/api/engine/stop' && method === 'POST') {
    const status = await supervisor.stop();
    store.update({ loaded: null });
    monitor.idle('Model unloaded');
    engine.markStopped();
    hub.send('engine', await engine.config());
    hub.send('models', models.library());
    return json(res, 200, status);
  }
  if (path === '/api/engine/export' && method === 'GET') return json(res, 200, await engine.exportConfig());

  // --- serving ------------------------------------------------------------
  if (path === '/api/serving/tunnel' && method === 'GET') return json(res, 200, await cloudflare.inspect());
  if (path === '/api/serving/tunnel' && method === 'POST') {
    try { const body = await readJsonObject(req); if (body.action === 'stop') await cloudflare.stop(); else if (body.action === 'start') await cloudflare.start(body); else if (body.action === 'prepare') await cloudflare.prepare(); else throw new Error('Unknown tunnel action.'); return json(res, 200, serving.state()); }
    catch(e) { return error(res, 400, e.message); }
  }
  if (path === '/api/monitor/snapshot' && method === 'POST') {
    try { const body = await readJsonObject(req, 25 * 1024 * 1024); return json(res, 200, await saveSnapshot(body.data)); }
    catch(e) { return error(res, 400, e.message); }
  }
  if (path === '/api/serving/share' && method === 'POST') {
    try { const body = await readJsonObject(req); if (body.enabled === true) await localShare.start(); else await localShare.stop(); return json(res, 200, serving.state()); }
    catch(e) { return error(res, 400, e.message); }
  }
  if (path === '/api/serving' && method === 'GET') return json(res, 200, serving.state());
  if (path === '/api/serving' && method === 'PATCH') {
    const body = await readJsonObject(req);
    return json(res, 200, serving.patch(body));
  }
  const cancelMatch = /^\/api\/serving\/requests\/([^/]+)\/cancel$/.exec(path);
  if (cancelMatch && method === 'POST') return json(res, 200, serving.cancel(cancelMatch[1]));

  // --- monitor ------------------------------------------------------------
  if (path === '/api/monitor') { monitor.watch(); if (url.searchParams.get('drives') === '1') monitor.watchDrives(); return json(res, 200, monitor.snapshot()); }


    return false;
  };
}
