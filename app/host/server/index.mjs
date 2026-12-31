#!/usr/bin/env node
import { engineProgressMark } from './agent/engine-progress.mjs';
import './system-ca.mjs';        // #3722: the operating system's certificates, before any HTTPS request
import { createCloudflare } from './cloudflare.mjs';
import { createConnectorInstaller } from './cloudflared-install.mjs';
import { findRunningConnector } from './cloudflared-find.mjs';
import { sweepIncomingEngines, sweepPreviews } from './artifacts.mjs';
import { createLocalShare } from './local-share.mjs';
import { workspaceBases } from './model-directory-default.mjs';
import { createTaskService } from './tasks.mjs';
import { createAgentTaskRunner } from './agent/task-run.mjs';
import { createAgentBridge } from './agent/agent-bridge.mjs';
import { savedContextOptimizer } from './agent/context-optimizer.mjs';
import { connectionReasoningEfforts, mcpSkippedNotices, setCompactionChoice, compactionNumber, thresholdRatio, headroomFraction, compactionThreshold, localOutputBudget, DEFAULT_THRESHOLD_RATIO, DEFAULT_HEADROOM_FRACTION } from './agent/profile.mjs';
import { createAgentTools } from './agent/tools-settings.mjs';
import { withPlainStatus } from './agent/status.mjs';
import { helperLimitMin } from './agent/children.mjs';
import { findBrowser, findPlaywrightMcp } from './agent/browser-probe.mjs';
import { createVisualBrowserManager } from './visual-browser.mjs';
import { shouldUseVisualBrowser } from './visual-browser-tools.mjs';
import { runVisualBrowserTurn } from './visual-agent-loop.mjs';
import { createCognitiveMemoryStore } from './cognitive-memory.mjs';
import { createWorkspaceIndexManager } from './workspace-index.mjs';
/**
 * Strata engine host.
 *
 *   node server/index.mjs                 # API only (use with `npm run dev`)
 *   node server/index.mjs --dist dist     # API + the built web app on one port
 *
 * Owns hardware detection, the model library, engine tuning, the serving log,
 * live metrics and the local inference API. No runtime dependencies.
 */
import http from 'node:http';
import { homedir } from 'node:os';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { randomBytes } from 'node:crypto';

import * as hardware from './hardware.mjs';
import * as models from './models.mjs';
import * as engine from './engine.mjs';
import * as monitor from './monitor.mjs';
import * as serving from './serving.mjs';
import { createRequestGuard } from './request-guard.mjs';
import * as store from './store.mjs';
import { createChatStore, drainChatStore } from './chat-store.mjs';
import { openHistoryDb } from './history-db.mjs';
import { createUiResumeRoute } from './ui-resume.mjs';
import { busyHelper, createHelperRecords } from './chat-helper-records.mjs';
import { makePrivateDir } from './private-file.mjs';
import * as supervisor from './supervisor.mjs';
import { detectBackend, currentBackend, inferenceLine } from './inference.mjs';
import { VARIANTS } from './catalog.mjs';
import { keepStreamAlive } from './stream-beat.mjs';
import { EventHub, InvalidJsonError, PayloadTooLargeError, badRequest, error, requestUrl } from './util.mjs';
import { createUploads } from './chat-uploads.mjs';
import { createNativeDrops } from './native-drop.mjs';
import { createVisionProbe, readsPicturesByDefault } from './vision-probe.mjs';
import { RequestQueue } from './request-queue.mjs';
import { selectSkills, withSkills, historyWithSkills } from './skill-selection.mjs';
import { createModelProviders } from './model-providers.mjs';
import { createForkTimeskip } from './timeskip-fork.mjs';
import { createChatFolders, chatRootOf, createAttachments } from './chat-files.mjs';
import { createUserRules, rulesFile } from './user-rules.mjs';
import { createLlmProxy, samplingFromExpert } from './agent/llm-shape.mjs';
import { createAppUi } from './app-ui.mjs';
import { appVersionFrom } from './app-version.mjs';
import { createImageModels } from './image-models.mjs';
import { createMediaIntegration } from './media-integration.mjs';
import { createRealMediaRunner } from './media-runner.mjs';
import { createRuntimeModels } from './runtime-models.mjs';
import { createNativeControl } from './native-control.mjs';
import { installBundledEngine, cleanupAfterInstall } from './bundled-engine.mjs';
import { createShellNotifier, DEFAULT_PORT, parsePortNotice, readShellPrefs } from './shell-prefs.mjs';
import { findControl, createControl, componentsDirectory } from './control-runtime.mjs';
import { apiPath } from './api-paths.mjs';
import { findFreePort, listenProblem } from './ports.mjs';
import { validateChatImages } from './chat-images.mjs';
import { createTimeSkip } from './timeskip.mjs';

import { combineAbortSignals, createStaticHandler, readJsonObject, safeParseJsonObject, safeResEnd, safeSseWrite } from './index-static.mjs';
import { SYSTEM_PROMPT, createTurnSubsystem } from './index-turns.mjs';
import { createCoreApiRoutes } from './index-routes-core.mjs';
import { createWorkspaceApiRoutes } from './index-routes-workspace.mjs';
import { createAgentAndOpenAiRoutes } from './index-routes-agent.mjs';
import { createRx7800xtRouter } from './rx7800xt/router.mjs';
import { createDesktopEngineReloadHook, buildEffectiveDesktopOptEnv } from './rx7800xt/desktop-engine-bridge.mjs';
import { mountLocalRlhfMiddleware } from './local-rlhf-wiring.mjs';

const READ_ONLY_METHODS = new Set(['GET', 'OPTIONS']);
const ACTIVE_REQUEST_STATES = new Set(['queued', 'generating']);
const MODEL_OPERATION_PATH_RE = /^\/api\/(models|local-models|runtime|image-models|engine|native)(\/|$)/;
const MODEL_OPERATION_EXEMPT_PATHS = new Set(['/api/runtime/plan', '/api/engine/validate', '/api/local-models/inspect']);
const NDJSON_STREAM_HEADERS = Object.freeze({
  'content-type': 'application/x-ndjson; charset=utf-8',
  'cache-control': 'no-cache, no-transform',
  connection: 'keep-alive',
});
const HY4_FLASH_RE = /^hy4-flash/i;
const INKLING2_MINI_RE = /^inkling-2-mini/i;
const HY4_EFFORT_MAP = Object.freeze({ off: 'none', minimal: 'high', low: 'high', medium: 'high', high: 'high', max: 'max', xhigh: 'max' });
const INKLING_EFFORT_MAP = Object.freeze({ off: 'none', xhigh: 'max', minimal: 'minimal' });
const DEFAULT_EFFORT_MAP = Object.freeze({ off: 'none', max: 'high', xhigh: 'high' });

const HERE = fileURLToPath(new URL('.', import.meta.url));
const ROOT = resolve(HERE, '..');
const argv = process.argv.slice(2);
const distFlag = argv.indexOf('--dist');
// `STRATA_DIST` exists for carriers that load this module directly rather than starting it as its
// own process (the Electron app does that). Such a carrier cannot rely on `--dist`: when the host
// runs as the Electron main process, `process.argv` is Chromium's switch list and the host's own
// flags are not reliably present. An explicit environment variable is unambiguous, and the CLI
// `--dist` form keeps working unchanged.
const DIST = process.env.STRATA_DIST
  ? resolve(process.env.STRATA_DIST)
  : distFlag >= 0
    ? resolve(argv[distFlag + 1] ?? join(ROOT, 'dist'))
    : join(ROOT, 'dist');
const _rawPort = Number(process.env.STRATA_PORT ?? 8791);
const PORT = Number.isInteger(_rawPort) && _rawPort >= 0 && _rawPort <= 65535 ? _rawPort : 8791;
const HOST = process.env.STRATA_BIND ?? '127.0.0.1';
/* The folder chats work in when nothing else is chosen. It is never the app's own folder (the host is started inside its install
   directory, so `process.cwd()` was "host" in the sidebar and the agent could read and write the app): the person's own
   Documents\Strata\Workspace (the models folder is next to it, not in it), created on first use, unless STRATA_WORKSPACE names one. */
function defaultWorkspace() {
  if (process.env.STRATA_WORKSPACE) return resolve(process.env.STRATA_WORKSPACE);
  const user = process.env.USERPROFILE ?? process.env.HOME ?? homedir();
  for (const base of workspaceBases(user)) {                // #3749: the Documents folder the models folder uses
    const dir = join(base, 'Strata', 'Workspace');
    try { mkdirSync(dir, { recursive: true }); return dir; } catch { /* try the next place */ }
  }
  return user;
}
const WORKSPACE = defaultWorkspace();
const WORKSPACE_NAME = process.env.STRATA_WORKSPACE ? basename(WORKSPACE) : 'Strata';
/** True for the app's own install/source folder or anything inside it. */
const insideApp = path => { const rel = relative(ROOT, resolve(path)); return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel)); };

const hub = new EventHub();
/** The chats, as files in the profile's data folder (chat-store.mjs). */
const chatStore = createChatStore({ dir: store.DATA_DIR, privateDir: makePrivateDir });
const historyDb = openHistoryDb(store.DATA_DIR);
const uiResume = createUiResumeRoute(historyDb);
const inFlightChatSaves = new Set();
const trackChatSave = fn => {
  const p = Promise.resolve().then(fn);
  const done = p.then(() => {}, () => {});
  inFlightChatSaves.add(done);
  done.finally(() => inFlightChatSaves.delete(done));
  return p;
};
const helperRecords = createHelperRecords(chatStore.root);
const modelProviders = createModelProviders({ directory: store.DATA_DIR, knownThinks: (connection, modelId) => visionProbe.knownThinks(connection, modelId), changed: value => hub.send('providers', withPictureAnswers(value)) });
const imageModels = createImageModels({ dataDir: store.DATA_DIR, modelsDir: () => store.MODELS_DIR, real: models.REAL, changed: value => hub.send('image-models', value) });
/* Default-OFF backend integration: STRATA_MEDIA_STUDIO=1 exposes the GUI/API,
   and STRATA_MEDIA_RUNNER=real additionally enables spawning a discovered or
   configured sd-cli / qwentts binary. No binary is bundled. */
function readSwapBytes() {
  try {
    const info = readFileSync('/proc/meminfo', 'utf8');
    const kb = name => { const m = new RegExp(`^${name}:\\s+(\\d+)\\s+kB`, 'm').exec(info); return m ? Number(m[1]) : null; };
    const total = kb('SwapTotal'), free = kb('SwapFree');
    if (total === null || free === null) return null;
    return Math.max(0, total - free) * 1024;
  } catch { return null; }
}
const mediaEnabled = process.env.STRATA_MEDIA_STUDIO === '1';
const mediaRunnerMode = mediaEnabled && process.env.STRATA_MEDIA_RUNNER === 'real' ? 'real' : 'off';
const mediaIntegration = createMediaIntegration({
  enabled: mediaEnabled,
  runnerMode: mediaRunnerMode,
  runner: mediaRunnerMode === 'real'
    ? createRealMediaRunner({ env: process.env })
    : null,
  modelsDir: join(store.DATA_DIR, 'media-models'),
  swapBytes: readSwapBytes,
  emit: value => hub.send('media-jobs', value),
});
/* The installed app ships Strata Control (python + strata_control) next to the host; a source checkout has none and keeps its older paths. */
const CONTROL = findControl();
const control = createControl({ control: CONTROL, log: line => console.log(line) });
// Files a run as administrator made in Strata's own folders (owner Administrators) are given back to the user at every start; best effort, never blocks.
if (control && process.platform === 'win32' && !process.env.STRATA_NO_REPAIR_ACCESS) void control.repairAccess().catch(() => {});
/* Which window shows the page (the app window or, when that cannot run, a browser tab) and what only the app window can do: app-ui.mjs. */
const appUi = createAppUi({ shutdown: () => shutdown() });
/* The app's version has one source: the desktop shell passes it (STRATA_APP_VERSION, from app/desktop/src-tauri/Cargo.toml). Outside the app it is read from the same file in a checkout, else 'dev'. */
function appVersion() { return appVersionFrom({ env: process.env, here: HERE }); }
const appUpdater = appUi.updater;
const shellNotifier = createShellNotifier();
/** What the page needs for the desktop settings: whether this is the desktop app, the port in use, the saved choices and a busy-port notice. */
function shellState() {
  const saved = readShellPrefs();
  const desktop = !!shellNotifier;
  return {
    desktop,
    tray: desktop && process.platform !== 'linux',
    port: PORT, defaultPort: DEFAULT_PORT,
    pinnedPort: saved.port || null, minimizeToTray: saved.tray,
    autoStart: saved.autoStart === true,
    ...(process.platform === 'linux' && appUi.mode === 'window' ? { startMinimized: saved.startMinimized === true } : {}),
    portNotice: parsePortNotice(process.env.STRATA_PORT_NOTICE),
  };
}
/* The engine that ships inside the installer is put in the components folder when this PC has none (or an older one); no network, hashes checked. The model list waits for it. */
const bundledEngine = control && !process.env.STRATA_NO_BUNDLED_ENGINE
  ? installBundledEngine({ bundleDir: process.env.STRATA_ENGINE_BUNDLE_DIR || resolve(HERE, '..', '..', 'engine-bundle'), components: componentsDirectory(), log: line => console.log(line) })
  : Promise.resolve({ action: 'none' });
const engineBundleDir = process.env.STRATA_ENGINE_BUNDLE_DIR || resolve(HERE, '..', '..', 'engine-bundle');
/* An update from a per-GPU installer leaves its engine-bundle behind; it goes only when the same engine is complete in the store (sizes and hashes). */
cleanupAfterInstall(bundledEngine, { bundleDir: engineBundleDir, components: componentsDirectory() });
const state = {
  bundledEngineSettled: !(control && !process.env.STRATA_NO_BUNDLED_ENGINE),
  bundledWrongMake: null,
  latestVisualChatId: null,
  storageChanging: false,
  modelOperations: 0,
  skillState: [],
  activeAgentWorkspaceId: 'root',
  workspaces: [],
};
bundledEngine.then(() => { state.bundledEngineSettled = true; }, () => { state.bundledEngineSettled = true; });
/* A build made for another make of graphics card is not unpacked; Control's answer then carries the plain sentence (with the right download) instead of its own. */
bundledEngine.then(result => { if (result?.action === 'wrong-make') { state.bundledWrongMake = result.notice; console.log(result.notice); } }, () => {});
if (control) {
  const engineOf = control.engine.bind(control);
  control.engine = async (...args) => {
    const answer = await engineOf(...args);
    return answer && !answer.usable && state.bundledWrongMake ? { ...answer, notice: state.bundledWrongMake, wrongMake: true } : answer;
  };
}
const native=createNativeControl({control,beforeUpdate:()=>agent.prepareForUpdate(),afterUpdate:()=>agent.resumeAfterUpdate(),ready:bundledEngine,appUpdater,hardwareProbe:()=>(hardware.cachedHardware()?.gpus??[]).map((g,n)=>({index:g.index??n,vram_gb:g.vramGb})),directory:store.DATA_DIR,modelsDirectory:()=>store.MODELS_DIR,nativeDataDirectory:store.nativeDataDirectory,beforeLoad:async({onDemand}={})=>{if(models.REAL&&models.library().loaded){if(onDemand)throw new Error('Unload the running model before switching models.');const activeInstanceIds=new Set(runtimeModels.state().instances.map(i=>i.id));if(serving.state().requests.some(r=>ACTIVE_REQUEST_STATES.has(r.state)&&activeInstanceIds.has(r.instanceId)))throw new Error("Finish requests before switching engines.");await models.unload();runtimeState();}},requests:()=>serving.state().requests,changed:value=>hub.send('native',value)});
/* The agent: chats become DeepSeek Harness sessions when that component is installed. It is a separate
   pinned component (STRATA_HARNESS_DIR), not part of this host, so its absence is a visible capability
   state and the chat falls back to the direct path with a notice, never silently to another model. */
// What the person chose in Settings -> Tools (tool groups, web search service and key, the browser, their own tools).
const llmProxy = createLlmProxy({ targetOf: key => agent.llmTarget(key), samplingNow: () => samplingFromExpert(store.get().expert), onMarker: marker => agent.noteToolMarker(marker) });
const agentTools = createAgentTools({ read: () => store.get().agentTools, write: value => store.update({ agentTools: value }), dataDir: store.DATA_DIR, browser: () => ({ ...findBrowser(), cli: findPlaywrightMcp(agent.harnessDir()) }) });
agentTools.ensureFile();
const visionProbe = createVisionProbe();
/** The model APIs as the chat picker sees them: each model says whether it reads pictures (what the person ticked, else what the server answered). Unanswered models are asked in the background. */
function withPictureAnswers(list) {
  const secrets = new Map();
  for (const c of modelProviders.withSecrets()) secrets.set(c.id, c);
  const connections = (list.connections ?? []).map(c => ({ ...c, models: c.models.map(m => {
    const asked = visionProbe.known(c, m.id);
    if ((m.vision == null || m.reasoning == null) && asked === undefined && c.protocol === 'openai-chat' && secrets.has(c.id)) void visionProbe.check(secrets.get(c.id), m.id).catch(() => {});
    // Pictures are on unless the person or the server says no; a model that thinks says so too (OpenRouter's supported_parameters).
    return { ...m, reads: readsPicturesByDefault(m, asked), thinks: !!connectionReasoningEfforts(c, { reasoning: m.reasoning ?? visionProbe.knownThinks(c, m.id) }) };
  }) }));
  return { ...list, connections };
}
/** Why a picture cannot go to this API model, in plain words and with the way to fix it; null when it can. */
async function pictureRefusal(connection, model) {
  if (!connection || !model) return 'This API model is no longer available. Choose another model in the chat picker.';
  if (connection.protocol !== 'openai-chat') return `Pictures can only be sent to model APIs that use the OpenAI chat style. "${connection.name}" uses a different style, so the picture stays in the preview. Add the model through an OpenAI-compatible address (a /v1 address) to send pictures.`;
  // Pictures are on by default: only an explicit no (the person's switch, or the server's own list) stops one.
  if (readsPicturesByDefault(model, await visionProbe.check(connection, model.id))) return null;
  const fix = `open Settings → Models, edit "${connection.name}" and turn on "Read pictures with this model"`;
  return `"${model.name}" is set not to read pictures (or its server says it cannot: a llama-server started without --mmproj, or a text-only model). If that is wrong, ${fix}. Otherwise choose a model that reads pictures.`;
}
const optimizerSettings = () => savedContextOptimizer(store.get().agentChat?.contextOptimizer);
const visualBrowserToken = randomBytes(32).toString('hex');
const shellBridgePort = (() => { try { return process.env.STRATA_SHELL_BRIDGE ? Number(new URL(process.env.STRATA_SHELL_BRIDGE).port) : null; } catch { return null; } })();
const visualBrowser = createVisualBrowserManager({
  hostPort: () => PORT,
  forbiddenPorts: () => [
    ...native.readyInstances().map(i => Number(i.port)).filter(Number.isFinite),
    ...(shellBridgePort ? [shellBridgePort] : []),
  ],
  publish: view => hub.send('browser-view', view),
});
const activeVisualTurns = new Map();
// latestVisualChatId tracked on `state.latestVisualChatId`
const cognitiveMemoryToken = randomBytes(32).toString('hex');
const cognitiveMemoryStore = createCognitiveMemoryStore({ dataDir: store.DATA_DIR });
const workspaceIndexManager = createWorkspaceIndexManager({ dataDir: store.DATA_DIR });


const AGENT_SKILLS = join(store.DATA_DIR, 'agent', 'skills-live');
const agent = createAgentBridge({
  contextOptimizer: optimizerSettings,
  tools: () => agentTools.profileView(),
  skillsDir: () => AGENT_SKILLS,
  visualBrowser: () => (visualBrowser.available().found
    ? { api: `http://127.0.0.1:${PORT}/api/visual-browser`, token: visualBrowserToken }
    : null),
  cognitiveMemory: () => (process.env.STRATA_AGENT_MEMORY === '0'
    ? null
    : { api: `http://127.0.0.1:${PORT}/api/internal/memory`, token: cognitiveMemoryToken }),
  onGoal: (chatId, goal) => hub.send('goal', { chatId, goal }),
  // The person's Response settings (thinking budget, Expert sampling) reach the agent's model through this host's own forwarding endpoint.
  proxyBase: `http://127.0.0.1:${PORT}/api/internal/agent-llm`,
  expertSampling: () => samplingFromExpert(store.get().expert),
  // How far a local engine has got (the 2 s /metrics poll), for the agent's stall watchdog: it moves while a long prompt is read.
  engineProgress: instanceId => engineProgressMark(native.readyInstances().find(i => i.id === instanceId)),
  // #5996: the person's helper time limit (Settings), read when the watchdog looks, so a change applies to helpers already running.
  helperLimitMs: () => (helperLimitMin(store.get().agentChat?.helperLimitMin) ?? 0) * 60_000,
  onPlan: (chatId, event, plan) => hub.send('plan', { chatId, event, plan }),
  onQueue: (chatId, queue) => hub.send('queue', { chatId, queue }),
  onWake: (chatId, requestId) => hub.send('chat-wake', { chatId, requestId }),
  dataDir: store.DATA_DIR,
  componentsDir: componentsDirectory(),
  // The installer ships the Harness next to the host (<install>/host/server -> <install>/harness).
  bundledDir: resolve(HERE, '..', '..', 'harness'),
  defaultLocalId: () => native.defaultInstanceId(),
  localInstances: () => native.readyInstances().map(i => ({
    id: i.id, label: i.label, baseUrl: `http://127.0.0.1:${i.port}/v1`, modelId: i.apiModelId, arch: i.arch ?? null,
    context: i.metrics?.engine?.max_context ?? i.context ?? undefined, key: i.key, vision: i.vision,
    // The engine's request slots: helper agents never outnumber them.
    slots: i.metrics?.live?.slots?.length || i.parallel || 1,
    // The tool servers set up for this model (Settings, Tools): the agent connects to the same ones.
    mcpServers: i.mcpServers,
    // its "Tool timeout (seconds)": the agent waits as long for those servers as the engine does (#5788)
    mcpTimeoutS: i.mcpTimeoutS ?? null,
  })),
  connections: () => modelProviders.withSecrets().map(c => ({ ...c, models: c.models.map(m => ({ ...m, vision: readsPicturesByDefault(m, visionProbe.known(c, m.id)), reasoning: m.reasoning ?? visionProbe.knownThinks(c, m.id) ?? null })) })),
  log: line => console.log(line),
});
// The person's choice of when the assistant summarises an old part of a chat, before the first profile is written.
setCompactionChoice(store.get().agentChat);
/** Where compaction starts on the model the chat would use now, for the Settings line that says it in tokens. */
function compactionModelLine() {
  const list = native.readyInstances();
  const inst = list.find(i => i.id === native.defaultInstanceId()) ?? list[0] ?? null;
  const context = inst?.metrics?.engine?.max_context ?? inst?.context ?? 0;
  if (!inst || !(context > 0)) return null;
  const thresholdTokens = compactionThreshold(context, localOutputBudget(context));
  if (!Number.isFinite(thresholdTokens)) return null;
  return { name: inst.label || inst.apiModelId, context, thresholdTokens, percent: Math.round((thresholdTokens / context) * 100) };
}
/** What Settings -> Chat shows about the summarising point: the saved choice, what answers now, and where it came from. */
function compactionView() {
  const saved = store.get().agentChat ?? {};
  const fromEnv = name => { const v = Number.parseFloat(process.env[name]); return Number.isFinite(v) ? v : null; };
  const validRatio = v => compactionNumber(v, 0.1, 0.99) !== null;
  const validFraction = v => compactionNumber(v, 0, 0.5) !== null;
  const sourceOf = (savedValue, envName, valid) => (valid(savedValue) ? 'setting' : (valid(fromEnv(envName)) ? 'environment' : 'default'));
  return {
    choice: { thresholdRatio: validRatio(saved.thresholdRatio) ? saved.thresholdRatio : null, headroomFraction: validFraction(saved.headroomFraction) ? saved.headroomFraction : null },
    effective: { thresholdRatio: thresholdRatio(), headroomFraction: headroomFraction() },
    defaults: { thresholdRatio: DEFAULT_THRESHOLD_RATIO, headroomFraction: DEFAULT_HEADROOM_FRACTION },
    source: { thresholdRatio: sourceOf(saved.thresholdRatio, 'STRATA_COMPACTION_THRESHOLD_RATIO', validRatio), headroomFraction: sourceOf(saved.headroomFraction, 'STRATA_COMPACTION_HEADROOM_FRACTION', validFraction) },
    model: compactionModelLine(),
  };
}
// storageChanging and modelOperations tracked on `state`
const requestQueue = new RequestQueue(n => monitor.queueWaiting(n));
// The supervisor raises its own event names; surface them on the client stream.
let runtimeModels;
const rawSend = hub.send.bind(hub);
hub.send = (event, payload) => {
  if (event === 'engine-status') rawSend('engine-status', payload);
  else if (event === 'engine-log') rawSend('log', payload);
  else if(event==='models' && runtimeModels){
    runtimeModels.adopt(payload.loaded,{beginner:store.get().beginner,expert:engine.params(),extra:store.get().configExtra??{}});
    rawSend('runtime',runtimeModels.state());rawSend(event,runtimeModels.libraryState(payload));
  } else rawSend(event, payload);
};

/* ------------------------------------------------------------------- boot --- */

const boot = await hardware.detect({ force: true });
models.init(hub);
engine.init(hub);
monitor.init(hub, boot);
monitor.setLiveProbe(() => native.hasActiveWork());
serving.init(hub, { port: PORT, host: HOST });
runtimeModels=createRuntimeModels({hardware:()=>hardware.cachedHardware()??boot,library:()=>models.library(),requests:()=>serving.state().requests,real:models.REAL,changed:value=>{
  if(!models.REAL){const primary=value.instances.find(i=>i.id===value.defaultId);if(store.get().loaded!==(primary?.variantId??null))store.update({loaded:primary?.variantId??null});}
  rawSend('runtime',value);rawSend('models',runtimeModels.libraryState(models.library()));
}});
runtimeModels.adopt(models.library().loaded,{beginner:store.get().beginner,expert:engine.params(),extra:store.get().configExtra??{}});
function runtimeState(){
  if(models.REAL)runtimeModels.adopt(models.library().loaded,{beginner:store.get().beginner,expert:engine.params(),extra:store.get().configExtra??{}});
  return runtimeModels.state();
}

/* No start-up load: the remembered model of the real-engine mode was loaded through a llama.cpp llama-server (0.2.14, also for an imported
   GGUF nobody had loaded). Models run on the Strata engine, whose own start does not come through here. */
const backend = await detectBackend({ force: true });

console.log(`strata host  ·  http://${HOST}:${PORT}`);
console.log(`hardware     ·  ${boot.accelerator.label} / ${boot.accelerator.backend} / ${boot.cpu.cores} cores / ${Math.round(boot.memory.totalGb)} GB`);
const printInference = engine => console.log(`inference    ·  ${models.REAL ? inferenceLine({ backend, engine, settled: state.bundledEngineSettled }) : 'simulated (design iteration) — set STRATA_REAL_ENGINE=1 for a real engine'}`);
if (models.REAL && control && backend.kind === 'unavailable' && state.bundledEngineSettled) void control.engine().catch(() => null).then(printInference);
else printInference(null);
console.log(`models dir   ·  ${store.MODELS_DIR}`);
console.log(`workspace    ·  ${WORKSPACE}`);

/* ------------------------------------------------------------------- data --- */

function setupState() {
  const s = store.get();
  return {
    complete: !!s.setup.complete,
    dismissed: !!s.setup.dismissed,
    choices: s.setup.choices ?? {},
    step: s.setup.step ?? 1,
    flowVersion: 2,
    completedAt: s.setup.completedAt,
    history: s.setup.history ?? [],
    app: { version: appVersion(), modelsDir: store.MODELS_DIR, dataDir: store.DATA_DIR, modelsDirNotice: store.MODELS_DIR_NOTICE },
  };
}


/* ------------------------------------------------------------- workspaces ---
   The host used to expose exactly one root, taken from the environment. A
   sidebar that offers "add a workspace" over a single-root host would be a lie,
   so the roots are now a small persisted registry. The original root is always
   first and cannot be removed, which keeps existing sessions and file paths
   valid. */
const WORKSPACES_FILE = join(store.DATA_DIR, 'workspaces.json');

function loadWorkspaces() {
  try {
    const parsed = JSON.parse(readFileSync(WORKSPACES_FILE, 'utf8'));
    if (Array.isArray(parsed) && parsed.length) {
      const valid = parsed.filter(w => w && typeof w === 'object' && typeof w.id === 'string' && typeof w.path === 'string');
      if (valid.length) {
        // An earlier version saved the app's own folder as the first workspace. The first entry keeps its id (chats point at it) and moves to the default folder.
        if (valid[0]?.id === 'root' && insideApp(valid[0].path)) valid[0] = { ...valid[0], aliases: [...new Set([...(Array.isArray(valid[0].aliases) ? valid[0].aliases : []), valid[0].path])], path: WORKSPACE, name: WORKSPACE_NAME };
        return valid;
      }
    }
  } catch {
    /* first run */
  }
  return [{ id: 'root', name: WORKSPACE_NAME, path: WORKSPACE }];
}

state.workspaces = loadWorkspaces();
/* The folder each chat works in ("Select a folder"): the agent's working folder and sandbox for that chat. */
const chatAttachments = createAttachments();
const nativeDrops = createNativeDrops();
const uploads = createUploads({ dir: join(store.DATA_DIR, 'uploads'), folderOf: chatId => chatRoot(chatId), attachments: chatAttachments });
const PREVIEWS_DIR = join(store.HOME, 'previews');
const INCOMING_ENGINE_DIR = join(store.DATA_DIR, 'incoming-engine');
function runHousekeeping() {
  try { uploads.sweep(); } catch { /* best effort */ }
  try { sweepPreviews(PREVIEWS_DIR); } catch { /* best effort */ }
  try { sweepIncomingEngines(INCOMING_ENGINE_DIR); } catch { /* best effort */ }
}
runHousekeeping();
const housekeepingTimer = setInterval(runHousekeeping, 6 * 3600_000);
housekeepingTimer.unref?.();
const chatFolders = createChatFolders({ file: join(store.DATA_DIR, 'chat-folders.json') });
/* The person's own rules for every answer (#5084): the AGENTS.md the Harness reads in agent mode, added to the plain chat paths' prompt too. */
const userRules = createUserRules({ file: rulesFile(store.DATA_DIR) });
/** Where a chat's files are: its chosen folder, else the folder its agent worked in, else the default workspace (chat-files.mjs). One source for every file route. */
const chatRoot = chatId => chatRootOf({ chosen: chatFolders.get(chatId), used: agent.workingFolder?.(chatId), fallback: state.workspaces[0]?.path ?? WORKSPACE });

function saveWorkspaces() {
  try {
    mkdirSync(store.DATA_DIR, { recursive: true });
    writeFileSync(WORKSPACES_FILE, JSON.stringify(state.workspaces, null, 2));
  } catch (err) {
    console.warn('workspaces · could not persist', err.message);
  }
}


const turnSub = createTurnSubsystem({
  HERE,
  WORKSPACE,
  CONTROL,
  store,
  hub,
  models,
  monitor,
  serving,
  native,
  agentTools,
  modelProviders,
  visionProbe,
  cognitiveMemoryStore,
  workspaceIndexManager,
  requestQueue,
  chatFolders,
  chatAttachments,
  userRules,
  runtimeState,
  state,
  getAgent: () => agent,
  getRuntimeModels: () => runtimeModels,
  getTimeskip: () => timeskip,
});
const {
  CREATED_SKILLS,
  REPO_ROOT,
  PYTHON,
  TS_PYTHON,
  TIMESKIP_REVISE,
  INTERNAL_SECRET,
  timeskipChoices,
  TIMESKIP_CHOICE_CAP,
  trials,
  trialByChat,
  trialActivity,
  executeCognitiveMemoryTool,
  skills,
  syncAgentSkills,
  workspaceListing,
  clientName,
  runAgentTurn,
  runTurn,
  watchTrial,
  stopTrial,
  createTuning,
} = turnSub;

const tuning = createTuning({ repoRoot: REPO_ROOT, python: TS_PYTHON, pythonArgs: PYTHON.args });

/* Time-skip: plan, lever, A all the way, B forked at the lever (notes-split-agent8.md). The older revise-the-draft job above stays reachable with legacy:true. */
const forkTs = createForkTimeskip({ agent, dir: join(store.DATA_DIR, 'timeskip-fork'), notify: (type, data) => hub.send(type, data) });
const timeskip = createTimeSkip({
  repoRoot: REPO_ROOT,
  python: TS_PYTHON,
  pythonArgs: PYTHON.args,
  env: { ...process.env, STRATA_TIMESKIP_DIR: process.env.STRATA_TIMESKIP_DIR ?? '' },
});

const runAgentTask = createAgentTaskRunner({
  agent, workspace: WORKSPACE,
  // The loaded local model. (STRATA_TASK_REMOTE_MODEL="<connection id>:<model id>" lets a developer or an API-only setup name a saved API model instead.)
  choice: () => {
    try { return { instanceId: native.resolveInstance(native.state().defaultId).id }; } catch { /* no local model is ready */ }
    const [connectionId, ...rest] = String(process.env.STRATA_TASK_REMOTE_MODEL ?? '').split(':');
    return connectionId && rest.length ? { connectionId, modelId: rest.join(':') } : null;
  },
});
const tasks = createTaskService({
  read: () => store.get().tasks ?? [],
  write: records => store.update({ tasks: records }),
  notify: task => hub.send('task', { id: task.id, title: task.title, status: task.status, attention: task.attention ?? null, error: task.error ?? null }),
  run: async (task, signal) => {
    if (agent.status().state !== 'unavailable') { const agentResult = await runAgentTask(task, signal); if (agentResult) return agentResult; }
    let text = '', failure = null, demo = !models.REAL;
    await runTurn({ message: task.prompt, signal, client: `Task: ${task.title}`, onFrame: frame => {
      if (frame.type === 'delta') text += frame.text ?? '';
      if (frame.type === 'start') demo = !!frame.demo;
      if (frame.type === 'error') failure = frame.message;
    }});
    if (failure) throw new Error(failure);
    signal.throwIfAborted();
    if (!text) throw new Error('The model returned no answer.');
    return { text, demo };
  },
});
const taskTimer = setInterval(() => { Promise.resolve(tasks.tick()).catch(err => console.error('[strata] task tick:', err)); }, 15000);
taskTimer.unref();

// The share and tunnel listeners take a free port (the next ones above the host's own) instead of a fixed PORT+1 / PORT+2 that Docker, WSL or Hyper-V may hold or reserve.
// The probe listens on the loopback address only: a probe on 0.0.0.0 made Windows Defender Firewall ask "Allow Node.js to communicate on these networks?" on the
// first start of every new install path (QA 0213). Reserved or taken ports are caught on any address; the share listener itself binds 0.0.0.0 only when the person turns sharing on.
const _rawSharePort = Number(process.env.STRATA_SHARE_PORT ?? PORT + 1);
const sharePort = await findFreePort(Number.isInteger(_rawSharePort) && _rawSharePort > 0 && _rawSharePort <= 65535 ? _rawSharePort : PORT + 1, '127.0.0.1', { skip: [PORT] });
const localShare = createLocalShare({ handle: (req, res, path, method) => openai(req, res, path, method, 'share'), hasKey: () => !!store.get().serving?.apiKey, port: sharePort, allowResponses: true, changed: () => serving.setSharing(localShare.state()) });
const _rawTunnelPort = Number(process.env.STRATA_TUNNEL_PORT ?? PORT + 2);
const tunnelPort = await findFreePort(Number.isInteger(_rawTunnelPort) && _rawTunnelPort > 0 && _rawTunnelPort <= 65535 ? _rawTunnelPort : PORT + 2, '127.0.0.1', { skip: [PORT, sharePort] });
const tunnelOrigin = createLocalShare({ handle: (req, res, path, method) => openai(req, res, path, method, 'tunnel'), hasKey: () => !!store.get().serving?.apiKey, host: '127.0.0.1', port: tunnelPort });
const connector = createConnectorInstaller({ directory: join(store.HOME, 'engine', 'cloudflare'), componentDirectory: join(componentsDirectory(), 'cloudflared') });
const cloudflare = createCloudflare({ origin: tunnelOrigin, originUrl: `http://127.0.0.1:${tunnelPort}`, hasKey: () => !!store.get().serving?.apiKey, changed: serving.setTunnel, locate: connector.locate, prepareConnector: connector.ensure, connectorInfo: connector.connector, findRunning: findRunningConnector });
await cloudflare.inspect();

/* --------------------------------------------------------------- routing --- */

const guard = createRequestGuard({ port: PORT, bind: HOST, allowV1Auth: req => !!store.get().serving?.apiKey && serving.authorized(req) });
const server = http.createServer(async (req, res) => {
  const url = requestUrl(req);
  if (!url) return badRequest(res);   // #4397: a bad Host or request target is a 400, never an unhandled rejection
  const path = url.pathname;
  const method = req.method ?? 'GET';

  // #7130: who may use this listener from a browser (request-guard.mjs): this PC's own names as Host, the host's own page as Origin, the page's
  // token on every change, and CORS for /v1 only. A preflight is answered only when its page is allowed to send the request that follows.
  const corsHeaders = guard.cors(req, path);
  for (const name in corsHeaders) res.setHeader(name, corsHeaders[name]);
  const refused = guard.refusal(req, path, method);
  if (refused) return error(res, refused.status, refused.message, { code: refused.code });
  if (method === 'OPTIONS') {
    res.writeHead(204);
    res.end();
    return;
  }

  try {
    if (path.startsWith('/api/')) {
      const modelOperation = !READ_ONLY_METHODS.has(method) && MODEL_OPERATION_PATH_RE.test(path) && !MODEL_OPERATION_EXEMPT_PATHS.has(path);
      if (modelOperation) state.modelOperations++;
      try { return await api(req, res, path, method, url); }
      finally { if (modelOperation) state.modelOperations--; }
    }
    if (path.startsWith('/v1/')) {
      if (state.storageChanging && method !== 'GET') return error(res, 409, 'Wait for the model folder check to finish.');
      return await openai(req, res, apiPath(path), method, 'app');
    }
    return await staticFile(req, res, path);
  } catch (err) {
    if (err instanceof InvalidJsonError) {
      if (res.headersSent) { safeResEnd(res); return; }
      return error(res, 400, err.message);
    }
    if (err instanceof PayloadTooLargeError) {
      if (res.headersSent) { safeResEnd(res); return; }
      return error(res, 413, err.message, { code: err.code });
    }
    console.error('[strata]', err);
    if (res.headersSent) { safeResEnd(res); return; }   // a stream already began: it ends here (a second writeHead would throw out of this handler and end the process)
    error(res, 500, err?.message ?? 'Internal error');
  }
});

async function savedChat(sessionId) {
  const text = await chatStore.read(sessionId);
  return safeParseJsonObject(text)?.session ?? null;
}

function chatHelperRow(sessionId, helperId, saved) {
  if (Array.isArray(saved?.dismissedAgentIds) && saved.dismissedAgentIds.includes(helperId)) return null;
  const recent = agent.helperState(sessionId, helperId);
  const rows = Array.isArray(saved?.agents) ? saved.agents : [];
  const row = recent ?? rows.find(row => row?.id === helperId) ?? null;
  return busyHelper(row) && (!recent || !agent.isRunning(sessionId))
    ? { ...row, status: 'cancelled', description: 'This helper is no longer running.' }
    : row;
}


const staticFile = createStaticHandler({ distDir: DIST, guard });

const handleCoreApi = createCoreApiRoutes({
  HERE, ROOT, DIST, PORT, HOST, WORKSPACE,
  hub, store, chatStore, historyDb, uiResume, trackChatSave, helperRecords, modelProviders, withPictureAnswers, imageModels,
  control, appUi, appVersion, appUpdater, shellNotifier, shellState, native, agent, agentTools,
  visualBrowser, visualBrowserToken, activeVisualTurns, cognitiveMemoryToken, cognitiveMemoryStore,
  mediaIntegration,
  workspaceIndexManager, executeCognitiveMemoryTool, hardware, models, engine, monitor, serving,
  supervisor, runtimeModels, runtimeState, setupState, currentBackend, detectBackend,
  localShare, cloudflare, connector, chatFolders, nativeDrops, shutdown: () => shutdown(), state,
});

const handleWorkspaceApi = createWorkspaceApiRoutes({
  ROOT, PORT, WORKSPACE, insideApp, hub, store, models, native, agent, supervisor,
  modelProviders, visionProbe, tuning, forkTs, timeskip, tasks, chatFolders, chatRoot,
  chatAttachments, uploads, nativeDrops, userRules, workspaceIndexManager, cognitiveMemoryStore,
  runTurn, skills, syncAgentSkills, workspaceListing, saveWorkspaces,
  CREATED_SKILLS, TIMESKIP_REVISE, INTERNAL_SECRET, timeskipChoices, TIMESKIP_CHOICE_CAP,
  trials, trialByChat, trialActivity, watchTrial, stopTrial, state,
});

const { handleAgentApi, openai } = createAgentAndOpenAiRoutes({
  appUi, shellNotifier, shellState,
  WORKSPACE, store, hub, native, agent, agentTools, modelProviders, models, serving,
  runtimeModels, runtimeState, compactionView, optimizerSettings, helperRecords, chatFolders,
  savedChat, chatHelperRow, runTurn, clientName, trialByChat, stopTrial, state,
});

const rx7800xtReloadHook = createDesktopEngineReloadHook({
  logger: console,
  onPresetUpdated: ({ reason, flags }) => {
    const effectiveEnv = buildEffectiveDesktopOptEnv(process.env, { env: flags });
    const appliedEnv = {
      STRATA_KV_FP8: effectiveEnv.STRATA_KV_FP8,
      STRATA_NO_ARENA_THP: effectiveEnv.STRATA_NO_ARENA_THP,
      STRATA_RX7800XT_AUTO_OPT: effectiveEnv.STRATA_RX7800XT_AUTO_OPT,
    };
    Object.assign(process.env, appliedEnv);
    hub.send('rx7800xt-preset-updated', { reason, effectiveEnv: appliedEnv });
  },
  getActiveRuntime: () => {
    const ready = native.readyInstances();
    if (!ready.length) return null;
    const preferredId = native.defaultInstanceId();
    return ready.find(i => i.id === preferredId) ?? ready[0];
  },
  restartRuntime: async ({ active }) => {
    if (!active?.id) return;
    const reloadPayload = active.loadArgs ?? (active.model ? { model: active.model } : null);
    if (!reloadPayload) throw new Error('Active runtime is missing model reload arguments');
    await native.unload(active.id);
    const res = await native.operation('load', reloadPayload);
    if (res && res.ok === false) {
      throw new Error(res.error || 'Failed to reload runtime after unload');
    }
  },
});
const handleRx7800xtApi = createRx7800xtRouter({ workspaceRoot: WORKSPACE, engineReloadHook: rx7800xtReloadHook });
const localRlhf = mountLocalRlhfMiddleware({ dataDir: store.DATA_DIR });

async function api(req, res, path, method, url) {
  if (path === '/api/rx7800xt' || path.startsWith('/api/rx7800xt/')) {
    await handleRx7800xtApi(req, res);
    return undefined;
  }
  if (path.startsWith('/api/local-rlhf/') && await localRlhf.handler(req, res)) return undefined;
  if ((await handleCoreApi(req, res, path, method, url)) !== false) return undefined;
  if ((await handleWorkspaceApi(req, res, path, method, url)) !== false) return undefined;
  if ((await handleAgentApi(req, res, path, method, url)) !== false) return undefined;

  // --- chat ---------------------------------------------------------------
  if ((path === '/api/chat/stream' || path === '/api/plan/start-goal') && method === 'POST') {
    const body = await readJsonObject(req,12*1024*1024);
    if (path === '/api/plan/start-goal') { body.message = '/plan start'; if (typeof body.planId !== 'string') return error(res, 400, 'planId is required'); }
    let images;try{const named=Array.isArray(body.imageIds)&&body.imageIds.length?uploads.dataUrls(typeof body.sessionId==='string'?body.sessionId:'',body.imageIds):[];images=validateChatImages([...(Array.isArray(body.images)?body.images:[]),...named]);}catch(e){return error(res,400,e.message);}
    if(images.length&&body.remoteModel){const own=modelProviders.withSecrets().find(c=>c.id===body.remoteModel.connectionId);const row=own?.models.find(m=>m.id===body.remoteModel.modelId);const refused=await pictureRefusal(own,row);if(refused)return error(res,409,refused);}
    else if(images.length){let selected;try{selected=native.resolveInstance(body.nativeModelId??native.state().defaultId);}catch(e){return error(res,409,e.message);}if(!selected.vision)return error(res,409,'This model was started without picture reading. Open Models, turn on Read pictures and load it again, or choose a model that reads pictures.');}
    // The goal bar's Resume has no words of its own: it is the same turn as "/goal resume".
    const message = body.goalAction === 'resume' ? '/goal resume' : String(body.message ?? '').trim();
    if (!message) return error(res, 400, 'message is required');
    /* Which workspace the caller is in, so a skill narrowed to one project
       does not fire in another. */
    const workspaceId = typeof body.workspaceId === 'string' ? body.workspaceId : null;

    res.writeHead(200, NDJSON_STREAM_HEADERS);
    keepStreamAlive(res);   // #4878: a quiet turn stays open; the timer ends with the response
    const controller = new AbortController();
    res.on('close', () => { if (!res.writableEnded) controller.abort(); });

    /* Agent turn, when the component is there and this request can use it. A client that disappears
       detaches from the turn (it keeps running in the Harness); Stop is its own request. */
    const chatId = typeof body.sessionId === 'string' && body.sessionId ? body.sessionId : null;
    const chatOnlyMode = body.mode === 'chat';
    const agentSkip = process.env.STRATA_AGENT === 'off' ? 'The agent is turned off (STRATA_AGENT=off).'
      : body.agent === false || body.tools === false || chatOnlyMode ? 'This chat runs without the agent.'
      : !chatId ? 'This request did not name a chat.'
      : !(body.remoteModel || native.hasLive()) ? 'The agent needs a loaded Strata model or an API model.'
      : null;
    if (chatId && !agentSkip) {
      const capability = agent.status();
      const turnCwd = chatFolders.get(chatId) ?? (workspaceId ? state.workspaces.find(w => w.id === workspaceId)?.path : null) ?? WORKSPACE;
      if (capability.state !== 'unavailable') {
        const skipped = mcpSkippedNotices(capability.skippedServers);
        for (const notice of skipped) safeSseWrite(res, `${JSON.stringify({ type: 'notice', ...notice })}\n`);
        state.latestVisualChatId = chatId;
        activeVisualTurns.set(chatId, {
          sessionId: chatId,
          workspacePath: turnCwd,
          mode: typeof body.mode === 'string' ? body.mode : 'manual',
          history: Array.isArray(body.history) ? body.history : [],
          vision: !body.remoteModel && !!native.readyInstances().find(i => i.id === (body.nativeModelId ?? native.state().defaultId))?.vision,
        });
        try {
          await runAgentTurn({ res, controller, chatId, body, message, workspaceId, images });
        } finally {
          activeVisualTurns.delete(chatId);
        }
        safeResEnd(res);
        return undefined;
      }
      let priorArtifactHtml = null;
      try {
        const storedSession = await savedChat(chatId);
        const msgs = storedSession?.messages;
        if (Array.isArray(msgs)) {
          outer: for (let i = msgs.length - 1; i >= 0; i--) {
            const arts = msgs[i]?.artifacts;
            if (!Array.isArray(arts)) continue;
            for (let j = arts.length - 1; j >= 0; j--) {
              const a = arts[j];
              if (a?.kind === 'website' && typeof a.content === 'string' && a.content.trim()) {
                priorArtifactHtml = a.content;
                break outer;
              }
            }
          }
        }
      } catch { priorArtifactHtml = null; }
      const wantsVisual = visualBrowser.available().found && shouldUseVisualBrowser({
        message,
        history: Array.isArray(body.history) ? body.history : [],
        hasActiveBrowser: !!visualBrowser.getState(chatId)?.active || !!priorArtifactHtml,
        explicit: body.visualBrowser === true,
      });
      if (wantsVisual) {
        let endpoint = null;
        let servingEntry = null;
        const turnStarted = Date.now();
        const turnCancel = new AbortController();
        const combinedTurn = combineAbortSignals([controller.signal, turnCancel.signal]);
        const turnSignal = combinedTurn.signal;
        if (body.remoteModel) {
          try {
            const resolved = modelProviders.resolve(body.remoteModel);
            if (resolved.connection.protocol === 'openai-chat') {
              endpoint = {
                baseUrl: resolved.connection.baseUrl,
                apiKey: resolved.connection.apiKey || '',
                modelId: resolved.model.id,
                label: resolved.model.name || resolved.model.id,
                contextMax: resolved.model.contextMax ?? 128000,
                vision: resolved.model.vision !== false,
                remoteModel: true,
              };
              servingEntry = serving.open({
                client: 'Strata chat',
                endpoint: '/chat/completions',
                model: `${resolved.connection.name} · ${resolved.model.name}`,
                cancel: () => turnCancel.abort(),
              });
            }
          } catch { endpoint = null; }
        } else if (native.hasLive() || body.nativeModelId) {
          try {
            const instance = native.resolveInstance(body.nativeModelId ?? native.state().defaultId);
            const modelTag = String(instance.model ?? instance.apiModelId ?? '');
            const hy4Local = instance.arch === 'hy4flash' || HY4_FLASH_RE.test(modelTag);
            const inklingLocal = instance.arch === 'inkling2_loop' || INKLING2_MINI_RE.test(modelTag);
            const thinkKey = String(body.thinking ?? 'high').toLowerCase();
            const effortWord = hy4Local
              ? (HY4_EFFORT_MAP[thinkKey] ?? 'high')
              : inklingLocal
                ? (INKLING_EFFORT_MAP[thinkKey] ?? thinkKey)
                : (DEFAULT_EFFORT_MAP[thinkKey] ?? thinkKey);
            const tBudget = Number.isInteger(body.thinkingBudget) && body.thinkingBudget > 0 ? Math.min(body.thinkingBudget, 262144) : 0;
            endpoint = {
              baseUrl: `http://127.0.0.1:${instance.port}/v1`,
              apiKey: instance.key,
              modelId: instance.apiModelId,
              label: instance.label,
              contextMax: instance.metrics?.engine?.max_context ?? instance.context ?? 32768,
              vision: !!instance.vision,
              remoteModel: false,
              extra: {
                reasoning_effort: effortWord,
                ...(tBudget > 0 && thinkKey !== 'off' ? { reasoning_budget_tokens: tBudget } : {}),
              },
            };
            servingEntry = serving.open({
              client: 'Strata chat',
              endpoint: '/chat/completions',
              model: instance.apiModelId,
              instanceId: instance.id,
              gpuIds: instance.gpus.map(String),
              cancel: () => turnCancel.abort(),
            });
          } catch { endpoint = null; }
        }
        if (endpoint) {
          if (servingEntry) serving.mark(servingEntry.id, { state: 'generating' });
          const applied = selectSkills(state.skillState, message, workspaceId);
          try {
            const out = await runVisualBrowserTurn({
              visualBrowser,
              sessionId: chatId,
              message: withSkills(state.skillState, message, workspaceId),
              history: historyWithSkills(state.skillState, Array.isArray(body.history) ? body.history : [], workspaceId),
              savedHtml: priorArtifactHtml,
              images,
              systemPrompt: [SYSTEM_PROMPT, userRules.promptBlock()].filter(Boolean).join('\n\n'),
              workspacePath: turnCwd,
              mode: typeof body.mode === 'string' ? body.mode : 'manual',
              endpoint,
              skills: applied.map(s => s.name),
              signal: turnSignal,
              onFrame: frame => {
                if (!res.writableEnded && !res.destroyed) {
                  safeSseWrite(res, `${JSON.stringify(servingEntry ? { ...frame, requestId: servingEntry.id } : frame)}\n`);
                }
              },
            });
            if (servingEntry) {
              serving.mark(servingEntry.id, { tokensIn: out.tokensIn, tokensOut: out.tokensOut, tps: out.tps, promptTps: out.promptTps, usageSource: 'reported' });
              serving.finish(servingEntry.id, { tokensOut: out.tokensOut, durationMs: Date.now() - turnStarted });
            }
          } catch (err) {
            const msg = turnSignal.aborted ? 'Request cancelled. Partial output is preserved.' : (err?.message ?? 'Browser turn failed.');
            if (servingEntry) serving.finish(servingEntry.id, { durationMs: Date.now() - turnStarted, error: msg });
            if (!res.writableEnded && !res.destroyed && !turnSignal.aborted) {
              safeSseWrite(res, `${JSON.stringify({ type: 'error', message: msg, ...(servingEntry ? { requestId: servingEntry.id } : {}) })}\n`);
            }
          } finally {
            combinedTurn.cleanup();
          }
          safeResEnd(res);
          return undefined;
        }
        combinedTurn.cleanup();
      }
      safeSseWrite(res, `${JSON.stringify({ type: 'notice', code: 'agent-unavailable', message: `${capability.reason}`, ...(capability.detail ? { details: capability.detail } : {}) })}\n`);
    } else if (agentSkip && chatId && body.agent !== false && body.tools !== false && !chatOnlyMode && process.env.STRATA_AGENT !== 'off') {
      safeSseWrite(res, `${JSON.stringify({ type: 'notice', code: 'agent-skipped', message: agentSkip })}\n`);
    }

    // A plain chat turn says what it is doing too (reading the message, thinking with a token count, writing).
    const plain = withPlainStatus(frame => { safeSseWrite(res, `${JSON.stringify(frame)}\n`); });
    const onPlainClose = () => plain.dispose();
    res.on('close', onPlainClose);
    try {
      await runTurn({
        message,
        history: Array.isArray(body.history) ? body.history : [],
        onFrame: plain,
        signal: controller.signal,
        req,
        client: 'Strata chat',
        workspaceId,
        sessionId: typeof body.sessionId === 'string' ? body.sessionId : null,
        remoteModel: body.remoteModel ?? null,
        maxTokens:body.maxTokens,
        nativeModelId:body.nativeModelId,
        images,useTools:body.useTools===true,thinking:body.thinking??'high',thinkingBudget:Number.isInteger(body.thinkingBudget)&&body.thinkingBudget>=0?Math.min(body.thinkingBudget,262144):undefined,rx7800xtAutoTune:(body.rx7800xtAutoTune&&typeof body.rx7800xtAutoTune==='object'&&!Array.isArray(body.rx7800xtAutoTune))?body.rx7800xtAutoTune:null,
      });
    } finally {
      res.off('close', onPlainClose);
      plain.dispose();
    }
    safeResEnd(res);
    return undefined;
  }


  return error(res, 404, `No route for ${method} ${path}`);
}

/* ------------------------------------------------------------------ start --- */

server.on('error', error => {
  if (server.listening) { console.error(`[strata] ${error.message}`); return; }
  // a taken or Windows-reserved port: one plain sentence instead of a stack trace
  console.error(`[strata] ${listenProblem(error, PORT, HOST)}`);
  process.exit(1);
});
server.listen(PORT, HOST, () => {
  if (process.send) process.send({ type: 'strata-ready', port: PORT });
  // Engines a lost owner left behind (an earlier crash, an older version): ended after a PID + start time + command-line check.
  if (control && process.env.STRATA_PACKAGED === '1') control.cleanup().catch(() => {});
  // A9: the first read of this PC (the graphics cards, the engine, the models: a few seconds) starts now, while the window is still opening,
  // instead of when the first page asks. The first-run "Your model" step then often finds the list ready. It reads only; nothing is downloaded.
  if (control && process.env.STRATA_PACKAGED === '1') Promise.resolve(native.refresh(false)).catch(() => { /* the page's own read tells the person */ });
  if (process.env.STRATA_PACKAGED !== '1' && (native.hasPendingResume?.() || (control && native.autoLoad().enabled))) Promise.resolve(native.refresh(false)).catch(() => {});
});

const CHAT_DRAIN_MS = Math.min(15000, Math.max(500, Number(process.env.STRATA_SHUTDOWN_CHAT_DRAIN_MS) || 5000));
let stopping=false;
let parentWatchTimer=null;
const shutdown = async () => {
  if(stopping)return;stopping=true;
  clearInterval(housekeepingTimer);
  clearInterval(taskTimer);if(parentWatchTimer)clearInterval(parentWatchTimer);tasks.close();
  const timeout=setTimeout(()=>process.exit(0),control?45000:10000);timeout.unref();   // stopping an engine through Control: drained (15 s), then ended; the shell's deadline is longer
  server.close();
  // #6661: drain any in-flight or queued chat saves to disk before tearing down sockets and exiting.
  await drainChatStore(chatStore, { inFlight: inFlightChatSaves, timeoutMs: CHAT_DRAIN_MS });
  server.closeAllConnections?.();
  await Promise.allSettled([localShare.stop(),cloudflare.stop(),handleCoreApi.stopGlimmer?.(),native.close(),agent.close(),visualBrowser.close(),localRlhf.shutdown()]);
  cognitiveMemoryStore.close();
  workspaceIndexManager.close();
  historyDb.close();
  await drainChatStore(chatStore, { timeoutMs: 1000 });
  process.exit(0);
};
// Every ordinary way of being told to stop takes the clean path: Ctrl+C, kill, the terminal closing (SIGHUP), Ctrl+Break.
for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP', 'SIGBREAK']) { try { process.on(signal, () => { void shutdown().catch(err => { console.error('[strata] shutdown:', err); process.exit(1); }); }); } catch { /* not on this platform */ } }
// Started by the desktop shell: when the shell is gone (killed, crashed, logged off) stop what this app started and leave.
// POSIX re-parents us (ppid changes); Windows keeps the old ppid, so the pid is probed (signal 0 never signals).
if (process.env.STRATA_EXIT_WITH_PARENT === '1') {
  const parent = process.ppid;
  const gone = () => {
    if (process.ppid !== parent) return true;
    try { process.kill(parent, 0); return false; } catch (e) { return e.code === 'ESRCH'; }
  };
  parentWatchTimer = setInterval(() => { if (gone()) void shutdown().catch(err => { console.error('[strata] shutdown:', err); process.exit(1); }); }, 1000);
  parentWatchTimer.unref?.();
}

process.on('unhandledRejection', err => {
  console.error('[strata] unhandledRejection:', err);
});

export { server, VARIANTS };
