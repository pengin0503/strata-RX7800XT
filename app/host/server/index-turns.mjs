import { memoryToolResult } from './cognitive-memory.mjs';
/**
 * Turn execution, cognitive memory tools, skills registry, workspace listing,
 * Time-skip trial watchers, and tuning CLI wrapper for the Strata host.
 */
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { join, resolve } from 'node:path';
import { randomBytes } from 'node:crypto';
import { tuningDir } from './platform-paths.mjs';
import { resolvePython } from './python-resolver.mjs';
import { materializeSkills, parseSkillFile } from './skill-files.mjs';
import { selectSkills, withSkills, historyWithSkills } from './skill-selection.mjs';
import { streamChat, proxyCompletion, strataChatOptions } from './inference.mjs';
import { variant } from './catalog.mjs';
import { plainNoModel } from './no-model-text.mjs';
import { plainTurnFailure } from './agent/agent-bridge.mjs';
import { withPlainStatus } from './agent/status.mjs';
import { withAttachments } from './chat-files.mjs';
import { forgetTrial } from './timeskip.mjs';
import { combineAbortSignals, safeParseJsonObject, safeSseWrite } from './index-static.mjs';

export const SYSTEM_PROMPT = `You are Strata, a local inference assistant running entirely on this computer.
Answer plainly and briefly. Use only tools actually offered to you. Ask for file content when no file tool is available.
Say when you do not know. Never claim to have done something you have not done.`;

const BUNDLED_SKILLS = Object.freeze([
  Object.freeze({
    id: 'commit-messages',
    body: `Write the commit message for the staged change.

Subject line: conventional commits, imperative mood, at most 72 characters.
Body: one paragraph explaining why the change was made, not what changed —
the diff already says what changed. Wrap at 72 columns.

If the diff contains more than one unrelated change, say so instead of
inventing a single narrative for it.`,
    name: 'Commit messages',
    description: 'Writes conventional-commit messages from a diff, with a scope line and a why-paragraph.',
    source: 'bundled',
    enabled: true,
    triggers: Object.freeze(['commit', 'git message', 'stage these changes']),
    sizeKb: 3.2,
  }),
  Object.freeze({
    id: 'code-review',
    body: `Review the code that follows and report findings.

Correctness first: wrong results, unhandled cases, races, resource leaks.
Then security. Then clarity. Style last, and only where it hides a bug.

For each finding give the line, what is wrong, and what would fix it. If the
code is fine, say that plainly rather than inventing minor notes to seem
useful. Never restate what the code does.`,
    name: 'Code review',
    description: 'Reviews a file or diff for correctness first, style second, and reports findings with line numbers.',
    source: 'bundled',
    enabled: true,
    triggers: Object.freeze(['review this', 'find bugs', 'check my code']),
    sizeKb: 5.6,
  }),
  Object.freeze({
    id: 'release-notes',
    body: `Turn the merged commits into release notes a user would understand.

Group by Feature, Fix, and Breaking change. Write for someone who uses the
product, not someone who wrote it: no commit hashes, no internal file names,
no "refactored X".

Omit anything with no user-visible effect. If nothing user-visible shipped,
say so in one line rather than padding.`,
    name: 'Release notes',
    description: 'Turns merged commits into user-facing release notes grouped by feature, fix and breaking change.',
    source: 'bundled',
    enabled: false,
    triggers: Object.freeze(['release notes', 'changelog', 'what shipped']),
    sizeKb: 2.8,
  }),
  Object.freeze({
    id: 'hardware-report',
    body: `Explain what this machine can run, in plain language.

Lead with the verdict: which model classes will run comfortably, which will be
tight, which will not fit. Then the evidence — CPU, accelerator, memory — in
that order of importance to the reader.

Avoid jargon a non-technical person would not know: "unified memory", not
"UMA"; "graphics memory", not "VRAM". Give sizes in GB and say what they mean
for the choice being made.`,
    name: 'Hardware report',
    description: 'Explains what this machine can run, in plain language, from the detected CPU, GPU and memory.',
    source: 'bundled',
    enabled: true,
    triggers: Object.freeze(['can this run', 'my hardware', 'how fast']),
    sizeKb: 2.1,
  }),
]);

const SKIP_DIRS = new Set(['node_modules', '.git', '.npm-cache', '.strata', '.shots', 'dist', '.vite', '__pycache__', '.cache']);
const TERMINAL_TRIAL_PHASES = new Set(['completed', 'cancelled', 'failed', 'interrupted']);
const HYPHEN_GLOBAL_RE = /-/g;
const FIRST_CHAR_RE = /^./;
const READABLE_EXT_RE = /\.(md|txt|json|ts|tsx|mjs|js|css)$/;
const UA_CURL_RE = /curl/i;
const UA_PYTHON_RE = /python|httpx|requests/i;
const UA_NODE_RE = /node|undici|axios/i;
const UA_STRATA_RE = /strata/i;
const HTTP_ERR_RE = /HTTP [45]\d\d/;
const GOAL_CMD_RE = /^\/goal(?:\s+([\s\S]*))?$/i;
const PLAN_CMD_RE = /^\/plan(?:\s+([\s\S]*))?$/i;
const RESEARCH_CMD_RE = /^\/research(?:\s+([\s\S]*))?$/i;
const COMPACT_CMD_RE = /^\/compact\s*$/i;
const JOB_ID_HEX_RE = /^[0-9a-f]{8,64}$/;
const EMPTY_STRING_ARRAY = Object.freeze([]);
const MAX_CONSOLIDATE_TEXT_CHARS = 2_000_000;
const REMOTE_SYSTEM_PROMPT = 'You are Strata, a helpful assistant. Answer clearly. Do not claim to have read files or performed actions unless their results are included in the conversation.';

function lastNonEmptyLine(text) {
  let end = text.length;
  while (end > 0) {
    const ch = text.charCodeAt(end - 1);
    if (ch === 10 || ch === 13 || ch === 32 || ch === 9) end--;
    else break;
  }
  if (end === 0) return '';
  const nl = text.lastIndexOf('\n', end - 1);
  return nl >= 0 ? text.slice(nl + 1, end) : text.slice(0, end);
}

export function createTurnSubsystem(ctx) {
  const {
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
    getAgent,
    getRuntimeModels,
    getTimeskip,
  } = ctx;

function executeCognitiveMemoryTool(name, args = {}, fallbackWorkspace = WORKSPACE) {
  const wsPath = typeof args.workspace_path === 'string' && args.workspace_path.trim() ? args.workspace_path.trim() : fallbackWorkspace;
  if (name === 'memory_remember') {
    const out = cognitiveMemoryStore.remember({
      title: args.title,
      content: args.content,
      kind: args.kind ?? 'convention',
      scope: args.scope ?? (wsPath ? 'workspace' : 'global'),
      workspacePath: wsPath,
      citedFiles: Array.isArray(args.cited_files) ? args.cited_files : [],
      source: 'tool',
    });
    return memoryToolResult(out);
  }
  if (name === 'memory_recall') {
    const hits = cognitiveMemoryStore.recall({
      query: args.query ?? '',
      kind: args.kind ?? null,
      workspacePath: wsPath,
      limit: args.limit ?? 6,
    });
    if (!hits.length) return { text: 'No matching saved memories found.' };
    const lines = hits.map(m => `[${m.id}] (${m.kind}, ${m.scope}${m.stale ? `, verify: ${m.staleFiles.join(', ')}` : ''}) ${m.title}\n  ${m.content}`);
    return { text: lines.join('\n\n') };
  }
  if (name === 'memory_list') {
    const items = cognitiveMemoryStore.list({ workspacePath: wsPath, limit: args.limit ?? 20 });
    if (!items.length) return { text: 'No saved memories in this workspace or global scope.' };
    return { text: items.map(m => `[${m.id}] (${m.kind}, ${m.scope}) ${m.title}: ${m.content}`).join('\n') };
  }
  if (name === 'memory_forget') {
    const res = cognitiveMemoryStore.forget({ id: args.id ?? null, query: args.query ?? null, workspacePath: wsPath });
    return { text: res.removed ? `Removed memory ${res.ids.join(', ')}.` : 'No matching memory found to remove.' };
  }
  if (name === 'workspace_search') {
    const blockedFolders = agentTools.profileView().blockedFolders ?? [];
    const { stats, results } = workspaceIndexManager.searchWorkspace({
      workspacePath: wsPath,
      query: args.query,
      pathFilter: args.path_filter ?? null,
      limit: args.limit ?? 6,
      blockedFolders,
    });
    if (!results.length) {
      return { text: `No matching code excerpts in ${stats.indexedFiles} indexed files.` };
    }
    const formatted = results.map((r, idx) => `[#${idx + 1}] ${r.header} (score ${r.score})\n${r.snippet}`).join('\n\n---\n\n');
    return { text: `Found ${results.length} hybrid match(es) across ${stats.indexedFiles} indexed files:\n\n${formatted}` };
  }
  throw new Error(`Unknown Strata memory tool: ${name}`);
}


/** Skills written in the Skills page live here (one folder each, SKILL.md inside). */
const CREATED_SKILLS = join(store.DATA_DIR, 'skills');
/** What the agent scans: the whole current list, written out by syncAgentSkills (the Harness watches it, so no restart). */
const AGENT_SKILLS = join(store.DATA_DIR, 'agent', 'skills-live');
/** Skill id -> the folder a written or added skill lives in, so the files beside its SKILL.md go to the agent too (#6245). Kept here, not on the
 *  skill, which the page receives. */
const skillFolders = new Map();

function skills() {
  // Two places hold skills a person brought or wrote: the app's own folder (written in the Skills page) and the workspace's skills folder (added
  // with "Add skill"). Both are plain `<name>/SKILL.md` folders; the frontmatter (name, description) is optional.
  const storeData = store.get();
  const removed = new Set(Array.isArray(storeData.removedSkills) ? storeData.removedSkills : []);
  const skillEdits = storeData.skillEdits;
  const out = [];
  for (let i = 0; i < BUNDLED_SKILLS.length; i++) {
    const s = BUNDLED_SKILLS[i];
    if (removed.has(s.id)) continue;
    const edit = skillEdits?.[s.id];
    out.push(edit ? { ...s, ...edit } : { ...s });
  }
  skillFolders.clear();
  for (const [dir, source, prefix] of [[CREATED_SKILLS, 'created', 'my-'], [join(WORKSPACE, 'skills'), 'workspace', 'ws-']]) {
    let entries;
    try { if (!existsSync(dir) || !statSync(dir).isDirectory()) continue; entries = readdirSync(dir); } catch { continue; }
    for (let i = 0; i < entries.length; i++) {
      const name = entries[i];
      const full = join(dir, name);
      try { if (!statSync(full).isDirectory()) continue; } catch { continue; }
      let text = '', sizeKb = 1;
      const md = join(full, 'SKILL.md');
      try { text = readFileSync(md, 'utf8'); sizeKb = Math.max(0.1, statSync(md).size / 1024); } catch { /* a folder with no SKILL.md is listed but has nothing to show */ }
      const parsed = parseSkillFile(text);
      const id = `${prefix}${name}`;
      const spaced = name.replace(HYPHEN_GLOBAL_RE, ' ');
      skillFolders.set(id, full);
      const item = {
        id,
        name: parsed.title ?? spaced.replace(FIRST_CHAR_RE, c => c.toUpperCase()),
        description: parsed.description ?? (source === 'created' ? 'A skill you wrote.' : `Workspace skill loaded from ${name}/SKILL.md`),
        source,
        enabled: true,
        triggers: [spaced],
        body: parsed.body,
        sizeKb: Number(sizeKb.toFixed(1)),
      };
      const edit = skillEdits?.[id];
      out.push(edit ? { ...item, ...edit } : item);
    }
  }
  return out;
}

const initialSkillPrefs = store.get().skillPreferences;
state.skillState = skills().map((s) => {
  const pref = initialSkillPrefs?.[s.id];
  return {
    ...s,
    // `enabled` is the standing answer; `onlyIn` narrows it to one workspace.
    // A skill written for one project is noise in another, and a plain on/off
    // switch cannot express "here but not there".
    enabled: pref?.enabled ?? s.enabled,
    onlyIn: pref?.onlyIn ?? null,
    useCount: 0,
    lastUsedAt: null,
  };
});

/**
 * Write the skills the agent may use into its folder. Global skills and skills scoped to `activeAgentWorkspaceId`
 * stay enabled; skills scoped to a different workspace are written as hidden (`disable-model-invocation: true`) so
 * workspace-scoped skills work in Agent mode without leaking across projects.
 */
let lastSyncedSkillsFingerprint = '';

function computeSkillsSyncFingerprint(activeWs, list) {
  let fp = `${activeWs ?? ''} ${list.length}`;
  for (let i = 0; i < list.length; i++) {
    const s = list[i];
    const effectiveEnabled = s.onlyIn && s.onlyIn !== activeWs ? false : !!s.enabled;
    fp += `${s.id}${effectiveEnabled ? '1' : '0'}${s.name ?? ''}${s.description ?? ''}${s.body?.length ?? 0}${skillFolders.get(s.id) ?? ''}`;
  }
  return fp;
}

function syncAgentSkills(workspaceId = state.activeAgentWorkspaceId) {
  if (workspaceId) state.activeAgentWorkspaceId = workspaceId;
  try {
    const activeWs = state.activeAgentWorkspaceId;
    const list = state.skillState;
    const fp = computeSkillsSyncFingerprint(activeWs, list);
    if (fp === lastSyncedSkillsFingerprint && existsSync(AGENT_SKILLS)) return;
    let needsScopedCopy = false;
    for (let i = 0; i < list.length; i++) {
      if (list[i].onlyIn && list[i].onlyIn !== activeWs) { needsScopedCopy = true; break; }
    }
    const scoped = needsScopedCopy
      ? list.map(s => (s.onlyIn && s.onlyIn !== activeWs ? { ...s, enabled: false } : s))
      : list;
    materializeSkills(AGENT_SKILLS, scoped, skillFolders);
    lastSyncedSkillsFingerprint = fp;
  } catch (e) { console.warn('skills · could not write the agent skills folder:', e.message); }
}
syncAgentSkills();

/** Whether a skill applies, given where the reader is. */
/**
 * Records which enabled skills a prompt actually triggered.
 *
 * The triggers were decorative: nothing consulted them, so a skill's list was a
 * claim the product could not back up. Matching them here is what makes "used in
 * N conversations" possible rather than invented.
 */
function noteSkillUse(selected) {
  if (!Array.isArray(selected) || !selected.length) return;
  const singleId = selected.length === 1 ? selected[0].id : null;
  let hit = null;
  if (singleId === null) {
    hit = new Set();
    for (let i = 0; i < selected.length; i++) hit.add(selected[i].id);
  }
  const now = new Date().toISOString();
  const prev = state.skillState;
  const next = new Array(prev.length);
  for (let i = 0; i < prev.length; i++) {
    const s = prev[i];
    const matched = hit ? hit.has(s.id) : s.id === singleId;
    next[i] = matched ? { ...s, useCount: (s.useCount ?? 0) + 1, lastUsedAt: now } : s;
  }
  state.skillState = next;
  hub.send('skills', state.skillState);
}


/**
 * Files a tool proposal could plausibly name.
 *
 * Scanned from the workspace so the demo proposes something that exists — it
 * used to name `README.md` unconditionally, including on machines with none.
 */
function readableCandidates(root = WORKSPACE, depth = 3) {
  const out = [];
  const walk = (dir, relPrefix, at) => {
    if (at > depth || out.length > 60) return;
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (let i = 0; i < entries.length; i++) {
      if (out.length > 60) return;
      const e = entries[i];
      const name = e.name;
      if (name.charCodeAt(0) === 46 || name === 'node_modules') continue;
      const rel = relPrefix ? join(relPrefix, name) : name;
      if (e.isDirectory()) walk(join(dir, name), rel, at + 1);
      else if (READABLE_EXT_RE.test(name)) out.push(rel);
    }
  };
  walk(root, '', 0);
  return out;
}


function workspaceListing(root = WORKSPACE) {
  const entries = [];
  const walk = (dir, prefix = '', depth = 0) => {
    if (depth > 2) return;
    let dirents;
    try {
      dirents = readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    const limit = Math.min(dirents.length, 60);
    for (let i = 0; i < limit; i++) {
      const dirent = dirents[i];
      const name = dirent.name;
      if (SKIP_DIRS.has(name) || name.startsWith('.DS')) continue;
      if (dirent.isSymbolicLink()) continue;
      const full = join(dir, name);
      const rel = prefix ? `${prefix}/${name}` : name;
      if (dirent.isDirectory()) {
        entries.push({ path: rel, kind: 'dir' });
        walk(full, rel, depth + 1);
        continue;
      }
      let st;
      try {
        st = statSync(full);
      } catch {
        continue;
      }
      if (st.isDirectory()) {
        entries.push({ path: rel, kind: 'dir' });
        walk(full, rel, depth + 1);
      } else {
        entries.push({ path: rel, kind: 'file', sizeKb: st.size / 1024, updatedAt: st.mtime.toISOString() });
      }
    }
  };
  walk(root);
  entries.sort((a, b) =>
    a.kind === b.kind ? a.path.localeCompare(b.path) : a.kind === 'dir' ? -1 : 1,
  );
  return { path: root, entries };
}

/* ----------------------------------------------------------------- chat io --- */

function clientName(req) {
  const ua = req.headers['user-agent'] ?? '';
  const header = req.headers['x-strata-client'];
  if (typeof header === 'string' && header) return header;
  if (UA_CURL_RE.test(ua)) return 'curl';
  if (UA_PYTHON_RE.test(ua)) return 'Python client';
  if (UA_NODE_RE.test(ua)) return 'Node client';
  if (UA_STRATA_RE.test(ua)) return 'Strata chat';
  return 'Local client';
}


async function runRemoteTurn({ selection, message, history, images = [], thinking, maxTokens, onFrame, signal, workspaceId }) {
  const controller = new AbortController();
  const combinedSignal = combineAbortSignals(signal ? [signal, controller.signal] : [controller.signal]);
  const requestSignal = combinedSignal.signal;
  let entry;
  const started = Date.now();
  try {
    const { connection, model } = modelProviders.resolve(selection);
    if (connection.protocol === 'openai-chat' && model.reasoning == null) await visionProbe.check(connection, model.id);
    const appliedSkills = selectSkills(state.skillState, message, workspaceId);
    const appliedSkillNames = appliedSkills.length ? appliedSkills.map(s => s.name) : EMPTY_STRING_ARRAY;
    const rulesBlock = userRules.promptBlock();
    const remoteSystemPrompt = rulesBlock ? `${REMOTE_SYSTEM_PROMPT}\n\n${rulesBlock}` : REMOTE_SYSTEM_PROMPT;
    const shapedHistory = Array.isArray(history) && history.length ? historyWithSkills(state.skillState, history, workspaceId) : history;
    entry = serving.open({ client: 'Strata chat', endpoint: connection.protocol === 'anthropic' ? '/messages' : connection.protocol === 'openai-responses' ? '/responses' : '/chat/completions', model: `${connection.name} · ${model.name}`, cancel: () => controller.abort(new DOMException('Cancelled by the user', 'AbortError')) });
    serving.mark(entry.id, { state: 'generating' });
    const result = await modelProviders.stream({ selection, message: withSkills(state.skillState, message, workspaceId), history: shapedHistory, images, thinking,maxTokens, signal: requestSignal, systemPrompt: remoteSystemPrompt, onFrame: frame => {
      if (frame.type === 'start') noteSkillUse(appliedSkills);
      if (frame.type === 'done') serving.mark(entry.id, { tokensIn: frame.tokensIn, tokensOut: frame.tokensOut, usageSource: frame.usageSource });
      onFrame({ ...frame, requestId: entry.id, model: model.name, contextMax: model.contextMax, remoteModel: true, ...(frame.type === 'start' ? { skills: appliedSkillNames } : {}) });
    } });
    serving.mark(entry.id,{tps:result.tps??null,promptTps:result.promptTps??null});
    serving.finish(entry.id, { tokensOut: result.tokensOut, durationMs: Date.now() - started });
    return result;
  } catch (err) {
    const refusedPicture = images.length && HTTP_ERR_RE.test(String(err.message)) ? ' If this model does not read pictures, turn off "Read pictures with this model" in Settings → Models (edit this connection), or choose a model that does.' : '';
    const message = requestSignal.aborted ? 'Request cancelled. Partial output is preserved.' : err?.name === 'TimeoutError' ? 'The model API timed out. Try again.' : (err?.message ?? String(err)) + refusedPicture;
    if (entry) serving.finish(entry.id, { durationMs: Date.now() - started, error: message });
    onFrame({ type: 'error', message, requestId: entry?.id });
    return { error: message };
  } finally {
    combinedSignal.cleanup();
  }
}

/** One agent turn for a chat, streamed to the caller as the NDJSON frames the chat already renders. */
async function runAgentTurn({ res, controller, chatId, body, message, workspaceId, images = [] }) {
  const memoryEnabled = process.env.STRATA_AGENT_MEMORY !== '0';
  const seenTools = [];
  const seenToolIdx = memoryEnabled ? new Map() : null;
  const assistantTextChunks = [];
  let assistantTextLen = 0;
  const write = frame => {
    if (memoryEnabled) {
      if (frame?.type === 'agent-tool' && frame.tool) {
        const toolId = frame.tool.id;
        const idx = seenToolIdx.get(toolId);
        if (idx !== undefined) seenTools[idx] = frame.tool;
        else {
          seenToolIdx.set(toolId, seenTools.length);
          seenTools.push(frame.tool);
        }
      } else if (frame?.type === 'delta' && typeof frame.text === 'string' && assistantTextLen < MAX_CONSOLIDATE_TEXT_CHARS) {
        const remaining = MAX_CONSOLIDATE_TEXT_CHARS - assistantTextLen;
        const chunk = frame.text.length <= remaining ? frame.text : frame.text.slice(0, remaining);
        assistantTextChunks.push(chunk);
        assistantTextLen += chunk.length;
      }
    }
    safeSseWrite(res, `${JSON.stringify(frame)}\n`);
  };
  const cwd = chatFolders.get(chatId) ?? (workspaceId ? state.workspaces.find(w => w.id === workspaceId)?.path : null) ?? WORKSPACE;
  syncAgentSkills(workspaceId || 'root');
  const rawUserMessage = message;
  let choice, instance = null;
  if (body.remoteModel) {
    choice = { connectionId: String(body.remoteModel.connectionId), modelId: String(body.remoteModel.modelId) };
    // Does this server read pictures? Asked before the agent is built, so a picture is never sent to one that cannot.
    const own = modelProviders.withSecrets().find(c => c.id === choice.connectionId);
    if (own && own.protocol === 'openai-chat') await visionProbe.check(own, choice.modelId);
  }
  else {
    try { instance = native.resolveInstance(body.nativeModelId ?? native.state().defaultId); }
    catch (e) { write({ type: 'error', message: plainNoModel(e.message) }); return; }
    choice = { instanceId: instance.id };
  }
  const started = Date.now();
  // A turn the engine is serving must be visible to the rest of the host (Serving, unload guards).
  const entry = instance ? serving.open({ client: 'Strata chat', endpoint: '/agent', model: instance.apiModelId, instanceId: instance.id, gpuIds: Array.isArray(instance.gpus) && instance.gpus.length ? instance.gpus.map(String) : EMPTY_STRING_ARRAY, cancel: () => { void Promise.resolve(getAgent().stop(chatId)).catch(() => {}); } }) : null;
  if (entry) serving.mark(entry.id, { state: 'generating' });
  const settle = (tokensOut, error) => {
    if (entry) serving.finish(entry.id, { tokensOut, durationMs: Date.now() - started, ...(error ? { error } : {}) });
    if (!error && !controller.signal.aborted && memoryEnabled) {
      const assistantAnswer = assistantTextChunks.length === 0 ? '' : assistantTextChunks.length === 1 ? assistantTextChunks[0] : assistantTextChunks.join('');
      assistantTextChunks.length = 0;
      setImmediate(() => {
        try {
          cognitiveMemoryStore.consolidateTurn({ userMessage: rawUserMessage, assistantAnswer, tools: seenTools, workspacePath: cwd });
        } catch { /* consolidation is best-effort */ }
      });
    } else {
      assistantTextChunks.length = 0;
    }
  };
  try {
    // "/goal ..." is the Harness's goal command (set, show, pause, resume, clear); everything else is a message.
    let trimmedMessage = message.trim();
    const attached = chatAttachments.take(chatId);
    if (attached.length && !trimmedMessage.startsWith('/')) {
      message = withAttachments(message, attached);
      trimmedMessage = message.trim();
    }
    // Cache-safe cross-session recall: attach standing conventions & relevant memories to Turn 1's user message, never mutating the root system prompt.
    if (process.env.STRATA_AGENT_MEMORY !== '0' && !trimmedMessage.startsWith('/') && !message.startsWith('SCRIPT:') && !getAgent().sessionOf(chatId)) {
      try {
        const recalled = cognitiveMemoryStore.recallForFirstTurn({ message: rawUserMessage, workspacePath: cwd });
        if (recalled.block) {
          message = `${message}\n\n${recalled.block}`;
          trimmedMessage = message.trim();
          write({ type: 'memories-used', memories: recalled.memories });
        }
      } catch { /* recall never blocks a turn */ }
    }
    const isSlash = trimmedMessage.startsWith('/');
    const goalLine = isSlash ? GOAL_CMD_RE.exec(trimmedMessage) : null;
    const planLine = isSlash ? PLAN_CMD_RE.exec(trimmedMessage) : null;
    const researchLine = isSlash ? RESEARCH_CMD_RE.exec(trimmedMessage) : null;
    // "/compact" summarises the older messages of this chat now (it used to go to the model as text, which answered it as a question).
    const compactLine = isSlash && COMPACT_CMD_RE.test(trimmedMessage);
    const turnOptions = { chatId, message, workspacePath: cwd, choice, images, mode: typeof body.mode === 'string' ? body.mode : null, thinking: typeof body.thinking === 'string' ? body.thinking : null, thinkingBudget: Number.isFinite(body.thinkingBudget) ? body.thinkingBudget : 0, history: Array.isArray(body.history) ? body.history : [], onFrame: write, signal: controller.signal };
    const result = typeof body.planId === 'string' && body.message === '/plan start' ? await getAgent().planGoal({ ...turnOptions, planId: body.planId })
      : compactLine ? await getAgent().compactCommand(turnOptions)
      : researchLine ? await getAgent().researchCommand({ ...turnOptions, line: researchLine[1] ?? '' })
      : planLine ? await getAgent().planCommand({ ...turnOptions, line: planLine[1] ?? '' })
      : goalLine ? await getAgent().goalCommand({ ...turnOptions, line: goalLine[1] ?? '' }) : await getAgent().runTurn(turnOptions);
    if (result?.detached) void Promise.resolve(result.ended).then(r => settle(r?.tokensOut ?? null, r?.failure ? 'The agent turn failed.' : undefined), () => settle(null));
    else settle(result?.tokensOut ?? null, result?.error ? 'The agent turn failed.' : undefined);
  } catch (err) {
    const plain = plainTurnFailure(err);
    write({ type: 'error', message: plain.message, ...(plain.details ? { details: plain.details } : {}), code: plain.code });
    settle(null, plain.message);
  }
}

async function runTurn({ message, history = [], onFrame, signal, client, workspaceId = null, sessionId = null, remoteModel = null, runtimeModelId = undefined, nativeModelId, images=[], useTools=false, thinking='medium', thinkingBudget, maxTokens, rx7800xtAutoTune=null }) {
  if (remoteModel) return runRemoteTurn({ selection: remoteModel, message, history, images, thinking,maxTokens, onFrame, signal, workspaceId });
  if(native.hasLive()||nativeModelId){
    let instance;try{instance=native.resolveInstance(nativeModelId??native.state().defaultId);}catch(e){const message=plainNoModel(e.message);onFrame({type:'error',message});return {error:message};}const started=Date.now(),cancel=new AbortController(),nativeCombined=combineAbortSignals(signal?[signal,cancel.signal]:[cancel.signal]);
    const entry=serving.open({client:client??'Strata chat',endpoint:'/chat/completions',model:instance.apiModelId,instanceId:instance.id,gpuIds:Array.isArray(instance.gpus)&&instance.gpus.length?instance.gpus.map(String):EMPTY_STRING_ARRAY,cancel:()=>cancel.abort()});
    try{serving.mark(entry.id,{state:'generating'});const applied=selectSkills(state.skillState,message,workspaceId);
      const appliedNames = applied.length ? applied.map(s => s.name) : EMPTY_STRING_ARRAY;
      const options = strataChatOptions({ model: instance.model ?? instance.apiModelId, arch: instance.arch, thinking, thinkingBudget, rx7800xtAutoTune });
      const rulesBlock = userRules.promptBlock();
      const systemPrompt = rulesBlock ? `${SYSTEM_PROMPT}\n\n${rulesBlock}` : SYSTEM_PROMPT;
      const shapedHistory = Array.isArray(history) && history.length ? historyWithSkills(state.skillState, history, workspaceId) : history;
      const result=await proxyCompletion({baseUrl:`http://127.0.0.1:${instance.port}/v1`,modelId:instance.apiModelId,authorization:instance.key,message:withSkills(state.skillState,message,workspaceId),history:shapedHistory,images,extra:{strata_mcp:useTools===true,...options},systemPrompt,signal:nativeCombined.signal,onFrame:frame=>onFrame({...frame,requestId:entry.id,model:instance.label,contextMax:instance.metrics?.engine?.max_context??instance.context,skills:appliedNames})});serving.mark(entry.id,{...result,usageSource:result.usageSource});serving.finish(entry.id,{tokensOut:result.tokensOut,durationMs:Date.now()-started});return result;}catch(e){const msg=e?.message??String(e);serving.finish(entry.id,{durationMs:Date.now()-started,error:msg});onFrame({type:'error',message:msg,requestId:entry.id});return {error:msg};}finally{nativeCombined.cleanup();}
  }
  runtimeState();
  let instance;
  try{instance=getRuntimeModels().resolve(runtimeModelId,{chatDefault:runtimeModelId===undefined});}
  catch(err){onFrame({type:'error',message:err.message});return {error:err.message};}
  const v = variant(instance.variantId);

  if (!v) {
    onFrame({ type: 'error', message: 'No model is loaded. Pick one in Models, then try again.' });
    return;
  }

  const controller = new AbortController();
  const combinedSignal = combineAbortSignals(signal ? [signal, controller.signal] : [controller.signal]);
  const requestSignal = combinedSignal.signal;
  const entry = serving.open({ client: client ?? 'Strata chat', endpoint: '/chat/completions', model: instance.apiModelId, instanceId:instance.id, gpuIds:instance.gpuIds, cancel: () => controller.abort(new DOMException('Cancelled by the user', 'AbortError')) });
  const started = Date.now();
  let result = { tokensIn: null, tokensOut: null };
  // Time to first token: the gap between asking and the first token arriving.
  let firstTokenMs = null;

  try {
    onFrame({ type: 'queued', requestId: entry.id });
    await (models.REAL?requestQueue:getRuntimeModels().queue(instance.id)).run(requestSignal, async () => {
      requestSignal.throwIfAborted();
      if(!getRuntimeModels().state().instances.some(i=>i.id===instance.id))throw new Error('This model was unloaded before dispatch.');
      getRuntimeModels().update(instance.id,{phase:'reading'});
      // Scope is resolved again at dispatch: a disabled skill never stays active
      // merely because the request waited in the queue.
      const appliedSkills = selectSkills(state.skillState, message, workspaceId);
      const appliedSkillNames = appliedSkills.length ? appliedSkills.map(s => s.name) : EMPTY_STRING_ARRAY;
      const rulesBlock = userRules.promptBlock();
      const systemPrompt = rulesBlock ? `${SYSTEM_PROMPT}\n\n${rulesBlock}` : SYSTEM_PROMPT;   // (the skills go with the message: skill-selection.mjs)
      serving.mark(entry.id, { state: 'generating' });
      const contextMax = instance.memory.context;
      const modelMonitor=models.REAL?monitor:{
        progressOutput:()=>{},
        beginReading:(total)=>getRuntimeModels().update(instance.id,{phase:'reading',prompt:{done:0,total,pct:0}}),
        progressReading:(done)=>{const total=getRuntimeModels().state().instances.find(i=>i.id===instance.id)?.prompt?.total??0;const safeDone=Number.isFinite(done)?done:0;const pct=Number.isFinite(total)&&total>0?(safeDone/total)*100:0;getRuntimeModels().update(instance.id,{prompt:{done:safeDone,total,pct}});},
        beginGenerating:()=>getRuntimeModels().update(instance.id,{phase:'generating'}),
        beginThinking:()=>getRuntimeModels().update(instance.id,{phase:'thinking'}),
      };
      try {
        result = await streamChat({
          thinking, thinkingBudget, rx7800xtAutoTune,
          message: withSkills(state.skillState, message, workspaceId),
          history: Array.isArray(history) && history.length ? historyWithSkills(state.skillState, history, workspaceId) : history,
          systemPrompt,
          modelLabel: v.label,
          candidates: readableCandidates(),
          onFrame: (frame) => {
            if(frame.type==='stats'||frame.type==='done')modelMonitor.progressOutput(frame.tokensOut);
            // Time to first *token*. A `tool` frame is a proposal, not generated
            // output, and it arrives before the prompt is even read — counting it
            // reported a 0ms first token. The stream emits `delta` for both
            // reasoning and content; the real-engine path also reports ttftMs
            // itself on the done frame.
            if (firstTokenMs === null && (frame.type === 'delta' || frame.type === 'reasoning')) {
              firstTokenMs = Date.now() - started;
            }
            if (frame.type === 'done' && typeof frame.ttftMs === 'number') firstTokenMs = frame.ttftMs;
            if (frame.type === 'start') {
              // Demo responses cannot demonstrate that instructions affected a model.
              if (!frame.demo) noteSkillUse(appliedSkills);
              serving.mark(entry.id, { tokensIn: frame.promptTokens ?? null, usageSource: frame.demo ? 'demo' : 'unavailable' });
            }
            if (frame.type === 'done') {
              serving.mark(entry.id, { tokensIn: frame.tokensIn, tokensOut: frame.tokensOut, usageSource: frame.usageSource });
            }
            onFrame({ ...frame, ...(frame.type==='done'?{ttftMs:firstTokenMs}:{}), requestId: entry.id, model: v.label, contextMax, ...(frame.type === 'start' ? { skills: frame.demo ? [] : appliedSkillNames } : {}) });
          },
          signal: requestSignal,
          engine: {
            variantId: v.id,
            beginReading: (tokens, id) => modelMonitor.beginReading(tokens, id),
            progressReading: (done) => modelMonitor.progressReading(done),
            beginGenerating: () => modelMonitor.beginGenerating(),
            beginThinking: () => modelMonitor.beginThinking(),
          },
        });
        requestSignal.throwIfAborted();
        serving.mark(entry.id,{cachedTokens:result.cachedTokens??null,tps:result.tps??null,promptTps:result.promptTps??null,hitRate:result.hitRate??null,pcieShare:result.pcieShare??null,finishReason:result.finishReason??null});
        serving.finish(entry.id, {
          tokensOut: result.tokensOut,
          durationMs: Date.now() - started,
        });
        const usedTokens=(Number.isFinite(result.tokensIn)?result.tokensIn:0)+(Number.isFinite(result.tokensOut)?result.tokensOut:0);
        const safeContextMax=Number.isFinite(contextMax)&&contextMax>0?contextMax:0;
        getRuntimeModels().update(instance.id,{phase:'idle',outputTps:Number.isFinite(result.tps)?result.tps:0,promptTps:Number.isFinite(result.promptTps)?result.promptTps:0,context:{usedTokens,maxTokens:safeContextMax,pct:safeContextMax>0?(usedTokens/safeContextMax)*100:0}});
        if(models.REAL)monitor.record({
          tokensIn: result.tokensIn,
          tokensOut: result.tokensOut,
          durationMs: Date.now() - started,
          ttftMs: firstTokenMs ?? undefined,
          cachedTokens: result.cachedTokens,
          tps: result.tps,
          usageSource: result.usageSource,
        });
        if(models.REAL){monitor.setRecordedContext({ ...result, requestId: entry.id, sessionId });monitor.idle();}
      } catch (error) {
        getRuntimeModels().update(instance.id,{phase:'idle'});
        if(models.REAL)monitor.idle(requestSignal.aborted ? 'Request cancelled' : 'Last request failed');
        throw error;
      }
    });
    return result;
  } catch (err) {
    const message = requestSignal.aborted ? 'Request cancelled. Partial output is preserved.' : (err?.message ?? String(err));
    serving.finish(entry.id, { durationMs: Date.now() - started, error: message });
    onFrame({ type: 'error', message, requestId: entry.id });
    return { error: message };
  } finally {
    combinedSignal.cleanup();
  }
}

// `HERE` is app/host/server, so the repository root is three levels up (server -> host -> app); the Terminal's sources are in its terminal/.
const REPO_ROOT = CONTROL ? CONTROL.dir : resolve(HERE, '..', '..', '..', 'terminal');
// The interpreter that drives the job is the same one the launcher would pick, named explicitly so
// a packaged run uses the runtime the bundle carries rather than whatever `python3` resolves to.
const PYTHON = resolvePython({ repo: REPO_ROOT, control: CONTROL });
const TS_PYTHON = PYTHON.command;
const REVISE_SCRIPT = resolve(REPO_ROOT, 'integrations', 'harness', 'revise_once.py');
// A revision attempt is an agent turn, performed by the Harness through the pinned integration
// script — which is a *Python* program, so it is invoked with the interpreter, not with Node.
// This is a configured path, never a value an HTTP caller supplies: accepting one would hand a
// remote caller command execution on the user's machine.
// The default revision step is the app's own assistant (server/timeskip-revise.mjs, run by Node), not the Harness's Python bridge, which
// needs a Harness build next to the checkout that the installed app does not have.
const REVISE_NODE_SCRIPT = resolve(HERE, 'timeskip-revise.mjs');
const TIMESKIP_REVISE = process.env.STRATA_TIMESKIP_REVISE
  ?? `"${process.execPath}" "${REVISE_NODE_SCRIPT}"`;
/** Proves a revision request comes from a job this host started, not from some other program on this PC. */
const INTERNAL_SECRET = randomBytes(24).toString('hex');
/** The model a trial runs on, by run id: the chat's saved API model when it uses one, else the loaded local model. */
const timeskipChoices = new Map();
/** How many of those to keep: a finished run never asks for its model again, and only the newest trials can still be
 * revised. The same bound the request board and the Time-skip listing use (serving.mjs `MAX_REQUESTS`, getTimeskip().mjs
 * `MAX_LISTED`). */
const TIMESKIP_CHOICE_CAP = 60;
/** Trials this host is driving: run id -> { chatId (the chat that asked), turnChat (the assistant's own chat id), controller, step (the assistant's current status), lastSent }. */
const trials = new Map();
const trialByChat = new Map();
/** What the job is doing, in the person's words, from its phase and the assistant's own current step (notes-split-agent3.md). */
function trialActivity(run) {
  const trial = trials.get(run.id);
  switch (run.phase) {
    case 'queued': case 'checkpointing': return { code: 'reading-files', text: 'Reading your files…' };
    case 'generating': return { code: 'trying-version', text: 'Trying an improved version…', ...(trial?.step ? { args: { step: trial.step.text, stepCode: trial.step.code, ...(trial.step.args ? { stepArgs: trial.step.args } : {}) } } : {}) };
    case 'checking': return { code: 'checking-result', text: 'Checking the result…' };
    case 'decision': return { code: 'comparing', text: 'Comparing the two versions…' };
    default: return null;
  }
}
/** Forget a trial this host drives: its poll, its entry, the chat's pointer to it, and the model it ran on (a trial
 * whose record on disk is gone can never ask for that model again). Every way out of `watchTrial` and `stopTrial`
 * goes through here, so dropping one of the four can no longer leave the other three behind. */
function dropTrial(id, timer) {
  if (timer) clearInterval(timer);
  forgetTrial({ trials, trialByChat, choices: timeskipChoices }, id);
}
/** Tell the page when the job's phase or the assistant's step changed (SSE `timeskip`), at most every 2 s. */
function watchTrial(id) {
  const trial = trials.get(id);
  if (!trial) return;
  if (trial.timer) clearInterval(trial.timer);
  const timer = setInterval(() => {
    try {
      const run = getTimeskip().status(id);
      // The run's record is gone (its folder was deleted, or another program removed it): the trial is over, so it
      // goes with everything keyed on its id - clearing only the timer left the entry, the chat's pointer and the
      // model choice held until the host restarted.
      if (!run) { dropTrial(id, timer); return; }
      const activity = trialActivity(run);
      const key = !activity ? `${run.phase} ` : !activity.args ? `${run.phase} ${activity.code} ${activity.text}` : JSON.stringify([run.phase, activity]);
      if (key !== trial.lastSent) { trial.lastSent = key; hub.send('timeskip', { id, phase: run.phase, activity }); }
      if (TERMINAL_TRIAL_PHASES.has(run.phase)) dropTrial(id, timer);
    } catch { /* avoid uncaught timer error */ }
  }, 2000);
  timer.unref?.();
  trial.timer = timer;
}
/** Stop a trial the person stopped: the assistant's turn, the job and its processes, and the copies. */
async function stopTrial(id) {
  const trial = trials.get(id);
  if (trial) { trial.controller?.abort(); if (trial.turnChat) void getAgent().stop(trial.turnChat).catch(() => {}); }
  const stopped = await getTimeskip().stop(id);
  dropTrial(id, trial?.timer);
  if (stopped) hub.send('timeskip', { id, phase: 'cancelled', activity: null });
  return stopped;
}
/**
 * Tuning, from the App Host.
 *
 * The job contract is Strata Control's (`strata_control/tuning.py`) and is driven through
 * `strata tune`. Two things the UI needs and neither is computable here:
 *
 *   * **what a sweep would search, and why the rest was excluded** — that depends on the selected
 *     engine binary's own flag list, so it is asked of the CLI rather than guessed;
 *   * **recorded jobs and their reports** — read from the job's durable `job.json`.
 *
 * There is deliberately no "run a sweep" route yet. A sweep needs a measurement harness that boots
 * the engine with each candidate, and inventing measurements is exactly what the handoff forbids.
 * The plan and the report are real; the sweep is gated on that harness.
 */
function createTuning({ repoRoot, python, pythonArgs = [], env = process.env } = {}) {
  const cli = join(repoRoot, 'strata.py');
  const stateDir = () => tuningDir(env);

  function runCli(args, timeoutMs = 60_000) {
    return new Promise((resolve) => {
      let settled = false;
      let killTimer = null;
      const clearKillTimer = () => {
        if (killTimer) { clearTimeout(killTimer); killTimer = null; }
      };
      const done = (value) => {
        if (settled) return;
        settled = true;
        clearTimeout(timeoutTimer);
        resolve(value);
      };
      const safeTimeoutMs = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : 60_000;
      let child;
      let timeoutTimer = null;
      try {
        child = spawn(python, [...pythonArgs, cli, ...args, '--output', 'json'], {
          cwd: repoRoot, windowsHide: true, env: { ...env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', STRATA_TUNE_DIR: stateDir() },
          stdio: ['ignore', 'pipe', 'pipe'],
        });
      } catch (e) {
        done({ ok: false, error: e?.message ?? String(e) });
        return;
      }
      timeoutTimer = setTimeout(() => {
        try { child.kill('SIGTERM'); } catch { /* ignore */ }
        if (child.exitCode == null && child.signalCode == null && !killTimer) {
          killTimer = setTimeout(() => { killTimer = null; try { child.kill('SIGKILL'); } catch { /* ignore */ } }, 3000);
          killTimer.unref?.();
        }
        done({ ok: false, code: -1, error: 'Tuning CLI timed out.' });
      }, safeTimeoutMs);
      timeoutTimer.unref?.();
      let out = '', err = '';
      child.stdout.on('data', (b) => { if (out.length <= 4_000_000) out += b.toString(); });
      child.stderr.on('data', (b) => { err += b.toString(); if (err.length > 200_000) err = err.slice(-100_000); });
      child.once('exit', clearKillTimer);
      child.on('error', (e) => { clearKillTimer(); done({ ok: false, error: e.message }); });
      child.on('close', (code) => { clearKillTimer();
        const parsed = safeParseJsonObject(lastNonEmptyLine(out));
        if (!parsed) return done({ ok: false, code, error: err.trim() || out.trim() || `exit ${code}` });
        done({ ok: Boolean(parsed.ok), code, envelope: parsed });
      });
    });
  }

  return {
    stateDir,
    /** The reviewable plan for one backend/engine pair. */
    async plan({ engine, backend, model, objective = 'generation', trials = 16, repeats = 3 }) {
      if (!engine || !backend) return { ok: false, code: 2, error: 'engine and backend are required' };
      const r = await runCli(['tune', 'plan', '--engine', engine, '--backend', backend,
        '--model', model ?? 'unknown', '--objective', objective,
        '--trials', String(Math.max(0, Math.min(512, Number(trials) || 16))),
        '--repeats', String(Math.max(1, Math.min(10, Number(repeats) || 3)))]);
      return r.ok ? { ok: true, plan: r.envelope.plan } : { ok: false, code: r.code, error: r.error };
    },
    /** Recorded jobs, newest state only: the durable record is the authority. */
    jobs() {
      const root = stateDir();
      if (!existsSync(root)) return [];
      const out = [];
      for (const entry of readdirSync(root, { withFileTypes: true })) {
        if (!entry.isDirectory()) continue;
        const file = join(root, entry.name, 'job.json');
        if (!existsSync(file)) continue;
        try {
          const data = safeParseJsonObject(readFileSync(file, 'utf8'));
          if (!data) continue;
          out.push({
            id: data.id, state: data.state,
            backend: data.plan?.backend ?? null, objective: data.plan?.objective ?? null,
            trials: data.report?.trials_run ?? null,
            recommendation: data.report?.recommendation_available === true,
            reason: data.report?.reason ?? null,
            startedAt: data.started_at ?? null, finishedAt: data.finished_at ?? null,
          });
        } catch {
          // A partially written record is skipped rather than reported as an empty job.
        }
      }
      return out;
    },
    job(id) {
      if (!JOB_ID_HEX_RE.test(String(id ?? ''))) return null;
      const file = join(stateDir(), id, 'job.json');
      if (!existsSync(file)) return null;
      try { return safeParseJsonObject(readFileSync(file, 'utf8')); } catch { return null; }
    },
  };
}


  return {
    CREATED_SKILLS,
    AGENT_SKILLS,
    skillFolders,
    REPO_ROOT,
    PYTHON,
    TS_PYTHON,
    REVISE_SCRIPT,
    REVISE_NODE_SCRIPT,
    TIMESKIP_REVISE,
    INTERNAL_SECRET,
    timeskipChoices,
    TIMESKIP_CHOICE_CAP,
    trials,
    trialByChat,
    executeCognitiveMemoryTool,
    skills,
    syncAgentSkills,
    noteSkillUse,
    readableCandidates,
    workspaceListing,
    clientName,
    runRemoteTurn,
    runAgentTurn,
    runTurn,
    trialActivity,
    dropTrial,
    watchTrial,
    stopTrial,
    createTuning,
  };
}
