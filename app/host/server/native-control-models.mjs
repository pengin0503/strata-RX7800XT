/** Model catalog disk pinning, run-config management, preferences, pictures fetching, and models-folder moves for native-control. */
import { randomUUID } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, writeFileSync, mkdirSync, realpathSync, copyFileSync, renameSync, rmSync, chmodSync, statSync, accessSync, constants, openSync, closeSync, fstatSync } from 'node:fs';
import { chooseParallel, applyParallel } from './native-parallel.mjs';
import { join, resolve, dirname, basename, sep, relative, isAbsolute } from 'node:path';
import { isHy4, hy4VisionShard, withoutHy4Vision } from './hy4.mjs';
import { isInkling, inklingVisionShard, withoutInklingVision } from './inkling.mjs';
import { draftingHint, NATIVE_FIELDS, validateNativeSettings, validateMcpServers, publicMcpServers, publicNativeEnv, restoreNativeEnv, mergeEnvChanges, speedSwitchRows, withPromptCacheSpread, withoutPromptCacheSpread } from './native-settings.mjs';
import { validModelPort } from './ports.mjs';
import { validRamReserve, withRamReserve, launchBudgetArgs } from './native-resources.mjs';
import { USER_KEY, capture as captureUserArgs, merge as mergeUserArgs, setFlag as setUserFlag, stamped as stampedUserArgs } from './native-user-args.mjs';
import { resolvePython } from './python-resolver.mjs';
import { componentsDirectory } from './control-runtime.mjs';
import { dataFolderFromPick, isDriveRoot, makeFolder, rememberDataFolder, syncDataFolder, terminalSettingsFile } from './model-folder.mjs';
import { checkAndParseRunConfig, checkRunConfig, describeIssues } from './run-config-check.mjs';
import { openTextFile } from './open-text-file.mjs';
import { parseSaved as parseRoles, mirror as mirrorRoles } from './gpu-roles.mjs';
import { safeReadJson } from './native-control-spawn.mjs';
import { busy } from './native-control-health.mjs';

const PICTURE_WORDS = new Set(['on', 'off', 'yes', 'no', 'gpu', 'cpu', 'none']);
const SAVED_KV_FAMILIES = new Set(['qwen', 'swift', 'coder', 'unsloth', 'gyro']);
const VALID_KV_VALUES = new Set(['fp16', 'int8', 'q4_0', 'k8v4']);
const ASKED_PICTURES_SET = new Set(['yes', 'gpu', 'cpu']);
const MODELS_FOLDER_CHOICES = new Set(['move', 'keep', 'empty']);
const MODELS_SUBDIRS = ['models', 'packs', 'mtp'];
const GPU_ROLE_CLEAR_KEYS = ['gpu', 'gpu_order', 'gpu_none', 'gpu_roles', 'gpu_cards', 'hip_ordinal'];
const GPU_LIST_CLEAR_KEYS = ['gpu_roles', 'gpu_cards', 'gpu_none', 'hip_ordinal'];
const SAFE_ID_RE = /^[a-z0-9](?:[a-z0-9_-]|\.(?!\.))*$/i;
const RETIRED_DEEPSEEK_ARCH_RE = /^deepseek/i;
const RETIRED_DEEPSEEK_EXE_RE = /strata-dsv41/i;
const STRATA_NAME_RE = /strata/i;
const STRATA_CONFIG_FILE_RE = /^strata-[a-z0-9_.-]+\.json$/i;
const CONTROL_SUBPATH_RE = /^(.+?[/\\]control)(?=[/\\]|$)(.*)$/i;
const INVALID_PATH_CHARS_RE = /[\r\n\0]/;
const CHECKING_STEP_RE = /^Checking/i;
const CONTROL_CHAR_RE = /[\x00-\x1f]/;
const STANDALONE_FLAG_RE = /^--[A-Za-z0-9][A-Za-z0-9-]*$/;
const JOINED_FLAG_RE = /^--[A-Za-z0-9][A-Za-z0-9-]*(?:\s+|=)(\S.*)$/;

const configIdentity=st=>[st.dev,st.ino,st.size,st.mtimeNs,st.ctimeNs].join(':');
function currentConfigStamp(path){
 try{return configIdentity(statSync(path,{bigint:true}));}catch(err){if(err.code==='ENOENT')return null;throw err;}
}
export function readOwnedConfig(path,{missing=false,rawOnly=false}={}){
 let fd;
 try{
  try{fd=openSync(path,constants.O_RDONLY|constants.O_NONBLOCK);}catch(err){
   if(missing&&err.code==='ENOENT')return {value:null,raw:null,stamp:null};throw err;
  }
  const before=fstatSync(fd,{bigint:true}),stamp=configIdentity(before);
  if(!before.isFile())throw new Error('Settings must be a regular file.');
  const raw=readFileSync(fd,'utf8');
  if(configIdentity(fstatSync(fd,{bigint:true}))!==stamp||currentConfigStamp(path)!==stamp)throw new Error('Settings changed during reading. Reload and retry.');
  // Diagnostic readers must be able to examine malformed JSON, while
  // mutation paths still require a parsed object and the same bound revision.
  if(rawOnly)return {raw,stamp};
  const value=JSON.parse(raw.charCodeAt(0)===0xFEFF?raw.slice(1):raw);
  if(!value||typeof value!=='object'||Array.isArray(value))throw new Error('Settings must be a JSON object.');
  return {value,raw,stamp};
 }catch(err){throw new Error('Cannot read model settings: '+err.message);}finally{if(fd!==undefined)closeSync(fd);}
}
export function replaceOwnedConfig(path,next,source,{backup=false,newline=true}={}){
 if(source.value!==null&&deepEqualJson(source.value,next))return false;
 const assertCurrent=()=>{if(currentConfigStamp(path)!==source.stamp)throw new Error('Settings changed externally. Reload and retry.');};
 assertCurrent();
 const temp=path+'.ui-'+randomUUID()+'.tmp',backupTemp=backup&&source.raw!==null?path+'.bak-'+randomUUID()+'.tmp':null;
 try{
  writeFileSync(temp,JSON.stringify(next,null,2)+(newline?'\n':''),{mode:0o600,flag:'wx'});
  if(backupTemp)writeFileSync(backupTemp,source.raw,{mode:0o600,flag:'wx'});
  assertCurrent();
  // Replace a backup symlink rather than writing through it.
  if(backupTemp)renameSync(backupTemp,path+'.bak');
  assertCurrent();
  renameSync(temp,path);
  return true;
 }finally{
  try{rmSync(temp,{force:true});}catch{}
  if(backupTemp)try{rmSync(backupTemp,{force:true});}catch{}
 }
}
function hasRunningJob(jobs) {
  for (const j of jobs.values()) {
    if (j.state === 'running') return true;
  }
  return false;
}

function clonePlainJson(value){return structuredClone(value);}

function deepEqualJson(a, b, depth = 0) {
  if (a === b) return true;
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object' || depth > 16) return false;
  const aArr = Array.isArray(a);
  if (aArr !== Array.isArray(b)) return false;
  if (aArr) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (!deepEqualJson(a[i], b[i], depth + 1)) return false;
    return true;
  }
  let countA = 0;
  for (const k in a) {
    if (!Object.prototype.hasOwnProperty.call(a, k) || a[k] === undefined) continue;
    countA++;
    if (!Object.prototype.hasOwnProperty.call(b, k) || !deepEqualJson(a[k], b[k], depth + 1)) return false;
  }
  let countB = 0;
  for (const k in b) {
    if (Object.prototype.hasOwnProperty.call(b, k) && b[k] !== undefined) countB++;
  }
  return countA === countB;
}

function hasBusyRequestForModel(reqList, instances, model) {
  if (!Array.isArray(reqList) || !reqList.length) return false;
  for (let i = 0; i < reqList.length; i++) {
    const r = reqList[i];
    if (!r) continue;
    const st = r.state;
    if ((st === 'queued' || st === 'generating') && instances.get(r.instanceId)?.model === model) return true;
  }
  return false;
}
const INKLING_FAMILY = 'inkling-2-mini';
const INKLING_DISK_PINS = {
  'SQ-20': [['Inkling-2-Mini-SQv2-20.strata', 19374768128], ['Inkling-2-Mini-SQ-20.strata', 19346685952]],
  'SQ-15': [['Inkling-2-Mini-SQ-15.strata', 14348316672]],
  'SQ-10': [['Inkling-2-Mini-SQ-10.strata', 10471526400]],
  'GSQ-RCO-IQ3_S': [['Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf', 11425259648]],
  'UD-Q4_K_XL': [['Inkling-2-Mini-UD-Q4_K_XL.gguf', 17629760736], ['Inkling-2-Mini-UD-Q4_K_XL.gguf', 17629759456]],
};
const INKLING_VISION_PINS = [['Inkling-2-Mini-Vision-v2.strata', 636551168], ['Inkling-2-Mini-Vision.strata', 636526592]];
const INKLING_DFLASH2_PINS = [551600700, 989975616];

export const safeId = value => typeof value === 'string' && SAFE_ID_RE.test(value);
export const retiredDeepSeek = config => RETIRED_DEEPSEEK_ARCH_RE.test(String(config?.arch ?? '')) || RETIRED_DEEPSEEK_EXE_RE.test(String(config?.exe ?? ''));

export function withoutVisionFlag(args) {
  if (!Array.isArray(args) || !args.length) return [];
  const out = [];
  for (let i = 0; i < args.length; i++) {
    const cur = String(args[i]);
    if (cur === '--vision') {
      if (i + 1 < args.length && PICTURE_WORDS.has(String(args[i + 1]).toLowerCase())) i++;
      continue;
    }
    out.push(cur);
  }
  return out;
}

export function savedKv(config, model, catalog) {
  if (!config || typeof config !== 'object' || Array.isArray(config)) return undefined;
  let family;
  const families = catalog?.families;
  if (Array.isArray(families)) {
    outer: for (let i = 0; i < families.length; i++) {
      const sizes = families[i]?.sizes;
      if (!Array.isArray(sizes)) continue;
      for (let j = 0; j < sizes.length; j++) {
        if (sizes[j]?.id === model) { family = families[i].family; break outer; }
      }
    }
  }
  if (!SAVED_KV_FAMILIES.has(family) || (config.arch && config.arch !== 'qwen4exp')) return undefined;
  const checkStrArr = arr => {
    if (arr === undefined) return true;
    if (!Array.isArray(arr)) return false;
    for (let i = 0; i < arr.length; i++) if (typeof arr[i] !== 'string') return false;
    return true;
  };
  if (!checkStrArr(config.args) || !checkStrArr(config[USER_KEY])) return undefined;
  const args = mergeUserArgs(config.args, captureUserArgs(config)), at = args.lastIndexOf('--kv'), value = at < 0 ? undefined : args[at + 1];
  return VALID_KV_VALUES.has(value) ? value : undefined;
}

export function markLocalFilesOnDisk(catalog, folder) {
  if (!catalog?.families || !folder) return catalog;
  const inkFamily = catalog.families.find(f => f.family === INKLING_FAMILY);
  if (!inkFamily?.sizes?.some(s => !s.installed && s.files_on_disk === undefined && INKLING_DISK_PINS[s.model])) return catalog;
  const dirs = [join(folder, INKLING_FAMILY), join(folder, 'models', INKLING_FAMILY), join(folder, 'Models', INKLING_FAMILY)];
  const candidates=[],seen=new Set();
  for(const dir of dirs){
    try{
      const real=realpathSync(dir);if(seen.has(real))continue;
      seen.add(real);candidates.push({dir,entries:new Set(readdirSync(dir)),sizes:new Map()});
    }catch{}
  }
  if(!candidates.length)return catalog;
  const hasExact=(candidate,name,size)=>{
    if(!candidate.entries.has(name)||candidate.entries.has(name+'.part'))return false;
    if(!candidate.sizes.has(name)){
      try{const st=statSync(join(candidate.dir,name));candidate.sizes.set(name,st.isFile()?st.size:-1);}
      catch{candidate.sizes.set(name,-1);}
    }
    return candidate.sizes.get(name)===size;
  };
  const remaining=c=>{
    const vision=INKLING_VISION_PINS.some(([n,sz])=>hasExact(c,n,sz));
    const draft=INKLING_DFLASH2_PINS.some(sz=>hasExact(c,'dflash2.safetensors',sz));
    return Math.round(((!vision?636551168:0)+(!draft?551600700:0))/1e8)/10;
  };
  let changed=false;
  const families=catalog.families.map(f=>{
    if(f.family!==INKLING_FAMILY)return f;
    let familyChanged=false;
    const sizes=(f.sizes??[]).map(s=>{
      if(s.installed||s.files_on_disk!==undefined)return s;
      let best=null;
      for(const c of candidates){
        const hit=INKLING_DISK_PINS[s.model]?.find(([n,sz])=>hasExact(c,n,sz));
        if(!hit)continue;
        const needed=remaining(c);
        if(!best||needed<best.remaining_download_gb)best={...s,files_on_disk:true,local_files_path:join(c.dir,hit[0]),remaining_download_gb:needed};
      }
      if(best){changed=true;familyChanged=true;return best;}
      return s;
    });
    return familyChanged?{...f,sizes}:f;
  });
  return changed?{...catalog,families}:catalog;
}

export function normalizeLoadArgs(args, port) {
  if (!args?.model) return null;
  return {
    model: String(args.model),
    ...(args.context !== undefined ? { context: args.context } : {}),
    ...(args.kv !== undefined ? { kv: args.kv } : {}),
    ...(args.lowRam !== undefined ? { lowRam: args.lowRam } : {}),
    ...(Array.isArray(args.gpus) ? { gpus: [...args.gpus] } : {}),
    ...(args.gpusFromRecommendation !== undefined ? { gpusFromRecommendation: args.gpusFromRecommendation } : {}),
    ...(args.gpuRoles && typeof args.gpuRoles === 'object' ? { gpuRoles: clonePlainJson(args.gpuRoles) } : {}),
    ...(Array.isArray(args.layerSplit) ? { layerSplit: args.layerSplit.slice() } : {}),
    ...(args.vision !== undefined ? { vision: args.vision } : {}),
    ...(args.resourceProfile !== undefined ? { resourceProfile: args.resourceProfile } : {}),
    ...(args.values && typeof args.values === 'object' ? { values: clonePlainJson(args.values) } : {}),
    ...(Number.isInteger(port) ? { port } : {}),
  };
}

export function ownFilesDataFolder(candidate, args) {
  if (!candidate || args.data_dir !== undefined || !args.gguf_dir) return candidate;
  const same = (a, b) => {
    const x = resolve(a), y = resolve(b);
    return process.platform === 'win32' ? x.toLowerCase() === y.toLowerCase() : x === y;
  };
  const inside = (a, b) => {
    const rel = relative(resolve(b), resolve(a));
    return rel === '' || (!!rel && !rel.startsWith('..') && !isAbsolute(rel));
  };
  if (!same(candidate, args.gguf_dir) && !inside(candidate, args.gguf_dir)) return candidate;
  const models = dirname(resolve(args.gguf_dir)), top = dirname(models);
  return basename(models).toLowerCase() === 'models' && STRATA_NAME_RE.test(basename(top)) ? top : undefined;
}

export function repairControlPaths(dir, packaged, control, writeModelConfig) {
  if (!packaged || !dir) return;
  const here = control?.control?.dir;
  if (!here) return;
  let allNames;
  try { allNames = readdirSync(dir); } catch { return; }
  const isWin = process.platform === 'win32';
  const hereNorm = isWin ? resolve(here).toLowerCase() : resolve(here);
  const fix = value => {
    if (typeof value !== 'string') return value;
    const m = value.match(CONTROL_SUBPATH_RE);
    if (!m) return value;
    const matchedNorm = isWin ? resolve(m[1]).toLowerCase() : resolve(m[1]);
    if (matchedNorm === hereNorm || existsSync(value)) return value;
    const candidate = join(here, m[2]);
    return existsSync(candidate) ? candidate : value;
  };
  for (let i = 0; i < allNames.length; i++) {
    const name = allNames[i];
    if (!STRATA_CONFIG_FILE_RE.test(name)) continue;
    const path = join(dir, name), config = safeReadJson(path, null);
    if (!config || typeof config !== 'object' || Array.isArray(config)) continue;
    let changed = false;
    let nextCwd = config.cwd;
    if (config.cwd !== undefined) {
      nextCwd = fix(config.cwd);
      if (nextCwd !== config.cwd) changed = true;
    }
    let nextArgs = config.args;
    if (Array.isArray(config.args)) {
      let argsChanged = false;
      const mapped = new Array(config.args.length);
      for (let j = 0; j < config.args.length; j++) {
        const orig = config.args[j];
        const fixed = fix(orig);
        mapped[j] = fixed;
        if (fixed !== orig) argsChanged = true;
      }
      if (argsChanged) { nextArgs = mapped; changed = true; }
    }
    if (changed) {
      const next = {
        ...config,
        ...(config.cwd !== undefined ? { cwd: nextCwd } : {}),
        ...(Array.isArray(config.args) ? { args: nextArgs } : {}),
      };
      try { writeModelConfig(path, next); } catch { /* read-only folder: the load reports it */ }
    }
  }
}

export function applyGpuSelection(cfg, args, config, snapshot, nativeEp) {
  config = config && typeof config === 'object' ? config : {};
  snapshot = snapshot && typeof snapshot === 'object' ? snapshot : {};
  const namedInFile = (Array.isArray(config.gpu) ? config.gpu.length > 0 : config.gpu !== undefined && config.gpu !== null && config.gpu !== '') || !!config.gpu_roles;
  if (args.gpuRoles !== undefined) {
    const make = snapshot.hardware?.engine_vendor;
    const cards = (snapshot.hardware?.gpus ?? []).filter(g => !make || !g.vendor || g.vendor === make);
    const named = parseRoles(args.gpuRoles);
    if (!named) throw new Error('Choose Main, Helper or Off for each graphics card, with one Main.');
    const known = new Set(cards.map(g => g.index));
    if (Object.keys(named).some(k => !known.has(Number(k)))) throw new Error('Choose detected graphics cards.');
    const roles = Object.fromEntries(cards.map(g => [g.index, named[g.index] ?? 'off']));
    const m = mirrorRoles(roles, cards);
    for (let i = 0; i < GPU_ROLE_CLEAR_KEYS.length; i++) delete cfg[GPU_ROLE_CLEAR_KEYS[i]];
    Object.assign(cfg, m);
    const count = Array.isArray(m.gpu) ? m.gpu.length : m.gpu_none ? 0 : 1;
    if (nativeEp) {
      delete cfg.layer_split;
    } else {
      cfg.layer_split = count > 1 ? validateNativeSettings({ layer_split: args.layerSplit ?? 'auto' }).layer_split : 'auto';
      if (cfg.layer_split !== 'auto' && cfg.layer_split.split(',').length !== count - 1) throw new Error('Choose one layer split point between each pair of GPUs.');
    }
  } else if (args.gpus !== undefined && !(args.gpusFromRecommendation && namedInFile)) {
    const hwGpus = snapshot.hardware?.gpus ?? [];
    if (!Array.isArray(args.gpus) || !args.gpus.length) {
      throw new Error('Choose distinct detected GPUs. CPU-only text inference is not supported by this native adapter.');
    }
    if (args.gpus.length === 1) {
      const g0 = args.gpus[0];
      let found = false;
      if (Number.isInteger(g0)) {
        for (let i = 0; i < hwGpus.length; i++) if (hwGpus[i]?.index === g0) { found = true; break; }
      }
      if (!found) {
        throw new Error('Choose distinct detected GPUs. CPU-only text inference is not supported by this native adapter.');
      }
    } else {
      const detected = new Set();
      for (let i = 0; i < hwGpus.length; i++) detected.add(hwGpus[i]?.index);
      const seen = new Set();
      for (let i = 0; i < args.gpus.length; i++) {
        const g = args.gpus[i];
        if (!Number.isInteger(g) || !detected.has(g) || seen.has(g)) {
          throw new Error('Choose distinct detected GPUs. CPU-only text inference is not supported by this native adapter.');
        }
        seen.add(g);
      }
    }
    cfg.gpu = args.gpus.length === 1 ? args.gpus[0] : args.gpus;
    for (let i = 0; i < GPU_LIST_CLEAR_KEYS.length; i++) delete cfg[GPU_LIST_CLEAR_KEYS[i]];
    if (nativeEp) {
      delete cfg.layer_split;
    } else {
      cfg.layer_split = args.gpus.length > 1 ? validateNativeSettings({ layer_split: args.layerSplit ?? 'auto' }).layer_split : 'auto';
      if (cfg.layer_split !== 'auto' && cfg.layer_split.split(',').length !== args.gpus.length - 1) throw new Error('Choose one layer split point between each pair of GPUs.');
    }
  }
}

export function createPreferencesStore({ settingsPath, packaged, instances, getPreferences, setPreferences, disconnect }) {
  function writeAtomic(next,_suffix){
    const base=getPreferences(),source=readOwnedConfig(settingsPath,{missing:true});
    const merged={...(source.value??base)};
    for(const key of new Set([...Object.keys(base),...Object.keys(next)])){
      if(deepEqualJson(base[key],next[key])&&Object.hasOwn(base,key)===Object.hasOwn(next,key))continue;
      if(Object.hasOwn(next,key))merged[key]=next[key];else delete merged[key];
    }
    const changed=replaceOwnedConfig(settingsPath,merged,source,{newline:false});
    setPreferences(merged);return changed;
  }
  function ramReserve() {
    const value = getPreferences().ramReserveGiB;
    return { gib: validRamReserve(value) ? value : null };
  }
  function saveRamReserve(gib) {
    if (gib !== null && !validRamReserve(gib)) throw new Error('Enter a whole number of GiB above zero, or choose Automatic.');
    writeAtomic({ ...getPreferences(), ramReserveGiB: gib }, '.ram-reserve-tmp');
    return ramReserve();
  }
  function modelPort() {
    const value = getPreferences().modelPort;
    const activePorts = [];
    if (instances.size > 0) {
      for (const i of instances.values()) {
        if (Number.isInteger(i.port)) activePorts.push(i.port);
      }
    }
    return { port: validModelPort(value) ? value : null, defaultPort: 18500, activePorts };
  }
  function saveModelPort(port) {
    if (port !== null && !validModelPort(port)) throw new Error('Choose a port between 1024 and 65535, or leave it empty for automatic.');
    const prior=getPreferences().modelPort;
    writeAtomic({...getPreferences(),modelPort:port},'.model-port-tmp');
    if(prior!==getPreferences().modelPort)disconnect();
    return modelPort();
  }
  function promptCacheSpread() {
    const prefs = getPreferences(), custom = typeof prefs.promptCacheSpread === 'boolean';
    return { enabled: custom ? prefs.promptCacheSpread : packaged, customized: custom };
  }
  function savePromptCacheSpread(enabled) {
    if (enabled !== null && typeof enabled !== 'boolean') throw new Error('Choose on, off, or default.');
    const next = { ...getPreferences() };
    if (enabled === null) delete next.promptCacheSpread;
    else next.promptCacheSpread = enabled;
    writeAtomic(next, '.prompt-cache-spread-tmp');
    return promptCacheSpread();
  }
  function saveAutoLoad(enabled) {
    if (typeof enabled !== 'boolean') throw new Error('Choose on or off.');
    writeAtomic({ ...getPreferences(), autoLoadLastModel: enabled }, '.auto-load-tmp');
    return { enabled: getPreferences().autoLoadLastModel === true, lastLoaded: getPreferences().lastLoaded ?? null };
  }
  function noteLastLoaded(args) {
    if (!args?.model) return;
    const lastLoaded = {
      model: String(args.model),
      ...(args.resourceProfile ? { resourceProfile: String(args.resourceProfile) } : {}),
      ...(args.vision ? { vision: String(args.vision) } : {}),
    };
    try { writeAtomic({ ...getPreferences(), lastLoaded }, '.last-loaded-tmp'); } catch {}
  }
  return { ramReserve, saveRamReserve, modelPort, saveModelPort, promptCacheSpread, savePromptCacheSpread, saveAutoLoad, noteLastLoaded };
}

export function createModelConfigManager({
  settingsPath, packaged, control, requests, instances, jobs,
  getPreferences, setPreferences, getPackagedInstall, setPackagedInstall,
  getSnapshot, nativeFields, invalidateDiskSpace, disconnect, resetLastRead,
  emit, getState, refresh,
}) {
  const defaultInstall = () => process.env.STRATA_INSTALL_DIR ? resolve(process.env.STRATA_INSTALL_DIR) : join(dirname(componentsDirectory()), 'install');

  function installRoot() {
    const prefDir = getPreferences().installDir;
    if (prefDir) {
      try { return realpathSync(prefDir); } catch {}
    }
    const fallbackDir = defaultInstall();
    mkdirSync(fallbackDir, { recursive: true });
    return realpathSync(fallbackDir);
  }

  function controlSettingsFile() {
    return process.env.STRATA_SETTINGS_FILE || join(dirname(componentsDirectory()), 'app-settings.json');
  }

  function shareDataFolder() {
    if (!packaged) return;
    try {
      const prefs = getPreferences();
      let at = 0;
      if (prefs.downloadDirectory) try { at = statSync(settingsPath).mtimeMs / 1000; } catch {}
      const found = syncDataFolder({
        appFile: controlSettingsFile(),
        terminalFile: terminalSettingsFile(),
        app: prefs.downloadDirectory ? { folder: prefs.downloadDirectory, at } : null,
      });
      if (found.from === 'terminal' && found.folder && found.folder !== prefs.downloadDirectory) {
        const next = { ...prefs, downloadDirectory: found.folder };
        setPreferences(next);
        writeFileSync(settingsPath, JSON.stringify(next, null, 2), { mode: 0o600 });
      }
    } catch { /* convenience */ }
  }

  function repo() {
    if (packaged) return installRoot();
    const configuredRepo = getPreferences().repo;
    if (typeof configuredRepo !== 'string' || !configuredRepo.trim()) throw new Error('Choose the Strata repository folder containing setup.py and tools/strata_mcp.py.');
    let path = realpathSync(configuredRepo);
    if (existsSync(join(path, 'terminal', 'setup.py'))) path = join(path, 'terminal');
    if (!existsSync(join(path, 'setup.py')) || !existsSync(join(path, 'tools/strata_mcp.py')) || !existsSync(join(path, 'serve/server.py'))) {
      throw new Error('Choose the Strata repository folder containing setup.py and tools/strata_mcp.py.');
    }
    return path;
  }

  function python() { return resolvePython({ repo: getPreferences().repo }); }

  function configure({ repository }) {
    if (typeof repository !== 'string' || !repository.trim() || INVALID_PATH_CHARS_RE.test(repository)) throw new Error('Choose a valid Strata folder.');
    if (packaged) {
      if (instances.size || hasRunningJob(jobs)) throw new Error('Unload models and finish operations before changing the installation.');
      const next = realpathSync(repository.trim());
      if (!statSync(next).isDirectory()) throw new Error('Choose the folder that holds your Strata model configurations.');
      const updated = { ...getPreferences(), installDir: next };
      setPreferences(updated);
      setPackagedInstall(null);
      invalidateDiskSpace(); disconnect();
      writeFileSync(settingsPath, JSON.stringify(updated, null, 2), { mode: 0o600 });
      resetLastRead();
      return refresh(true);
    }
    if (instances.size || hasRunningJob(jobs)) throw new Error('Unload models and finish operations before changing the installation.');
    const next = realpathSync(repository.trim());
    const old = getPreferences();
    const updated = { ...old, repo: next };
    setPreferences(updated);
    try { repo(); } catch (e) { setPreferences(old); throw e; }
    invalidateDiskSpace(); disconnect();
    writeFileSync(settingsPath, JSON.stringify(updated, null, 2), { mode: 0o600 });
    resetLastRead();
    return refresh(true);
  }

  function setDownloadDirectory(input, { insideJob = false } = {}) {
    if (!insideJob && hasRunningJob(jobs)) throw new Error('Finish the current operation before changing the folder.');
    if (typeof input !== 'string' || !input.trim() || INVALID_PATH_CHARS_RE.test(input)) throw new Error('Choose a model folder.');
    let path;
    try { path = realpathSync(input.trim()); } catch { throw new Error('That folder does not exist. Check the path, or that the drive is connected.'); }
    if (!statSync(path).isDirectory()) throw new Error('Choose a folder, not a file.');
    if (isDriveRoot(path)) { const own = dataFolderFromPick(path).path; makeFolder(own); path = realpathSync(own); }
    try { accessSync(path, constants.R_OK | constants.W_OK); } catch { throw new Error('Strata cannot write in that folder. Choose a folder you can save files in.'); }
    const updated = { ...getPreferences(), downloadDirectory: path };
    setPreferences(updated);
    if (packaged) rememberDataFolder(controlSettingsFile(), path, Date.now() / 1000, true);
    writeFileSync(settingsPath, JSON.stringify(updated, null, 2), { mode: 0o600 });
    shareDataFolder(); invalidateDiskSpace(); disconnect(); resetLastRead(); emit();
    void refresh(true).catch(() => {});
    return getState();
  }

  function recordFile(model) {
    if (!safeId(model)) throw new Error('Choose an installed model.');
    const entry = getSnapshot().installed?.models?.find(i => i.model === model);
    if (!entry) throw new Error('This model is not installed. Download and prepare it first.');
    const repoDir = repo();
    const rawCfg = entry.configPath ?? (typeof entry.config === 'string' && entry.config ? join(repoDir, entry.config) : null);
    if (!rawCfg) throw new Error('The model configuration path is missing.');
    const path = realpathSync(rawCfg);
    if (dirname(path) !== repoDir || !STRATA_CONFIG_FILE_RE.test(basename(path))) {
      throw new Error('The model configuration is outside the Strata installation.');
    }
    return { entry, path };
  }

  function record(model) {
    const { entry, path } = recordFile(model);
    const source=readOwnedConfig(path);
    return {entry,path,config:source.value,source};
  }

  function settingsFile(model) {
    const { path } = recordFile(model);
    return { model, path, name: basename(path), ...checkRunConfig(readOwnedConfig(path,{rawOnly:true}).raw,{hardware:getSnapshot().hardware}), note: 'Changes you make in the file apply the next time the model starts.' };
  }

  async function openSettingsFile(model, options = {}) {
    const info = settingsFile(model);
    await openTextFile(info.path, options);
    return info;
  }

  function checkedSettingsConfig(text) {
    const check = checkAndParseRunConfig(text, { hardware: getSnapshot().hardware });
    if (!check.ok) throw new Error(`The settings file for this model has a mistake, so the model was not started. ${describeIssues(check.issues, 'error').join(' ')}`);
    return check.config;
  }

  function settings(model) {
    const snapshot = getSnapshot();
    const { entry, config } = record(model);
    const values = {};
    for (let i = 0; i < NATIVE_FIELDS.length; i++) {
      const fid = NATIVE_FIELDS[i].id;
      values[fid] = config[fid] ?? null;
    }
    if (typeof values.aliases === 'string') values.aliases = values.aliases.split(',').map(v => v.trim()).filter(Boolean);
    values.sampling = config.sampling ?? {};
    values.args = config.args ?? [];
    values.env = publicNativeEnv(config.env ?? {});
    return {
      model, values,
      mcp: publicMcpServers(config.mcp_servers ?? config.mcpServers ?? {}),
      restartNeeded: true,
      speedSwitches: speedSwitchRows(config.env ?? {}, {
        deepseek: retiredDeepSeek(config),
        arch: config.arch ?? null,
        vision: !!config.vision,
        backend: config.backend ?? entry?.backend ?? snapshot.installed?.engine?.backend ?? null,
        gpus: snapshot.hardware?.gpus ?? [],
      }),
    };
  }

  async function settingsHints(model) {
    try {
      const { path, config } = record(model);
      if (isHy4(config)) return { drafting: 'DFly2 is Hy4-Flash’s built-in speculative drafter (on by default). Off disables speculative drafting.' };
      if (isInkling(config)) return { drafting: 'DFlash 2 is Inkling-2-Mini’s drafter: a 1 GB file (dflash2.safetensors) that setup downloads beside the model. Without the file the model runs with no drafter. Off disables speculative drafting.' };
      if (!packaged || typeof control.draftingPlan !== 'function') return {};
      const d = await control.draftingPlan({ configPath: path, mode: 'dflash2' });
      return Number(d?.drafter_gb) > 0 ? { drafting: draftingHint(d.drafter_gb) } : {};
    } catch { return {}; }
  }

  function save(model, { values, mcp, base }) {
    if (hasRunningJob(jobs)) throw new Error('Finish the current operation before saving native settings.');
    const { path, config, source } = record(model);
    if (hasBusyRequestForModel(requests(), instances, model)) throw new Error('Finish this model’s requests before saving its settings.');
    const patch = validateNativeSettings(values ?? {}), next = { ...config };
    let baseValues = null;
    try { if (base && typeof base === 'object' && !Array.isArray(base)) baseValues = validateNativeSettings(base); } catch { baseValues = null; }
    const isChanged = key => {
      if (!baseValues || !(key in baseValues)) return true;
      return !deepEqualJson(patch[key], baseValues[key]);
    };
    for (const field of nativeFields()) {
      if (field.supported === false && patch[field.id] != null && !deepEqualJson(patch[field.id], config[field.id])) {
        throw new Error(`${field.label} needs a newer native Strata installation. Update it in Settings → About.`);
      }
    }
    for (const [key, value] of Object.entries(patch)) {
      if (!isChanged(key)) continue;
      if (key === 'env') next.env = restoreNativeEnv(baseValues ? mergeEnvChanges(value, baseValues.env ?? {}, config.env ?? {}) : value, config.env ?? {});
      else if (value === null) delete next[key];
      else next[key] = value;
    }
    if ('vram_reserve_mib' in patch && isChanged('vram_reserve_mib')) {
      const baseArgs = captureUserArgs(next);
      const mine = setUserFlag(baseArgs, '--vram-reserve-mib', patch.vram_reserve_mib);
      if (mine.length) next[USER_KEY] = mine; else delete next[USER_KEY];
      next.args = mine.length && patch.vram_reserve_mib !== null ? mergeUserArgs(next.args ?? [], mine) : setUserFlag(next.args ?? [], '--vram-reserve-mib', null);
      delete next.ui_reserve_applied;
      if (Array.isArray(next.args_written)) next.args_written = [...next.args];
    }
    if (mcp !== undefined) {
      next.mcp_servers = validateMcpServers(mcp, config.mcp_servers ?? config.mcpServers ?? {});
      delete next.mcpServers;
    }
    const changed=replaceOwnedConfig(path,next,source,{backup:true});
    return changed?settings(model):{...settings(model),restartNeeded:false};
  }

  function previousEngine() {
    const snapshot = getSnapshot();
    if (packaged) return !!snapshot.engine?.previous;
    try {
      const repoDir = repo();
      const data = snapshot.installed?.data_dir ?? snapshot.installed?.data_folder;
      const hasPrev = existsSync(join(repoDir, 'engine/.previous')) || (!!data && existsSync(join(data, 'engine/.previous')));
      return hasPrev && readFileSync(join(repoDir, 'setup.py'), 'utf8').includes('--rollback-engine');
    } catch { return false; }
  }

  function writeModelConfig(path,next){
    const source=readOwnedConfig(path,{missing:true});
    const mine=mergeUserArgs(captureUserArgs(source.value??{}),next[USER_KEY]??[]);
    next=stampedUserArgs(next,mine);
    replaceOwnedConfig(path,next,source,{backup:true});
  }
  function rememberSetting(configFile,key,value){
    try{
      const source=readOwnedConfig(configFile),current=source.value;
      if(value===null?!(key in current):deepEqualJson(current[key],value))return;
      const next={...current};
      if(value===null)delete next[key];else next[key]=value;
      replaceOwnedConfig(configFile,next,source);
    }catch{/* load goes on; an externally changed config is never overwritten */}
  }

  function repairAllControlPaths() {
    if (!packaged) return;
    try {
      const seen = new Set();
      for (const dir of [getPreferences().installDir, getPackagedInstall(), installRoot()]) {
        if (!dir) continue;
        const norm = process.platform === 'win32' ? resolve(dir).toLowerCase() : resolve(dir);
        if (seen.has(norm)) continue;
        seen.add(norm);
        repairControlPaths(dir, packaged, control, writeModelConfig);
      }
    } catch { /* read that follows reports a bad folder */ }
  }

  return {
    installRoot, controlSettingsFile, shareDataFolder, repo, python,
    configure, setDownloadDirectory, recordFile, record, settingsFile, openSettingsFile,
    checkedSettingsConfig, settings, settingsHints, save, previousEngine,
    writeModelConfig, rememberSetting, repairAllControlPaths,
  };
}

export function createPicturesManager({
  packaged, control, repo, getSnapshot, getPreferences, modelsDirectory, nativeDataDirectory,
  writeModelConfig, recordFile, checkedSettingsConfig, refresh, emit, append,
  PICTURES_WORDS, PLAIN_PICTURE_CODES,
}) {
  const plainPictureCodesSet = new Set(PLAIN_PICTURE_CODES);
  const askedPictures = value => ASKED_PICTURES_SET.has(value);
  const pictureFileGone = config => !config.vision?.mmproj || !existsSync(resolve(repo(), String(config.vision.mmproj)));

  function pictureCard(config) {
    const snapshot = getSnapshot();
    const make = snapshot.hardware?.engine_vendor;
    const named = Array.isArray(config.gpu) ? config.gpu : config.gpu === undefined || config.gpu === null ? null : [config.gpu];
    const namedSet = named ? new Set(named) : null;
    let best = null, bestVram = -Infinity;
    for (const g of snapshot.hardware?.gpus ?? []) {
      if (g.usable === false) continue;
      if (make && g.vendor && g.vendor !== make) continue;
      if (namedSet && !namedSet.has(g.index)) continue;
      const vram = Number(g.vram_gb) || 0;
      if (!best || vram > bestVram) { best = g; bestVram = vram; }
    }
    return best ? { vram_gb: bestVram, make: best.vendor ?? make ?? null, arch: best.arch ?? null } : null;
  }

  async function ensurePictures(job, args, configFile, config, { strict = false, missing = false } = {}) {
    const keep = { config, args, note: null };
    if (!packaged || args.visionUnavailable === true) return keep;
    const snapshot = getSnapshot();
    const onProgress = event => {
      if (event?.event !== 'progress' || job.state !== 'running') return;
      const rawTotal = Number(event.total), rawDone = Number(event.done);
      const total = Number.isFinite(rawTotal) && rawTotal > 0 ? rawTotal : 0;
      const done = Number.isFinite(rawDone) && rawDone >= 0 ? rawDone : 0;
      if (CHECKING_STEP_RE.test(String(event.step))) { job.summary = PICTURES_WORDS.check; }
      else {
        job.summary = PICTURES_WORDS.download;
        if (total > 0) job.result = { install: { download: { file: 'picture reader', done_gb: done / 1e9, total_gb: total / 1e9, remaining_gb: Math.max(0, total - done) / 1e9, percent: Math.max(0, Math.min(99, Math.floor(100 * done / total))) } } };
      }
      emit();
    };
    const handleFetchError = error => {
      job.result = null;
      if (job.state !== 'running') return keep;
      const code = error?.code, details = error?.output?.error?.details;
      append(args.model, `Picture files: ${error?.message ?? error}${details ? ` (${details})` : ''}`);
      if (strict) throw Object.assign(new Error(plainPictureCodesSet.has(code) ? String(error.message) : 'The picture files could not be downloaded. Try again.'), { details: details ? [details] : undefined });
      job.summary = PICTURES_WORDS.loading; job.details = undefined; emit();
      return { config, args: { ...args, vision: 'no', visionUnavailable: true }, note: code === 'offline' ? PICTURES_WORDS.offline : code === 'disk' ? PICTURES_WORDS.disk : PICTURES_WORDS.failed };
    };

    if (isHy4(config) || isInkling(config)) {
      const isInk = isInkling(config);
      const shard = isInk ? inklingVisionShard(config) : hy4VisionShard(config), asked = askedPictures(args.vision);
      if (shard && !missing && existsSync(resolve(repo(), shard))) return keep;
      if (!asked) { const none = { ...args, vision: 'no', visionUnavailable: true }; return shard ? { config, args: none, note: PICTURES_WORDS.gone } : keep; }
      if (typeof control.picturesFetch !== 'function') return { config, args: { ...args, vision: 'no', visionUnavailable: true }, note: PICTURES_WORDS.gone };
      job.abort = new AbortController(); job.summary = PICTURES_WORDS.download; job.details = undefined; emit();
      try {
        const engine = await control.engine().catch(() => null), engineDir = engine?.engine?.root ?? '';
        const here = snapshot.installed?.models?.find(m => m.model === args.model);
        let fallbackData = null;
        try { fallbackData = here?.runDataFolder ?? here?.dataFolder ?? nativeDataDirectory(getPreferences().downloadDirectory ?? modelsDirectory?.()) ?? null; }
        catch { fallbackData = here?.runDataFolder ?? here?.dataFolder ?? null; }
        const got = await control.picturesFetch({ configPath: configFile, engineDir, vision: args.vision, dataDir: fallbackData, family: isInk ? 'inkling-2-mini' : 'hy4-flash', hardware: pictureCard(config), signal: job.abort.signal, onEvent: onProgress });
        if (job.state !== 'running') return keep;
        if (!got || typeof got.mmproj !== 'string' || !got.mmproj) throw Object.assign(new Error('Picture reader file was not returned.'), { code: 'failed' });
        const stripFn = isInk ? withoutInklingVision : withoutHy4Vision;
        const nextArgs = [...stripFn(config.args), '--vision', got.mmproj];
        const next = { ...config, args: nextArgs, ...(Array.isArray(config.args_written) ? { args_written: [...nextArgs] } : {}) };
        writeModelConfig(configFile, next);
        if (got.note) append(args.model, `Picture files: ${got.note}`);
        job.result = null; job.summary = PICTURES_WORDS.loading; job.details = undefined; emit();
        return { config: next, args, note: null };
      } catch (error) { return handleFetchError(error); }
      finally { job.abort = null; }
    }

    const prepared = !!config.vision, asked = askedPictures(args.vision);
    if (prepared && !missing && !(asked && pictureFileGone(config))) return keep;
    if (!asked) { const none = { ...args, vision: 'no', visionUnavailable: true }; return prepared ? { config, args: none, note: PICTURES_WORDS.gone } : keep; }
    if (typeof control.picturesFetch !== 'function') return keep;
    job.abort = new AbortController(); job.summary = PICTURES_WORDS.download; job.details = undefined; emit();
    try {
      const engine = await control.engine(); const engineDir = engine?.engine?.root;
      if (!engineDir) throw Object.assign(new Error('This engine has no picture reader.'), { code: 'no_reader' });
      const family = snapshot.catalog?.families?.find(f => f.sizes?.some(s => s.id === args.model))?.family ?? null;
      const here = snapshot.installed?.models?.find(m => m.model === args.model);
      let fallbackData = null;
      try { fallbackData = here?.runDataFolder ?? here?.dataFolder ?? nativeDataDirectory(getPreferences().downloadDirectory ?? modelsDirectory?.()) ?? null; }
      catch { fallbackData = here?.runDataFolder ?? here?.dataFolder ?? null; }
      const got = await control.picturesFetch({ configPath: configFile, engineDir, vision: args.vision, dataDir: fallbackData, family, hardware: pictureCard(config), signal: job.abort.signal, onEvent: onProgress });
      if (job.state !== 'running') return keep;
      if (!got || !got.vision) throw Object.assign(new Error('Picture reader metadata was not returned.'), { code: 'failed' });
      const next = { ...config, vision: got.vision };
      writeModelConfig(configFile, next);
      if (got.note) append(args.model, `Picture files: ${got.note}`);
      job.result = null; job.summary = PICTURES_WORDS.loading; job.details = undefined; emit();
      return { config: next, args, note: null };
    } catch (error) { return handleFetchError(error); }
    finally { job.abort = null; }
  }

  async function picturesOnly(job, args) {
    await refresh(true); if (job.state !== 'running') return;
    const { path: configFile, entry } = recordFile(args.model);
    const config = checkedSettingsConfig(readFileSync(configFile, 'utf8'));
    if (!packaged) throw new Error('The picture files are downloaded by the installed app.');
    const hy4Shard = hy4VisionShard(config), inkShard = inklingVisionShard(config);
    if ((isHy4(config) || isInkling(config)) ? ((inkShard || hy4Shard) && !entry.picturesMissing && existsSync(resolve(repo(), inkShard || hy4Shard))) : (config.vision && !entry.picturesMissing && !pictureFileGone(config))) {
      return { summary: 'The picture files are ready.' };
    }
    await ensurePictures(job, { ...args, vision: askedPictures(args.vision) ? args.vision : 'yes' }, configFile, config, { strict: true, missing: entry.picturesMissing === true });
    if (job.state !== 'running') return;
    await refresh(true);
    return { summary: 'The picture files are ready.' };
  }

  return { ensurePictures, picturesOnly, pictureCard };
}

export function createModelsFolderManager({
  directory, packaged, control, repo, instances, jobs,
  currentModelsFolder, setDownloadDirectory, unload, begin,
  invalidateDiskSpace, resetLastRead, refresh, emit,
}) {
  const moveFile = () => join(directory, 'models-move.cancel');

  function pickedModelsFolder(input) {
    if (typeof input !== 'string' || !input.trim() || INVALID_PATH_CHARS_RE.test(input)) throw new Error('Choose a models folder.');
    const picked = resolve(input.trim()), target = dataFolderFromPick(picked);
    return { picked, folder: target.path, wholeDrive: !!target.note, shown: target.note ? join(target.path, 'Models') : target.path };
  }

  async function planModelsFolder(input) {
    if (!packaged) throw new Error('Changing the models folder is part of the Strata app.');
    const now = currentModelsFolder();
    if (!now) throw new Error('Strata is still reading your models folder. Try again in a moment.');
    const pick = pickedModelsFolder(input), plan = await control.planModelsMove(now, pick.folder);
    return { ...plan, ...pick, current: now, running: instances.size, busy: hasRunningJob(jobs) };
  }

  function setAsideConfigs(old) {
    const folder = repo(), kept = join(folder, 'old-models'), aside = [];
    if (typeof old !== 'string' || !old) return aside;
    const baseEntries = MODELS_SUBDIRS.map(item => {
      const base = join(old, item).toLowerCase();
      return [base, base + sep, base + '/'];
    });
    const under = value => {
      if (typeof value !== 'string') return false;
      const v = value.toLowerCase();
      for (let i = 0; i < baseEntries.length; i++) {
        const [base, baseSep, baseSlash] = baseEntries[i];
        if (v === base || v.startsWith(baseSep) || v.startsWith(baseSlash)) return true;
      }
      return false;
    };
    const scan = value => {
      if (typeof value === 'string') return under(value);
      if (Array.isArray(value)) {
        for (let i = 0; i < value.length; i++) if (scan(value[i])) return true;
        return false;
      }
      if (value && typeof value === 'object') {
        for (const k in value) if (Object.prototype.hasOwnProperty.call(value, k) && scan(value[k])) return true;
        return false;
      }
      return false;
    };
    let names = [];
    try { names = readdirSync(folder); } catch { return aside; }
    for (const name of names) {
      if (!STRATA_CONFIG_FILE_RE.test(name) || name.endsWith('.shared-settings.json')) continue;
      if (!scan(safeReadJson(join(folder, name)))) continue;
      mkdirSync(kept, { recursive: true });
      renameSync(join(folder, name), join(kept, name));
      aside.push(name);
    }
    return aside;
  }

  function runModelsMove(old, target, run) {
    rmSync(moveFile(), { force: true });
    return begin('models-move', async job => {
      job.cancelFile = moveFile(); job.summary = 'Starting…';
      try {
        const result = await run(old, target, {
          installDir: repo(), cancelFile: moveFile(),
          onEvent: event => {
            if (event?.event !== 'progress') return;
            const rawDone = Number(event.done), rawTotal = Number(event.total), rawSec = Number(event.seconds_left);
            const done = Number.isFinite(rawDone) && rawDone >= 0 ? rawDone : 0;
            const total = Number.isFinite(rawTotal) && rawTotal >= 0 ? rawTotal : 0;
            const secondsLeft = Number.isFinite(rawSec) && rawSec >= 0 ? rawSec : 0;
            job.progress = { done, total, file: event.file, group: event.group, index: event.index, count: event.count, secondsLeft, sameDrive: !!event.same_drive };
            job.summary = `${Math.round(done / 1e8) / 10} of ${Math.round(total / 1e8) / 10} GB`;
            emit();
          },
        });
        const finished = { done: !!result.done, stopped: !!result.stopped, moved: result.moved ?? [], remaining: result.remaining ?? [], bytes: result.bytes_moved ?? 0, total: result.total_bytes ?? 0, from: old, to: target, files: result.files_moved ?? 0, sameDrive: !!result.same_drive };
        if (result.done) { setDownloadDirectory(target, { insideJob: true }); finished.folder = target; }
        job.progress = null;
        return { summary: result.done ? 'Your models are moved.' : 'Moving stopped. Nothing was lost.', ...finished };
      } catch (error) {
        const left = error.output;
        job.result = { failed: true, code: error.code, moved: left?.moved ?? [], remaining: left?.remaining ?? [], bytes: left?.bytes_moved ?? 0, total: left?.total_bytes ?? 0, from: old, to: target };
        job.progress = null;
        throw error;
      } finally { rmSync(moveFile(), { force: true }); }
    }, { family: undefined });
  }

  async function startModelsFolder({ folder: input, choice, stopRunning = false }) {
    if (!packaged) throw new Error('Changing the models folder is part of the Strata app.');
    if (!MODELS_FOLDER_CHOICES.has(choice)) throw new Error('Choose what to do with your models.');
    if (hasRunningJob(jobs)) throw new Error('Finish or stop the download to change the folder.');
    const plan = await planModelsFolder(input);
    if (plan.issue) throw Object.assign(new Error(plan.issue.message), { details: plan.issue.details, code: plan.issue.code });
    if (!plan?.choices?.[choice]?.possible) throw Object.assign(new Error(plan?.choices?.[choice]?.reason || 'That choice is not possible here.'), { code: 'not_possible' });
    if (instances.size) {
      if (!stopRunning) throw Object.assign(new Error('A model is running. Stop it first, then change the folder.'), { code: 'running' });
      for (const id of [...instances.keys()]) await unload(id);
    }
    const old = plan.current, target = plan.folder;
    if (choice !== 'move') {
      makeFolder(target);
      const aside = choice === 'empty' ? setAsideConfigs(old) : [];
      setDownloadDirectory(target); resetLastRead(); await refresh(true);
      return { done: true, choice, folder: target, oldFolder: old, setAside: aside };
    }
    return runModelsMove(old, target, (from, to, options) => control.moveModels(from, to, options));
  }

  async function interruptedMove() {
    if (!packaged) return null;
    const now = currentModelsFolder();
    if (!now) return null;
    for (const j of jobs.values()) {
      if (j.kind === 'models-move' && j.state === 'running') return null;
    }
    try { return await control.interruptedModelsMove(now); } catch { return null; }
  }

  async function finishInterruptedMove({ stopRunning = false } = {}) {
    const st = await interruptedMove();
    if (!st) throw new Error('No move was interrupted.');
    if (hasRunningJob(jobs)) throw new Error('Finish or stop the download to change the folder.');
    if (instances.size) {
      if (!stopRunning) throw Object.assign(new Error('A model is running. Stop it first, then change the folder.'), { code: 'running' });
      for (const id of [...instances.keys()]) await unload(id);
    }
    return runModelsMove(st.from, st.to, (from, _to, options) => control.resumeModelsMove(from, options));
  }

  async function leaveInterruptedMove() {
    const st = await interruptedMove();
    if (!st) throw new Error('No move was interrupted.');
    if (hasRunningJob(jobs)) throw new Error('Finish or stop the download to change the folder.');
    const result = await control.leaveModelsMove(st.from, { installDir: repo() });
    invalidateDiskSpace(); resetLastRead(); await refresh(true);
    return { done: true, folder: st.from, partial: st.to, removed: result.removed ?? 0, restored: result.restored ?? 0 };
  }

  async function localPreview(path) {
    if (!packaged) throw new Error('Checking local model files is part of the Strata app.');
    if (typeof path !== 'string' || !path.trim() || CONTROL_CHAR_RE.test(path)) throw new Error('Choose a folder.');
    return control.importPlan(path.trim());
  }

  return { planModelsFolder, startModelsFolder, interruptedMove, finishInterruptedMove, leaveInterruptedMove, localPreview };
}

export function finalizeLaunchConfig({
  cfg, args, mine, nativeEp, packaged, repo, snapshot, hardwareProbe,
  drafter, ramReserve, promptCacheSpread,
}) {
  if (!nativeEp && cfg.vram_reserve_mib !== undefined && cfg.vram_reserve_mib !== null) {
    cfg.args = [...(cfg.args ?? [])];
    const at = cfg.args.indexOf('--vram-reserve-mib');
    if (at >= 0) cfg.args.splice(at, 2);
    cfg.args.push('--vram-reserve-mib', String(cfg.vram_reserve_mib));
  }
  if (cfg.vision) {
    if (cfg.vision_tokens != null) cfg.vision = { ...cfg.vision, max_tokens: cfg.vision_tokens };
    if (cfg.vision_min_tokens != null) cfg.vision = { ...cfg.vision, min_tokens: cfg.vision_min_tokens };
  }
  cfg.mcp = {
    ...(cfg.mcp ?? {}),
    ...(cfg.mcp_timeout_s != null ? { timeout_s: cfg.mcp_timeout_s } : {}),
    ...(cfg.mcp_max_rounds != null ? { max_rounds: cfg.mcp_max_rounds } : {}),
    ...(cfg.mcp_max_result_chars != null ? { max_result_chars: cfg.mcp_max_result_chars } : {}),
  };
  // Mirror serve.split_joined_args for path checks without rewriting the saved
  // argv. A flag-looking value following a standalone flag is a literal.
  const checkedFiles = new Set();
  let root, previous;
  for (const arg of cfg.args ?? []) {
    const joined = typeof arg === 'string' && arg.startsWith('--') && !STANDALONE_FLAG_RE.test(previous)
      ? JOINED_FLAG_RE.exec(arg) : null;
    const file = joined ? joined[1].trim() : arg;
    previous = file;
    if (typeof file !== 'string' || !(file.endsWith('.gguf') || (nativeEp && file.endsWith('.strata')))) continue;
    const path = resolve(root ??= repo(), file);
    if (checkedFiles.has(path)) continue;
    checkedFiles.add(path);
    if (!existsSync(path)) {
      if (file.endsWith('.gguf')) throw new Error('An engine argument names a missing GGUF. Restore the saved arguments or repair the files.');
      throw new Error(isInkling(cfg) ? 'An Inkling-2-Mini file is missing. Restore the saved arguments or download the model again.' : 'A Hy4-Flash file is missing. Restore the saved arguments or download the model again.');
    }
  }
  const parallelChoice = packaged && !isHy4(cfg)
    ? chooseParallel({ config: cfg, values: args.values ?? {}, drafter, hardware: snapshot.hardware?.gpus?.length ? snapshot.hardware : { gpus: hardwareProbe() ?? [] } })
    : null;
  let parallelNote = null;
  if (packaged && cfg.fit_max_tokens === undefined) cfg.fit_max_tokens = true;
  if (cfg.effort_position === undefined) cfg.effort_position = 'end';
  if (isInkling(cfg) && cfg.env?.STRATA_INKLING_SHARED_PREFIX === undefined) {
    cfg.env = { ...(cfg.env ?? {}), STRATA_INKLING_SHARED_PREFIX: '1' };
  }
  if (parallelChoice) {
    const applied = applyParallel(cfg, parallelChoice);
    for (const k of Object.keys(cfg)) if (!(k in applied.cfg)) delete cfg[k];
    Object.assign(cfg, applied.cfg);
    parallelNote = applied.note;
  }
  const launch = withRamReserve(cfg, ramReserve().gib);
  if (args.resourceProfile && Array.isArray(launch.args)) launch.args = launchBudgetArgs(launch, args.resourceProfile);
  if (!isHy4(launch) && !isInkling(launch) && Array.isArray(launch.args)) {
    const spread = launch.prompt_cache_spread === false ? false : launch.prompt_cache_spread === true ? true : mine.includes('--prompt-cache-spread') ? true : promptCacheSpread().enabled;
    if (spread) launch.args = withPromptCacheSpread(launch.args);
    else if (launch.prompt_cache_spread === false) launch.args = withoutPromptCacheSpread(launch.args);
  }
  return { cfg: launch, parallelChoice, parallelNote };
}

export function autoChoice(value) {
  return value == null || String(value).toLowerCase() === 'auto';
}

export function createDraftingHelpers({ directory, packaged, control, getSnapshot, getDflash2Served, unloadsRunning }) {
  async function withPlanFile(args, configFile, use) {
    let planFile = configFile, temporary = null;
    if (Array.isArray(args.gpus) && args.gpus.length && args.gpus.every(Number.isInteger)) {
      try {
        const work = join(directory, 'native-instances');
        mkdirSync(work, { recursive: true });
        temporary = join(work, 'drafting-plan-' + randomUUID() + '.json');
        writeFileSync(temporary, JSON.stringify({ ...safeReadJson(configFile), gpu: args.gpus.length === 1 ? args.gpus[0] : args.gpus }), { mode: 0o600 });
        planFile = temporary;
      } catch {
        temporary = null;
        planFile = configFile;
      }
    }
    try { return await use(planFile); }
    finally { if (temporary) { try { rmSync(temporary, { force: true }); } catch {} } }
  }

  async function controlDrafter(args) {
    if (!packaged || args.drafter !== undefined || typeof control.draftingPlan !== 'function') return args;
    const choice = args.drafting ?? (getDflash2Served() === true ? 'auto' : undefined);
    if (typeof choice !== 'string') return args;
    try {
      const snap = getSnapshot();
      const size = snap.catalog?.families?.find(f => f.family === args.family)?.sizes?.find(s => s.model === args.model);
      const here = snap.installed?.models?.find(m => m.model === size?.id);
      const d = await control.draftingPlan({ mode: choice, family: args.family ?? null, model: args.model ?? null, dataDir: here?.runDataFolder ?? snap.installed?.data_folder ?? null });
      if (d?.choice === 'mtp' || d?.choice === 'dflash2') return { ...args, drafter: d.choice };
    } catch {}
    return args;
  }

  async function draftPlan(args, configFile, { noSplit = false } = {}) {
    if (!packaged || typeof control.draftingPlan !== 'function') return null;
    const asked = args.values?.drafting;
    try {
      return await withPlanFile(args, configFile, planFile => control.draftingPlan({
        configPath: planFile,
        ...(asked === undefined ? {} : { mode: asked === null ? 'auto' : asked }),
        ...(noSplit ? { noSplit: true } : {}),
        ...(unloadsRunning(args) ? { unloading: true } : {}),
      }));
    } catch { return null; }
  }

  return { withPlanFile, controlDrafter, draftPlan };
}
