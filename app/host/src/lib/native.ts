import type { RememberedModelRecord } from './mixServeDesktopBridge.mjs';
import { useEffect, useSyncExternalStore } from 'react';
import { api } from './client';
import { createNativeStateStore } from './native-state-store.ts';
import type { Hardware, RuntimeModels } from './types';
import {gpuId,nativeGpuIndex} from './monitor-hardware';
export interface GpuChoiceOption {key:string;cards:number[];label:string;verdict:'fits'|'tight'|'spills'|'unknown';words:string;notes:string[];recommended:boolean}
export interface GpuChoice {options:GpuChoiceOption[];recommended:string|null;ignored:{name?:string;why_ignored:string}[];cards:number}
export interface NativeSize {/** The first engine that reads this size's files (the catalog), and whether the installed engine is older: the screen then says "needs a newer engine" and offers the update. */engine_min?:string|null;needsNewerEngine?:boolean;id:string;model:string;about:string;download_gb:number;ram_needed_gb:number;experts_gb:number;on_this_pc:string|null;/** The files without the lookup table (the download minus the n-gram / PLE / Engram file): what the fit label and the "Needs" figure use. */fit_gb?:number|null;format?:string;/** Qwen3.6: its own context rule (strata_control/own_path_fit.py via the catalog, #5715). */context_fit?:import('./native-fit').ContextFit|null;/** Tencent Hy4-Flash: where the build's experts go on this PC (strata_control/hy4_fit.py via the catalog). */hy4?:{placement:{vram_gb:number;ram_gb:number;ssd_gb:number};mode:'ram_vram_zero_ssd'|'near_resident_ssd'|'cross_tier_ssd';recommended:boolean;unified:boolean;engram_gb:number}|null;/** Inkling-2-Mini: hardware placement & auto-selection (strata_control/inkling_fit.py via the catalog). */inkling?:{placement:{vram_gb:number;ram_gb:number;ssd_gb:number;full_vram?:boolean};mode:'full_vram'|'ram_vram_zero_ssd'|'near_resident_ssd'|'cross_tier_ssd';recommended:boolean;unified:boolean;context:number;kv_gb:number;parallel_choices?:number[]}|null;installed:boolean;/** Model files are already present on disk in the models folder even before a run config is created (#7216 / SQv2-20). */files_on_disk?:boolean;/** Path to the discovered local .strata/.gguf weight file on disk when unregistered. */local_files_path?:string;/** Remaining download size in GB when primary model files are already on disk. */remaining_download_gb?:number;/** Inkling-2-Mini: false for a quant 0.2.23 no longer offers (listed only while it is installed; never recommended, never downloaded). */offered?:boolean;/** The line of credit shown with the version (GSQ-RCO: GSQ + RCO by IST Austria DASLab, Apache-2.0). */credit?:string;/** Installed, but the file is an older one than the one offered now (SQ-20 of 0.2.22): the list says so; the old file keeps working and is never deleted. */update_available?:boolean;gpu_options?:GpuChoice|null;images?:boolean;imagesCapable?:boolean;/** A custom build (the person's own .strata or .gguf, used in place): its id is its own run config; `model` is the closest official build. */custom?:boolean;displayName?:string;customBytes?:number;}
export interface NativeFamily {family:string;title:string;about:string;experimental:boolean;images:boolean;sizes:NativeSize[];/** A model of the signed update feed (shown after the built-in ones); `available:false` = this engine does not run it, `unavailable_reason` says so in plain words. */feed?:boolean;available?:boolean;unavailable_reason?:string}
export interface NativeField {id:string;label:string;group:string;type:'number'|'boolean'|'string'|'enum'|'array';min?:number;max?:number;choices?:string[];hint?:string;supported?:boolean}
export interface NativeJob {id:string;dismissed?:boolean;kind:string;guided?:boolean;model?:string;family?:string;state:'running'|'done'|'error'|'cancelled';startedAt:string;summary:string;error:string|null;details?:string;result:Record<string,any>|null;progress?:Record<string,any>|null;/** An engine or Strata update beside a loaded model: which step it is on and the models it concerns (the app words these itself). */step?:'downloading'|'applying'|'getting-ready'|'stopping'|'stopped';models?:string[]}
export interface NativeInstance {id:string;apiModelId:string;model:string;label:string;/** A custom build (the person's own model files, used in place). */custom?:boolean;arch?:string|null;aliases?:string[];vision?:boolean;resourceProfile?:'work'|'performance'|null;context?:number;port:number;gpus:number[];status:'loading'|'ready'|'unloading'|'error';phase:string;loadedAt:string;error:string|null;/** One short line when the model was loaded without picture reading although it was on (no internet for the picture files, no room on the disk). */picturesNote?:string;metrics:Record<string,any>|null}
export interface NativeState {
  /** The host has not had an answer from Control yet (it is still starting): not "nothing installed". */
  checking?: boolean;
  /** Monotonic host snapshot generation (X19): stale SSE/poll results with an older generation are ignored. */
  generation?: number;
  /** The picture reader (strata-vision) is installed with the engine, so models marked for pictures can read them here. */
  /** Strata Control's view of the engine for this computer (the app): usable false = none found or recognised; `notice` says why in plain words. */
  engine?:{usable:boolean;notice?:string|null;wrongMake?:boolean;version?:string|null;/** Installed shape engines (e.g. strata-inkling, strata-hy4) reported by Control. */shapes?:{shape:string;component:string;usable:boolean;version?:string|null;backend?:string|null;notice?:string|null}[];/** What the last update check found newer (kept on this PC, read without the network): the engine, the app. */updateAvailable?:{engine?:string|null;app?:string|null}|null};
  visionReader?: boolean;/** The installed app (Strata Control is bundled): picture files, engines and updates go through it. */packaged?: boolean;available:boolean;repo:string;downloadDirectory?:string;/** Free bytes on the drive that holds the models folder. */downloadFreeBytes?:number|null;downloadTotalBytes?:number|null;/** The models folder exists but cannot be read (D5): keep settings and model list, show an offline notice. */dataFolderOffline?:boolean;version?:string|null;summary:string;error:string|null;catalog:{families:NativeFamily[];contexts:number[];recommendation:{family:string|null;model:string|null;context?:number;why?:string};context_note:string}|null;installed:{models:{model:string;config:string;model_name:string;ready:boolean;/** A custom build kept in place (Control writes its own run config, with these fields): only the run config is removed, never the person's files. */custom?:boolean;display_name?:string;base_family?:string;base_model?:string;custom_bytes?:number;/** A DeepSeek model of an earlier Strata (Control's models list: no longer run): its one line and Control's refusal. */retired?:{line:string;refusal:string};/** The picture-reading files are on this computer (notes-split-agent8.md, item 8). */visionPrepared?:boolean;/** The picture choice saved was made with a reader present (ui_vision_chosen): an off holds even without the picture files. */visionChosen?:boolean;/** The data folder the model's own run config keeps its pack and draft layer in (not the app's models folder). */runDataFolder?:string;context?:number;kv?:string;images?:string;visionEnabled?:boolean;visionDevice?:string;lowRamMode?:string;/** The Main / Helper / Off per card the model was last started with (its run config's gpu_roles), when it has them. */gpuRoles?:Record<string,string>;gpu?:number|string|number[];gpuOrder?:string;gpuNone?:boolean;resourceProfile?:'work'|'performance';/** The Drafting choice saved with the model: auto | mtp | dflash2 | off. */drafting?:string;/** The context was picked by a person (a marker saved with the model); a saved 32K without it is the old default. */contextChosen?:boolean;dataFolder?:string;diskGb?:number;diskBytes?:number;/** Files this model shares with another (the picture reader, the draft layer): counted once, in `usage`. */sharedBytes?:number;/** What Delete frees: files in Strata's own folders that no other model uses. */removableGb?:number;missing_files?:string[]}[];/** What all models take on disk, from their real files, shared files counted once. */usage?:{total_bytes:number;total_gb:number;shared_bytes:number;shared_gb:number;models:Record<string,{bytes:number;gb:number}>}|null;data_folder:string;engine:{version:string|null}}|null;hardware:{ram_gb:number;engine_vendor?:string;gpus:{index:number;name:string;bus?:string;uuid?:string;pci_bus_id?:string;vram_gb:number;usable:boolean;/** SMs x clock: only the order between cards matters (strata_control/gpu_roles.py). */speed?:number;vendor?:string;uma?:boolean;/** a unified-memory chip's BIOS carve-out (setup.py amd_apply_uma) */dedicated_gb?:number;integrated?:boolean;unified_gb?:number;problem?:string|null}[]}|null;fields:NativeField[];instances:NativeInstance[];defaultId:string|null;/** Models an engine update stopped, to offer starting them again with the same settings (updated: false = the update did not finish, the old engine is unchanged). */stoppedForUpdate?:{updated:boolean;at:string;models:{id:string;label:string}[]}|null;jobs:NativeJob[];capabilities:{/** The engine serves DFlash2 (Control says): the Drafting choice then offers it. */dflash2?:boolean;/** Control's word that DFlash2 uses the converted pack (the selector as Q4_0 rows, 175 MiB less graphics memory): the fit says 0.72 GB instead of 0.89 */dflash2Selq4?:boolean;/** Control's plan: the all-cards split engine takes an Auto start on this computer (it runs the MTP, so Auto is the MTP, not DFlash2) */dflash2Split?:boolean;/** What was measured on this kind of card, in Control's words (null until Control answers). */dflash2Support?:{level:'tested'|'slower'|'untested';line:string}|null;responses?:boolean;updates:boolean;rollback:boolean;calibration:boolean;componentUpdates?:boolean}}
const store=createNativeStateStore();
export const nativeState=():NativeState|null=>store.get() as NativeState|null;
/** True once the first read of the native state has ended, whatever its answer: until then the Models page must not pick a model of its own (#3740). */
let settled=false;
export const nativeSettled=()=>settled;
export function subscribeNative(fn:()=>void){return store.subscribe(fn);}
/** The host pushes its whole native state (jobs included) at every progress step: the page shows it at once, without waiting for the next poll. */
export function applyNativeEvent(value:unknown){if(value&&typeof value==='object'&&'available' in value&&'jobs' in value)store.put(value as NativeState);}
const READ_LIMIT_MS=60000;
const activeLightControllers=new Set<AbortController>();
function read(force:boolean):Promise<void>{
  const revision = store.nextRevision();
  const controller=new AbortController();
  if(!force)activeLightControllers.add(controller);
  const request=api.get<NativeState>(`/api/native${force?'?refresh=1':''}`,controller.signal);
 // A read that never answers must not freeze the page: after the limit the next poll starts a fresh one.
 let stop:ReturnType<typeof setTimeout>|undefined;
 let timedOut=false;
 const limit=new Promise<never>((_,reject)=>{stop=setTimeout(()=>{timedOut=true;controller.abort();reject(new Error('The host did not answer in time.'));},READ_LIMIT_MS);});
  return Promise.race([request, limit]).then(value => {
    if (!controller.signal.aborted) store.put(value, revision);
  }).catch(error => {
    const current = nativeState();
    if (revision < store.acceptedRevision() || (!timedOut && controller.signal.aborted) || !current) return;
    store.put({
      ...current, error: error instanceof Error ? error.message : String(error),
      instances: (current.instances ?? []).map(i => ({ ...i, metrics: null, phase: 'unavailable' })),
    }, revision);
  }).finally(() => {
    clearTimeout(stop);
    activeLightControllers.delete(controller);
    if (!settled) { settled = true; store.notify(); }
  });
}
/* Two kinds of read that never wait for each other: the light poll (the host answers at once with the jobs it holds) and the forced read after an action (the host
   re-reads the installation, which can take many seconds while a download is writing). A slow forced read used to hold every later poll, so a running download looked stuck. */
let light: Promise<void> | null = null, forced: Promise<void> | null = null, queued: Promise<void> | null = null;
/** A forced refresh (after an action) never joins a read that began before the action: that read cannot know about the new job. It waits for it, then reads again. */
export function refreshNative(force=false):Promise<void>{
 if(!force){if(light)return light;light=read(false).finally(()=>{light=null;});return light;}
 if (forced) {
   queued ??= forced.then(() => {
     queued = null;
     return refreshNative(true);
   });
   return queued;
 }
 forced=read(true).finally(()=>{forced=null;});return forced;
}
const POLL_MS=2500,RUNNING_POLL_MS=1000;
let users=0,timeout:ReturnType<typeof setTimeout>|null=null,watching=false;
const hidden=()=>typeof document!=='undefined'&&document.visibilityState==='hidden';
/** How long until the next poll: quicker while a download or load is running, none while the window is hidden (it reads again the moment it is shown). */
export const nativePollDelay=(value:NativeState|null,isHidden=false):number|null=>isHidden?null:value?.jobs?.some(j=>j.state==='running')?RUNNING_POLL_MS:POLL_MS;
function schedule(){
 if(timeout){clearTimeout(timeout);timeout=null;}
 if(!users)return;
  const wait=nativePollDelay(nativeState(),hidden());
 if(wait===null)return;
 timeout=setTimeout(()=>{timeout=null;void refreshNative().finally(schedule);},wait);
}
const shown=()=>{if(!hidden()&&users){void refreshNative();schedule();}};
const onVisibility=()=>{if(hidden()){if(timeout){clearTimeout(timeout);timeout=null;}}else shown();};
const identityNative=<T,>(s:NativeState|null):T=>s as unknown as T;
export function useNative<T=NativeState|null>(selector:(s:NativeState|null)=>T=identityNative):T{
  const slice=useSyncExternalStore(subscribeNative,()=>selector(nativeState()),()=>selector(nativeState()));
  const running=useSyncExternalStore(subscribeNative,()=>nativeState()?.jobs?.some(j=>j.state==='running')??false,()=>false);
 useEffect(()=>{
  users++;if(!hidden())void refreshNative().finally(schedule);
  if(!watching&&typeof document!=='undefined'){watching=true;document.addEventListener('visibilitychange',onVisibility);window.addEventListener('focus',shown);}
  return()=>{users=Math.max(0,users-1);if(!users){if(timeout){clearTimeout(timeout);timeout=null;}activeLightControllers.forEach(c=>c.abort());activeLightControllers.clear();if(watching&&typeof document!=='undefined'){watching=false;document.removeEventListener('visibilitychange',onVisibility);window.removeEventListener('focus',shown);}}};
 },[]);
 // a new job (or its end) changes how fast the next poll should come
 useEffect(()=>{schedule();},[running]);
 return slice;
}
/** A model label can be shared by different quantizations or editions.
 * A remembered native id must never load a different file just because the
 * latter is already running. Only old, untyped records may fall back to a
 * unique name if their id is no longer known. */
export function rememberedTarget(
  saved: RememberedModelRecord,
  native: NativeState | null,
  variants: readonly { id: string; name: string }[] = [],
): { instance: string } | { native: string } | { variant: string } | null {
  if (saved.format !== 'native' && variants.some(v => v.id === saved.path)) return { variant: saved.path };
  const ready = (native?.instances ?? []).filter(i => i.status === 'ready');
  const exact = ready.find(i => i.model === saved.path);
  if (exact) return { instance: exact.id };
  const installed = (native?.installed?.models ?? []).filter(m => m.ready);
  if (installed.some(m => m.model === saved.path) || (saved.format === 'native' && native?.available)) {
    return { native: saved.path };
  }
  if (saved.format !== 'auto' || !saved.name) return null;
  const matches = new Map<string, { instance: string } | { native: string } | { variant: string }>();
  for (const m of installed) if (m.model_name === saved.name || m.display_name === saved.name) matches.set('n:' + m.model, { native: m.model });
  for (const i of ready) if (i.label === saved.name) matches.set('n:' + i.model, { instance: i.id });
  for (const v of variants) if (v.name === saved.name) matches.set('v:' + v.id, { variant: v.id });
  return matches.size === 1 ? matches.values().next().value ?? null : null;
}

/** QAGUI 0213: the engine answered but Control's list of installed models has not arrived yet (the first seconds after a start): a downloaded model must not be offered as a download. */
export const installedListPending=(value:Pick<NativeState,'available'|'installed'|'error'|'checking'>|null|undefined):boolean=>!!value&&(value.checking===true||value.available===true&&!value.installed&&!value.error);
/** FIX-APP A2: the first-run "Your model" step has no version list yet because the host is still reading the PC (nothing read yet, Control still starting, or the engine
 *  answered and its catalog has not come): the page says it is checking, not "Connect engine" with a disabled Continue. A real "no installation" answer (`available` false
 *  after the reads, or an error) is not loading. */
export const catalogLoading=(value:Pick<NativeState,'available'|'catalog'|'error'|'checking'>|null|undefined):boolean=>!value||value.checking===true||(value.available===true&&!value.catalog&&!value.error);
/** Connection-list projection only; memory reservations are not inferred. */
const finNum=(v:unknown)=>typeof v==='number'&&Number.isFinite(v)?v:0;
// Prefer the engine's complete physical receipt to config ordinals. The
// legacy single-vendor report has only numeric IDs: accept a unique index
// there, never a host sort position or one of two equal mixed-backend IDs.
function routedGpuIds(instance:NativeInstance,native:NativeState,hardware:Hardware|null):string[] {
 const devices=hardware?.gpus??[],control=native.hardware?.gpus;
 const received=instance.metrics?.hardware?.gpus;
 const reports=Array.isArray(received)&&received.length?received:null;
 const rows=reports??(Array.isArray(instance.gpus)?instance.gpus.map(index=>({index})):[]);
 const result=new Set<string>();
 for(const row of rows){
  const index=row?.index;
  if(!Number.isInteger(index)||index<0)return [];
  const hasHint=!!(row.bus||row.pci_bus_id||row.uuid||row.name||row.vendor||row.backend);
  let g=(hasHint||control?.length)?nativeGpuIndex(index,control,devices,row):undefined;
  if(!g&&!hasHint&&!control?.length&&devices.length&&devices.every(d=>d.vendor===devices[0].vendor)){
   const matches=devices.filter(d=>d.index===index);
   if(matches.length===1)g=matches[0];
  }
  if(!g)return []; // unverified assignment: show all, not incomplete totals
  result.add(gpuId(g));
 }
 return [...result];
}
export function nativeRouting(native:NativeState|null,hardware:Hardware|null):RuntimeModels|null{
 if(!native?.instances?.length)return null;
 return {revision:Date.now(),mode:'real',capabilities:{multipleModels:true,deviceAssignment:true},defaultId:native.defaultId,instances:native.instances.filter(i=>i.status==='ready').map(i=>{const maxCtx=finNum(i.metrics?.engine?.max_context??i.context);return {id:i.id,apiModelId:i.apiModelId,variantId:i.model,family:i.label,name:i.model,quant:i.model,loadedAt:i.loadedAt,status:'ready',phase:i.phase as RuntimeModels['instances'][number]['phase'],active:finNum(i.metrics?.live?.running),queued:finNum(i.metrics?.live?.queued),prompt:{done:0,total:0,pct:0},outputTps:finNum(i.metrics?.live?.tok_s),promptTps:finNum(i.metrics?.live?.prefill_tok_s_mean),context:{usedTokens:0,maxTokens:maxCtx,pct:0},gpuIds:routedGpuIds(i,native,hardware),memory:{context:maxCtx,ramGb:0,gpuGb:0,spillGb:0,reserveGb:0,totalGb:0,devices:[]}}; }),memory:{ramGb:0,budgetGb:0,reserveGb:0,totalGb:0,fits:true,devices:[]}};
}
/** X19 (upstream files.ts downloadAction): share one in-flight POST for identical path+body clicks.
 *  A double-click on Start/Select/Cancel must not send two overlapping engine operations — Control
 *  rejects the second with "Finish or cancel the current engine operation first". */
const activeActions=new Map<string,Promise<unknown>>();
export async function nativeAction<T=unknown>(path:string,body:unknown={}):Promise<T>{
  const key=`${path} ${JSON.stringify(body)}`;
  const pending=activeActions.get(key) as Promise<T>|undefined;
  if(pending)return pending;
  const generationBefore=nativeState()?.generation??null;
  const run=(async()=>{
    const result=await api.post<T>(`/api/native/${path}`,body);
    // A started operation is a job: show it at once instead of waiting for the next read (the owner saw download progress only after switching tabs).
    // X19: only insert it while the host generation is unchanged — a newer SSE/poll snapshot that
    // arrived during the POST is authoritative, and inserting a pre-restart job would resurrect it.
    const job=result as unknown as NativeJob|undefined;
    const current=nativeState();
    const sameGeneration=(current?.generation??null)===generationBefore;
    if(sameGeneration&&current&&job&&typeof job.id==='string'&&path==='operations'&&!(current.jobs??[]).some(j=>j.id===job.id)){
      store.put({ ...current, jobs: [...(current.jobs ?? []), job] });
    }
    await refreshNative(true);
    return result;
  })();
  activeActions.set(key,run);
  try{return await run;}finally{if(activeActions.get(key)===run)activeActions.delete(key);}
}

export {nativeVersionLabel} from './native-catalog';
