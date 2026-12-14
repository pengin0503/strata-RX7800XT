/** User bindings are separate from commands, so the dispatcher and labels agree. */
import { useSyncExternalStore } from 'react';
export interface Binding { key: string; mod: boolean; shift: boolean; alt: boolean; }
const KEY='strata.shortcuts.v1';
const UNSAFE_KEYS=new Set(['__proto__','constructor','prototype']);
let overrides: Record<string,Binding|null> = {};
try { const raw=JSON.parse(localStorage.getItem(KEY)??'{}'); if(raw&&typeof raw==='object'&&!Array.isArray(raw)) for(const [id,b] of Object.entries(raw)) if(!UNSAFE_KEYS.has(id) && (b===null || (typeof b==='object' && !Array.isArray(b) && b && typeof (b as Binding).key==='string' && ['mod','shift','alt'].every(k=>typeof (b as Record<string,unknown>)[k]==='boolean')))) overrides[id]=b as Binding|null; } catch { /* Defaults remain available. */ }
const listeners=new Set<()=>void>();
export const bindingFor=(id:string,fallback:Binding|null):Binding|null => Object.hasOwn(overrides,id)?overrides[id]:fallback;
export function setBinding(id:string,value:Binding|null|undefined) { if(UNSAFE_KEYS.has(id)) return; overrides={...overrides}; if(value===undefined) delete overrides[id]; else overrides[id]=value; try{localStorage.setItem(KEY,JSON.stringify(overrides));}catch{/* Ignore storage quota/access errors. */} listeners.forEach(fn=>fn()); }
export function resetBindings(){overrides={};try{localStorage.removeItem(KEY);}catch{/* Ignore storage errors. */}listeners.forEach(fn=>fn());}
export const useBindings=()=>useSyncExternalStore(fn=>{listeners.add(fn);return()=>listeners.delete(fn);},()=>overrides);
export const bindingEqual=(a:Binding|null,b:Binding|null)=>!!a&&!!b&&a.key===b.key&&a.mod===b.mod&&a.shift===b.shift&&a.alt===b.alt;
export function eventBinding(e:Pick<KeyboardEvent,'key'|'metaKey'|'ctrlKey'|'shiftKey'|'altKey'> & Partial<Pick<KeyboardEvent,'code'>>):Binding {
  // Option changes digit characters on macOS; navigation still uses the physical digit.
  const rawKey=e.altKey && /^Digit[0-9]$/.test(e.code??'') ? e.code!.slice(5) : (e.key??'');
  return {key:rawKey.toLowerCase(),mod:e.metaKey||e.ctrlKey,shift:e.shiftKey,alt:e.altKey};
}
export function bindingKeys(b:Binding|null,mod:string) { return b?[...(b.mod?[mod]:[]),...(b.alt?['Alt']:[]),...(b.shift?['Shift']:[]),b.key===' '?'Space':b.key.length===1?b.key.toUpperCase():b.key]:['Unassigned']; }
export function composerSends(e:Pick<KeyboardEvent,'key'|'metaKey'|'ctrlKey'|'shiftKey'|'altKey'> & Partial<Pick<KeyboardEvent,'isComposing'|'keyCode'>>){if(e.isComposing||e.keyCode===229||e.key==='Process')return false;return bindingEqual(eventBinding(e),bindingFor('chat:send',{key:'enter',mod:false,shift:false,alt:false}));}
