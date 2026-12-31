import type { Hardware, ModelVariant, ModelLibrary, GpuInfo } from './types';
export type VersionFit = {zone:'fast'|'slower'|'too-big'|'unknown';needed:number;fastBudget:number;budget:number;over:number};
/** Fit uses detected pools without double-counting unified memory. No speed benchmark is implied. */
export function versionFit(v:ModelVariant, hardware:Hardware|null, context=32768):VersionFit {
 const needed=v.diskGb+(v.kvKbPerToken??0)*context/1024**2+(v.experts?2.5:1.2);
 if(!hardware||v.local?.kvEstimateKnown===false||!Number.isFinite(needed)||needed<0||!Number.isFinite(context)||context<=0||!Number.isFinite(hardware.memory.totalGb)||!Number.isFinite(hardware.accelerator.usableVramGb))return {zone:'unknown',needed:Number.isFinite(needed)?needed:0,fastBudget:0,budget:0,over:0};
 const ram=Math.max(0,hardware.memory.totalGb);
 const unified=hardware.accelerator.unified;
 const combinedVram=typeof hardware.accelerator.combinedVramGb==='number'&&Number.isFinite(hardware.accelerator.combinedVramGb)&&hardware.accelerator.combinedVramGb>0?hardware.accelerator.combinedVramGb:0;
 const gpu=Math.max(0,unified?hardware.accelerator.usableVramGb:Math.max(hardware.accelerator.usableVramGb,combinedVram));
 const freeRam=Number.isFinite(hardware.memory.freeGb)?Math.max(0,Math.min(ram,hardware.memory.freeGb)):ram;
 const free=combinedVram>0?hardware.accelerator.combinedFreeVramGb:hardware.accelerator.freeVramGb;
 const availableGpu=typeof free==='number'&&Number.isFinite(free)?Math.max(0,Math.min(gpu,free)):gpu;
 const cpu=hardware.accelerator.backend==='cpu';
 const fastBudget=cpu?0:unified?Math.min(freeRam,ram*.72):Math.min(availableGpu,gpu*.92);
 const budget=unified?Math.min(freeRam,ram*.9):(cpu?0:availableGpu)+Math.min(freeRam,ram*.6);
 const zone=(v.local?.contextDeclared!==false&&context>v.contextMax)||needed>budget?'too-big':needed<=fastBudget?'fast':'slower';
 return {zone,needed,fastBudget,budget,over:Math.max(0,needed-budget)};
}
export function modelFamilies(library:ModelLibrary){return [...new Set(library.variants.map(v=>v.family))];}
export function modelVersions(library:ModelLibrary, selectedFamily?:string){const family=selectedFamily??library.variants.find(v=>v.id===(library.loaded??library.current))?.family??library.variants[0]?.family;return library.variants.filter(v=>v.family===family).sort((a,b)=>a.diskGb-b.diskGb);}
/** Keep family choices within their exact catalog identity, preferring downloaded files. */
export function familyVersion(library:ModelLibrary,family:string,quant?:string,remembered?:string){
 const versions=modelVersions(library,family),installed=versions.filter(v=>['installed','loaded','loading','unloading'].includes(v.state)||!!v.installedAt);
 return versions.find(v=>v.id===remembered)??versions.find(v=>v.id===library.loaded)??installed.find(v=>v.quant===quant)??installed[0]??versions.find(v=>v.quant===quant)??versions.find(v=>v.quant==='Q4_K_M')??versions[0];
}
export function recommendedVersion(versions:ModelVariant[],hardware:Hardware|null,context=32768){return versions.reduce<ModelVariant|undefined>((best,v)=>versionFit(v,hardware,context).zone==='fast'&&(!best||v.diskGb>best.diskGb)?v:best,undefined);}
export const VERSION_FIT_LABEL={fast:'Fast fit',slower:'Slower · system memory','too-big':'Memory estimate high','unknown':'Fit unknown'};

/** Prefer dedicated devices, but keep shared-memory accelerators usable when
 * they are the only ones present. Explicit picks remain untouched. */
export function automaticGpuCandidates(devices:GpuInfo[]):GpuInfo[]{
 const supported=devices.filter(g=>g.backend!=='cpu'&&g.usable!==false);
 const dedicated=supported.filter(g=>!g.unified&&g.vramGb>0);
 return dedicated.length?dedicated:supported;
}
/** Immutable planning view of the picked devices, without retaining other
 * cards' capacity/backend or double-counting integrated shared memory. */
export function selectedHardware(hardware:Hardware,active:GpuInfo[]):Hardware{
 const discrete=active.filter(g=>!g.unified&&g.backend!=='cpu'),gpu=discrete.length?discrete:active.filter(g=>g.backend!=='cpu');
 const primary=gpu[0],total=(g:GpuInfo)=>Math.max(0,Number.isFinite(g.vramTotalGb)?g.vramTotalGb!:Number.isFinite(g.vramGb)?g.vramGb:0);
 const capacity=discrete.length?discrete.reduce((n,g)=>n+total(g),0):Math.max(0,...gpu.map(total));
 const allFree=discrete.length>0&&discrete.every(g=>typeof g.freeVramGb==='number'&&Number.isFinite(g.freeVramGb));
 return {...hardware,gpus:active,accelerator:{
   backend:primary?.backend??'cpu',label:primary?.name??'CPU',unified:!!primary?.unified,
   usableVramGb:capacity,...(discrete.length>1?{multiGpu:true,discreteGpuCount:discrete.length,combinedVramGb:capacity,heterogeneousMultiGpu:new Set(discrete.map(g=>g.vendor)).size>1}:{}),
   ...(allFree?{combinedFreeVramGb:discrete.reduce((n,g)=>n+g.freeVramGb!,0),freeVramGb:primary?.freeVramGb}:{}),
 }};
}
