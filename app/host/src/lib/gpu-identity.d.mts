import type {GpuInfo} from './types';
export function normalizePciBus(value:unknown):string|null;
export function gpuIdentity(device:GpuInfo):string;
export function shortGpuName(name:unknown):string;
export function resolveInventoryGpu(row:unknown,inventory:GpuInfo[]|undefined):GpuInfo|undefined;
