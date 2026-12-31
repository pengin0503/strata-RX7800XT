/** Physical topology and GPU sensors; unavailable values stay null. */
import { readFile, readdir, realpath } from 'node:fs/promises';
import { probe, round } from './util.mjs';
import { windowsGpuReading } from './windows-gpu.mjs';

const number = value => value != null && String(value).trim() !== '' && Number.isFinite(Number(value)) ? Number(value) : null;
/** A percentage reading; "[N/A]" and out-of-range values are no reading. */
const percentOf = v => { const n = number(v); return n !== null && n >= 0 && n <= 100 ? n : null; };
const integerRange = (v,min,max) => { const n=number(v); return Number.isInteger(n)&&n>=min&&n<=max?n:null; };
import {normalizePciBus} from '../src/lib/gpu-identity.mjs';
export {normalizePciBus};
const positive = v => { const n = number(v); return n !== null && n >= 0 ? n : null; };
const safeVramGb = gpu => (typeof gpu?.vramGb === 'number' && Number.isFinite(gpu.vramGb) && gpu.vramGb > 0 ? gpu.vramGb : 0);

/** Unified GPUs share one system memory pool; dedicated GPUs each have their own. */
export function gpuMemoryTotals(devices, readings) {
  const safeDevices = Array.isArray(devices) ? devices : [];
  const safeReadings = Array.isArray(readings) ? readings : [];
  const byId = new Map(safeReadings.map(r => [r?.id, r?.memoryUsedGb]));
  const id = gpu => gpu.id ?? `${gpu.vendor}:${gpu.index}`;
  const values = safeDevices.map(gpu => byId.get(id(gpu)));
  const total = safeDevices.filter(g => !g.unified).reduce((n, g) => n + safeVramGb(g), 0)
    + Math.max(0, ...safeDevices.filter(g => g.unified).map(safeVramGb));
  if (!values.length || values.some(v => typeof v !== 'number' || !Number.isFinite(v))) return { used: null, total };
  const used = values.filter((_, i) => !safeDevices[i].unified).reduce((n, v) => n + v, 0)
    + Math.max(0, ...values.filter((_, i) => safeDevices[i].unified));
  return { used, total };
}

export function parseCpuTopology(raw, model, arch, ghz = 0, names = new Map()) {
  if (typeof raw !== 'string') return [];
  const safeGhz = Number.isFinite(ghz) ? ghz : 0;
  const sockets = new Map();
  for (const line of raw.split('\n')) {
    if (!line.trim() || line.startsWith('#')) continue;
    const [cpu, core, socket] = line.split(',').map(v => v.trim());
    if (!/^\d+$/.test(cpu) || !/^\d+$/.test(core) || !/^\d+$/.test(socket)) continue;
    const entry = sockets.get(socket) ?? { cores: new Set(), threads: new Set() };
    entry.cores.add(core);
    entry.threads.add(cpu);
    sockets.set(socket, entry);
  }
  return [...sockets].map(([socket, s]) => ({
    id: `socket-${socket}`,
    socket,
    model: names.get(socket) ?? model,
    cores: s.cores.size,
    threads: s.threads.size,
    logicalIds: [...s.threads].map(Number),
    arch,
    ghz: safeGhz,
  }));
}

export function parseWindowsProcessors(raw, arch) {
  if (typeof raw !== 'string' || !raw.trim()) return [];
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return [];
    const rows = Array.isArray(parsed) ? parsed : [parsed];
    return rows
      .filter(r => r?.DeviceID && Number(r.NumberOfCores) > 0 && Number(r.NumberOfLogicalProcessors) > 0)
      .map(r => ({
        id: String(r.DeviceID),
        socket: String(r.SocketDesignation ?? r.DeviceID),
        model: String(r.Name ?? 'Unknown processor').trim(),
        cores: Number(r.NumberOfCores),
        threads: Number(r.NumberOfLogicalProcessors),
        arch,
        ghz: round((number(r.MaxClockSpeed) ?? 0) / 1000, 2),
      }));
  } catch {
    return [];
  }
}

export function parseNvidiaDevices(raw) {
  if (typeof raw !== 'string' || !raw.trim()) return [];
  const seen=new Set();
  return raw.split('\n').flatMap(line => {
    const [index, uuid, bus, name, memory, driver, computeCap, free] = line.split(',').map(s => s.trim());
    const idx = number(index);
    if (!uuid?.startsWith('GPU-') || !name || idx === null || !Number.isInteger(idx) || idx < 0 || seen.has(uuid)) return [];
    seen.add(uuid);
    const cap=/^(\d+)\.(\d+)$/.exec(computeCap??''),total=positive(memory),available=positive(free);
    return [{
      id: uuid,
      index: idx,
      sensorIndex: idx,
      busId: normalizePciBus(bus) ?? undefined,
      vendor: 'nvidia',
      name,
      vramGb: round((total ?? 0) / 1024, 1),
      ...(total>0?{vramTotalGb:total/1024}:{}),
      ...(total>0&&available!==null&&available<=total?{freeVramGb:available/1024}:{}),
      ...(cap?{arch:'sm_'+cap[1]+cap[2],archEvidence:'driver'}:{}),
      unified: false,
      backend: 'cuda',
      driver,
    }];
  });
}

export function parseNvidiaReadings(raw) {
  if (typeof raw !== 'string' || !raw.trim()) return [];
  return raw.split('\n').flatMap(line => {
    const [id, temp, load, memory, power, limit, gen, maxGen, width, fan, clock, maxWidth, sensorIndex, free, total] = line.split(',').map(s => s.trim());
    if (!id?.startsWith('GPU-')) return [];
    const t = number(temp), m = positive(memory);
    return [{
      id,
      temperatureC: t !== null && t >= 0 && t <= 150 ? t : null,
      utilizationPct: percentOf(load),
      memoryUsedGb: m !== null ? round(m / 1024, 2) : null,
      powerW: positive(power),
      powerLimitW: positive(limit),
      pcieGen: integerRange(gen,1,7),
      pcieGenMax: integerRange(maxGen,1,7),
      pcieWidth: integerRange(width,1,32),
      pcieWidthMax: integerRange(maxWidth,1,32),
      sensorIndex: integerRange(sensorIndex,0,65535),
      memoryTotalGb: positive(total)>0 ? positive(total)/1024 : null,
      memoryFreeGb: positive(free)!==null && positive(total)>0 && positive(free)<=positive(total) ? positive(free)/1024 : null,
      pcieRxMbs: null,
      fanPct: percentOf(fan),
      clockMhz: positive(clock),
    }];
  });
}

/** A GP100 reports just under 200 GiB/s now and then, even idle (see serve/telemetry.py). No PCIe link carries that: 6.0 x16 is under 120 GiB/s. */
const PCIE_MBS_MAX = 150 * 1024;
export function parsePcieDirections(raw) {
 const values=new Map(), duplicate=new Set();
 if(typeof raw!=='string')return values;
 for(const line of raw.split('\n')){
   if(line.trim().startsWith('#'))continue;
   const fields=line.trim().split(/\s+/), index=integerRange(fields[0],0,65535);
   if(fields.length!==3||index===null||duplicate.has(index))continue;
   if(values.has(index)){values.delete(index);duplicate.add(index);continue;}
   const rate=v=>{const n=number(v);return n!==null&&n>=0&&n<=PCIE_MBS_MAX?n:null;};
   values.set(index,{rx:rate(fields[1]),tx:rate(fields[2])});
 }
 return values;
}
export function parsePcieThroughput(raw) {
 return new Map([...parsePcieDirections(raw)].filter(([,row])=>row.rx!==null).map(([index,row])=>[index,row.rx]));
}

/** PCIe 1-5 GT/s encoding-only directional rate, excluding TLP overhead.
 * For FLIT generations do not pretend legacy encoding arithmetic is valid. */
export function pcieEncodingCeiling(gen, width) {
 const rate={1:2.5,2:5,3:8,4:16,5:32}[gen];
 if(!rate||integerRange(width,1,32)===null)return null;
 return rate*width/8*(gen<=2?0.8:128/130);
}

export async function readPciePath(sensorPath,{resolve=realpath,attr=read}={}) {
 if(!sensorPath)return null;
 let path;
 try{path=await resolve(sensorPath);}catch{return null;}
 const parts=path.split('/');
 if(!normalizePciBus(parts.at(-1)))return null;
 const at=parts.map((part,i)=>normalizePciBus(part)?i:-1).filter(i=>i>=0).reverse();
 const hops=await Promise.all(at.map(async i=>{
  const folder=parts.slice(0,i+1).join('/');
  const names=['current_link_speed','current_link_width','max_link_speed','max_link_width'];
  const [speed,width,maxSpeed,maxWidth]=await Promise.all(names.map(k=>attr(folder+'/'+k)));
  const speedGen=v=>{const m=/^(2\.5|5(?:\.0)?|8(?:\.0)?|16(?:\.0)?|32(?:\.0)?|64(?:\.0)?|128(?:\.0)?) GT\/s(?: PCIe)?$/.exec(v);return m?PCIE_SPEED_TO_GEN[Number(m[1])]??null:null;};
  const gen=speedGen(speed), lanes=integerRange(width,1,32), maximum=speedGen(maxSpeed), maxLanes=integerRange(maxWidth,1,32);
  return {busId:normalizePciBus(parts[i]),gen,width:lanes,maxGen:maximum,maxWidth:maxLanes,
          ceilingGBs:pcieEncodingCeiling(gen,lanes),maxCeilingGBs:pcieEncodingCeiling(maximum,maxLanes)};
 }));
 const min=key=>hops.every(h=>h[key]!==null)?Math.min(...hops.map(h=>h[key])):null;
 return {hops,ceilingGBs:min('ceilingGBs'),maxCeilingGBs:min('maxCeilingGBs')};
}

async function read(path) { try { return (await readFile(path, 'utf8')).trim(); } catch { return ''; } }
async function list(path) { try { return await readdir(path); } catch { return []; } }

/** A server's remote-console chip (ASPEED), a virtual display or a framebuffer is not a graphics card: no maker we know and no memory of its own. */
export function isComputeAdapter(vendor, vramBytes) { return vendor !== 'unknown' || vramBytes > 0; }

/**
 * The temperature of an amdgpu card from its hwmon inputs [{label, milli}]: the edge sensor (what nvtop and rocm-smi show), else the
 * junction, else the first one that has a plausible value. Cards such as the Instinct line have no edge sensor. 0 is no reading.
 */
export function pickGpuTemperature(inputs) {
  if (!Array.isArray(inputs)) return null;
  const ok = inputs.filter(i => typeof i?.milli === 'number' && Number.isFinite(i.milli) && i.milli > 0 && i.milli <= 150000);
  const first = re => ok.find(i => re.test(i.label ?? ''));
  const chosen = first(/edge|^gpu/i) ?? ok.find(i => !i.label) ?? first(/junction|hotspot/i) ?? ok.find(i => !/mem/i.test(i.label ?? ''));
  return chosen ? chosen.milli / 1000 : null;
}

/** Exact PCI identity from KFD topology. A CPU node has no gfx target;
 * duplicate location records are ambiguous and never certify a device. */
export function parseKfdNode(raw) {
 const p=new Map();
 for(const line of String(raw??'').split('\n')){
  const m=/^(\w+)\s+(\d+)\s*$/.exec(line);
  if(m&&!p.has(m[1]))p.set(m[1],Number(m[2]));
 }
 const version=integerRange(p.get('gfx_target_version'),1,999999),domain=integerRange(p.get('domain'),0,65535),location=integerRange(p.get('location_id'),0,65535);
 if(version===null||domain===null||location===null)return null;
 const hex=(n,width)=>n.toString(16).padStart(width,'0');
 const busId=hex(domain,4)+':'+hex(location>>8,2)+':'+hex((location>>3)&31,2)+'.'+(location&7);
 const arch='gfx'+Math.floor(version/10000)+Math.floor(version/100%100).toString(16)+(version%100).toString(16);
 return {busId,arch};
}
export async function readKfdTopology({root='/sys/class/kfd/kfd/topology/nodes',listNodes=list,readAttr=read}={}) {
 const ids=(await listNodes(root)).filter(n=>/^\d+$/.test(n));
 const rows=await Promise.all(ids.map(async n=>parseKfdNode(await readAttr(root+'/'+n+'/properties'))));
 const found=new Map(),ambiguous=new Set();
 for(const row of rows){
  if(!row||ambiguous.has(row.busId))continue;
  if(found.has(row.busId)){found.delete(row.busId);ambiguous.add(row.busId);continue;}
  found.set(row.busId,row);
 }
 return found;
}
const integratedAmdIds=new Set(['0x1586','0x150e','0x15bf','0x15c8','0x164f','0x1900','0x1901','0x1114','0x1902','0x164e','0x1681','0x1638','0x1636','0x15d8','0x15e7']);
const integratedAmdArchs=new Set(['gfx1035','gfx1036','gfx1037','gfx1103','gfx1150','gfx1151','gfx1152','gfx90c']);
export function amdUnifiedByIdentity(gpu){return gpu.vendor==='amd'&&(integratedAmdIds.has(gpu.deviceId)||integratedAmdArchs.has(gpu.arch));}
export async function detectDrmGpus({root='/sys/class/drm',listCards=list,resolve=realpath,readAttr=read,runProbe=probe}={}) {
 const cards=(await listCards(root)).filter(n=>/^card\d+$/.test(n));
 if(!cards.length)return [];
 const names=new Map();
 // A single lspci call covers every GPU. Use domain-qualified IDs to avoid
 // accidentally merging cards on different PCI roots.
 const pci=await runProbe('lspci',['-D'],2000);
 for(const line of String(pci??'').split('\n')){
  const match=/^(\S+)\s+[^:]+:\s*(.+)$/.exec(line),bus=normalizePciBus(match?.[1]);
  if(bus)names.set(bus,match[2]);
 }
 const result=await Promise.all(cards.map(async card=>{
    const device=root+'/'+card+'/device';
    let resolved;
    try { resolved=await resolve(device); } catch{return null;}
    const busId=normalizePciBus(resolved.split('/').at(-1)??'');
    const [vendorId,devId,total,used]=await Promise.all(['vendor','device','mem_info_vram_total','mem_info_vram_used'].map(k=>readAttr(device+'/'+k)));
    const vendor={'0x1002':'amd','0x8086':'intel','0x10de':'nvidia'}[String(vendorId).toLowerCase()]??'unknown';
    let bytes=positive(total);
    if(bytes===null&&vendor==='intel'){
      const [tile,lmem]=await Promise.all([readAttr(device+'/tile0/physical_vram_size_bytes'),readAttr(device+'/lmem_total_bytes')]);
      bytes=positive(tile)??positive(lmem);
    }
    if(!isComputeAdapter(vendor,bytes))return null;
    const usedBytes=positive(used),deviceId=String(devId??'').toLowerCase();
    const name=(busId&&names.get(busId))||vendor.toUpperCase()+' GPU';
    const unified=vendor==='intel'&&!(bytes>0) || amdUnifiedByIdentity({vendor,deviceId});
    return {id:'drm:'+(busId??card),busId:busId??undefined,vendor,name,deviceId,
      vramGb:bytes===null?0:round(bytes/1024**3,1),
      ...(bytes>0?{vramTotalGb:bytes/1024**3}:{}),
      ...(bytes>0&&usedBytes!==null&&usedBytes<=bytes?{freeVramGb:(bytes-usedBytes)/1024**3}:{}),
      unified,backend:'vulkan',sensorPath:device};
 }));
 const seen=new Set();
 return result.filter(row=>row&&!seen.has(row.id)&&seen.add(row.id)).map((row,index)=>({...row,index}));
}

const PCIE_SPEED_TO_GEN = { 2.5: 1, 5: 2, 8: 3, 16: 4, 32: 5, 64: 6 };

/** `transfer: false` skips the PCIe throughput sample (a second nvidia-smi); it only means something while a model runs. */
export async function readGpuTelemetry(gpus, { transfer: wantTransfer = true, windowsPoll = true, run = probe } = {}) {
  const safeGpus = Array.isArray(gpus) ? gpus : [];
  const now = new Date().toISOString();
  const safeRun = async (cmd, args, timeout) => {
    try {
      const out = await run(cmd, args, timeout);
      return typeof out === 'string' ? out : '';
    } catch {
      return '';
    }
  };
  const hasNvidia = safeGpus.some(g => g?.vendor === 'nvidia');
  const nvidiaPromise=(async()=>{
    if(!hasNvidia)return new Map();
    let raw=await safeRun('nvidia-smi',['--query-gpu=uuid,temperature.gpu,utilization.gpu,memory.used,power.draw,power.limit,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,fan.speed,clocks.current.graphics,pcie.link.width.max,index,memory.free,memory.total','--format=csv,noheader,nounits'],2000);
    if(!raw)raw=await safeRun('nvidia-smi',['--query-gpu=uuid,temperature.gpu,utilization.gpu,memory.used,power.draw,power.limit,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,fan.speed,clocks.current.graphics','--format=csv,noheader,nounits'],2000);
    if(!raw)raw=await safeRun('nvidia-smi',['--query-gpu=uuid,temperature.gpu,utilization.gpu,memory.used','--format=csv,noheader,nounits'],2000);
    const rows=new Map(),duplicates=new Set();
    for(const row of parseNvidiaReadings(raw)){
      if(duplicates.has(row.id))continue;
      if(rows.has(row.id)){rows.delete(row.id);duplicates.add(row.id);continue;}
      rows.set(row.id,row);
    }
    return rows;
  })();
  const transferPromise=hasNvidia&&wantTransfer
    ?safeRun('nvidia-smi',['dmon','-s','t','-c','1'],1500).then(parsePcieDirections)
    :Promise.resolve(new Map());

  return Promise.all(safeGpus.map(async gpu => {
    const nvidia=gpu.vendor==='nvidia'?await nvidiaPromise:new Map();
    let reading = nvidia.get(gpu.id) ?? {
      id: gpu.id ?? `${gpu.vendor}:${gpu.index}`,
      temperatureC: null, utilizationPct: null, memoryUsedGb: null,
      powerW: null, powerLimitW: null, pcieGen: null, pcieGenMax: null, pcieWidth: null, pcieRxMbs: null,
    };
    if (gpu.vendor === 'nvidia') {
      const transfer=await transferPromise;
      // Host sort index is never an NVML ordinal. If neither driver probe
      // supplies it, the transfer reading is unavailable.
      const ordinal=reading.sensorIndex??gpu.sensorIndex;
      const row=nvidia.has(gpu.id)&&Number.isInteger(ordinal)?transfer.get(ordinal):null;
      reading = { ...reading, pcieRxMbs: row?.rx ?? null, pcieTxMbs: row?.tx ?? null };
    }
    if (gpu.luid && !nvidia.has(gpu.id) && windowsPoll) {
      try {
        const counters = windowsGpuReading(gpu.luid);
        if (counters) {
          reading = {
            ...reading,
            utilizationPct: counters.utilizationPct,
            memoryUsedGb: Number.isFinite(counters.memoryUsedGb) ? round(counters.memoryUsedGb, 2) : null,
            temperatureC: counters.temperatureC ?? null,
          };
        }
      } catch { /* ignore Windows counter failure */ }
    }
    if (gpu.sensorPath && !nvidia.has(gpu.id)) {
      let temperature = null, power = null, powerLimit = null, fanPwm = null, clockHz = null;
      for (const hwmon of await list(`${gpu.sensorPath}/hwmon`)) {
        const folder = `${gpu.sensorPath}/hwmon/${hwmon}`;
        const inputs=(await list(folder)).filter(n=>/^temp\d+_input$/.test(n));
        const [pAverage,pInput,pLimit,pFan,pClock,sensors]=await Promise.all([
          power===null?read(folder+'/power1_average'):null,
          power===null?read(folder+'/power1_input'):null,
          powerLimit===null?read(folder+'/power1_cap'):null,
          fanPwm===null?read(folder+'/pwm1'):null,
          clockHz===null?read(folder+'/freq1_input'):null,
          Promise.all(inputs.map(async input=>{
            const [label,milli]=await Promise.all([read(folder+'/'+input.replace('_input','_label')),read(folder+'/'+input)]);
            return {label,milli:number(milli)};
          })),
        ]);
        power??=number(pAverage)??number(pInput);powerLimit??=number(pLimit);
        fanPwm??=number(pFan);clockHz??=number(pClock);
        temperature??=pickGpuTemperature(sensors);
        if(temperature!==null&&power!==null&&powerLimit!==null&&fanPwm!==null&&clockHz!==null)break;
      }
      const [utilRaw,bytesRaw]=await Promise.all([read(gpu.sensorPath+'/gpu_busy_percent'),read(gpu.sensorPath+'/mem_info_vram_used')]);
      const utilization=number(utilRaw),bytes=number(bytesRaw);
      const gen = path => read(path).then(v => PCIE_SPEED_TO_GEN[Number.parseFloat(v)] ?? null);
      const [pcieGen, pcieGenMax, width,maxWidth,totalBytes] = await Promise.all([
        gen(`${gpu.sensorPath}/current_link_speed`),
        gen(`${gpu.sensorPath}/max_link_speed`),
        read(`${gpu.sensorPath}/current_link_width`),
        read(`${gpu.sensorPath}/max_link_width`),
        read(`${gpu.sensorPath}/mem_info_vram_total`),
      ]);
      reading = {
        ...reading,
        fanPct: fanPwm !== null && fanPwm >= 0 && fanPwm <= 255 ? Math.round(fanPwm / 255 * 100) : null,
        clockMhz: clockHz !== null && clockHz > 0 ? Math.round(clockHz / 1e6) : null,
        temperatureC: temperature,
        utilizationPct: utilization !== null && utilization >= 0 && utilization <= 100 ? utilization : null,
        memoryUsedGb: bytes !== null && bytes >= 0 ? round(bytes / 1024 ** 3, 2) : null,
        powerW: power !== null && power >= 0 ? power / 1e6 : null,
        powerLimitW: powerLimit !== null && powerLimit >= 0 ? powerLimit / 1e6 : null,
        pcieGen,
        pcieGenMax,
        pcieWidth: integerRange(width,1,32),
        pcieWidthMax: integerRange(maxWidth,1,32),
        memoryTotalGb: positive(totalBytes)===null?null:Number(totalBytes)/1024**3,
        memoryFreeGb: bytes!==null && bytes>=0 && positive(totalBytes)!==null && bytes<=Number(totalBytes)?(Number(totalBytes)-bytes)/1024**3:null,
      };
    }
    const busId=normalizePciBus(gpu.busId);
    const path=process.platform==='linux'&&wantTransfer&&busId
      ? await readPciePath(gpu.sensorPath ?? `/sys/bus/pci/devices/${busId}`) : null;
    // Kernel path includes the bridge which caps an external x4 link even if card advertises x16.
    return {
      ...reading,
      busId,
      ...(path?{pciePath:path}:{}),
      sampledAt: now,
      source: Object.entries(reading).some(([key, value]) => !['id','sensorIndex'].includes(key) && typeof value === 'number') ? 'sensor' : 'none',
    };
  }));
}
