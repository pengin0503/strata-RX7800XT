import { glimmerProfileMismatch, experimentalGlimmerWires } from './gguf-native-profile.mjs';
import { projectionFlagsEnabled } from './native-projection-capabilities.mjs';
import { isSwiftTrunk } from './swift-desktop.mjs';
import { readdirSync, realpathSync, statSync } from 'node:fs';
import { basename, dirname, extname, join } from 'node:path';
import { inspectGgufSet } from './local-models.mjs';

const splitName = input => basename(input).match(/^(.*)-\d{5}-of-(\d{5})(\.gguf)$/i);
function describe(input, path = realpathSync(input), receipt = {}) {
  const inputExt = extname(input).toLowerCase();
  const ext = inputExt === '.gguf' ? '.gguf' : extname(path).toLowerCase();
  if (ext !== '.gguf') {
    if (!['.mix', '.mix1', '.strata'].includes(ext)) return null;
    const stat = statSync(path);
    if (!stat.isFile() || !stat.size) return null;
    receipt.key=JSON.stringify([path]);
    return { path, name: basename(path), sizeBytes: stat.size, engine: 'native', quant: ext.slice(1).toUpperCase(), shards: 1 };
  }
  const model = inspectGgufSet(/-\d{5}-of-\d{5}\.gguf$/i.test(input) ? input : extname(path).toLowerCase() === '.gguf' ? path : input); // preserve split symlink names
  const { file, arch, bytes, count, quant, files, tensorTypes } = model;
  // Dedupe complete ordered backing sets, not the first shard. Distinct
  // quantized variants can share one metadata/weight shard via symlinks.
  receipt.key=JSON.stringify(files.map(shard=>shard.path));
  const { engine, engineWarning, experimentalWires }=classifyGguf(model);
  return {
    path: file, name: basename(file), architecture: arch, sizeBytes: bytes, shards: count, quant,
    engine, route: { evidence: 'candidate', tensorTypes, ...(experimentalWires.length?{experimentalWires}: {}) }, ...(engineWarning ? { engineWarning } : {}),
  };
}

// One metadata-driven classification for both the picker and API auto launch.
export function classifyGguf(model, {env=process.env}={}) {
  const {arch,count}=model;
  const archNorm = String(arch ?? '').toLowerCase();
  const isGlimmerArch = archNorm === 'muse-glimmer' || archNorm === 'muse_glimmer' || archNorm === 'museglimmer';
  const isSwift = isSwiftTrunk(model);
  const mismatch = isGlimmerArch && count === 1 ? glimmerProfileMismatch(model) : null;
  const experimentalWires = isGlimmerArch&&count===1&&mismatch?experimentalGlimmerWires(model):[];
  const experimentalEnabled=projectionFlagsEnabled(experimentalWires,env);
  const engine = isSwift ? 'swift' : isGlimmerArch && count === 1 && (!mismatch||experimentalEnabled) ? 'glimmer' : 'llama';
  const engineWarning = experimentalEnabled ? 'Experimental native projection candidate; the installed KFD binary and kernel artifacts must be validated before launch.'
    : isGlimmerArch && count > 1
    ? 'Split Muse Glimmer GGUF requires single-file pack for the native Glimmer engine.'
    : mismatch || (/plamo[-_]?3/.test(archNorm)
      ? 'PLaMo-3 uses the dedicated PLaMo-3 engine / pack.'
      : (archNorm === 'qwen4exp' && !isSwift)
        ? 'This Qwen4 GGUF does not match the pinned Swift trunk profile.'
        : undefined);
  return {engine,engineWarning,experimentalWires};
}

export function desktopModels(items) {
  const models = new Map();
  const inspected = new Set();
  const rank = e => ({ glimmer: 0, swift: 1, native: 2, llama: 3 }[e] ?? 4);
  for (const item of items) {
    if (item.kind !== 'model') continue;
    // A split's lexical sibling group is the inspection unit, even when
    // listing pagination shows a single shard or sets share a canonical file.
    const split=splitName(item.path);
    const group=split?join(dirname(item.path),`${split[1]}-00001-of-${split[2]}${split[3]}`):null;
    if(group&&inspected.has(group))continue;
    let realPath;
    try { realPath=realpathSync(item.path); } catch { if(group)inspected.add(group);continue; }
    const candidate=group??realPath;
    if(inspected.has(candidate))continue;
    inspected.add(candidate);
    try {
      const receipt={};
      const model=describe(item.path,realPath,receipt);
      if(model&&!models.has(receipt.key))models.set(receipt.key,model);
    } catch {
      // Refused candidates are memoized by group, never by a shared shard.
    }
  }
  return [...models.values()].sort((a, b) => rank(a.engine) - rank(b.engine) || a.name.localeCompare(b.name));
}

export async function previewDesktopModel(path, nativePreview) {
  let stat=statSync(path);
  if (stat.isDirectory()) {
    const items = readdirSync(path, { withFileTypes: true })
      .filter(d => (d.isFile() || d.isSymbolicLink()) && !/(?:^|[-_. ])(?:ple|mtp|dflash2?|mmproj|lora|drafter)(?:[-_. ]|$)/i.test(d.name))
      .map(d => ({ kind: 'model', path: join(path, d.name) }));
    const choices = desktopModels(items);
    if (choices.length > 1) return { path, choices };
    if (choices.length === 1) {
      const localModel = choices[0];
      if (localModel.architecture) return { path: localModel.path, localModel };
      path = localModel.path;
      stat=statSync(path);
    }
  }
  if (/\.gguf$/i.test(path) && stat.size) {
    const localModel = describe(path);
    return { path: localModel.path, localModel };
  }
  return { path, preview: await nativePreview(path) };
}
