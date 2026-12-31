import { glimmerProfileMismatch } from './gguf-native-profile.mjs';
import { isSwiftTrunk } from './swift-desktop.mjs';
import { readdirSync, realpathSync, statSync } from 'node:fs';
import { basename, extname, join } from 'node:path';
import { inspectGgufSet } from './local-models.mjs';

function describe(input, inspected) {
  const inputExt = extname(input).toLowerCase();
  const path = realpathSync(input);
  const ext = inputExt === '.gguf' ? '.gguf' : extname(path).toLowerCase();
  if (ext !== '.gguf') {
    if (!['.mix', '.mix1', '.strata'].includes(ext)) return null;
    const stat = statSync(path);
    if (!stat.isFile() || !stat.size) return null;
    return { path, name: basename(path), sizeBytes: stat.size, engine: 'native', quant: ext.slice(1).toUpperCase(), shards: 1 };
  }
  const model = inspectGgufSet(/-\d{5}-of-\d{5}\.gguf$/i.test(input) ? input : extname(path).toLowerCase() === '.gguf' ? path : input); // preserve split symlink names
  const { file, arch, bytes, count, quant, files, tensorTypes } = model;
  if (inspected) for (const shard of files) inspected.add(shard.path);
  const archNorm = String(arch ?? '').toLowerCase();
  const isGlimmerArch = archNorm === 'muse-glimmer' || archNorm === 'muse_glimmer' || archNorm === 'museglimmer';
  const isSwift = isSwiftTrunk(model);
  const mismatch = isGlimmerArch && count === 1 ? glimmerProfileMismatch(model) : null;
  const engine = isSwift ? 'swift' : isGlimmerArch && count === 1 && !mismatch ? 'glimmer' : 'llama';
  const engineWarning = isGlimmerArch && count > 1
    ? 'Split Muse Glimmer GGUF requires single-file pack for the native Glimmer engine.'
    : mismatch || (/plamo[-_]?3/.test(archNorm)
      ? 'PLaMo-3 uses the dedicated PLaMo-3 engine / pack.'
      : (archNorm === 'qwen4exp' && !isSwift)
        ? 'This Qwen4 GGUF does not match the pinned Swift trunk profile.'
        : undefined);
  return {
    path: file, name: basename(file), architecture: arch, sizeBytes: bytes, shards: count, quant,
    engine, route: { evidence: 'candidate', tensorTypes }, ...(engineWarning ? { engineWarning } : {}),
  };
}

export function desktopModels(items) {
  const models = new Map();
  const inspected = new Set();
  const rank = e => ({ glimmer: 0, swift: 1, native: 2, llama: 3 }[e] ?? 4);
  for (const item of items) {
    if (item.kind !== 'model') continue;
    let realPath = item.path;
    try { realPath = realpathSync(item.path); } catch { /* handled in describe */ }
    if (inspected.has(realPath) || models.has(realPath)) continue;
    try {
      const model = describe(item.path, inspected);
      if (model) models.set(model.path, model);
      else inspected.add(realPath);
    } catch {
      // Memoize failed candidates so duplicate entries are not re-inspected.
      inspected.add(realPath);
    }
  }
  return [...models.values()].sort((a, b) => rank(a.engine) - rank(b.engine) || a.name.localeCompare(b.name));
}

export async function previewDesktopModel(path, nativePreview) {
  if (statSync(path).isDirectory()) {
    const items = readdirSync(path, { withFileTypes: true })
      .filter(d => (d.isFile() || d.isSymbolicLink()) && !/(?:^|[-_. ])(?:ple|mtp|dflash2?|mmproj|lora|drafter)(?:[-_. ]|$)/i.test(d.name))
      .map(d => ({ kind: 'model', path: join(path, d.name) }));
    const choices = desktopModels(items);
    if (choices.length > 1) return { path, choices };
    if (choices.length === 1) {
      const localModel = choices[0];
      if (localModel.architecture) return { path: localModel.path, localModel };
      path = localModel.path;
    }
  }
  if (/\.gguf$/i.test(path) && statSync(path).size) {
    const localModel = describe(path);
    return { path: localModel.path, localModel };
  }
  return { path, preview: await nativePreview(path) };
}
