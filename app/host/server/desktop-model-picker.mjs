import { isSwiftTrunk } from './swift-desktop.mjs';
import { readdirSync, realpathSync, statSync } from 'node:fs';
import { basename, extname, join } from 'node:path';
import { inspectGgufSet } from './local-models.mjs';

function describe(input, inspected) {
  const path = realpathSync(input);
  const ext = extname(path).toLowerCase();
  if (ext !== '.gguf') {
    if (!['.mix', '.mix1', '.strata'].includes(ext)) return null;
    const stat = statSync(path);
    if (!stat.isFile() || !stat.size) return null;
    return { path, name: basename(path), sizeBytes: stat.size, engine: 'native', quant: ext.slice(1).toUpperCase(), shards: 1 };
  }
  const { file, arch, bytes, count, quant, files } = inspectGgufSet(path);
  if (inspected) for (const shard of files) inspected.add(shard.path);
  return {
    path: file, name: basename(file), architecture: arch, sizeBytes: bytes, shards: count, quant,
    engine: isSwiftTrunk({ file, arch, count, quant, bytes }) ? 'swift' : arch === 'muse-glimmer' && count === 1 ? 'glimmer' : 'llama',
  };
}

export function desktopModels(items) {
  const models = new Map();
  const inspected = new Set();
  for (const item of items) {
    if (item.kind !== 'model' || inspected.has(item.path) || models.has(item.path)) continue;
    try {
      const model = describe(item.path, inspected);
      if (model) models.set(model.path, model);
    } catch {
      // Stale entries and incomplete sets must not break discovery of other models.
    }
  }
  return [...models.values()].sort((a, b) =>
    Number(b.engine === 'glimmer') - Number(a.engine === 'glimmer') || a.name.localeCompare(b.name));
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
