/** Prepared vision files stay in the source config; activation belongs to a loaded instance. */
import { isHy4, isHy4Family, hy4VisionShard } from './hy4.mjs';
import { isInkling, isInklingFamily, inklingVisionShard } from './inkling.mjs';

export function runtimeVision(config, requested) {
  const cfg = config && typeof config === 'object' ? config : {};
  const mode = requested ?? (cfg.ui_vision_enabled === false ? 'no' : cfg.ui_vision_device);
  if (mode !== undefined && !['yes', 'no', 'cpu', 'gpu'].includes(mode)) throw new Error('Choose whether to enable picture reading.');
  if (isHy4(cfg)) {
    if (mode && mode !== 'no' && !hy4VisionShard(cfg)) throw new Error('Prepare this model’s vision files before enabling picture reading.');
    return undefined;
  }
  if (isInkling(cfg)) {
    if (mode && mode !== 'no' && !inklingVisionShard(cfg)) throw new Error('Prepare this model’s vision files before enabling picture reading.');
    return undefined;
  }
  if (mode === 'no') return undefined;
  const vision = cfg.vision && typeof cfg.vision === 'object' ? cfg.vision : null;
  if (mode === undefined) return vision ? { ...vision } : undefined;
  if (!vision) throw new Error('Prepare this model’s vision files before enabling picture reading.');
  if (mode === 'cpu' && typeof vision.cpu_exe === 'string' && vision.cpu_exe.trim()) {
    const { cpu_exe, ...rest } = vision;
    return { ...rest, exe: cpu_exe, gpu: false }; // AMD: the CPU reader program, not the HIP one with the GPU hidden
  }
  return { ...vision, ...(mode === 'cpu' ? { gpu: false } : mode === 'gpu' ? { gpu: true } : {}) };
}

/**
 * The catalog with each picture-capable size marked as ready (`images`) or not (`imagesCapable` stays true either way). The Qwen engines
 * read pictures with a separate program (strata-vision) that has to sit in the engine folder; Hy4-Flash and Inkling-2-Mini read pictures inside their runners.
 */
export function markPictures(catalog, visionReader) {
  if (!catalog || !Array.isArray(catalog.families)) return catalog;
  return {
    ...catalog,
    families: catalog.families.map(f => {
      if (!f || typeof f !== 'object') return f;
      const builtin = isHy4Family(f.family) || isInklingFamily(f.family);
      const ready = s => !!s?.images && (builtin || visionReader === true);
      const rawSizes = Array.isArray(f.sizes) ? f.sizes : [];
      const sizes = rawSizes.map(s => (s && typeof s === 'object' ? { ...s, imagesCapable: !!s.images, images: ready(s) } : s));
      return { ...f, imagesCapable: !!f.images, images: sizes.length ? sizes.some(s => !!s?.images) : !!f.images && (builtin || visionReader === true), sizes };
    }),
  };
}
