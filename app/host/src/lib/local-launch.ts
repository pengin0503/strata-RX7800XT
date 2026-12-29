export const lastModelKey = 'strata.local.lastModel.v1';
export const launchKey = (path: string, engine: string) => 'strata.local.launch.v1:' + engine + ':' + path;

export const contextSizes = [262144, 131072, 65536, 32768, 8192, 4096];
export type Gpu2Mode = 'auto' | 'cuda' | 'off';

// Only restore controls, never executable paths or arbitrary engine arguments.
export function launchSettings(raw: string | null) {
  let value: Record<string, unknown> = {};
  try {
    const parsed = raw && JSON.parse(raw);
    if (parsed && typeof parsed === 'object') value = parsed;
  } catch { /* Ignore incomplete browser storage. */ }
  const context = (n: unknown) => typeof n === 'number' && contextSizes.includes(n) ? n : undefined;
  const gpu2: Gpu2Mode = value.gpu2 === 'cuda' || value.gpu2 === 'off' ? value.gpu2 : 'auto';
  return {
    gpu2,
    contexts: { single: context(value.single), dual: context(value.dual) },
    dflash2: value.dflash2 !== false,
    draft: typeof value.draft === 'string' ? value.draft : '',
    reasoningGuard: value.reasoningGuard !== false,
    compressedKv: value.compressedKv === true,
    preset: value.preset === 'code' || value.preset === 'off' ? value.preset : 'ja',
    llamaCtx: typeof value.llamaCtx === 'string' && /^[1-9]\d{0,6}$/.test(value.llamaCtx) ? value.llamaCtx : '4096',
  };
}

export function matchesLocalModel(name: string, quant: string, arch: string | undefined, query: string) {
  const simplify = (s: string) => s.toLowerCase().replace(/[_.\s-]+/g, '');
  const text = simplify([name, quant, arch].join(' '));
  return query.trim().split(/\s+/).every(term => text.includes(simplify(term)));
}
