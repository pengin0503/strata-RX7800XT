/**
 * Registers the app's web search with the Harness's web seam (`ctx.web`), in place of the Harness's own backends that all need a service key.
 *
 *   config.provider   'duckduckgo' (default, no key), 'exa' or 'perplexity' (the person's own key, read from the environment variable
 *                     named by config.keyEnv, which the host sets; the key is never in the profile file).
 *
 * The profile pins `web.searchProvider` to the id registered here, so a second usable backend cannot make the choice ambiguous.
 * Plain ESM, loaded by absolute path like strata-gate.mjs; its only imports are the app's own search modules next to the host.
 */
import { createDuckDuckGoSearch } from '../../web-search-ddg.mjs';
import { createExaSearch, createPerplexitySearch } from '../../web-search-keyed.mjs';

export const name = 'strata-web-search';
export const inject = ['web'];

const SAFE_KEY_ENV = /^STRATA_[A-Z0-9_]{1,64}$/;

export function apply(ctx, config = {}) {
  if (typeof ctx?.web?.registerSearchProvider !== 'function') return;
  const cfg = config && typeof config === 'object' ? config : {};
  const keyEnv = typeof cfg.keyEnv === 'string' && SAFE_KEY_ENV.test(cfg.keyEnv) ? cfg.keyEnv : '';
  const keyOf = () => (keyEnv ? String(process.env[keyEnv] ?? '').trim() : '');
  // Tests only (the bridge option `searchMock`): the same search code on a pretend web, so nothing leaves the machine.
  const pretend = cfg.mock === 'offline'
    ? { fetch: async (_url, opts) => { opts?.signal?.throwIfAborted(); throw new TypeError('fetch failed'); } }
    : cfg.mock === 'limited'
      ? { fetch: async (url, opts) => { opts?.signal?.throwIfAborted(); return new Response('<html>please verify you are human: captcha</html>', { status: /duckduckgo/.test(String(url)) ? 202 : 429 }); } }
      : null;
  const provider = pretend ? createDuckDuckGoSearch(pretend)
    : cfg.provider === 'exa' ? createExaSearch({ key: keyOf })
    : cfg.provider === 'perplexity' ? createPerplexitySearch({ key: keyOf })
    : createDuckDuckGoSearch();
  ctx.web.registerSearchProvider(provider);
}
