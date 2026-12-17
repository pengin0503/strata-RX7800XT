/**
 * The second keyless source for the agent's web search: Bing's plain result page, used only when DuckDuckGo refuses.
 *
 * It is read the way a browser reads it (an ordinary User-Agent, the page's own request shape, nothing hidden) and is held to the same
 * manners as DuckDuckGo (see web-search-ddg.mjs): one request at a time, spaced out, a cooldown after a refusal. Results are not ranked or
 * filtered here. Pure parsing lives in this file so it can be tested on saved pages.
 */

const ENTITIES = Object.assign(Object.create(null), { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' });
const MAX_HTML_CHARS = 2 * 1024 * 1024;
const MAX_BLOCK_CHARS = 32768;
const MAX_RESULTS = 50;
const MAX_REDIRECT_PARAM = 8192;

const decode = text => String(text ?? '').replace(/&(?:#x([0-9a-f]{1,6})|#([0-9]{1,7})|([a-z]+));/gi, (whole, hex, dec, named) => {
  if (hex || dec) {
    const code = hex ? parseInt(hex, 16) : parseInt(dec, 10);
    return Number.isFinite(code) && code > 0 && code < 0x110000 && (code < 0xd800 || code > 0xdfff)
      ? String.fromCodePoint(code)
      : whole;
  }
  return ENTITIES[named.toLowerCase()] ?? whole;
});
const plain = html => decode(String(html ?? '').replace(/<[^>]*>/g, '')).replace(/\s+/g, ' ').trim();

function isPrivateIpv4(host) {
  const m = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
  if (!m) return false;
  const [a, b, c, d] = m.slice(1).map(Number);
  if (a > 255 || b > 255 || c > 255 || d > 255) return true;
  if (a === 0 || a === 10 || a === 127) return true;
  if (a === 169 && b === 254) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 192 && b === 168) return true;
  if (a === 100 && b >= 64 && b <= 127) return true;
  return false;
}

export function isPublicHttpUrl(url) {
  if (!/^https?:$/.test(url.protocol)) return false;
  if (url.username || url.password) return false;
  const host = url.hostname.toLowerCase().replace(/^\[|\]$/g, '');
  if (!host || host === 'localhost' || host.endsWith('.localhost') || host.endsWith('.local') || host.endsWith('.internal')) return false;
  if (isPrivateIpv4(host)) return false;
  if (host.includes(':')) {
    if (host === '::' || host === '::1' || /^(?:fe[89ab]|f[cd])[0-9a-f]{2}:/.test(host)) return false;
    const mapped = /^::ffff:(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})$/.exec(host);
    if (mapped && isPrivateIpv4(mapped[1])) return false;
    const mappedHex = /^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(host);
    if (mappedHex) {
      const hi = parseInt(mappedHex[1], 16), lo = parseInt(mappedHex[2], 16);
      if (isPrivateIpv4(`${(hi >> 8) & 255}.${hi & 255}.${(lo >> 8) & 255}.${lo & 255}`)) return false;
    }
  }
  return true;
}

export const BING_URL = 'https://www.bing.com/search';

/** Bing wraps every result link in its own redirect (`/ck/a?...&u=a1<base64url of the real address>`). */
export function bingTarget(href) {
  const value = decode(href).trim();
  if (!value) return null;
  try {
    const url = new URL(value, 'https://www.bing.com/');
    if (/(^|\.)bing\.com$/i.test(url.hostname)) {
      const u = url.searchParams.get('u');
      if (u && u.length <= MAX_REDIRECT_PARAM && /^a1/.test(u)) {
        const target = Buffer.from(u.slice(2), 'base64url').toString('utf8');
        const real = new URL(target);
        return isPublicHttpUrl(real) ? real.href : null;
      }
      return null;                                       // Bing's own page (images, maps, "more results")
    }
    return isPublicHttpUrl(url) ? url.href : null;
  } catch { return null; }
}

/** The result list of the page. Tolerant: a result needs a link and a title; the snippet is optional. */
export function parseBingResults(html) {
  const out = [];
  const seen = new Set();
  const src = String(html ?? '').slice(0, MAX_HTML_CHARS);
  const blocks = src.split(/<li\b[^>]*\bclass="[^"]*\bb_algo\b[^"]*"/i).slice(1);
  for (const block of blocks) {
    if (out.length >= MAX_RESULTS) break;
    const end = block.search(/<li\b[^>]*\bclass="[^"]*\bb_(?:algo|ans|ad|pag)\b/i);
    const body = (end > 0 ? block.slice(0, end) : block).slice(0, MAX_BLOCK_CHARS);
    const h2 = /<h2\b[^>]*>\s*<a\b([^>]*)>([\s\S]*?)<\/a>/i.exec(body);
    if (!h2) continue;
    const hrefMatch = /\bhref=(?:"([^"]*)"|'([^']*)')/i.exec(h2[1]);
    const href = hrefMatch?.[1] ?? hrefMatch?.[2];
    const url = href ? bingTarget(href) : null;
    const title = plain(h2[2]);
    if (!url || !title || seen.has(url)) continue;
    const snippetMatch = /<p\b[^>]*class="[^"]*\bb_lineclamp\d*\b[^"]*"[^>]*>([\s\S]*?)<\/p>/i.exec(body)
      ?? /<div\b[^>]*class="[^"]*\bb_caption\b[^"]*"[^>]*>[\s\S]*?<p\b[^>]*>([\s\S]*?)<\/p>/i.exec(body);
    const snippet = snippetMatch ? plain(snippetMatch[1]) : '';
    seen.add(url);
    out.push({ url, title, ...(snippet ? { snippet } : {}) });
  }
  return out;
}

/** Bing serves a challenge page, or a refusal, instead of results. A page with results is never "blocked". */
export function bingLooksBlocked(status, html) {
  if (status === 403 || status === 429 || status === 503) return true;
  const text = String(html ?? '').slice(0, 80000);
  if (/\bclass="[^"]*\bb_algo\b/.test(text)) return false;
  return /captcha|unusual traffic|are you a robot|verify you are (?:a )?human|\bcf-chl|challenge-platform/i.test(text);
}
