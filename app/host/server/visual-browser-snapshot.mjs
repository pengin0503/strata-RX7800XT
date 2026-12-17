/**
 * Accessibility + layout snapshotter and visual design auditor for Strata's Live Sidebar Browser.
 *
 * Inspired by `vercel-labs/agent-desktop` / `agent-browser`: assigns compact deterministic `@e1..@eN`
 * element refs with exact viewport bounding boxes `(x, y, width, height)` for both LLM tool calls and
 * smooth virtual cursor / highlight overlays in the sidebar, plus real DOM computed-style diagnostics
 * (WCAG contrast, horizontal overflow, text clipping, tap targets, typography hierarchy, and console errors).
 */

const REF_PREFIX_RE = /^@/;
const REF_INVALID_CHARS_RE = /[^a-zA-Z0-9_-]/g;
const HTML_ESCAPE_RE = /[&<>"']/g;
const HTML_ESCAPE_MAP = Object.freeze({
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
});
const WWW_PREFIX_RE = /^www\./;

/** Browser-evaluated script that tags interactive & landmark elements with `data-strata-ref="e1"..` and returns snapshot data. */
export const SNAPSHOT_EXPRESSION = `(() => {
  const WS_RE = /\\s+/g;
  const HEADING_TAG_RE = /^h[1-6]$/;
  const clean = (s, max = 140) => String(s ?? '').replace(WS_RE, ' ').trim().slice(0, max);
  const vw = window.innerWidth || document.documentElement.clientWidth || 1280;
  const vh = window.innerHeight || document.documentElement.clientHeight || 800;

  for (const old of document.querySelectorAll('[data-strata-ref]')) {
    old.removeAttribute('data-strata-ref');
  }

  const interactiveSelector = [
    'a[href]',
    'button',
    'input:not([type="hidden"])',
    'textarea',
    'select',
    'summary',
    '[role="button"]',
    '[role="link"]',
    '[role="tab"]',
    '[role="menuitem"]',
    '[role="checkbox"]',
    '[role="switch"]',
    '[role="combobox"]',
    '[role="searchbox"]',
    '[contenteditable="true"]',
    '[onclick]',
  ].join(',');

  const landmarkSelector = 'h1, h2, h3, nav, header, main, section, article, form, footer, canvas, svg, img[alt]';

  const visibleRect = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4 || r.bottom <= -vh * 2 || r.top >= vh * 6) return null;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') < 0.03) return null;
    return r;
  };

  const roleOf = (el, tag) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit;
    if (tag === 'a') return 'link';
    if (tag === 'button') return 'button';
    if (tag === 'input') return el.getAttribute('type') || 'textbox';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'select') return 'combobox';
    if (HEADING_TAG_RE.test(tag)) return 'heading';
    return tag;
  };

  const labelOf = (el, tag) => {
    const aria = el.getAttribute('aria-label');
    if (aria) return clean(aria);
    const labelledBy = el.getAttribute('aria-labelledby');
    if (labelledBy) {
      let joined = '';
      for (const id of labelledBy.split(WS_RE)) {
        const t = id ? (document.getElementById(id)?.innerText || '') : '';
        if (t) joined = joined ? joined + ' ' + t : t;
      }
      const refText = clean(joined);
      if (refText) return refText;
    }
    if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) {
      if (el.labels?.length) {
        let joined = '';
        for (let i = 0; i < el.labels.length; i++) {
          const t = el.labels[i]?.innerText || '';
          if (t) joined = joined ? joined + ' ' + t : t;
        }
        const l = clean(joined);
        if (l) return l;
      }
      if (el.placeholder) return clean(el.placeholder);
      if (el.value && el.type !== 'password') return clean(el.value);
    }
    if (el instanceof HTMLImageElement && el.alt) return clean(el.alt);
    const title = el.getAttribute('title');
    const txt = clean(el.innerText || el.textContent || '');
    return txt || clean(title) || tag;
  };

  const seen = new Set();
  const elements = [];
  let seq = 0;

  const pushCandidate = (el, interactive) => {
    if (seen.has(el) || elements.length >= 75) return;
    const r = visibleRect(el);
    if (!r) return;
    seen.add(el);
    const ref = 'e' + (++seq);
    el.setAttribute('data-strata-ref', ref);
    const tag = el.tagName.toLowerCase();
    const item = {
      ref,
      tag,
      role: roleOf(el, tag),
      name: labelOf(el, tag),
      interactive,
      inViewport: r.bottom > 0 && r.top < vh && r.right > 0 && r.left < vw,
      rect: {
        x: Math.round(r.left),
        y: Math.round(r.top),
        width: Math.round(r.width),
        height: Math.round(r.height),
      },
    };
    if (el instanceof HTMLAnchorElement && el.href) item.href = el.href.slice(0, 240);
    if ((el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || el instanceof HTMLSelectElement) && el.type !== 'password') {
      if (el.value) item.value = clean(el.value, 100);
      if ('placeholder' in el && el.placeholder) item.placeholder = clean(el.placeholder, 80);
    }
    if ('disabled' in el && el.disabled) item.disabled = true;
    if (el instanceof HTMLInputElement && (el.type === 'checkbox' || el.type === 'radio')) item.checked = el.checked;
    elements.push(item);
  };

  for (const el of document.querySelectorAll(interactiveSelector)) {
    if (elements.length >= 75) break;
    pushCandidate(el, true);
  }
  for (const el of document.querySelectorAll(landmarkSelector)) {
    if (elements.length >= 75) break;
    pushCandidate(el, false);
  }

  const rawText = clean(document.body?.innerText || '', 3600);
  return {
    title: clean(document.title, 180) || 'Untitled',
    url: String(location.href),
    viewport: {
      width: vw,
      height: vh,
      scrollX: Math.round(window.scrollX || 0),
      scrollY: Math.round(window.scrollY || 0),
      docWidth: Math.round(document.documentElement?.scrollWidth || vw),
      docHeight: Math.round(document.documentElement?.scrollHeight || vh),
    },
    elements,
    excerpt: rawText,
  };
})()`;

/** Look up the fresh viewport rect + label for a previously assigned `@eN` element (even after scrolling). */
export function resolveRefExpression(ref) {
  const cleanRef = String(ref ?? '').replace(REF_PREFIX_RE, '').replace(REF_INVALID_CHARS_RE, '').slice(0, 32);
  if (!cleanRef) return '(() => null)()';
  return `(() => {
    const el = document.querySelector('[data-strata-ref="${cleanRef}"]');
    if (!el) return null;
    el.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'instant' });
    const r = el.getBoundingClientRect();
    const label = (el.getAttribute('aria-label') || el.innerText || el.getAttribute('placeholder') || el.tagName || '').replace(/\\s+/g, ' ').trim().slice(0, 64);
    return {
      ref: '${cleanRef}',
      tag: el.tagName.toLowerCase(),
      type: el.getAttribute('type') || '',
      label,
      rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.round(r.width), height: Math.round(r.height) },
      center: { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) },
    };
  })()`;
}

/** Browser-evaluated visual design & layout QA audit expression (`browser_inspect_design`). */
export const DESIGN_AUDIT_EXPRESSION = `(() => {
  const WS_RE = /\\s+/g;
  const RGBA_RE = /rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/i;
  const WHITE = [255, 255, 255, 1];
  const LUM_LUT = new Float64Array(256);
  for (let i = 0; i < 256; i++) {
    const s = i / 255;
    LUM_LUT[i] = s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  }

  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 800;
  const docW = Math.round(document.documentElement?.scrollWidth || vw);
  const docH = Math.round(document.documentElement?.scrollHeight || vh);
  const clean = (s, max = 90) => String(s ?? '').replace(WS_RE, ' ').trim().slice(0, max);

  const parseRgba = (str) => {
    const m = RGBA_RE.exec(String(str || ''));
    if (!m) return null;
    const r = Number(m[1]), g = Number(m[2]), b = Number(m[3]);
    const a = m[4] !== undefined ? Number(m[4]) : 1;
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b) || !Number.isFinite(a)) return null;
    return [Math.min(255, Math.max(0, r)), Math.min(255, Math.max(0, g)), Math.min(255, Math.max(0, b)), Math.min(1, Math.max(0, a))];
  };
  const blend = (fg, bg) => {
    const a = fg[3];
    if (a >= 0.999) return [fg[0], fg[1], fg[2], 1];
    return [
      Math.round(fg[0] * a + bg[0] * (1 - a)),
      Math.round(fg[1] * a + bg[1] * (1 - a)),
      Math.round(fg[2] * a + bg[2] * (1 - a)),
      1,
    ];
  };
  const lum = ([r, g, b]) => 0.2126 * LUM_LUT[r] + 0.7152 * LUM_LUT[g] + 0.0722 * LUM_LUT[b];
  const ratio = (c1, c2) => {
    const l1 = lum(c1), l2 = lum(c2);
    return Math.round(((Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05)) * 100) / 100;
  };
  const bgCache = new Map();
  const effectiveBg = (el) => {
    if (!el || !(el instanceof Element)) return WHITE;
    const cached = bgCache.get(el);
    if (cached) return cached;
    const c = parseRgba(window.getComputedStyle(el).backgroundColor);
    let bg;
    if (c && c[3] >= 0.99) {
      bg = blend(c, WHITE);
    } else {
      const parentBg = effectiveBg(el.parentElement);
      bg = (c && c[3] > 0.01) ? blend(c, parentBg) : parentBg;
    }
    bgCache.set(el, bg);
    return bg;
  };

  const issues = [];
  const regions = [];

  if (docW > vw + 2) {
    const culprits = [];
    for (const el of document.querySelectorAll('body *')) {
      const r = el.getBoundingClientRect();
      if (r.right > vw + 4 && r.width > 10) {
        culprits.push({
          tag: el.tagName.toLowerCase(),
          ref: el.getAttribute('data-strata-ref') || null,
          label: clean((typeof el.className === 'string' ? el.className : el.className?.baseVal || '') || el.id || el.tagName),
          overflowPx: Math.round(r.right - vw),
          rect: { x: Math.max(0, Math.round(r.left)), y: Math.max(0, Math.round(r.top)), width: Math.min(vw, Math.round(r.width)), height: Math.round(r.height) },
        });
        if (culprits.length >= 4) break;
      }
    }
    issues.push({
      kind: 'horizontal-overflow',
      severity: 'high',
      summary: 'Page overflows horizontally (' + docW + 'px wide in ' + vw + 'px viewport).',
      culprits,
      rect: culprits[0]?.rect || { x: 0, y: 0, width: vw, height: Math.min(120, vh) },
    });
  }

  let contrastChecked = 0;
  let lowContrastCount = 0;
  for (const el of document.querySelectorAll('h1, h2, h3, h4, p, a, button, label, span, li, td, th')) {
    if (contrastChecked >= 120 || lowContrastCount >= 5) break;
    let rawDirect = '';
    for (let n = el.firstChild; n; n = n.nextSibling) {
      if (n.nodeType === 3 && n.textContent) rawDirect += n.textContent;
    }
    const directText = rawDirect.trim();
    if (!directText) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 6 || r.height < 6 || r.bottom <= 0 || r.top >= vh * 3) continue;
    const cs = window.getComputedStyle(el);
    if (cs.visibility === 'hidden' || cs.display === 'none' || parseFloat(cs.opacity || '1') < 0.2) continue;
    const fgRaw = parseRgba(cs.color);
    if (!fgRaw) continue;
    const bg = effectiveBg(el);
    const fg = blend(fgRaw, bg);
    const cr = ratio(fg, bg);
    const rawFs = parseFloat(cs.fontSize || '16');
    const fs = Number.isFinite(rawFs) && rawFs > 0 ? rawFs : 16;
    const bold = Number(cs.fontWeight) >= 700 || cs.fontWeight === 'bold';
    const minCr = (fs >= 24 || (fs >= 18.5 && bold)) ? 3.0 : 4.5;
    contrastChecked++;
    if (Number.isFinite(cr) && cr < minCr) {
      lowContrastCount++;
      issues.push({
        kind: 'low-contrast',
        severity: cr < 2.5 ? 'high' : 'medium',
        ref: el.getAttribute('data-strata-ref') || null,
        summary: 'Low text contrast ' + cr + ':1 (needs ' + minCr + ':1) on "' + clean(directText, 44) + '"',
        rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.round(r.width), height: Math.round(r.height) },
      });
    }
  }

  let tinyTargetCount = 0;
  for (const el of document.querySelectorAll('button, a[href], input, select, [role="button"]')) {
    if (tinyTargetCount >= 3) break;
    const r = el.getBoundingClientRect();
    if (r.width >= 4 && r.height >= 4 && (r.width < 24 || r.height < 22) && r.bottom > 0 && r.top < vh * 2) {
      tinyTargetCount++;
      issues.push({
        kind: 'tiny-target',
        severity: 'low',
        ref: el.getAttribute('data-strata-ref') || null,
        summary: 'Small interactive target (' + Math.round(r.width) + 'x' + Math.round(r.height) + 'px) on "' + clean(el.innerText || el.getAttribute('aria-label') || el.tagName, 36) + '"',
        rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.round(r.width), height: Math.round(r.height) },
      });
    }
  }

  for (const img of document.querySelectorAll('img')) {
    if (img.complete && img.naturalWidth === 0) {
      const r = img.getBoundingClientRect();
      issues.push({
        kind: 'broken-image',
        severity: 'high',
        summary: 'Broken image: ' + clean(img.alt || img.src, 60),
        rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.max(24, Math.round(r.width)), height: Math.max(24, Math.round(r.height)) },
      });
    }
  }

  for (const [label, sel] of [
    ['Navigation', 'header, nav'],
    ['Hero heading', 'h1, main h2'],
    ['Primary action', 'button, a[href], [role="button"]'],
    ['Main layout', 'main, section, article, canvas'],
  ]) {
    const el = document.querySelector(sel);
    if (!el) continue;
    const r = el.getBoundingClientRect();
    if (r.width >= 12 && r.height >= 12 && r.bottom > 0 && r.top < vh) {
      regions.push({
        label,
        ref: el.getAttribute('data-strata-ref') || null,
        rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.round(Math.min(r.width, vw - Math.max(0, r.left))), height: Math.round(Math.min(r.height, vh - Math.max(0, r.top))) },
      });
    }
  }

  const bodyStyle = document.body ? window.getComputedStyle(document.body) : null;
  const h1 = document.querySelector('h1');
  const h1Style = h1 ? window.getComputedStyle(h1) : null;

  return {
    viewport: { width: vw, height: vh, docWidth: docW, docHeight: docH },
    palette: {
      bodyBg: bodyStyle?.backgroundColor || '',
      bodyColor: bodyStyle?.color || '',
      fontFamily: clean(bodyStyle?.fontFamily || '', 80),
      h1Size: h1Style?.fontSize || null,
    },
    issueCount: issues.length,
    issues,
    regions,
  };
})()`;

/** Format snapshot data into compact `@eN` text lines for LLM consumption. */
export function formatSnapshotForModel(snap, consoleErrors = []) {
  if (!snap || typeof snap !== 'object') return 'No page is open.';
  const vp = snap.viewport && typeof snap.viewport === 'object' ? snap.viewport : { width: 0, height: 0, scrollY: 0, docHeight: 0 };
  const errs = Array.isArray(consoleErrors) ? consoleErrors : [];
  const lines = [
    `Page: ${snap.title ?? 'Untitled'}`,
    `URL: ${snap.url ?? ''}`,
    `Viewport: ${vp.width ?? 0}x${vp.height ?? 0} (scroll ${vp.scrollY ?? 0}/${vp.docHeight ?? 0}px)`,
  ];
  if (errs.length) {
    lines.push(`Console errors (${errs.length}): ${errs.slice(-4).join(' | ')}`);
  }
  if (Array.isArray(snap.elements) && snap.elements.length) {
    lines.push('', 'Interactive & key elements (use ref like "e1" in click/hover/type/scroll):');
    for (let i = 0; i < snap.elements.length; i++) {
      const el = snap.elements[i];
      if (!el || typeof el !== 'object') continue;
      const rect = el.rect && typeof el.rect === 'object' ? el.rect : null;
      const parts = [];
      if (el.role) parts.push(el.role);
      if (el.name) parts.push(`"${el.name}"`);
      if (el.value !== undefined) parts.push(`value="${el.value}"`);
      if (el.placeholder && !el.value) parts.push(`placeholder="${el.placeholder}"`);
      if (el.href) parts.push(`-> ${el.href}`);
      if (el.disabled) parts.push('[disabled]');
      if (el.checked === true) parts.push('[checked]');
      else if (el.checked === false) parts.push('[unchecked]');
      if (rect) parts.push(`(${rect.x ?? 0},${rect.y ?? 0} ${rect.width ?? 0}x${rect.height ?? 0})`);
      if (!el.inViewport) parts.push('[offscreen]');
      lines.push(`  @${el.ref ?? '?'} ${parts.join(' ')}`);
    }
  }
  if (typeof snap.excerpt === 'string' && snap.excerpt) {
    lines.push('', 'Visible text excerpt:', snap.excerpt.slice(0, 2400));
  }
  return lines.join('\n');
}

/** Format `DESIGN_AUDIT_EXPRESSION` output into actionable design feedback for the model. */
export function formatDesignAuditForModel(audit, consoleErrors = []) {
  if (!audit || typeof audit !== 'object') return 'Could not audit page design.';
  const vp = audit.viewport && typeof audit.viewport === 'object' ? audit.viewport : { width: 0, height: 0, docWidth: 0, docHeight: 0 };
  const palette = audit.palette && typeof audit.palette === 'object' ? audit.palette : {};
  const rawIssues = Array.isArray(audit.issues) ? audit.issues : [];
  const issueLines = [];
  for (let i = 0; i < rawIssues.length; i++) {
    const issue = rawIssues[i];
    if (!issue || typeof issue !== 'object') continue;
    issueLines.push(`  - [${String(issue.severity ?? 'info').toUpperCase()}] ${issue.ref ? `@${issue.ref} ` : ''}${issue.summary ?? ''}`);
  }
  const errs = Array.isArray(consoleErrors) ? consoleErrors : [];
  const lines = [
    `Design & Layout Audit (${vp.width ?? 0}x${vp.height ?? 0}, document ${vp.docWidth ?? 0}x${vp.docHeight ?? 0}px)`,
    `Typography & Surface: font=${palette.fontFamily || 'default'}, bg=${palette.bodyBg ?? ''}, text=${palette.bodyColor ?? ''}${palette.h1Size ? `, h1=${palette.h1Size}` : ''}`,
  ];
  if (errs.length) {
    lines.push(`Runtime/Console errors (${errs.length}):`);
    const start = Math.max(0, errs.length - 5);
    for (let i = start; i < errs.length; i++) lines.push(`  - ${errs[i]}`);
  }
  if (!issueLines.length && !errs.length) {
    lines.push('Automated checks: 0 contrast, overflow, clipping, or broken-image issues detected.');
  } else if (issueLines.length) {
    lines.push(`Detected ${issueLines.length} layout/design issue(s):`, ...issueLines);
  }
  return lines.join('\n');
}

function escHtml(s) {
  const str = String(s ?? '');
  return str ? str.replace(HTML_ESCAPE_RE, ch => HTML_ESCAPE_MAP[ch]) : '';
}

function parseSafeHttpUrl(raw) {
  try {
    const u = new URL(String(raw ?? ''));
    if (u.protocol === 'http:' || u.protocol === 'https:') {
      return { href: u.href, host: u.hostname.replace(WWW_PREFIX_RE, '') };
    }
  } catch { /* invalid url */ }
  return null;
}

/** Render a clean, responsive HTML page for `browser_search` results so the user sees the search & clicks live in the sidebar. */
export function renderSearchResultsHtml(query, sources = []) {
  const rawSources = Array.isArray(sources) ? sources : [];
  const cardParts = [];
  for (let i = 0; i < rawSources.length; i++) {
    const s = rawSources[i];
    if (!s || typeof s !== 'object') continue;
    const rank = cardParts.length + 1;
    const parsedUrl = parseSafeHttpUrl(s.url);
    const host = parsedUrl ? parsedUrl.host : String(s.url ?? '');
    const label = escHtml(s.title || s.url || 'Result');
    const heading = parsedUrl
      ? `<a href="${escHtml(parsedUrl.href)}">${label}</a>`
      : `<span>${label}</span>`;
    cardParts.push(`<article class="result">
          <div class="meta"><span class="rank">${rank}</span><span class="host">${escHtml(host)}</span></div>
          <h2>${heading}</h2>
          ${s.snippet ? `<p>${escHtml(s.snippet)}</p>` : ''}
        </article>`);
  }
  const escapedQuery = escHtml(query);
  const cards = cardParts.length
    ? cardParts.join('\n')
    : `<div class="empty">No search results matched "${escapedQuery}". Try refining your search terms.</div>`;

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapedQuery} — Web Search</title>
<style>
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 28px 36px 56px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
    background: #f8fafc; color: #0f172a; line-height: 1.55;
  }
  header {
    max-width: 780px; margin: 0 auto 22px; padding-bottom: 16px;
    border-bottom: 1px solid #e2e8f0;
    display: flex; align-items: center; gap: 12px;
  }
  .pill {
    flex: 1; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 999px;
    padding: 9px 18px; font-size: 14px; font-weight: 500; color: #0f172a;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  .count { font-size: 12px; color: #64748b; font-weight: 500; }
  main { max-width: 780px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
  .result {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
    padding: 15px 18px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
  }
  .meta { display: flex; align-items: center; gap: 8px; font-size: 12px; color: #475569; margin-bottom: 4px; }
  .rank {
    display: inline-flex; align-items: center; justify-content: center;
    width: 18px; height: 18px; border-radius: 999px; background: #f1f5f9; color: #334155; font-weight: 600; font-size: 11px;
  }
  h2 { margin: 0 0 6px; font-size: 16px; line-height: 1.35; }
  h2 a { color: #0284c7; text-decoration: none; }
  h2 a:hover { text-decoration: underline; }
  p { margin: 0; font-size: 13.5px; color: #334155; }
  .empty { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 24px; color: #475569; }
</style>
</head>
<body>
  <header>
    <div class="pill">${escapedQuery}</div>
    <span class="count">${cardParts.length} results</span>
  </header>
  <main>${cards}</main>
</body>
</html>`;
}
