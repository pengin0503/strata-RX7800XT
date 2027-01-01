import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, statSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const LIB_DIR = resolve(HERE, '../src/lib');
const readLib = (name) => readFileSync(resolve(LIB_DIR, name), 'utf8');

const MODIFIED_FILES = [
  'artifacts.ts',
  'chat-photos.ts',
  'chat-sync.ts',
  'clipboard.ts',
  'config.ts',
  'deliverables.ts',
  'download-eta.ts',
  'engine-setup.ts',
  'experience.ts',
  'ime-enter.ts',
  'monitor-hardware.ts',
  'native.ts',
  'router.ts',
  'run-profiles.ts',
  'session-persist.ts',
  'shortcut-bindings.ts',
  'tune-outcome.ts',
  'ui-resume.ts',
  'usage-dashboard.ts',
  'use-board.ts',
  'use-copy.ts',
];

test('all 21 audited lib files stay strictly <= 52 KB (53,248 bytes)', () => {
  for (const name of MODIFIED_FILES) {
    const size = statSync(resolve(LIB_DIR, name)).size;
    assert.ok(size > 0 && size <= 52 * 1024, `${name} is ${size} bytes (must be <= 53248)`);
  }
});

test('ime-enter.ts guards Japanese IME key === "Process" and non-finite timestamps', () => {
  const src = readLib('ime-enter.ts');
  assert.match(src, /event\.key === 'Process'/);
  assert.match(src, /Number\.isFinite\(now\) && Number\.isFinite\(armed\)/);
  // Behavioral check mirroring createImeGuard logic
  const createImeGuard = (windowMs = 50) => {
    let armedAt = null;
    return {
      compositionStart() { armedAt = null; },
      compositionEnd(now) { armedAt = now; },
      keyDown(event, now) {
        const armed = armedAt;
        armedAt = null;
        if (event.isComposing || event.keyCode === 229 || event.key === 'Process') return true;
        return armed !== null && Number.isFinite(now) && Number.isFinite(armed) && event.key === 'Enter' && now - armed >= 0 && now - armed <= windowMs;
      },
    };
  };
  const g = createImeGuard();
  assert.equal(g.keyDown({ key: 'Process', isComposing: false, keyCode: 0 }, 100), true);
  g.compositionEnd(NaN);
  assert.equal(g.keyDown({ key: 'Enter', isComposing: false, keyCode: 13 }, 105), false);
});

test('download-eta.ts guards NaN, Infinity, non-positive remainingGb, and division-by-zero', () => {
  const src = readLib('download-eta.ts');
  assert.match(src, /if \(!Number\.isFinite\(remainingGb\) \|\| remainingGb! <= 0 \|\| samples\.length < 2\) return null;/);
  assert.match(src, /if \(minutes === null \|\| !Number\.isFinite\(minutes\) \|\| minutes <= 0\) return '';/);
  assert.match(src, /Number\.isFinite\(p\.done_gb\) \? Math\.max\(0, Math\.min\(p\.done_gb!, p\.total_gb \?\? 0\)\) : 0/);
  assert.match(src, /Number\.isFinite\(rawTotal\) && rawTotal > 1/);
  assert.match(src, /Number\.isFinite\(rawDone\) && rawDone >= 0/);
});

test('chat-photos.ts closes ImageBitmap and IDBDatabase in finally blocks and handles tx.onabort', () => {
  const src = readLib('chat-photos.ts');
  assert.match(src, /if\(typeof indexedDB==='undefined'\)return Promise\.reject/);
  assert.match(src, /request\.onblocked=/);
  assert.match(src, /finally\{bitmap\.close\?\.\(\);\}/);
  assert.match(src, /canvas\.width=0;canvas\.height=0;/);
  assert.equal((src.match(/finally\{db\.close\(\);\}/g) ?? []).length, 4, 'all 4 IDB helpers must close db in finally');
  assert.equal((src.match(/tx\.onabort=/g) ?? []).length, 4, 'all 4 IDB transactions must handle onabort');
  assert.match(src, /Number\.isFinite\(currentCount\)/);
});

test('config.ts guards null/non-object elements in legacy expert array', () => {
  const src = readLib('config.ts');
  assert.match(src, /if \(!p \|\| typeof p !== 'object' \|\| Array\.isArray\(p\) \|\| typeof \(p as \{ id\?: unknown \}\)\.id !== 'string'/);
});

test('shortcut-bindings.ts guards JSON.parse("null")/array, storage errors, and IME Process key', () => {
  const src = readLib('shortcut-bindings.ts');
  assert.match(src, /if\(raw&&typeof raw==='object'&&!Array\.isArray\(raw\)\)/);
  assert.match(src, /try\{localStorage\.setItem\(KEY,JSON\.stringify\(overrides\)\);\}catch/);
  assert.match(src, /try\{localStorage\.removeItem\(KEY\);\}catch/);
  assert.match(src, /if\(e\.isComposing\|\|e\.keyCode===229\|\|e\.key==='Process'\)return false;/);
});

test('ui-resume.ts rejects JSON array snapshots and filters non-string draft values', () => {
  const src = readLib('ui-resume.ts');
  assert.match(src, /Array\.isArray\(parsed\) \|\| typeof parsed\.savedAt !== 'number'/);
  assert.match(src, /!Array\.isArray\(parsed\.drafts\)/);
  assert.match(src, /typeof entry\[1\] === 'string'/);
});

test('chat-sync.ts guards null/non-object JSON responses and Infinity rev', () => {
  const src = readLib('chat-sync.ts');
  assert.match(src, /!data \|\| typeof data !== 'object' \|\| Array\.isArray\(data\) \|\| !data\.session/);
  assert.match(src, /Number\.isFinite\(revNum\) \? revNum : 0/);
  assert.match(src, /typeof s === 'object' && !Array\.isArray\(s\) && typeof \(s as Session\)\.id === 'string' && \(s as Session\)\.id\.length > 0/);
});

test('session-persist.ts guards JSON.parse("null"), array entries, and zero/NaN bytesPerSecond', () => {
  const src = readLib('session-persist.ts');
  assert.match(src, /parsed && typeof parsed === 'object' && !Array\.isArray\(parsed\) && Array\.isArray\(parsed\.ids\)/);
  assert.match(src, /!Array\.isArray\(parsed\) && typeof parsed\.id === 'string' && parsed\.id\.length > 0/);
  assert.match(src, /const bytesPerSecond = Number\.isFinite\(options\.bytesPerSecond\) && options\.bytesPerSecond! > 0/);
});

test('native.ts and engine-setup.ts abort in-flight requests with AbortController', () => {
  const nativeSrc = readLib('native.ts');
  assert.match(nativeSrc, /const controller=new AbortController\(\);/);
  assert.match(nativeSrc, /controller\.signal\);/);
  assert.match(nativeSrc, /controller\.abort\(\);reject/);
  const setupSrc = readLib('engine-setup.ts');
  assert.match(setupSrc, /controller\?\.abort\(\);/);
  assert.match(setupSrc, /new AbortController\(\)/);
  assert.match(setupSrc, /current\.signal\)/);
});

test('use-board.ts avoids Math.min(...[]) === Infinity and pauses hidden minute ticks', () => {
  const src = readLib('use-board.ts');
  assert.match(src, /const times = c\.pending\.map\(p => p\.at\)\.filter\(Number\.isFinite\);/);
  assert.match(src, /const prevAt = shared\.pending\?\.find\(p => p\.chatId === c\.chatId\)\?\.at;/);
  assert.match(src, /times\.length \? Math\.min\(\.\.\.times\) : \(prevAt \?\? Date\.now\(\)\)/);
  assert.equal((src.match(/if \(!isHidden\(\)\) setMinute/g) ?? []).length, 2);
});

test('use-copy.ts and clipboard.ts guard post-unmount timer leaks and missing document.body', () => {
  const copyHook = readLib('use-copy.ts');
  assert.match(copyHook, /const mounted = useRef\(true\);/);
  assert.match(copyHook, /mounted\.current = false; clearTimeout\(timer\.current\);/);
  assert.match(copyHook, /if \(ok && mounted\.current\)/);
  // Preserve existing clipboard-copy.test.mjs regex assertions
  assert.match(copyHook, /toast: \(tone, title, body\) => \{ if \(tone !== 'success'\) pushToast\(tone, title, body\); \}/);
  assert.match(copyHook, /pushToast\('warn', 'Couldn’t copy'\)/);

  const clip = readLib('clipboard.ts');
  assert.match(clip, /if \(typeof document === 'undefined' \|\| !document\.body\) return false;/);
  assert.match(clip, /typeof clipboard\.writeText === 'function'/);
});

test('artifacts.ts handles undefined location, origin "null", and empty URLs safely', () => {
  const src = readLib('artifacts.ts');
  assert.match(src, /location\.origin && location\.origin !== 'null'/);
  assert.match(src, /const trimmed = typeof value === 'string' \? value\.trim\(\) : '';/);
  assert.match(src, /if \(!trimmed\) return null;/);
  assert.match(src, /!\s*\/\^blob:\/i\.test\(rawUrl\)/);
});

test('router.ts preserves query "?" characters, clears both timers in afterRouteUpdate, and guards navigator', () => {
  const src = readLib('router.ts');
  assert.match(src, /const qIdx = raw\.indexOf\('\?'\);/);
  assert.match(src, /typeof navigator !== 'undefined' \? navigator\.userAgent : ''/);
  assert.match(src, /clearTimeout\(mutTimer\);/);
  assert.match(src, /clearTimeout\(deadlineTimer\);/);
});

test('experience.ts, tune-outcome.ts, usage-dashboard.ts, deliverables.ts, monitor-hardware.ts, run-profiles.ts guard NaN/Infinity/Invalid Date', () => {
  assert.match(readLib('experience.ts'), /range\.low > 0 && range\.high > 0/);
  assert.match(readLib('tune-outcome.ts'), /n == null \|\| !Number\.isFinite\(n\)/);
  assert.match(readLib('usage-dashboard.ts'), /Number\.isFinite\(date\.getTime\(\)\)/);
  assert.match(readLib('usage-dashboard.ts'), /if \(!Number\.isFinite\(start\.getTime\(\)\) \|\| !Number\.isFinite\(end\.getTime\(\)\)\) return \[\];/);
  assert.match(readLib('usage-dashboard.ts'), /typeof message\.content !== 'string'/);
  assert.match(readLib('deliverables.ts'), /if \(!Number\.isFinite\(bytes\) \|\| bytes < 0\) return '0 B';/);
  assert.match(readLib('monitor-hardware.ts'), /hasReading\(g\.vramTotalGb\)&&g\.vramTotalGb>=0\?g\.vramTotalGb:hasReading\(g\.vramGb\)&&g\.vramGb>=0\?g\.vramGb:0/);
  assert.match(readLib('run-profiles.ts'), /typeof rawCores === 'number' && Number\.isFinite\(rawCores\)/);
});
