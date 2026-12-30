// D6 (upstream v0.2.46 #12255): returning to an empty chat must not steal focus from another input,
// an IME composition, a menu or a dialog.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { shouldFocusComposerOnReturn, OPEN_SURFACE_SELECTOR } from '../src/lib/composer-focus.ts';

const body = { tagName: 'BODY' };
const html = { tagName: 'HTML' };
const composer = { tagName: 'TEXTAREA', value: '' };
const doc = (activeElement, open = []) => ({
  activeElement,
  body,
  documentElement: html,
  querySelector: selector => {
    assert.equal(selector, OPEN_SURFACE_SELECTOR);
    return open.find(node => node.matches(selector)) ?? null;
  },
});
const el = (tagName, extra = {}) => ({ tagName, ...extra });

test('an unfocused page hands focus to the composer', () => {
  assert.equal(shouldFocusComposerOnReturn(doc(body), null), false, 'composer not mounted');
  assert.equal(shouldFocusComposerOnReturn(doc(body), composer), true);
  assert.equal(shouldFocusComposerOnReturn(doc(html), composer), true);
  assert.equal(shouldFocusComposerOnReturn(doc(null), composer), true);
  assert.equal(shouldFocusComposerOnReturn(doc(undefined), composer), true);
});

test('another input, IME composition, button or already-focused composer keeps focus', () => {
  assert.equal(shouldFocusComposerOnReturn(doc(el('INPUT')), composer), false, 'another input');
  assert.equal(shouldFocusComposerOnReturn(doc(el('TEXTAREA')), composer), false, 'another textarea');
  assert.equal(shouldFocusComposerOnReturn(doc(el('SELECT')), composer), false, 'a select');
  assert.equal(shouldFocusComposerOnReturn(doc(el('BUTTON')), composer), false, 'keyboard navigation');
  assert.equal(shouldFocusComposerOnReturn(doc(composer), composer), false, 'composer already owns focus');
  assert.equal(shouldFocusComposerOnReturn(doc(el('TEXTAREA', { isComposing: true })), composer), false, 'IME composing');
  assert.equal(shouldFocusComposerOnReturn(doc(el('TEXTAREA', { keyCode: 229 })), composer), false, 'IME keyCode 229');
});

test('open dialogs and menus own focus; closed ones do not block the composer', () => {
  const dialog = el('DIV', { matches: () => true });
  assert.equal(shouldFocusComposerOnReturn(doc(body, [dialog]), composer), false, 'open dialog');
  assert.equal(shouldFocusComposerOnReturn(doc(body, []), composer), true, 'no open surface');
  assert.equal(shouldFocusComposerOnReturn(null, composer), false, 'no document');
  assert.match(OPEN_SURFACE_SELECTOR, /\[role="dialog"\]\[data-open="true"\]/);
  assert.match(OPEN_SURFACE_SELECTOR, /\[data-menu-open="true"\]/);
  assert.doesNotMatch(OPEN_SURFACE_SELECTOR, /data-open="false"/);
});

test('Chat.tsx guards its return-to-composer focus with the decision', () => {
  const src = readFileSync(resolve(import.meta.dirname, '../src/screens/Chat.tsx'), 'utf8');
  assert.match(src, /import \{ shouldFocusComposerOnReturn \} from '\.\.\/lib\/composer-focus'/);
  const effect = src.match(/if \(scroller\.current\?\.querySelector\('\.usage-home'\)[^\n]*\n?[^\n]*/);
  assert.ok(effect, 'the usage-home focus effect is present');
  assert.match(effect[0], /shouldFocusComposerOnReturn\(document, textarea\.current\)/);
  assert.match(effect[0], /textarea\.current\?\.focus\(\{ preventScroll: true \}\)/);
});
