/** D6: long drafts fold at six lines plus 8 px of slack, re-measured for Japanese wrapping and zoom. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { COLLAPSE_LINES, FOLD_SLACK_PX, promptFold, promptLineHeight, applyPromptHeight } from '../src/lib/collapsible-prompt.ts';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const el = (scrollHeight, style = { lineHeight: '20px' }) => ({
  scrollHeight, clientHeight: scrollHeight,
  style: { maxHeight: '', height: '', overflowY: '' },
  ...style,
});

test('threshold: six lines plus 8 px of slack, with a toggle only when folding saves room', () => {
  assert.equal(COLLAPSE_LINES, 6);
  assert.equal(FOLD_SLACK_PX, 8);
  const foldAt = 6 * 20 + 8;
  assert.deepEqual(promptFold({ scrollHeight: foldAt, lineHeight: 20, cap: 400 }), { foldable: false, folded: false, height: null });
  assert.deepEqual(promptFold({ scrollHeight: foldAt + 1, lineHeight: 20, cap: 400 }), { foldable: true, folded: true, height: foldAt });
  assert.deepEqual(promptFold({ scrollHeight: 400, lineHeight: 20, cap: 400, expanded: true }), { foldable: true, folded: false, height: null });
  assert.deepEqual(promptFold({ scrollHeight: 400, lineHeight: 20, cap: foldAt }), { foldable: false, folded: false, height: null }, 'cap already short enough');
  assert.deepEqual(promptFold({ scrollHeight: NaN, lineHeight: 20, cap: 400 }), { foldable: false, folded: false, height: null });
  assert.deepEqual(promptFold({ scrollHeight: 400, lineHeight: 0, cap: 400 }), { foldable: false, folded: false, height: null });
});

test('zoom and Japanese wrapping: fold height tracks computed line height and measured scroll height', () => {
  assert.equal(promptLineHeight({ lineHeight: '20px' }), 20);
  assert.equal(promptLineHeight({ lineHeight: 'normal', fontSize: '16px' }), 22.4);
  assert.equal(promptLineHeight(null), 20);
  // Zoomed display: 6 lines at 28 px + 8 px = 176 px, so 180 px of Japanese wrapped text folds.
  assert.deepEqual(promptFold({ scrollHeight: 180, lineHeight: 28, cap: 400 }), { foldable: true, folded: true, height: 176 });
  assert.deepEqual(promptFold({ scrollHeight: 180, lineHeight: 28, cap: 400, expanded: true }), { foldable: true, folded: false, height: null });
});

test('applyPromptHeight measures full content first, then folds or restores the cap', () => {
  const target = el(300);
  assert.deepEqual(applyPromptHeight(target, { cap: 400, style: { lineHeight: '20px' } }), { foldable: true, folded: true, height: 128 });
  assert.equal(target.style.maxHeight, '128px');
  assert.equal(target.style.height, '128px');
  assert.equal(target.style.overflowY, 'auto');
  assert.deepEqual(applyPromptHeight(target, { cap: 400, style: { lineHeight: '20px' }, expanded: true }), { foldable: true, folded: false, height: null });
  assert.equal(target.style.maxHeight, '400px');
  assert.equal(target.style.overflowY, 'hidden');
  assert.equal(applyPromptHeight(target, { cap: 100, style: { lineHeight: '20px' } }).foldable, false);
});

test('composer wiring: resize hook applies the fold and Chat offers a show-all button', () => {
  const helpers = readFileSync(join(root, 'src/screens/ChatHelpers.ts'), 'utf8');
  const chat = readFileSync(join(root, 'src/screens/Chat.tsx'), 'utf8');
  assert.match(helpers, /applyPromptHeight\(/);
  assert.match(helpers, /toggleFold/);
  assert.match(helpers, /foldable: foldState\.foldable, folded: foldState\.folded/);
  assert.match(chat, /composer__fold-toggle/);
  assert.match(chat, /aria-expanded=\{!folded\}/);
  assert.match(chat, /tr\(folded \? 'Show all' : 'Show less'\)/);
});
