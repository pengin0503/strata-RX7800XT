// Feature contracts for the GUIC add-on. Load the ten files once, keeping the original per-feature diagnostics.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { FIXING_STATUS, END_NOTE } from '../server/agent/tool-fix.mjs';

const dir = new URL('../src/locales/', import.meta.url);
const LANGS = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
const cats = Object.fromEntries(LANGS.map(lang => [lang, JSON.parse(readFileSync(new URL(`guic-${lang}.json`, dir), 'utf8'))]));
const en = cats.en;
const frenchPunctuation = /[^  ][;:?!]| [;:?!]/;
const sameInFrench = new Set(['30 minutes', 'code']);
const notice = 'Windows is close to its memory limit (memory plus page file). Strata may stop without a message. Make the Windows page file larger, or choose a shorter context.';
const remaining = '{0} GB of {1} GB are left.';
const picture = 'Strata is still busy with this chat. Add the picture again when it is done.';
const workspace = 'New chat in {0}';
const firstRun = 'Strata checks the files first.';
const move = ['Move to workspace…', 'Move chat to another workspace', 'Workspace', 'Move chat',
  'The chat is listed under this workspace. Its next answer works in that workspace’s folder, unless you chose a folder for this chat.',
  'This chat is still working. Stop it or wait for it to finish, then move it.'];

test('GUIC has its full ten-catalog inventory and real translations, with documented exceptions', () => {
  assert.equal(readdirSync(dir).filter(f => /^guic-[a-z]{2}\.json$/.test(f)).length, LANGS.length);
  assert.ok(Object.keys(en).length >= 24);
  const wrong = [];
  for (const lang of LANGS.slice(1, -1)) { // original all-key check covers zh through fr; individual Hebrew contracts below
    for (const [key, text] of Object.entries(en)) {
      const value = cats[lang][key];
      if (!value || (value === text && key !== 'guic03' && !(lang === 'fr' && sameInFrench.has(text)))) wrong.push(`${lang} ${key}`);
    }
  }
  assert.deepEqual(wrong, [], 'missing or unchanged GUIC translations');
});

test('GUIC features keep their English keys, nonempty texts, slots, punctuation and terminology', () => {
  const groups = [
    ['move chats', move],
    ['connection retry and engine error', ['Strata’s background part has stopped. Close Strata and open it again.',
      'Strata couldn’t read its download list, so it can’t pick an engine yet. Press Try again, or choose another way below.'], { translated: true }],
    ['composer no model', ['No model is loaded. Load one in Models to send this message.'], { translated: true, minLength: 11 }],
    ['connect only', ['Only connect to Strata on another computer', 'Nothing is downloaded. You can add the engine later from the Models page.']],
    ['numbered quotes', ['Number quotes', 'When one message quotes several passages, each gets a number and says who wrote it, so the assistant can tell them apart. Start a line with [1] or [2] to answer one of them.', 'Quote {0} · you', 'Quote {0} · the assistant']],
    ['tool call correction', [FIXING_STATUS, END_NOTE], { translated: true, noHebrew: true }],
    ['new workspace chat', [workspace], { slots: ['{0}'] }],
    ['commit warning', [notice], { french: true }],
    ['commit warning numbers', [remaining], { french: true, slots: ['{0}', '{1}'] }],
    ['busy chat attachment', ['Picture not added', picture], { french: true }],
    ['compaction', ['Room left before older messages are summarized'], { french: true }],
    ['reply width', ['Reply width', 'How wide the text of an answer can be. Tables and code always use the whole width.', 'Wide', 'Full width'], { french: true }],
    ['first run and usage', ['Preparing the model...', 'Checking the model files...', 'Already on this computer', 'Part of the model is already here', firstRun, '30d', '7d'], { french: true }],
    ['helper time limit', ['Helper time limit', 'Stops a helper that keeps working longer than this. Off lets helpers run as long as they need.', '30 minutes', '1 hour', '2 hours',
      'This helper has been working for over 30 minutes.', 'Stopped: it reached the helper time limit.'], { french: true }],
  ];
  const keyFor = text => Object.keys(en).find(key => en[key] === text);
  const wrong = [];
  for (const [feature, texts, rules = {}] of groups) {
    for (const text of texts) {
      const key = keyFor(text);
      if (!key) { wrong.push(`${feature}: missing English key for "${text}"`); continue; }
      for (const lang of rules.noHebrew ? LANGS.slice(0, -1) : LANGS) {
        const value = cats[lang][key];
        const label = `${feature}: ${lang} ${key}`;
        if (typeof value !== 'string' || !value.trim()) { wrong.push(`${label}: missing or empty`); continue; }
        if (rules.translated && lang !== 'en' && value === text) wrong.push(`${label}: still English`);
        if (rules.minLength && value.length < rules.minLength) wrong.push(`${label}: truncated`);
        for (const slot of rules.slots ?? []) if (!value.includes(slot)) wrong.push(`${label}: missing ${slot}`);
        if (rules.french && lang === 'fr' && frenchPunctuation.test(value)) wrong.push(`${label}: French punctuation needs a nonbreaking space`);
      }
    }
  }
  assert.deepEqual(wrong, []);
  assert.match(cats.de[keyFor(END_NOTE)], /\bSie\b/, 'tool correction: German uses Sie');
  assert.match(cats.de[keyFor(workspace)], /^Neuer Chat in \{0\}$/);
  assert.match(cats.de[keyFor(picture)], /Fügen Sie/, 'busy chat attachment: German uses Sie');
  assert.match(cats.de[keyFor(notice)], /Vergrößern Sie/, 'commit warning: German uses Sie');
  assert.match(cats.de[keyFor('Full width')], /^Volle Breite$/);
  assert.match(cats.de[keyFor(firstRun)], /^Strata prüft/);
  assert.notEqual(cats.ja[keyFor('30d')], '30d');
  assert.notEqual(cats.he[keyFor('7d')], '7d');
  assert.equal(cats.fr[keyFor('30d')], '30 j');
  assert.match(cats.de.guic23, /Tool-Aufruf/);
  assert.match(cats.de.guic24, /Tool-Aufrufe/);
  assert.match(cats.de.guic24, /diese Runde/);
  for (const key of ['guic23', 'guic24']) assert.doesNotMatch(cats.de[key], /Werkzeug|Durchgang/, key);
  assert.match(cats.pt.guic24, /interrompeu este turno/);
});
