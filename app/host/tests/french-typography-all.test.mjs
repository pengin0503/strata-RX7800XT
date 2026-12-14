// French typography in EVERY French catalog (the main one, each add-on family and the web page): a no-break space before ; : ? ! and inside « ».
// The locale generators had NBSP = " " (a plain space, so their French rule changed nothing): 49 strings in df2, dmg, engine, fix, gui, guic, pic,
// pick, r3, sav, ui and upd kept a plain space. The main and the first add-on families also guard glued punctuation and apostrophes.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const APP = join(here, '..', 'src', 'locales');
const WEB = join(here, '..', '..', '..', 'terminal', 'serve', 'web', 'locales');
const files = [...readdirSync(APP).filter(f => /(^|-)fr\.json$/.test(f)).map(f => join(APP, f)), join(WEB, 'fr.json')];

const strictFiles = new Map(['fr', 'fix-fr', 'tune-fr', 'tools-fr'].map(name => [join(APP, name + '.json'), name.replace(/fr$/, 'en') + '.json']));
const PLAIN = /(?<=\S) [;:?!]|« (?=\S)|(?<=\S) »/;

test('no French string keeps a plain space before ; : ? ! or inside « »', () => {
  assert.ok(files.length >= 15, `French catalogs found (${files.length})`);
  const wrong = [];
  for (const file of files) {
    const catalog = JSON.parse(readFileSync(file, 'utf8'));
    const english = strictFiles.has(file) ? JSON.parse(readFileSync(join(APP, strictFiles.get(file)), 'utf8')) : null;
    for (const [key, value] of Object.entries(catalog)) {
      if (english && value !== english[key] && typeof value === 'string') {
        if (/[A-Za-zÀ-ÿ\)\]\d%] [?!;:]/.test(value) && !/https?:|\d:\d/.test(value)) wrong.push(`${file}:${key}: plain space`);
        if (/[A-Za-zÀ-ÿ\)\]\d%][?!;]/.test(value)) wrong.push(`${file}:${key}: glued punctuation`);
        if (/[A-Za-zÀ-ÿ]'[A-Za-zÀ-ÿ{]/.test(value)) wrong.push(`${file}:${key}: straight apostrophe`);
      }
      for (const text of typeof value === 'string' ? [value] : Object.values(value)) {
        if (PLAIN.test(text)) wrong.push(`${file.slice(file.lastIndexOf('locales'))}:${key}`);
      }
    }
  }
  assert.deepEqual(wrong, []);
});
