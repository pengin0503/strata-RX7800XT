// Catalog integrity for App Host and the engine web UI. Parse each file once per run, then check independent invariants.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const APP = join(here, '..', 'src', 'locales');
const WEB = join(here, '..', '..', '..', 'terminal', 'serve', 'web', 'locales');
const LANGS = ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
const load = file => JSON.parse(readFileSync(file, 'utf8'));

/** family -> { lang -> parsed catalog }: app:main (en.json ...), app:<fam> (<fam>-en.json ...), web (serve/web/locales). */
function catalogs(appDir = APP, webDir = WEB) {
  const out = new Map();
  for (const f of readdirSync(appDir)) {
    const m = /^(?:(.+)-)?([a-z]{2})\.json$/.exec(f);
    if (!m) continue;
    const fam = `app:${m[1] ?? 'main'}`;
    if (!out.has(fam)) out.set(fam, {});
    out.get(fam)[m[2]] = load(join(appDir, f));
  }
  const web = {};
  for (const f of readdirSync(webDir)) { const m = /^([a-z]{2})\.json$/.exec(f); if (m) web[m[1]] = load(join(webDir, f)); }
  out.set('web', web);
  return out;
}

/** English running text: three words in a row, written as words of a sentence ("Delete chat file"). Product names ("OpenAI Chat
 * Completions"), paths, commands, units and single words may stay as they are. */
function isSentence(text) {
  return /(?:^|[^A-Za-z])[A-Za-z][a-z]+(?:['’][a-z]+)? [a-z]{2,} [a-z]{2,}/.test(String(text).replace(/\{[A-Za-z0-9_.]+\}/g, ' '));
}

/** The printf markers of a value (%s, %d, %1$s, %%), sorted. */
function printfMarkers(text) {
  return [...String(text).matchAll(/%(?:\d+\$)?[sdif%]/g)].map(m => m[0]).sort().join(' ');
}

/** The plural categories a language uses for the whole numbers 0..10000 (the web page counts chats, messages, tool calls). */
function integerCategories(lang) {
  const rules = new Intl.PluralRules(lang), seen = new Map();
  for (let n = 0; n <= 10000; n++) { const c = rules.select(n); if (!seen.has(c)) seen.set(c, new Set()); if (seen.get(c).size < 3) seen.get(c).add(n); }
  return seen; // category -> a few numbers it covers
}

const families = catalogs();
const values = entry => typeof entry === 'string' ? [entry] : Object.values(entry ?? {}).filter(v => typeof v === 'string');

test('the helpers', () => {
  assert.equal(isSentence('Delete chat file'), true);
  assert.equal(isSentence('{0}{1} tok/s'), false);
  assert.equal(isSentence('Qwen · IQ2_M'), false);
  assert.equal(isSentence('OpenAI Chat Completions'), false);
  assert.equal(isSentence('Documents / Strata / Models'), false);
  assert.equal(isSentence('-y @modelcontextprotocol/server-filesystem /your/folder'), false);
  assert.equal(isSentence("Don't stop now"), true);
  assert.equal(printfMarkers('%s of %d'), '%d %s');
  assert.deepEqual([...integerCategories('ru').keys()].sort(), ['few', 'many', 'one']);
  assert.deepEqual([...integerCategories('ja').keys()], ['other']);
  assert.deepEqual([...integerCategories('fr').get('one')], [0, 1]);
});

test('every catalog family has every language with exactly the keys of its English catalog', () => {
  const fams = families;
  assert.ok(fams.size >= 10, `catalog families found (${fams.size})`);
  const wrong = [];
  for (const [fam, cats] of fams) {
    assert.ok(cats.en, `${fam} has an English catalog`);
    const en = Object.keys(cats.en);
    for (const lang of LANGS) {
      if (!cats[lang]) { wrong.push(`${fam} ${lang}: no catalog`); continue; }
      const have = new Set(Object.keys(cats[lang]));
      for (const k of en) if (!have.has(k)) wrong.push(`${fam} ${lang}: missing ${k}`);
      for (const k of have) if (!(k in cats.en)) wrong.push(`${fam} ${lang}: ${k} is not in English`);
    }
  }
  assert.deepEqual(wrong, []);
});

test('no translation is still the English sentence', () => {
  const left = [];
  for (const [fam, cats] of families) {
    for (const [k, enEntry] of Object.entries(cats.en)) {
      const enText = typeof enEntry === 'string' ? enEntry : enEntry?.other;
      if (!isSentence(enText)) continue;
      for (const lang of LANGS) for (const v of values(cats[lang]?.[k])) if (values(enEntry).includes(v)) left.push(`${fam} ${lang} ${k}: ${v}`);
    }
  }
  assert.deepEqual(left, []);
});

test('the web page has every plural form a language uses for whole numbers, each keeping {n}', () => {
  const web = families.get('web'), wrong = [];
  const categories = new Map(LANGS.map(lang => [lang, integerCategories(lang)]));
  for (const [k, enEntry] of Object.entries(web.en)) {
    if (typeof enEntry === 'string') continue;
    const slotsOf = t => [...String(t).matchAll(/\{[A-Za-z0-9_]+\}/g)].map(m => m[0]).sort().join(' ');
    const want = slotsOf(enEntry.other);
    for (const lang of LANGS) {
      const entry = web[lang]?.[k];
      if (!entry || typeof entry !== 'object') { wrong.push(`${lang} ${k}: not a plural`); continue; }
      for (const [cat, numbers] of categories.get(lang)) {
        const text = entry[cat];
        if (typeof text !== 'string') { wrong.push(`${lang} ${k}: no '${cat}' form (used for ${[...numbers].join(', ')})`); continue; }
        // a form for 1 alone ("one" in English, French, ...) may say the number in words ("le message"); any other form shows the count
        const onlyOne = [...numbers].every(n => n <= 1);
        if (slotsOf(text) !== want && !(onlyOne && want.split(' ').filter(s => s !== '{n}').join(' ') === slotsOf(text))) wrong.push(`${lang} ${k} ${cat}: [${want}] vs [${slotsOf(text)}]`);
      }
    }
  }
  assert.deepEqual(wrong, []);
});

const strings = obj => Object.entries(obj).filter(([, v]) => typeof v === 'string');

/** The placeholders and markup tags in a value, sorted, as one comparable string. */
function slots(text) {
  return [...String(text).matchAll(/\{[A-Za-z0-9_.]+\}|<\/?[A-Za-z][A-Za-z0-9-]*[^>]*>/g)].map(m => m[0].replace(/\s+/g, ' ')).sort().join(' ');
}

/** English plural endings are filled in as a placeholder glued to a word ("{0} file{1} skipped", {1} = "s" or ""); a language that
 * says the plural its own way leaves that one out. Only such a glued placeholder may be missing; nothing may be added. */
function withoutPluralSuffix(text) {
  return String(text).replace(/(?<=[A-Za-z])\{\d+\}(?![A-Za-z0-9])/g, '');
}

test('the slot reader finds placeholders and tags, in any order', () => {
  assert.equal(slots('Delete {0}.json'), '{0}');
  assert.equal(slots('{1} von {0}'), slots('{0} of {1}'));
  assert.equal(slots('Branch of {title}'), '{title}');
  assert.equal(slots('Press <b>Run</b>'), '</b> <b>');
  assert.notEqual(slots('{0}{1} tok/s'), slots('{0} tok/s'));
  assert.equal(slots(withoutPluralSuffix('{0} file{1} skipped.')), '{0}', 'an English plural ending may be left out');
  assert.equal(slots(withoutPluralSuffix('{0}{1} tok/s')), '{0} {1}', 'a value placeholder is never a plural ending');
});

test('no catalog value still carries a [DRAFT] marker', () => {
  const left = [];
  for (const [fam, catalogsByLang] of families) {
    for (const [lang, catalog] of Object.entries(catalogsByLang)) {
      for (const [k, v] of strings(catalog)) if (/\[DRAFT\]/i.test(v)) left.push(`${fam} ${lang} ${k}`);
    }
  }
  assert.deepEqual(left, []);
});

// The keys of the 0.2.16 pass (GUI-1116 and GUI-B-1116): each language has a real translation, not the English text, unless the English
// is only placeholders and a unit the catalog keeps as is ("tok/s", as at "at {0} tok/s").
const PASS = {
  'app:main': ['s9039', 's9040', 's9041', 's9042', 's9043', 's9044', 's9045', 's9046', 's9047', 's9048', 's9049', 's9050', 's9051', 's9101'],
  'app:dmg': ['dmg01', 'dmg02', 'dmg03', 'dmg04', 'dmg05', 'dmg06', 'dmg07', 'dmg08', 'dmg09', 'dmg10', 'dmg11'],
  'app:fix': ['fx86'],
  web: ['header.github'],
};
const wordsOf = text => String(text).replace(/\{[A-Za-z0-9_.]+\}/g, '').replace(/\btok\/s\b/g, '').replace(/[^\p{L}]+/gu, '');

test('the keys of the 0.2.16 translation pass are translated in every language', () => {
  const fams = families;
  const english = [];
  let seen = 0;
  for (const [fam, keys] of Object.entries(PASS)) {
    const files = fams.get(fam);
    if (!files) continue;
    const en = files.en;
    for (const k of keys) {
      if (typeof en[k] !== 'string') continue; // a key of the other lane's branch, until the branches meet
      for (const lang of LANGS) {
        const v = files[lang][k];
        assert.equal(typeof v, 'string', `${fam} ${lang} ${k} exists`);
        seen++;
        if (v === en[k] && wordsOf(en[k]) !== '') english.push(`${fam} ${lang} ${k}`);
      }
    }
  }
  assert.ok(seen >= 25 * LANGS.length, `the pass keys were found (${seen} values)`);
  assert.deepEqual(english, []);
});

test('translations keep printf markers, placeholders and tags in each catalog', () => {
  assert.ok(families.size >= 10, `catalog families found (${families.size})`);
  const wrong = [];
  for (const [fam, cats] of families) {
    assert.ok(cats.en, `${fam} has an English catalog`);
    for (const [key, enEntry] of Object.entries(cats.en)) {
      const flat = typeof enEntry === 'string';
      const markers = printfMarkers(flat ? enEntry : enEntry?.other);
      const wanted = flat ? slots(enEntry) : null;
      const withoutSuffix = flat ? slots(withoutPluralSuffix(enEntry)) : null;
      for (const lang of LANGS) {
        const entry = cats[lang]?.[key];
        for (const translated of values(entry)) {
          const found = printfMarkers(translated);
          if (found !== markers) wrong.push(`${fam} ${lang} ${key}: printf [${markers}] vs [${found}]`);
        }
        // The original tag/slot contract applies to flat strings. Object-valued web plurals
        // still get their separate, category-aware check above, including the singular exception.
        if (!flat || typeof entry !== 'string') continue;
        const found = slots(entry);
        if (found !== wanted && found !== withoutSuffix) wrong.push(`${fam} ${lang} ${key}: slots [${wanted}] vs [${found}]`);
      }
    }
  }
  assert.deepEqual(wrong, []);
});
