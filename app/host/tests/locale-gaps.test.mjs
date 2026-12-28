// Shared runtime integration for all catalog-backed UI surfaces. Bundle i18n once.
import test from 'node:test';
import assert from 'node:assert/strict';
import ts from 'typescript';
import { readFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { draftingHint } from '../server/native-settings.mjs';

const languages = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
const LANGS = languages.slice(1);
const read = async name => JSON.parse(await readFile(new URL(`../src/locales/${name}.json`, import.meta.url), 'utf8'));
const [mainCatalog, damaged, tools, tune, fix] = await Promise.all([
  Object.fromEntries(await Promise.all(languages.map(async lang => [lang, await read(lang)]))),
  ...['dmg', 'tools', 'tune', 'fix'].map(async family =>
    Object.fromEntries(await Promise.all(languages.map(async lang => [lang, await read(`${family}-${lang}`)])))),
]);
const built = await build({ stdin: { contents: "export * from './src/lib/i18n';", resolveDir: fileURLToPath(new URL('..', import.meta.url)) }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' } });
const { tr, setTranslationLanguage, loadCatalog } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);
for (const lang of LANGS) await loadCatalog(lang);
const slots = text => [...text.matchAll(/\{\d+\}/g)].map(m => m[0]).sort();
const en = mainCatalog.en;
const main = en;
const neighbours = await Promise.all(['fix-en', 'gui-en', 'sav-en', 'ui-en'].map(read));
const merged = Object.assign({}, main, tune.en, ...neighbours);
const settings = await readFile(new URL('../server/native-settings.mjs', import.meta.url), 'utf8');
const fieldTexts = [...settings.matchAll(/(?:label|group|hint):'([^']{4,})'/g)].map(m => m[1]);
const mention = t => /Draft layer|MTP per request|Recovery|GPU & memory|draft layer/.test(t);

test('Main, Tune, Tools, damaged-chat and Fix keep ordered keys and numbered slots in every locale', () => {
  for (const [family, catalogs] of Object.entries({ main: mainCatalog, tune, tools, damaged, fix })) {
    for (const lang of languages) {
      assert.deepEqual(Object.keys(catalogs[lang]), Object.keys(catalogs.en), `${family}:${lang}`);
      for (const [id, source] of Object.entries(catalogs.en)) {
        const text = catalogs[lang][id];
        const label = `${family}:${lang}:${id}`;
        assert.equal(typeof text, 'string', label);
        const emptyAllowed = family === 'main' && lang === 'zh' && ['s2376', 's2440'].includes(id);
        if (family !== 'fix') assert.ok(text.trim() || emptyAllowed, `${label} is empty`);
        const expected = slots(source).filter(slot =>
          !(family === 'main' && lang !== 'en' && id === 's2463' && slot === '{1}'));
        assert.deepEqual(slots(text), expected, label);
      }
    }
  }
});

test('the damaged-chat ids and texts do not collide with the catalogs they are merged with, and translate through tr()', () => {
  for (const [id, text] of Object.entries(damaged.en)) {
    assert.ok(!(id in merged), id);
    assert.ok(!(text in merged), `already in another catalog: ${text}`);
  }
  for (const l of languages) {
    setTranslationLanguage(l);
    for (const [id, text] of Object.entries(damaged.en)) assert.equal(tr(text), damaged[l][id], `${l}:${id}`);
  }
  setTranslationLanguage('ru');
  assert.equal(tr('Delete {0}.json'.replace('{0}', 's_9ab1cd')), damaged.ru.dmg05.replace('{0}', 's_9ab1cd'));
  setTranslationLanguage('en');
});

test('the ids and texts do not collide with the main or Tune catalogs, and translate through tr()', () => {
  const seen = new Set([...Object.values(main), ...Object.values(tune.en)]);
  for (const [id, text] of Object.entries(tools.en)) {
    assert.ok(!(id in main) && !(id in tune.en), id);
    assert.ok(!seen.has(text), `already in another catalog: ${text}`);
  }
  const first = Object.keys(tools.en)[0];
  for (const l of languages) {
    setTranslationLanguage(l);
    assert.equal(tr(tools.en[first]), tools[l][first], l);
  }
  setTranslationLanguage('de');
  const withName = Object.entries(tools.en).find(([, t]) => t.includes('{0}'));
  const shown = tr(withName[1].replace('{0}', 'files, a.b'));
  assert.equal(shown, tools.de[withName[0]].replace('{0}', 'files, a.b'));
  setTranslationLanguage('en');
});

test('the Tune strings do not collide with the main catalog ids or texts, and translate through tr()', () => {
  const mainTexts = new Set(Object.values(main));
  for (const [id, text] of Object.entries(tune.en)) {
    assert.ok(!(id in main), id);
    assert.ok(!mainTexts.has(text), `already in the main catalog: ${text}`);
  }
  setTranslationLanguage('de');
  assert.equal(tr('Tune this model'), tune.de.tune01);
  assert.equal(tr('about {0} min left', [7]), tune.de.tune03.replace('{0}', '7'));
  assert.equal(tr("+{0}% faster answers, saved as '{1}'", [12, 'IQ3_S 128K']), tune.de.tune10.replace('{0}', '12').replace('{1}', 'IQ3_S 128K'));
  setTranslationLanguage('en');
  assert.equal(tr('Tune this model'), 'Tune this model');
});

test('the Tune dialog shows the answer-changing switch in plain words, off by default, in the simple dialog', async () => {
  const source = await readFile('src/components/NativeTune.tsx', 'utf8');
  const label = 'Allow settings that change answers very slightly (same quality)';
  assert.ok(Object.values(tune.en).includes(label), 'the label is in the catalogs');
  assert.ok(source.includes(`tr("${label}")`));
  assert.match(source, /\[allowSmall, setAllowSmall\] = useState\(false\)/);
  assert.match(source, /type="checkbox" checked=\{allowSmall\}/);
  assert.match(source, /allowSmallDifferences: allowSmall/);
});

test('both live templates of the chat speed pill have English catalog keys', () => {
  assert.ok(Object.values(en).includes('{0}{1} tok/s'), 'the English catalog has no key for "{0}{1} tok/s"');
  assert.ok(Object.values(en).includes('{0}{1} tok/s · last reply'), 'the English catalog has no key for "{0}{1} tok/s · last reply"');
});

test('the speed pill places the number in a translated sentence in every language, never a raw placeholder', () => {
  const PLACE = '\u0001';
  const around = (template, before, number) => { const [head, tail = ''] = tr(template, [before, PLACE]).split(PLACE); return head + number + tail; };
  for (const language of languages) {
    setTranslationLanguage(language);
    for (const template of ['{0}{1} tok/s', '{0}{1} tok/s · last reply']) {
      const out = around(template, '≈ ', '18');
      assert.ok(!out.includes('{'), `${language}: ${out} still holds a raw placeholder`);
      assert.ok(out.includes('18'), `${language}: ${out} does not carry the number`);
    }
  }
  setTranslationLanguage('zh');
  assert.equal(around('{0}{1} tok/s · last reply', '≈ ', '18'), '≈ 18 词元/秒 · 上次回复');
  assert.equal(around('{0}{1} tok/s', '≈ ', '18'), '≈ 18 词元/秒');
  setTranslationLanguage('ja');
  assert.ok(around('{0}{1} tok/s · last reply', '', '71').startsWith('71'), 'Japanese puts the number where its words expect it');
  setTranslationLanguage('ko');
  assert.ok(around('{0}{1} tok/s · last reply', '', '71').includes('토큰/초'), 'Ko translates tok/s');
  setTranslationLanguage('en');
});

test('every text of the engine settings fields that names the draft layer, MTP, or the two groups is translated in all nine languages', async () => {
  const texts = [...new Set(fieldTexts.filter(mention)), draftingHint(1.2), draftingHint(0.8)];
  assert.ok(texts.length >= 6, 'the texts were found');
  for (const l of LANGS) {
    await setTranslationLanguage(l);
    for (const t of texts) {
      const said = tr(t);
      assert.notEqual(said, t, `${l}: still English: ${t.slice(0, 50)}`);
      assert.ok(!/\{\d+\}/.test(said), `${l}: raw slot in ${said.slice(0, 50)}`);
    }
  }
});

test('the drafter size is carried into the sentence, whatever the number', async () => {
  for (const l of LANGS) {
    await setTranslationLanguage(l);
    assert.ok(tr(draftingHint(1.2)).includes('1.2'), `${l} 1.2`);
    assert.ok(tr(draftingHint(0.75)).includes('0.75'), `${l} 0.75`);
  }
});

test('the Monitor "Last:" line is translated with its numbers in place', async () => {
  for (const l of LANGS) {
    await setTranslationLanguage(l);
    const a = tr('Last: 49 tokens at 43.6 tok/s'), b = tr('Last: 49 tokens');
    assert.ok(a.includes('49') && a.includes('43.6') && !a.startsWith('Last'), `${l}: ${a}`);
    assert.ok(b.includes('49') && !b.startsWith('Last'), `${l}: ${b}`);
  }
});

test('every tr("...") literal and every command hint has a key in the English catalog, so no language is stuck in English (#3479)', async () => {
  const known = new Set();
  for (const name of ['en', 'tune-en', 'tools-en', 'fix-en', 'gh-en', 'ui-en', 'engine-en', 'pick-en', 'df2-en', 'upd-en', 'r3-en', 'pic-en', 'gui-en', 'sav-en', 'dmg-en', 'guic-en', 'fixa-en', 'gtui-en']) for (const v of Object.values(await read(name))) known.add(String(v));
  const missing = [];
  const scan = async dir => {
    for (const entry of await readdir(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) { if (entry.name !== 'locales') await scan(path); continue; }
      if (!/\.tsx?$/.test(path)) continue;
      const source = await readFile(path, 'utf8'), sf = ts.createSourceFile(path, source, ts.ScriptTarget.Latest, true, path.endsWith('.tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
      const visit = node => {
        if (ts.isCallExpression(node) && node.expression.getText(sf) === 'tr' && node.arguments[0] && (ts.isStringLiteral(node.arguments[0]) || ts.isNoSubstitutionTemplateLiteral(node.arguments[0]))) {
          const text = node.arguments[0].text.trim();
          if (text && /[a-zA-Z]{2}/.test(text) && !known.has(text)) missing.push(`${path}: ${text}`);
        }
        if (ts.isPropertyAssignment(node) && node.name.getText(sf) === 'hint' && ts.isStringLiteral(node.initializer) && !path.endsWith('chat-showcase.ts')) {
          const text = node.initializer.text.trim();
          if (text && !known.has(text)) missing.push(`${path}: hint ${text}`);
        }
        ts.forEachChild(node, visit);
      };
      visit(sf);
    }
  };
  await scan('src');
  assert.deepEqual(missing, []);
});

test('new GPU, log and local feedback strings resolve through each language, including the dynamic Settings label', () => {
  const strings = [
    'The log was not downloaded', 'Memory unknown', 'Total VRAM', 'Local RLHF (opt-in)',
    'Optional local preference feedback and KLD-gated adapter status. Off by default.',
  ];
  try {
    for (const language of languages.slice(1)) {
      setTranslationLanguage(language);
      for (const text of strings) {
        assert.ok(tr(text).trim());
        assert.notEqual(tr(text), text, language + ': ' + text);
      }
    }
  } finally {
    setTranslationLanguage('en');
  }
});

test('the /plan, /research and /new hints and the four "Open ..." hints are translated (#3479, #3825)', () => {
  for (const language of ['zh', 'ru']) {
    setTranslationLanguage(language);
    for (const hint of ['Have the assistant write a plan first; nothing runs until you approve it', 'Search the web, read the pages and answer with sources', 'Start a new conversation; keep this one'])
      assert.notEqual(tr(hint), hint, `${language}: ${hint}`);
    for (const label of ['Model settings', 'Serving', 'Models', 'Skills']) {
      const hint = tr(`Open ${label}`);
      assert.notEqual(hint, `Open ${label}`, `${language}: ${label} template`);
      assert.ok(!hint.includes(label), `${language}: the label is translated too: ${hint}`);
    }
  }
  setTranslationLanguage('zh');
  assert.equal(tr('Open Skills'), '打开 技能');
  setTranslationLanguage('en');
  assert.equal(tr('Open Skills'), 'Open Skills');
});

test('Japanese drop instructions name the actual browse button and keep the model filename', () => {
  setTranslationLanguage('ja');
  try {
    const button = tr('Browse local file');
    assert.equal(button, 'ファイルを選択');
    const hint = tr('Your browser hid the full path for "{0}". Use Browse local file to load it.', ['試験用.mix']);
    assert.ok(hint.includes('試験用.mix'));
    assert.ok(hint.includes(button));
    assert.match(tr('Use local model files (.gguf, .strata, or .mix)…'), /読み込む.*\.mix/);
  } finally {
    setTranslationLanguage('en');
  }
});
