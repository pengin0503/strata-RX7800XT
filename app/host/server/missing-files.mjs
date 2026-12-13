/**
 * Which files of a model are missing, in words a person can act on (#3478). Control's model list says which required parts of the run
 * config are absent (`missing`: part + file name), and the installer's status says which GGUF files and shards it could not find
 * (`missing_files`, full paths). Together they give the names; the app shows them instead of only "some files are missing".
 */
import { posix } from 'node:path';

const PART_WORDS = Object.assign(Object.create(null), {
  engine: 'the engine program',
  'component:strata-engine': 'the engine program',
  'tokenizer/vocab.json': 'the tokenizer',
  'tokenizer/merges.txt': 'the tokenizer',
  'tokenizer/token_type.json': 'the tokenizer',
});

/** Short readable names, no duplicates, most useful first. */
export function missingNames(controlParts, installerFiles) {
  const names = [];
  const seen = new Set();
  const add = text => {
    const t = String(text ?? '').trim();
    if (t && !seen.has(t)) { seen.add(t); names.push(t); }
  };
  for (const file of Array.isArray(installerFiles) ? installerFiles : []) {
    if (typeof file !== 'string' || !file.trim()) continue;
    const name = posix.basename(file.replace(/\\/g, '/'));
    add(PART_WORDS[name] ?? name);
  }
  for (const item of Array.isArray(controlParts) ? controlParts : []) {
    if (!item || typeof item !== 'object') continue;
    add(PART_WORDS[item.part] ?? PART_WORDS[item.file] ?? item.file ?? item.part);
  }
  return names;
}

/** The error a load or a tune raises for a model that is not whole. Names are in the sentence (at most four) and all of them in `details`. */
export function missingFilesError(model, names) {
  const list = Array.isArray(names) ? names.map(n => String(n ?? '').trim()).filter(Boolean) : [];
  const label = String(model ?? '').trim() || 'this model';
  const shown = list.slice(0, 4).join(', ') + (list.length > 4 ? ` and ${list.length - 4} more` : '');
  const error = new Error(list.length
    ? `Some model files are missing: ${shown}. Use Download / repair to restore them.`
    : 'Some model files are missing. Use Download / repair to restore them.');
  error.details = [list.length ? `Missing for ${label}: ${list.join(', ')}` : `Missing for ${label}: Strata could not tell which files`];
  return error;
}
