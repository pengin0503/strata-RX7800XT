/**
 * Skills on disk, for the app and for the agent.
 *
 * The app keeps the skills a person writes in its own folder (`<data>/skills/<id>/SKILL.md`). The agent (the Harness) finds skills by scanning
 * folders of `<name>/SKILL.md` files whose frontmatter has a kebab-case `name` and a `description`. So the app also writes the whole current
 * list (bundled, written, added, edited, switched on or off) into one folder the Harness is told to scan (`materializeSkills`), every time
 * anything changes. The Harness watches that folder, so a skill saved in the app is there for the next message without a restart.
 */
import { copyFileSync, cpSync, existsSync, lstatSync, mkdirSync, readFileSync, readdirSync, realpathSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve, sep } from 'node:path';

/** The note a skill's agent folder keeps of the files it copied from the skill's own folder, so a file taken out there is taken out here too (#6245). */
const COPIED = '.strata-copied.json';
export const SKILL_EXTRAS_LIMITS = { files: 500, bytes: 64 * 1024 * 1024, depth: 6, file: 16 * 1024 * 1024 };
let atomicSeq = 0;

function atomicWriteFileSync(filePath, content) {
  const tmp = `${filePath}.tmp-${process.pid}-${++atomicSeq}`;
  try {
    writeFileSync(tmp, content, 'utf8');
    renameSync(tmp, filePath);
  } catch (err) {
    try { rmSync(tmp, { force: true }); } catch { /* ignore cleanup error */ }
    throw err;
  }
}

/**
 * A skill's instructions refer to its own files ("run scripts/build.py", "use the template in assets/"). The agent reads `<agent skills>/<name>/`, so those
 * files go there beside the SKILL.md (#6245): every file under `from` except the SKILL.md at its top, in the same places. Not followed: links, folders whose
 * name starts with a dot, node_modules; not copied past the limits (500 files, 64 MB, 6 levels, 16 MB a file). A file that is already there with the same
 * size and a newer or equal time is left alone (the agent treats every write as a change); a file the person took out of the skill is taken out here.
 * @returns {string[]} the relative paths now copied
 */
export function copySkillExtras(from, to, limits = SKILL_EXTRAS_LIMITS) {
  if (typeof from !== 'string' || typeof to !== 'string' || from.includes('\0') || to.includes('\0')) return [];
  const rawLimits = limits && typeof limits === 'object' ? limits : {};
  const lim = {
    files: Number.isFinite(rawLimits.files) && rawLimits.files >= 0 ? rawLimits.files : SKILL_EXTRAS_LIMITS.files,
    bytes: Number.isFinite(rawLimits.bytes) && rawLimits.bytes >= 0 ? rawLimits.bytes : SKILL_EXTRAS_LIMITS.bytes,
    depth: Number.isFinite(rawLimits.depth) && rawLimits.depth >= 0 ? rawLimits.depth : SKILL_EXTRAS_LIMITS.depth,
    file: Number.isFinite(rawLimits.file) && rawLimits.file >= 0 ? rawLimits.file : SKILL_EXTRAS_LIMITS.file,
  };
  const toRoot = resolve(to);
  const found = [];
  let bytes = 0;
  const walk = (dir, rel, depth) => {
    if (depth > lim.depth) return;
    let entries;
    try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return; }
    for (const entry of entries) {
      if (found.length >= lim.files) return;
      const name = entry.name, relative = rel ? `${rel}/${name}` : name;
      if (!rel && name.toLowerCase() === 'skill.md') continue;
      if (entry.isDirectory()) {
        if (name.startsWith('.') || name === 'node_modules') continue;
        walk(join(dir, name), relative, depth + 1);
      } else if (entry.isFile() && !name.startsWith('.')) {
        let size;
        try { size = statSync(join(dir, name)).size; } catch { continue; }
        if (size > lim.file || bytes + size > lim.bytes) continue;
        bytes += size;
        found.push(relative);
      }
    }
  };
  walk(from, '', 0);
  const isSafeTarget = (target) => {
    if (!target.startsWith(toRoot + sep)) return false;
    try {
      const st = lstatSync(target);
      if (st.isSymbolicLink()) return false;
    } catch { /* target does not exist yet */ }
    if (!existsSync(toRoot)) return true;
    let realToRoot;
    try { realToRoot = realpathSync(toRoot); } catch { return false; }
    const realToPrefix = realToRoot.endsWith(sep) ? realToRoot : realToRoot + sep;
    let probe = dirname(target);
    while (!existsSync(probe)) {
      const parent = dirname(probe);
      if (parent === probe) break;
      probe = parent;
    }
    try {
      const realProbe = realpathSync(probe);
      if (realProbe !== realToRoot && !realProbe.startsWith(realToPrefix)) return false;
    } catch { return false; }
    return true;
  };
  for (const relative of found) {
    const parts = relative.split('/');
    const source = join(from, ...parts);
    const target = resolve(toRoot, ...parts);
    if (!isSafeTarget(target)) continue;
    let current = false;
    try {
      const targetLstat = lstatSync(target);
      if (targetLstat.isSymbolicLink()) continue;
      const a = statSync(source);
      current = a.size === targetLstat.size && targetLstat.mtimeMs >= a.mtimeMs;
    } catch { /* not there yet */ }
    if (!current) { mkdirSync(dirname(target), { recursive: true }); copyFileSync(source, target); }
  }
  let before = [];
  try { before = JSON.parse(readFileSync(join(to, COPIED), 'utf8')); } catch { /* the first copy */ }
  const now = new Set(found);
  for (const relative of Array.isArray(before) ? before : []) {
    if (typeof relative !== 'string' || !relative || now.has(relative) || relative.includes('\0') || relative.includes('\\')) continue;
    const target = resolve(toRoot, ...relative.split('/'));
    if (isSafeTarget(target)) rmSync(target, { force: true });
  }
  const note = JSON.stringify(found);
  let same = false; try { same = readFileSync(join(to, COPIED), 'utf8') === note; } catch { /* not there yet */ }
  if (!same) atomicWriteFileSync(join(to, COPIED), note);
  return found;
}

/** The kebab-case name the Harness requires, from what a person typed ("Directory opener" -> "directory-opener"). */
export function skillSlug(name) {
  return String(name ?? '').toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60);
}

const yamlText = value => JSON.stringify(String(value ?? '').replace(/\s+/g, ' ').trim());

/** `SKILL.md` text: the frontmatter the Harness reads, then the instructions. */
export function skillFileText({ name, title = null, description, body, hidden = false }) {
  return `---\nname: ${skillSlug(name)}\n${title ? `title: ${yamlText(title)}\n` : ''}description: ${yamlText(description || name)}\n${hidden ? 'disable-model-invocation: true\n' : ''}---\n\n${String(body ?? '').trim()}\n`;
}

/** Name, description and instructions out of a SKILL.md (frontmatter optional). */
export function parseSkillFile(text) {
  const raw = String(text ?? '').replace(/^﻿/, '').replace(/\r\n/g, '\n');
  const m = /^---\n([\s\S]*?)\n---\n?/.exec(raw);
  if (!m) return { name: null, title: null, description: null, body: raw.trim() };
  const field = key => {
    const line = new RegExp(`^${key}:\\s*(.*)$`, 'mi').exec(m[1])?.[1]?.trim();
    if (line === undefined) return null;
    if (line.startsWith("'") && line.endsWith("'") && line.length >= 2) {
      return line.slice(1, -1).replace(/''/g, "'");
    }
    try {
      if (line.startsWith('"')) {
        const parsed = JSON.parse(line);
        return typeof parsed === 'string' ? parsed : line;
      }
    } catch { /* plain scalar */ }
    return line;
  };
  return { name: field('name'), title: field('title'), description: field('description'), body: raw.slice(m[0].length).trim() };
}

/** Where a skill written in the app lives, and writing it there. */
export function writeCreatedSkill(root, { name, description, body }) {
  const id = skillSlug(name);
  if (!id) throw new Error('Give the skill a name with letters or numbers in it.');
  const dir = join(root, id);
  if (existsSync(dir)) throw new Error(`You already have a skill called "${id}". Choose another name, or edit the one you have.`);
  mkdirSync(dir, { recursive: true });
  atomicWriteFileSync(join(dir, 'SKILL.md'), skillFileText({ name: id, title: String(name).trim(), description, body }));
  return id;
}

/**
 * Make `root` hold exactly the skills the agent may use: one folder each, a SKILL.md with frontmatter. A skill switched off is written
 * with `disable-model-invocation` (the agent does not offer it). Folders of skills that are gone are moved to `skills-removed` next to `root`, but only
 * folders Strata wrote (named in `.strata-skills.json`, or holding `.strata-copied.json`): a folder the person put in `root` is never removed, and a
 * skill whose name it shares is written under another name (#6857). Only this folder is touched.
 * A skill that comes from a folder of its own (`folders`: skill id -> that folder) brings the rest of the folder along (`copySkillExtras`).
 * @param {string} root
 * @param {Array<{id: string, name: string, description?: string, body?: string, enabled?: boolean}>} skills
 * @param {Map<string, string>|Record<string, string>} [folders]
 */
export function materializeSkills(root, skills, folders = {}) {
  const folderOf = id => (folders instanceof Map ? folders.get(id) : (folders && Object.hasOwn(folders, id) ? folders[id] : undefined));
  mkdirSync(root, { recursive: true });
  const manifest = readOwned(root);
  const keep = new Set();
  for (const s of Array.isArray(skills) ? skills : []) {
    if (!s || typeof s !== 'object') continue;
    const slug = skillSlug(String(s.id ?? '').replace(/^(?:ws|my)-/, '') || s.name);
    if (!slug || !s.body?.trim()) continue;
    let unique = slug, n = 2;
    // A folder the person put here by hand is theirs: a skill with the same name goes under another name instead of over it (#6857).
    while (keep.has(unique) || isForeign(root, unique, manifest)) unique = `${slug}-${n++}`;
    keep.add(unique);
    const dir = join(root, unique);
    mkdirSync(dir, { recursive: true });
    const triggerList = Array.isArray(s.triggers) ? s.triggers.map(t => String(t ?? '').trim()).filter(Boolean).slice(0, 6) : [];
    const baseDesc = `${s.name}. ${s.description ?? ''}`.trim();
    const baseDescLower = baseDesc.toLowerCase();
    const extraTriggers = triggerList.filter(t => !baseDescLower.includes(t.toLowerCase()));
    const fullDesc = extraTriggers.length ? `${baseDesc} (Triggers: ${extraTriggers.join(', ')})` : baseDesc;
    const text = skillFileText({ name: unique, description: fullDesc, body: s.body, hidden: s.enabled === false });
    const file = join(dir, 'SKILL.md');
    // Only a changed skill is rewritten: the agent watches this folder and treats every write as a change to its list.
    let same = false; try { same = readFileSync(file, 'utf8') === text; } catch { /* not there yet */ }
    if (!same) atomicWriteFileSync(file, text);
    const from = folderOf(s.id);
    if (from) { try { copySkillExtras(from, dir); } catch (e) { console.warn(`skills · could not copy the files of "${unique}":`, e.message); } }
  }
  // Only a folder Strata wrote is ever taken away, and it is moved aside, not deleted (#6857). Everything else in this folder is the person's.
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    if (!entry.isDirectory() || keep.has(entry.name) || !isOwned(root, entry.name, manifest)) continue;
    try { moveAside(root, entry.name); } catch (e) { console.warn(`skills · could not move the folder of the removed skill "${entry.name}" aside; it stays:`, e.message); }
  }
  const kept = [...keep];
  writeOwned(root, kept);
  return kept;
}

/** The note the agent skills folder keeps of the folders Strata wrote in it. Not a folder, so the agent's scan skips it. */
const OWNED = '.strata-skills.json';
/** Where a removed skill's folder goes: next to the agent skills folder, outside what the agent scans. */
export const SKILLS_REMOVED = 'skills-removed';
export const KEEP_ARCHIVED_SKILLS = 40;
export const MAX_ARCHIVED_SKILLS_BYTES = 128 * 1024 * 1024;
const LOOKS_WRITTEN_RE = /^---\nname: [^\n]*\n(?:title: "[^\n]*"\n)?description: "[^\n]*"\n(?:disable-model-invocation: true\n)?---\n\n/;

function directoryBytes(root, depth = 0) {
  if (depth > 16) return 0;
  let total = 0;
  let entries;
  try { entries = readdirSync(root, { withFileTypes: true }); } catch { return 0; }
  for (const entry of entries) {
    const full = join(root, entry.name);
    if (entry.isDirectory()) total += directoryBytes(full, depth + 1);
    else if (entry.isFile()) {
      try { total += statSync(full).size; } catch { /* ignore */ }
    }
  }
  return total;
}

/** The folder names Strata wrote here the last time, or null when there is no note yet (a folder from 0.2.20 or older). */
function readOwned(root) {
  try {
    const note = JSON.parse(readFileSync(join(root, OWNED), 'utf8'));
    if (note && typeof note === 'object' && !Array.isArray(note) && Array.isArray(note.folders)) {
      return new Set(note.folders.filter(name => typeof name === 'string' && name && !/[\\/\0]/.test(name) && name !== '.' && name !== '..'));
    }
  } catch { /* no note yet, or one that cannot be read */ }
  return null;
}

function writeOwned(root, names) {
  const note = JSON.stringify({ folders: [...names].sort() });
  let same = false; try { same = readFileSync(join(root, OWNED), 'utf8') === note; } catch { /* not there yet */ }
  if (!same) atomicWriteFileSync(join(root, OWNED), note);
}

/** A folder Strata made: named in the note, or holding the copy note of `copySkillExtras` (every folder 0.2.20 wrote for a skill that has a folder of its own). */
function isOwned(root, name, manifest) {
  return Boolean(manifest?.has(name)) || existsSync(join(root, name, COPIED));
}

/** What `skillFileText` writes: a frontmatter of name, optional title, a quoted description, optional hidden flag, then the body. */
function looksWritten(root, name) {
  try {
    const text = readFileSync(join(root, name, 'SKILL.md'), 'utf8');
    return text.startsWith(`---\nname: ${name}\n`) && LOOKS_WRITTEN_RE.test(text);
  } catch { return false; }
}

/** A folder at `name` that Strata did not make. Folders from before the note existed that look like what Strata writes are taken for its own once, so an upgrade does not leave a twin. */
function isForeign(root, name, manifest) {
  if (!existsSync(join(root, name))) return false;
  if (isOwned(root, name, manifest)) return false;
  return !(manifest === null && looksWritten(root, name));
}

/** Move a user-created or workspace skill folder into `skills-removed/<name>-<time>` (#7209). */
export function archiveSkillFolder(sourceDir, removedRoot, opts) {
  if (typeof sourceDir !== 'string' || typeof removedRoot !== 'string' || sourceDir.includes('\0') || removedRoot.includes('\0')) {
    throw new TypeError('Invalid skill archive path.');
  }
  const { maxCount: rawMaxCount = KEEP_ARCHIVED_SKILLS, maxBytes: rawMaxBytes = MAX_ARCHIVED_SKILLS_BYTES } = opts && typeof opts === 'object' ? opts : {};
  const parsedMaxCount = Number(rawMaxCount);
  const parsedMaxBytes = Number(rawMaxBytes);
  const maxCount = Number.isFinite(parsedMaxCount) && parsedMaxCount >= 0 ? Math.floor(parsedMaxCount) : KEEP_ARCHIVED_SKILLS;
  const maxBytes = Number.isFinite(parsedMaxBytes) && parsedMaxBytes >= 0 ? parsedMaxBytes : MAX_ARCHIVED_SKILLS_BYTES;
  const cleanName = basename(sourceDir).replace(/[^\p{L}\p{N}._-]/gu, '-').replace(/^\.+/, '').replace(/^-+|-+$/g, '').slice(0, 64) || 'skill';
  mkdirSync(removedRoot, { recursive: true });
  const to = join(removedRoot, `${cleanName}-${new Date().toISOString().replace(/[-:.TZ]/g, '').slice(0, 14)}-${Math.random().toString(36).slice(2, 6)}`);
  try { renameSync(sourceDir, to); } catch {
    cpSync(sourceDir, to, { recursive: true, verbatimSymlinks: true });
    rmSync(sourceDir, { recursive: true, force: true });
  }
  try {
    const entries = readdirSync(removedRoot, { withFileTypes: true })
      .filter(e => e.isDirectory())
      .map(e => {
        const full = join(removedRoot, e.name);
        let mtimeMs = 0;
        try { mtimeMs = statSync(full).mtimeMs; } catch { /* ignore */ }
        return { name: e.name, full, mtimeMs };
      })
      .sort((a, b) => a.mtimeMs - b.mtimeMs || a.name.localeCompare(b.name));
    while (entries.length > maxCount) {
      const gone = entries.shift();
      rmSync(gone.full, { recursive: true, force: true });
    }
    const sized = entries.map(e => ({ ...e, bytes: directoryBytes(e.full) }));
    let totalBytes = sized.reduce((sum, e) => sum + e.bytes, 0);
    while (sized.length > 0 && totalBytes > maxBytes) {
      const oldest = sized.shift();
      rmSync(oldest.full, { recursive: true, force: true });
      totalBytes -= oldest.bytes;
    }
  } catch { /* the backups are a convenience */ }
  return to;
}

/** Move a folder Strata wrote out of the scanned folder into `skills-removed/<name>-<time>`, so a skill whose source went missing for a moment can be put back. */
function moveAside(root, name) {
  archiveSkillFolder(join(root, name), join(dirname(root), SKILLS_REMOVED));
}
