import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { SKILLS_REMOVED, archiveSkillFolder } from '../server/skill-files.mjs';
import { createWorkspaceApiRoutes } from '../server/index-routes-workspace.mjs';
import { requestJson } from './helpers/host-json-request.mjs';

test('#7209: archiveSkillFolder moves deleted skills into skills-removed without permanent data loss', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-skill-del-'));
  try {
    const skillDir = join(dir, 'skills', 'custom-helper');
    const removedRoot = join(dir, SKILLS_REMOVED);
    mkdirSync(skillDir, { recursive: true });
    writeFileSync(join(skillDir, 'SKILL.md'), '---\nname: custom-helper\ndescription: "Test."\n---\n\nDo work.\n');
    const archived = archiveSkillFolder(skillDir, removedRoot);
    assert.equal(existsSync(skillDir), false, 'original skill folder removed from active library');
    assert.equal(existsSync(archived), true, 'skill archived to skills-removed');
    assert.ok(readdirSync(archived).includes('SKILL.md'));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('#7209: DELETE /api/skills/:id removes bundled, created, and workspace skills from the library', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-skill-route-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const created = join(dir, 'created'), workspace = join(dir, 'workspace');
  const entries = [
    { id: 'builtin', source: 'bundled' },
    { id: 'already-hidden', source: 'bundled' },
    { id: 'my-note', source: 'created' },
    { id: 'ws-brief', source: 'workspace' },
  ];
  const folders = [join(created, 'note'), join(workspace, 'skills', 'brief')];
  for (const [i, path] of folders.entries()) {
    mkdirSync(path, { recursive: true });
    writeFileSync(join(path, 'SKILL.md'), entries[i + 2].id);
  }
  const saved = { removedSkills: ['already-hidden'], skillPreferences: { 'my-note': {} }, skillEdits: { 'ws-brief': {} } };
  const state = { skillState: entries };
  const route = createWorkspaceApiRoutes({
    state, CREATED_SKILLS: created, WORKSPACE: workspace,
    store: { DATA_DIR: dir, get: () => saved, update: patch => Object.assign(saved, patch) },
    syncAgentSkills() {}, hub: { send() {} },
  });
  for (const [i, { id }] of entries.entries()) {
    const result = await requestJson(route, '/api/skills/' + id, 'DELETE');
    assert.deepEqual(result, entries.slice(i + 1));
    assert.deepEqual(state.skillState, result);
  }
  assert.deepEqual(saved, { removedSkills: ['already-hidden', 'builtin'], skillPreferences: {}, skillEdits: {} });
  for (const path of folders) assert.equal(existsSync(path), false);
  const archives = join(dir, SKILLS_REMOVED);
  const texts = readdirSync(archives).map(name => readFileSync(join(archives, name, 'SKILL.md'), 'utf8'));
  assert.deepEqual(texts.sort(), ['my-note', 'ws-brief'], 'both local skill files were preserved');
  const serverSrc = readFileSync(new URL('../server/index-turns.mjs', import.meta.url), 'utf8');
  const skillsTsx = readFileSync(new URL('../src/screens/Skills.tsx', import.meta.url), 'utf8');
  assert.match(serverSrc, /bundled\.filter\(s => !removed\.has\(s\.id\)\)/);
  assert.doesNotMatch(skillsTsx, /s\.source !== 'bundled' \? <IconBtn name="trash"/, 'every skill row in the library offers Delete');
  assert.match(skillsTsx, /deleteSkill\(target\.id\)/);
  assert.match(skillsTsx, /"Delete skill\?"/);
});
