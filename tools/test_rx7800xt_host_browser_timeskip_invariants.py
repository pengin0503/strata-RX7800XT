#!/usr/bin/env python3
"""Invariants and Node ESM behavioral tests for Desktop Web/Browser & Time-Skip modules.

Covers:
  - app/host/server/visual-browser.mjs
  - app/host/server/visual-browser-snapshot.mjs
  - app/host/server/timeskip.mjs
  - app/host/server/timeskip-fork.mjs
"""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = ROOT / "app" / "host" / "server"
OWNED_MODULES = (
    "visual-browser.mjs",
    "visual-browser-snapshot.mjs",
    "timeskip.mjs",
    "timeskip-fork.mjs",
)


class HostBrowserTimeskipInvariantsTest(unittest.TestCase):
    _BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';
import { readFileSync as __readFileSync } from 'node:fs';
import { join as __join } from 'node:path';

const __targetDir = process.argv[1];
const __ownedModules = JSON.parse(process.argv[2]);
const __results = {
  syntax: {},
  esm_runtime: { ok: false, error: null },
};

for (const __name of __ownedModules) {
  const __fullPath = __join(__targetDir, __name);
  try {
    const __code = __readFileSync(__fullPath, 'utf8');
    new vm.SourceTextModule(__code, { identifier: __fullPath });
    __results.syntax[__name] = { ok: true, error: null };
  } catch (__err) {
    __results.syntax[__name] = {
      ok: false,
      error: __err && __err.stack ? __err.stack : String(__err),
    };
  }
}

try {
  const serverDir = process.argv[1];
  const modUrl = name => pathToFileURL(`${serverDir}/${name}`).href;

  const snapMod = await import(modUrl('visual-browser-snapshot.mjs'));
  const browserMod = await import(modUrl('visual-browser.mjs'));
  const tsMod = await import(modUrl('timeskip.mjs'));
  const forkMod = await import(modUrl('timeskip-fork.mjs'));

  const scratch = mkdtempSync(join(tmpdir(), 'strata-r54-s3-test-'));

  try {
    // -------------------------------------------------------------------------
    // 1. visual-browser-snapshot.mjs
    // -------------------------------------------------------------------------
    {
      const expectedExports = [
        'DESIGN_AUDIT_EXPRESSION',
        'SNAPSHOT_EXPRESSION',
        'formatDesignAuditForModel',
        'formatSnapshotForModel',
        'renderSearchResultsHtml',
        'resolveRefExpression',
      ].sort();
      assert.deepEqual(Object.keys(snapMod).sort(), expectedExports);

      // Verify browser expressions parse cleanly as valid JS
      new Function(`return (${snapMod.SNAPSHOT_EXPRESSION});`);
      new Function(`return (${snapMod.DESIGN_AUDIT_EXPRESSION});`);
      new Function(`return (${snapMod.resolveRefExpression('@e42')});`);

      assert.equal(snapMod.resolveRefExpression(''), '(() => null)()');
      assert.equal(snapMod.resolveRefExpression('@@@!!!'), '(() => null)()');
      assert.ok(snapMod.resolveRefExpression('@e7_foo!').includes('[data-strata-ref="e7_foo"]'));

      assert.equal(snapMod.formatSnapshotForModel(null), 'No page is open.');
      const formattedSnap = snapMod.formatSnapshotForModel(
        {
          title: 'Demo',
          url: 'https://example.com',
          viewport: { width: 1280, height: 800, scrollY: 120, docHeight: 2400 },
          elements: [
            {
              ref: 'e1',
              role: 'textbox',
              name: 'Search',
              placeholder: 'Type here',
              inViewport: true,
              rect: { x: 10, y: 20, width: 200, height: 32 },
            },
            {
              ref: 'e2',
              role: 'checkbox',
              name: 'Agree',
              checked: false,
              disabled: true,
              inViewport: false,
              rect: { x: 10, y: 900, width: 16, height: 16 },
            },
            {
              ref: 'e3',
              role: 'link',
              name: 'Docs',
              href: 'https://example.com/docs',
              inViewport: true,
              rect: { x: 50, y: 60, width: 80, height: 24 },
            },
            null,
          ],
          excerpt: 'Hello world',
        },
        ['e1', 'e2', 'e3', 'e4', 'e5'],
      );
      assert.ok(formattedSnap.includes('Page: Demo'));
      assert.ok(formattedSnap.includes('Console errors (5): e2 | e3 | e4 | e5'));
      assert.ok(formattedSnap.includes('@e1 textbox "Search" placeholder="Type here" (10,20 200x32)'));
      assert.ok(formattedSnap.includes('@e2 checkbox "Agree" [disabled] [unchecked] (10,900 16x16) [offscreen]'));
      assert.ok(formattedSnap.includes('@e3 link "Docs" -> https://example.com/docs (50,60 80x24)'));
      assert.ok(formattedSnap.includes('Hello world'));

      assert.equal(snapMod.formatDesignAuditForModel(null), 'Could not audit page design.');
      const cleanAudit = snapMod.formatDesignAuditForModel({
        viewport: { width: 1280, height: 800, docWidth: 1280, docHeight: 900 },
        palette: { fontFamily: 'Inter', bodyBg: 'rgb(255, 255, 255)', bodyColor: 'rgb(0, 0, 0)', h1Size: '32px' },
        issues: [],
      });
      assert.ok(cleanAudit.includes('0 contrast, overflow, clipping, or broken-image issues detected.'));
      assert.ok(cleanAudit.includes('h1=32px'));

      const dirtyAudit = snapMod.formatDesignAuditForModel(
        {
          viewport: { width: 390, height: 844, docWidth: 460, docHeight: 1200 },
          palette: {},
          issues: [{ severity: 'high', ref: 'e4', summary: 'Low contrast' }, null],
        },
        ['err1', 'err2', 'err3', 'err4', 'err5', 'err6'],
      );
      assert.ok(dirtyAudit.includes('Runtime/Console errors (6):'));
      assert.ok(!dirtyAudit.includes('- err1'));
      assert.ok(dirtyAudit.includes('- err6'));
      assert.ok(dirtyAudit.includes('Detected 1 layout/design issue(s):'));
      assert.ok(dirtyAudit.includes('[HIGH] @e4 Low contrast'));

      const html = snapMod.renderSearchResultsHtml('a <b & "c">', [
        { title: 'Safe & Sound', url: 'https://www.example.com/path?x=1&y=2', snippet: 'Snip <tag>' },
        { title: 'Bad Proto', url: 'javascript:alert(1)', snippet: '' },
        null,
      ]);
      assert.ok(html.includes('<title>a &lt;b &amp; &quot;c&quot;&gt; — Web Search</title>'));
      assert.ok(html.includes('<span class="count">2 results</span>'));
      assert.ok(html.includes('<span class="host">example.com</span>'));
      assert.ok(html.includes('<a href="https://www.example.com/path?x=1&amp;y=2">Safe &amp; Sound</a>'));
      assert.ok(html.includes('<span>Bad Proto</span>'));
      assert.ok(!html.includes('href="javascript:'));

      const emptyHtml = snapMod.renderSearchResultsHtml('nothing', []);
      assert.ok(emptyHtml.includes('No search results matched "nothing"'));
    }

    // -------------------------------------------------------------------------
    // 2. visual-browser.mjs
    // -------------------------------------------------------------------------
    {
      const expectedExports = [
        'MAX_SESSIONS',
        'SCREENCAST_IDLE_MS',
        'TEMP_DIR_MAX_AGE_MS',
        'VIEWPORT_PRESETS',
        'createVisualBrowserManager',
        'readDevToolsPortFile',
        'sweepTempDirs',
        'validateBrowserTarget',
      ].sort();
      assert.deepEqual(Object.keys(browserMod).sort(), expectedExports);

      const profDir = join(scratch, 'profile');
      mkdirSync(profDir, { recursive: true });
      assert.equal(browserMod.readDevToolsPortFile(profDir), null);
      writeFileSync(join(profDir, 'DevToolsActivePort'), '9222\n/devtools/browser/abc-123\n');
      assert.equal(browserMod.readDevToolsPortFile(profDir), 'ws://127.0.0.1:9222/devtools/browser/abc-123');
      writeFileSync(join(profDir, 'DevToolsActivePort'), 'bad\n/devtools/browser/abc\n');
      assert.equal(browserMod.readDevToolsPortFile(profDir), null);

      const sweepBase = join(scratch, 'sweep');
      const oldDir = join(sweepBase, 'strata-vbrowser-old');
      const freshDir = join(sweepBase, 'strata-vbrowser-fresh');
      const otherDir = join(sweepBase, 'keep-me');
      mkdirSync(oldDir, { recursive: true });
      mkdirSync(freshDir, { recursive: true });
      mkdirSync(otherDir, { recursive: true });
      const oldTime = new Date(Date.now() - 10_000_000);
      utimesSync(oldDir, oldTime, oldTime);
      const swept = browserMod.sweepTempDirs({ baseDir: sweepBase, maxAgeMs: 60_000 });
      assert.equal(swept, 1);
      assert.equal(existsSync(oldDir), false);
      assert.equal(existsSync(freshDir), true);
      assert.equal(existsSync(otherDir), true);

      const wsDir = join(scratch, 'ws');
      const outsideFile = join(scratch, 'secret.html');
      mkdirSync(wsDir, { recursive: true });
      writeFileSync(join(wsDir, 'index.html'), '<h1>Hi</h1>');
      writeFileSync(outsideFile, '<h1>Secret</h1>');

      const okWeb = browserMod.validateBrowserTarget('example.com/test');
      assert.equal(okWeb.url, 'https://example.com/test');
      assert.equal(okWeb.localFile, null);

      const okLocal = browserMod.validateBrowserTarget('index.html', { workspacePath: wsDir });
      assert.ok(okLocal.url.startsWith('file://'));
      assert.equal(okLocal.displayUrl, 'index.html');

      assert.throws(
        () => browserMod.validateBrowserTarget('../secret.html', { workspacePath: wsDir }),
        /outside the current workspace/,
      );
      assert.throws(
        () => browserMod.validateBrowserTarget(pathToFileURL(outsideFile).href, { workspacePath: wsDir }),
        /outside the chat workspace/,
      );
      assert.throws(
        () => browserMod.validateBrowserTarget('javascript:alert(1)'),
        /Unsupported browser protocol/,
      );
      for (const meta of [
        'http://169.254.169.254/latest/meta-data/',
        'http://[::ffff:169.254.169.254]/',
        'http://[::ffff:a9fe:a9fe]/',
        'http://metadata.google.internal/',
      ]) {
        assert.throws(() => browserMod.validateBrowserTarget(meta), /cloud metadata/);
      }
      assert.throws(
        () => browserMod.validateBrowserTarget('http://127.0.0.1:8080/', { forbiddenPorts: [8080] }),
        /internal Strata engine or bridge ports/,
      );
      assert.throws(
        () => browserMod.validateBrowserTarget('http://localhost:8787/api/chat', { hostPort: 8787 }),
        /internal API routes/,
      );
      const stageOk = browserMod.validateBrowserTarget('http://127.0.0.1:8787/api/visual-browser/stage/tok123', { hostPort: 8787 });
      assert.ok(stageOk.url.includes('/api/visual-browser/stage/tok123'));

      const mgr = browserMod.createVisualBrowserManager({
        sweepOnInit: false,
        findBrowserImpl: () => ({ found: false, path: null, name: 'none' }),
      });
      assert.deepEqual(mgr.available(), { found: false, path: null, name: 'none' });
      assert.equal(mgr.getState('missing'), null);
      assert.equal(mgr.getStagePage('missing'), null);
      await mgr.close();
    }

    // -------------------------------------------------------------------------
    // 3. timeskip.mjs
    // -------------------------------------------------------------------------
    {
      const expectedExports = [
        'IMAGE_TYPES',
        'createTimeSkip',
        'diffRun',
        'forgetTrial',
        'imageTypeOf',
        'isNoisePath',
        'measureFolder',
        'runImagePath',
        'runRoots',
        'timeskipRevisionMessage',
      ].sort();
      assert.deepEqual(Object.keys(tsMod).sort(), expectedExports);

      const revMsg = tsMod.timeskipRevisionMessage('  Fix button spacing  ');
      assert.ok(revMsg.startsWith("You are improving a copy of the user's work."));
      assert.ok(revMsg.endsWith('The request:\nFix button spacing'));

      const trials = new Map([['t1', { chatId: 'c1' }], ['t2', { chatId: 'c1' }]]);
      const trialByChat = new Map([['c1', 't2']]);
      const choices = new Map([['t1', 'm1'], ['t2', 'm2']]);
      tsMod.forgetTrial({ trials, trialByChat, choices }, 't1');
      assert.equal(trials.has('t1'), false);
      assert.equal(choices.has('t1'), false);
      assert.equal(trialByChat.get('c1'), 't2');
      tsMod.forgetTrial({ trials, trialByChat, choices }, 't2');
      assert.equal(trialByChat.has('c1'), false);

      assert.equal(tsMod.imageTypeOf('a/b/pic.PNG'), 'image/png');
      assert.equal(tsMod.imageTypeOf('icon.svg'), 'image/svg+xml');
      assert.equal(tsMod.imageTypeOf('png'), 'image/png');
      assert.equal(tsMod.imageTypeOf('readme.md'), null);
      assert.equal(tsMod.imageTypeOf('evil.toString'), null);

      assert.equal(tsMod.isNoisePath('.git/config'), true);
      assert.equal(tsMod.isNoisePath('foo/Cache/entry'), true);
      assert.equal(tsMod.isNoisePath('a/.hidden/b.txt'), true);
      assert.equal(tsMod.isNoisePath('src/index.html'), false);
      assert.equal(tsMod.isNoisePath('index.html'), false);

      // diffRun + measureFolder + runImagePath
      const baseDir = join(scratch, 'diff_base');
      const updDir = join(scratch, 'diff_upd');
      mkdirSync(join(baseDir, 'Cache'), { recursive: true });
      mkdirSync(join(updDir, 'Cache'), { recursive: true });
      mkdirSync(join(baseDir, 'node_modules'), { recursive: true });
      writeFileSync(join(baseDir, 'node_modules', 'ignored.js'), 'ignored');
      writeFileSync(join(baseDir, 'index.html'), '<h1>v1</h1>');
      writeFileSync(join(updDir, 'index.html'), '<h1>v2</h1>');
      writeFileSync(join(baseDir, 'same.txt'), 'unchanged');
      writeFileSync(join(updDir, 'same.txt'), 'unchanged');
      writeFileSync(join(updDir, 'added.txt'), 'new file');
      writeFileSync(join(baseDir, 'logo.png'), Buffer.from([137, 80, 78, 71, 0, 1]));
      writeFileSync(join(updDir, 'logo.png'), Buffer.from([137, 80, 78, 71, 0, 1]));
      writeFileSync(join(baseDir, 'hero.png'), Buffer.from([137, 80, 78, 71, 0, 1]));
      writeFileSync(join(updDir, 'hero.png'), Buffer.from([137, 80, 78, 71, 0, 2]));
      writeFileSync(join(baseDir, 'same.bin'), Buffer.from([0, 1, 2, 3]));
      writeFileSync(join(updDir, 'same.bin'), Buffer.from([0, 1, 2, 3]));
      writeFileSync(join(baseDir, 'diff.bin'), Buffer.from([0, 1, 2, 3]));
      writeFileSync(join(updDir, 'diff.bin'), Buffer.from([0, 1, 2, 4]));
      writeFileSync(join(updDir, 'Cache', 'c1.dat'), 'x');

      const measured = tsMod.measureFolder(baseDir);
      assert.equal(measured.tooBig, false);
      assert.equal(measured.files, 6); // node_modules skipped
      const tooBig = tsMod.measureFolder(baseDir, { maxFiles: 2 });
      assert.equal(tooBig.tooBig, true);

      const rec = {
        checkpoints: [
          { id: 'cp0', label: 'baseline', path: baseDir },
          { id: 'cp1', label: 'kept', path: updDir },
        ],
        selected_checkpoint: 'cp1',
        attempts: [],
      };
      const diff = tsMod.diffRun(rec);
      assert.deepEqual(
        diff.files.map(f => f.path),
        ['index.html', 'added.txt', 'hero.png', 'diff.bin', 'Cache/c1.dat'],
      );
      assert.equal(diff.files[0].original, '<h1>v1</h1>');
      assert.equal(diff.files[0].updated, '<h1>v2</h1>');
      assert.equal(diff.files[1].status, 'added');
      assert.equal(diff.files[2].image, true);
      assert.equal(diff.files[3].unreadable, true);
      assert.equal(diff.files[4].noise, true);

      assert.equal(tsMod.runImagePath(rec, 'hero.png', 'updated'), join(updDir, 'hero.png'));
      assert.equal(tsMod.runImagePath(rec, '../hero.png', 'updated'), null);
      assert.equal(tsMod.runImagePath(rec, 'index.html', 'updated'), null);

      // Housekeeping-only diff
      const noiseA = join(scratch, 'noiseA');
      const noiseB = join(scratch, 'noiseB');
      mkdirSync(join(noiseA, 'Cache'), { recursive: true });
      mkdirSync(join(noiseB, 'Cache'), { recursive: true });
      writeFileSync(join(noiseA, 'a.txt'), 'same');
      writeFileSync(join(noiseB, 'a.txt'), 'same');
      writeFileSync(join(noiseB, 'Cache', 'only.dat'), '1');
      const noiseDiff = tsMod.diffRun({
        checkpoints: [
          { id: 'cp0', label: 'baseline', path: noiseA },
          { id: 'cp1', label: 'kept', path: noiseB },
        ],
        selected_checkpoint: 'cp1',
        attempts: [],
      });
      assert.deepEqual(noiseDiff.files, []);
      assert.equal(noiseDiff.housekeeping, 1);

      // createTimeSkip basic contract
      const tsRoot = join(scratch, 'ts_state');
      const runId = 'abcdef1234567890';
      mkdirSync(join(tsRoot, runId), { recursive: true });
      writeFileSync(
        join(tsRoot, runId, 'run.json'),
        JSON.stringify({
          id: runId,
          state: 'generating',
          workspace: baseDir,
          prompt: 'improve',
          started_at: 100,
          attempts: [{ index: 1, decision: 'keep', checks: [{ id: 'c1', outcome: 'pass', kind: 'test' }, null] }],
          checkpoints: [{ id: 'cp0', label: 'baseline', digest: 'abc', checks: [] }],
        }),
      );
      const tsApi = tsMod.createTimeSkip({
        repoRoot: scratch,
        python: 'python3',
        env: { ...process.env, STRATA_TIMESKIP_DIR: tsRoot },
      });
      assert.equal(tsApi.status('bad-id'), null);
      const listed = tsApi.list();
      assert.equal(listed.length, 1);
      assert.equal(listed[0].phase, 'interrupted'); // non-terminal and not live
      assert.equal(listed[0].attempts[0].checks.length, 1);
      assert.equal((await tsApi.start({ workspace: '', prompt: 'x' })).ok, false);
      assert.equal((await tsApi.apply({ id: 'invalid' })).ok, false);
    }

    // -------------------------------------------------------------------------
    // 4. timeskip-fork.mjs
    // -------------------------------------------------------------------------
    {
      const expectedExports = [
        'UNATTENDED',
        'copyProject',
        'createForkTimeskip',
        'defaultLever',
        'improvementPrompt',
        'leverPrompt',
        'parseLever',
      ].sort();
      assert.deepEqual(Object.keys(forkMod).sort(), expectedExports);

      const cpSrc = join(scratch, 'cp_src');
      const cpDst = join(scratch, 'cp_dst');
      mkdirSync(join(cpSrc, 'src'), { recursive: true });
      mkdirSync(join(cpSrc, '.git'), { recursive: true });
      mkdirSync(join(cpSrc, 'node_modules'), { recursive: true });
      writeFileSync(join(cpSrc, 'src', 'app.js'), 'console.log(1);');
      writeFileSync(join(cpSrc, '.git', 'HEAD'), 'ref');
      writeFileSync(join(cpSrc, 'node_modules', 'pkg.js'), 'pkg');
      forkMod.copyProject(cpSrc, cpDst);
      assert.equal(existsSync(join(cpDst, 'src', 'app.js')), true);
      assert.equal(existsSync(join(cpDst, '.git')), false);
      assert.equal(existsSync(join(cpDst, 'node_modules')), false);

      const steps = [
        { id: '1', text: 'Inspect files', detail: 'read only' },
        { id: '2', text: 'Build layout' },
        { id: '3', text: 'Polish styles' },
      ];
      assert.ok(forkMod.leverPrompt('Make it shine', steps).includes('1. Inspect files (read only)'));
      assert.deepEqual(forkMod.parseLever('{"step": 2, "why": "  Key   turning point  "}', 3), {
        step: 2,
        why: 'Key turning point',
      });
      assert.equal(forkMod.parseLever('{"step": 1, "why": "no"}', 3), null);
      assert.equal(forkMod.parseLever('{"step": 4, "why": "oob"}', 3), null);
      assert.equal(forkMod.parseLever('not json', 3), null);
      assert.equal(forkMod.defaultLever(steps).step, 3);
      assert.equal(forkMod.defaultLever(steps).defaulted, true);
      assert.ok(
        forkMod.improvementPrompt({
          request: 'Make it shine',
          steps,
          lever: { step: 3, why: 'check layout' },
          doneSummaries: ['1. Inspect files'],
        }).includes('Steps 1 to 2 are done'),
      );

      // End-to-end fork run + apply + restore
      const ws = join(scratch, 'fork_ws');
      const forkDir = join(scratch, 'fork_runs');
      mkdirSync(ws, { recursive: true });
      writeFileSync(join(ws, 'page.html'), '<p>orig</p>');

      const plans = new Map();
      const notifications = [];
      const mockAgent = {
        async planCommand({ chatId }) {
          const isB = chatId.endsWith(':B');
          plans.set(chatId, {
            id: isB ? 'plan-b' : 'plan-a',
            title: isB ? 'Plan B' : 'Plan A',
            steps: isB
              ? [{ id: 'b1', text: 'Improve B', state: 'pending' }, { id: 'b2', text: 'Finish B', state: 'pending' }]
              : [
                  { id: 'a1', text: 'Inspect', state: 'pending' },
                  { id: 'a2', text: 'Build page', state: 'pending' },
                  { id: 'a3', text: 'Refine page', state: 'pending' },
                ],
          });
        },
        planState: chatId => plans.get(chatId) ?? null,
        setPlanBriefing() {},
        planControl() {},
        reopenPlan() {},
        resetSession() {},
        skipStep(chatId, at) { plans.get(chatId).steps[at].state = 'skipped'; },
        async stop() {},
        forget(chatId) { plans.delete(chatId); },
        async runTurn({ onFrame }) {
          onFrame({ type: 'delta', text: '{"step": 3, "why": "After building the page"}' });
        },
        async planGoal({ chatId, workspacePath, onFrame }) {
          const p = plans.get(chatId);
          const idx = p.steps.findIndex(s => s.state !== 'done');
          if (idx >= 0) {
            p.steps[idx].state = 'done';
            if (chatId.endsWith(':A') && idx === 2) {
              writeFileSync(join(workspacePath, 'page.html'), '<p>version A</p>');
            }
            if (chatId.endsWith(':B') && idx === 1) {
              writeFileSync(join(workspacePath, 'page.html'), '<p>version B</p>');
              writeFileSync(join(workspacePath, 'extra.txt'), 'from B');
            }
            onFrame({ type: 'plan-step', index: idx + 1, total: p.steps.length, text: p.steps[idx].text, line: `Step ${idx + 1}`, state: 'done', summary: 'ok' });
          }
        },
      };

      const forkApi = forkMod.createForkTimeskip({
        agent: mockAgent,
        dir: forkDir,
        notify: (ev, payload) => notifications.push({ ev, payload }),
      });
      const started = forkApi.start({ prompt: 'Redesign page', workspace: ws, chatId: 'chat-1', slots: 1 });
      assert.equal(forkApi.has(started.id), true);
      assert.equal(forkApi.byChat('chat-1'), started.id);

      // Wait for completion
      for (let i = 0; i < 100 && forkApi.status(started.id)?.phase !== 'completed'; i++) {
        await new Promise(r => setTimeout(r, 10));
      }
      const doneStatus = forkApi.status(started.id);
      assert.equal(doneStatus.phase, 'completed');
      assert.equal(doneStatus.a.state, 'done');
      assert.equal(doneStatus.b.state, 'done');
      assert.equal(forkApi.byChat('chat-1'), null);
      assert.ok(notifications.length >= 3);

      const cmp = forkApi.files(started.id);
      assert.ok(cmp.files.some(f => f.path === 'page.html' && f.original === '<p>version A</p>' && f.updated === '<p>version B</p>'));
      assert.ok(cmp.files.some(f => f.path === 'extra.txt' && f.status === 'added'));

      const applied = forkApi.apply({ id: started.id, which: 'b' });
      assert.equal(applied.applied, 'b');
      assert.equal(readFileSync(join(ws, 'page.html'), 'utf8'), '<p>version B</p>');
      assert.equal(existsSync(join(ws, 'extra.txt')), true);

      const restored = forkApi.apply({ id: started.id, restore: true });
      assert.equal(restored.restored, true);
      assert.equal(readFileSync(join(ws, 'page.html'), 'utf8'), '<p>orig</p>');
      assert.equal(existsSync(join(ws, 'extra.txt')), false);
    }

    console.log('ALL_ESM_PARITY_ASSERTIONS_PASSED');
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
  __results.esm_runtime = { ok: true, error: null };
} catch (__err) {
  __results.esm_runtime = {
    ok: false,
    error: __err && __err.stack ? __err.stack : String(__err),
  };
}

process.stdout.write('\n__BATCH_JSON_START__\n' + JSON.stringify(__results) + '\n__BATCH_JSON_END__\n');
"""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._missing_modules = [
            name for name in OWNED_MODULES if not (SERVER_DIR / name).is_file()
        ]
        proc = subprocess.run(
            [
                "node",
                "--experimental-vm-modules",
                "--no-warnings",
                "--input-type=module",
                "-e",
                cls._BATCHED_NODE_SCRIPT,
                str(SERVER_DIR),
                json.dumps(list(OWNED_MODULES)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        cls._node_proc = proc
        cls._node_results = None
        if proc.returncode == 0:
            start_tag = "__BATCH_JSON_START__\n"
            end_tag = "\n__BATCH_JSON_END__"
            s_idx = proc.stdout.rfind(start_tag)
            e_idx = proc.stdout.rfind(end_tag)
            if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
                cls._node_results = json.loads(
                    proc.stdout[s_idx + len(start_tag) : e_idx]
                )

    def test_node_syntax_check_all_owned_modules(self) -> None:
        for name in OWNED_MODULES:
            path = SERVER_DIR / name
            self.assertTrue(path.is_file(), f"Missing module: {path}")
        self.assertEqual(
            self._node_proc.returncode,
            0,
            f"Batched node invocation failed:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        self.assertIsNotNone(
            self._node_results,
            f"Missing batched JSON output:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        syntax_results = self._node_results["syntax"]
        for name in OWNED_MODULES:
            entry = syntax_results.get(name)
            self.assertIsNotNone(entry, f"Missing syntax result for {name}")
            self.assertTrue(
                entry["ok"],
                f"node syntax check failed for {name}:\n{entry.get('error')}",
            )
    def test_static_optimization_invariants(self) -> None:
        snap_src = (SERVER_DIR / "visual-browser-snapshot.mjs").read_text(encoding="utf-8")
        self.assertIn("const REF_PREFIX_RE =", snap_src)
        self.assertIn("const REF_INVALID_CHARS_RE =", snap_src)
        self.assertIn("const HTML_ESCAPE_RE =", snap_src)
        self.assertIn("const HTML_ESCAPE_MAP =", snap_src)
        self.assertIn("const WWW_PREFIX_RE =", snap_src)
        self.assertIn("const bgCache = new Map();", snap_src)
        self.assertIn("const LUM_LUT = new Float64Array(256);", snap_src)
        self.assertNotIn("Array.from(el.childNodes).filter(", snap_src)

        browser_src = (SERVER_DIR / "visual-browser.mjs").read_text(encoding="utf-8")
        self.assertIn("const EMPTY_BUF = Buffer.alloc(0);", browser_src)
        self.assertIn("const SCHEME_PREFIX_RE =", browser_src)
        self.assertIn("const IPV4_MAPPED_HEX_RE =", browser_src)
        self.assertIn("const LOOPBACK_HOSTS = new Set(", browser_src)
        self.assertIn("const DEVTOOLS_LISTENING_RE =", browser_src)
        self.assertIn("const SCROLL_KEY_RE =", browser_src)
        self.assertIn("const KEY_SPECS = Object.freeze(", browser_src)
        self.assertNotIn("[...sessions.values()].sort(", browser_src)

        ts_src = (SERVER_DIR / "timeskip.mjs").read_text(encoding="utf-8")
        self.assertIn("const RUN_ID_RE =", ts_src)
        self.assertIn("const REVISION_MSG_PREFIX =", ts_src)
        self.assertIn("const MAX_SAME_BYTES =", ts_src)
        self.assertIn("function walkFilesSet(", ts_src)
        self.assertIn("function lastNonEmptyLine(", ts_src)
        self.assertIn("function mapChecks(", ts_src)
        self.assertNotIn("String(path).split('/').slice(0, -1)", ts_src)

        fork_src = (SERVER_DIR / "timeskip-fork.mjs").read_text(encoding="utf-8")
        self.assertIn("const DONE_STEP_STATES = new Set(", fork_src)
        self.assertIn("const LEVER_JSON_RE =", fork_src)
        self.assertIn("const WS_RE =", fork_src)
        self.assertIn("const MAKING_STEP_RE =", fork_src)
        self.assertIn("const lastPersisted = new Map();", fork_src)
        self.assertIn("const createdDirs = new Set();", fork_src)
        self.assertNotIn("[...runs.values()].find(", fork_src)

    def test_esm_runtime_parity_and_behavior(self) -> None:
        self.assertEqual(
            self._node_proc.returncode,
            0,
            f"Node ESM behavioral test failed:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        self.assertIsNotNone(
            self._node_results,
            f"Missing batched JSON output:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        esm_res = self._node_results["esm_runtime"]
        self.assertTrue(
            esm_res["ok"],
            f"Node ESM behavioral assertions failed:\n{esm_res.get('error')}\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        self.assertIn("ALL_ESM_PARITY_ASSERTIONS_PASSED", self._node_proc.stdout)

if __name__ == "__main__":
    unittest.main()
