import './helpers/isolate-profile.mjs';
import { createCoreApiRoutes } from '../server/index-routes-core.mjs';
import { createAgentAndOpenAiRoutes } from '../server/index-routes-agent.mjs';
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { cleanGeneratedTitle, buildTitleMessages } from '../server/chat-title.mjs';
import { readShellPrefs, writeShellPrefs } from '../server/shell-prefs.mjs';

const root = join(import.meta.dirname, '..');

describe('Opt-in auto settings', () => {
  it('defaults all four auto settings to off in store, shell prefs, and Settings UI', () => {
    const store = readFileSync(join(root, 'src/lib/store.ts'), 'utf8');
    assert.match(store, /autoUpdateCheck:\s*false/);
    assert.match(store, /autoChatTitle:\s*false/);

    const dir = mkdtempSync(join(tmpdir(), 'strata-autostart-'));
    try {
      const file = join(dir, 'shell-prefs.json');
      assert.equal(Boolean(readShellPrefs(file).autoStart), false);
      writeShellPrefs({ port: 47900, tray: true, language: 'de' }, file);
      assert.deepEqual(JSON.parse(readFileSync(file, 'utf8')), { port: 47900, tray: true, language: 'de' });
      writeShellPrefs({ autoStart: true }, file);
      assert.equal(readShellPrefs(file).autoStart, true);
      assert.equal(JSON.parse(readFileSync(file, 'utf8')).autoStart, true);
      writeShellPrefs({ autoStart: false }, file);
      assert.equal(readShellPrefs(file).autoStart, false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }

    const settings = readFileSync(join(root, 'src/screens/Settings.tsx'), 'utf8');
    assert.match(settings, /AutoStartSetting/);
    assert.match(settings, /AutoLoadModelSetting/);
    assert.match(settings, /AutoChatTitleSetting/);
    assert.match(settings, /AutoUpdateCheckSetting/);
  });

  it('cleans generated chat titles from reasoning blocks, quotes, and punctuation', () => {
    assert.equal(cleanGeneratedTitle('<think>hmm</think>\n"Quantum Computing Basics."\nExtra line'), 'Quantum Computing Basics');
    assert.equal(cleanGeneratedTitle("  'Fix sidebar settings icon' ! "), 'Fix sidebar settings icon');
    assert.equal(cleanGeneratedTitle(''), null);
    assert.equal(cleanGeneratedTitle('<think>only thinking'), null);
    const msgs = buildTitleMessages('How does CUDA graph caching work?', 'CUDA graphs capture kernel launches.');
    assert.equal(msgs.length, 2);
    assert.equal(msgs[0].role, 'system');
    assert.match(msgs[1].content, /How does CUDA graph caching work/);
  });

  it('wires native auto-load last model and POST /api/chat/title on the host', async () => {
    const native = readFileSync(join(root, 'server/native-control.mjs'), 'utf8');
    assert.match(native, /preferences\.autoLoadLastModel===true/);
    assert.match(native, /noteLastLoaded\(args\)/);
    assert.match(native, /maybeAutoLoadLastModel\(\)/);
    const server = readFileSync(join(root, 'server/index.mjs'), 'utf8');
    assert.match(server, /await handleCoreApi\(req, res, path, method, url\)/);
    assert.match(server, /await handleAgentApi\(req, res, path, method, url\)/);

    // Exercise the split route handlers with the real request decoder. Only
    // storage, desktop notifications and model I/O are in-memory substitutes.
    async function send(handler, path, body) {
      const req = body === undefined ? [] : [JSON.stringify(body)];
      const response = {};
      await handler(req, {
        writeHead(status) { response.status = status; },
        end(data) { response.body = JSON.parse(data); },
      }, path, body === undefined ? 'GET' : 'POST', new URL(path, 'http://localhost'));
      return response;
    }
    let enabled = false;
    const control = {
      autoLoad: () => ({ enabled }),
      saveAutoLoad: value => { enabled = value; return { enabled }; },
      hasLive: () => false,
    };
    const state = { storageChanging: true };
    const core = createCoreApiRoutes({ native: control, state });
    assert.equal((await send(core, '/api/native/auto-load', { enabled: true })).status, 409);
    assert.equal(enabled, false, 'a blocked settings change is not applied');
    state.storageChanging = false;
    const startup = [];
    const { handleAgentApi } = createAgentAndOpenAiRoutes({
      native: control,
      writeShellPrefs() {},
      shellState: () => ({ autoStart: startup.at(-1) }),
      shellNotifier: { async setAutoStart(value) { startup.push(value); } },
      modelProviders: { async stream({ onFrame }) {
        onFrame({ type: 'delta', text: '<think>hidden</think>"Swift results."' });
      } },
    });
    for (const enabled of [true, false]) {
      const updated = await send(core, '/api/native/auto-load', { enabled });
      assert.deepEqual(updated, { status: 200, body: { enabled } });
      assert.deepEqual(await send(core, '/api/native/auto-load'), updated);
      assert.deepEqual(await send(handleAgentApi, '/api/shell/prefs', { autoStart: enabled }),
        { status: 200, body: { autoStart: enabled } });
    }
    assert.deepEqual(startup, [true, false]);
    assert.equal((await send(handleAgentApi, '/api/chat/title', {})).status, 400);
    assert.deepEqual(await send(handleAgentApi, '/api/chat/title', {
      prompt: 'Compare generation speeds', remoteModel: { connectionId: 'c', modelId: 'm' },
    }), { status: 200, body: { title: 'Swift results' } });
  });
});
