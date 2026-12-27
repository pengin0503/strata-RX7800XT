// Run with the packaged Node binary, from target/release/host.
import { spawn } from 'node:child_process';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { createServer } from 'node:net';
import assert from 'node:assert/strict';
import { once } from 'node:events';

const { createModelProviders } = await import(process.cwd() + '/server/model-providers.mjs');
async function port() {
  const s = createServer().listen(0, '127.0.0.1');
  await once(s, 'listening');
  const number = s.address().port;
  await new Promise(resolve => s.close(resolve));
  return number;
}
const home = mkdtempSync(join(tmpdir(), 'glimmer-smoke-'));
const h = await port(), base = 'http://127.0.0.1:' + h;
const child = spawn(process.execPath, ['server/index.mjs'], {
  stdio: ['ignore', 'ignore', 'inherit'],
  env: {
    ...process.env, STRATA_PORT: String(h), STRATA_HOME: home, STRATA_WORKSPACE: home + '/ws',
    STRATA_BIND: '127.0.0.1', STRATA_DIST: process.cwd() + '/dist', STRATA_PACKAGED: '1',
    STRATA_REAL_ENGINE: '1', STRATA_NO_ACQUIRE: '1', STRATA_UI_MODE: 'window',
  },
});
let token;
async function api(name, obj) {
  const r = await fetch(base + '/api/' + name, {
    headers: { origin: base, 'x-strata-token': token, 'content-type': 'application/json' },
    method: obj ? 'POST' : 'GET', body: JSON.stringify(obj),
  });
  if (!r.ok) throw Error(r.status + ' ' + (await r.text()).slice(0, 1300));
  return r.json();
}
try {
  for (let j = 0; j < 100 && child.exitCode === null; j++) {
    try {
      const html = await (await fetch(base)).text();
      token = html.match(/name="strata-token" content="([^"]+)"/)?.[1];
      if (token) break;
    } catch {}
    await sleep(120);
  }
  assert(token);
  const modelPort = await port();
  let registered;
  for (const mode of process.argv.slice(2)) {
    const single = mode === 'single', ctx = mode === 'default' ? 262144 : 32768;
    const s = await api('glimmer/start', { port: modelPort, gpu2: single ? 'off' : 'auto',
      ...(mode === 'fast' ? { ctx } : {}) });
    assert(s.running && s.live.max_ctx === ctx && s.live.llama4_split && s.live.dflash2);
    assert.equal(s.live.gpu2.enabled, !single);
    assert.equal(s.live.prefill_rows, ctx === 32768 ? 512 : 128);
    const c = (await api('model-providers')).connections.find(x => x.provider === 'strata-glimmer');
    if (registered) assert.equal(c.id, registered);
    registered = c.id;
    assert.equal(c.models[0].contextMax, ctx);
    const p = createModelProviders({ directory: home + '/data' });
    const history = [];
    const output = [];
    for (const [message, expected] of [
      ['次の管理番号を一字も変えず、番号だけ返してください。ALPHA-7392-MIYAZAKI', 'ALPHA-7392-MIYAZAKI'],
      ['さっきの管理番号だけをもう一度転記してください。', 'ALPHA-7392-MIYAZAKI'],
      ['15 と 12 の合計は？ 数字だけで答えてください。', '27'],
    ]) {
      let answer = '';
      const metrics = await p.stream({
        selection: { connectionId: c.id, modelId: c.models[0].id }, message, history,
        signal: AbortSignal.timeout(75000),
        onFrame: ({ type, text }) => { if (type === 'delta') answer += text; },
      });
      assert(metrics.tokensOut > 0);
      output.push({ answer, tokensIn: metrics.tokensIn, tokensOut: metrics.tokensOut });
      assert.equal(answer.trim(), expected);
      history.push({ role: 'user', content: message }, { role: 'assistant', content: answer });
    }
    const live = (await api('glimmer/status')).live;
    assert.equal(live.total_requests, 3);
    const stopped = await api('glimmer/stop', {});
    assert.equal(stopped.managedPid, null);
    console.log(JSON.stringify({ mode, ctx, model: live.model, rows: live.prefill_rows,
      split: live.gpu2.ffn_split_blocks, reused: live.prefix_reused_tokens, output }));
    await sleep(900);
  }
} finally {
  if (token) await api('glimmer/stop', {}).catch(() => {});
  child.kill();
}
