// Browser lifecycle regressions using the shipped scripts with manually ordered fetches.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const source = file => readFileSync(new URL('../terminal/serve/web/' + file, import.meta.url), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));
function page() {
  const events = {}, elements = {}, pending = [], timers = new Set();
  const element = (id = '') => ({
    id,
    dataset: { pane: 'input' },
    children: [],
    value: '',
    textContent: '',
    hidden: false,
    disabled: false,
    className: '',
    style: {},
    classList: { toggle() {}, add() {}, remove() {} },
    parentElement: { tabIndex: 0 },
    setAttribute() {},
    getAttribute() { return null; },
    get firstChild() { return this.children[0] ?? null; },
    get lastChild() { return this.children.at(-1) ?? null; },
    removeAttribute() {},
    focus() {},
    remove() {},
    after(...nodes) { for (const n of nodes) { if (n?.dataset?.request) get('requests').children.push(n); } },
    contains() { return false; },
    querySelector(sel) { return sel.includes('tabindex') ? null : element(sel); },
    querySelectorAll() { return []; },
    getContext() { return { clearRect() {}, fillRect() {}, fillStyle: '' }; },
    replaceChildren(...children) { this.children = [...children]; },
    append(...children) { this.children.push(...children); },
    addEventListener() {},
    removeEventListener() {},
  });
  const get = id => {
    const key = String(id).replace(/^#/, '');
    return elements[key] ??= element(key);
  };
  get('filter').value = 'all';
  const addEventListener = (name, cb) => { events[name] = cb; };
  const removeEventListener = (name, cb) => { if (events[name] === cb) delete events[name]; };
  const document = {
    hidden: false,
    activeElement: null,
    documentElement: element('html'),
    getElementById: get,
    createElement: tag => element(tag),
    querySelectorAll: sel => sel === '[data-pane]' ? [element('tab-input')] : [],
    addEventListener,
    removeEventListener,
  };
  let nextTimerId = 1;
  const schedule = cb => { const id = nextTimerId++; timers.add(id); return id; };
  const clear = id => timers.delete(id);
  const storage = { getItem: () => null, setItem() {} };
  const media = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  const fetchMock = url => new Promise((resolve, reject) => pending.push({
    url,
    reject,
    reply: json => resolve({ ok: true, status: 200, headers: { get: () => 'application/json' }, json: async () => json }),
  }));
  const context = vm.createContext({
    fetch: fetchMock,
    sessionStorage: storage,
    localStorage: storage,
    document,
    window: { addEventListener, removeEventListener, matchMedia: media },
    matchMedia: media,
    addEventListener,
    removeEventListener,
    setTimeout: schedule,
    clearTimeout: clear,
    setInterval: schedule,
    clearInterval: clear,
    AbortController,
    performance: { now: () => Date.now() },
    $: get,
    fmt: (n, d = 0) => Number.isFinite(n) ? (d ? Number(n).toFixed(d) : String(Math.round(n))) : '—',
    spanText: s => `${Math.round(s)} s`,
    headers: () => ({}),
    metadata: url => fetchMock(url),
    lastMetrics: {},
    authBlocked: false,
    speedModel: '',
    apiKey: '',
  });
  const run = s => vm.runInContext(s, context);
  return { get, events, pending, timers, document, run };
}
const status = model => ({ model, loaded: true, activity: { in_flight: 0 } });
const record = id => ({ id, path: '/chat', started_at: 10, finished_at: 11, state: 'completed', input: 'test ' + id });
const history = { requests: [record('A'), record('B')] };

test('monitor ignores slower old status responses; visibilitychange stops polling even during a fetch', async () => {
  const { get, pending, run, timers, events, document } = page();
  run(source('monitor.js'));
  const latest = run('refresh()');
  pending[2].reply(status('new')); pending[3].reply(history);
  await latest;
  document.hidden = true;
  events.visibilitychange();
  pending[0].reply(status('old')); pending[1].reply(history);
  await tick();
  assert.equal(get('model').textContent, 'new');
  assert.equal(timers.size, 0);
  document.hidden = false;
  events.visibilitychange();
  assert.equal(pending.length, 6);
});

test('monitor discards late A/B/A detail replies and does not poll immutable captures', async () => {
  const { get, pending, run } = page();
  run(source('monitor.js'));
  pending[0].reply(status('live')); pending[1].reply(history);
  await tick();
  const click = n => get('requests').onclick({ target: { closest: () => get('requests').children[n] } });
  click(0); click(1); click(0);
  await tick();
  pending[4].reply(record('A'));
  await tick();
  pending[3].reject(new Error('expired'));
  pending[2].reply({ ...record('A'), input: 'older' });
  await tick();
  assert.equal(get('content').textContent, 'test A');
  const next = run('refresh()');
  pending[5].reply(status('live')); pending[6].reply(history);
  await tick();
  assert.equal(pending.length, 7, 'finished detail was downloaded again');
  await next;
  click(1);
  await tick();
  pending[7].reject(new Error('not retained'));
  await tick();
  assert.equal(get('model').textContent, 'live');
});

test('experts: no overlapping tab/visibility refreshes or stale draws after stop and restart', async () => {
  const { get, events, pending, timers, run, document } = page();
  run(source('experts.js'));
  run('StrataExperts.init({model:"test-model", headers:()=>({})})');
  const start = () => run('StrataExperts.start({dataset:{}, contains:()=>false, querySelector: id => $(id)})');
  start();
  events.visibilitychange();
  assert.equal(pending.length, 1);
  run('StrataExperts.stop()');
  start();
  pending[1].reply({ configured: true, error: 'current' });
  await tick();
  pending[0].reply({ configured: true, error: 'stale' });
  await tick();
  assert.ok(get('monitor-experts-status').textContent.length > 0);
  document.hidden = true;
  events.visibilitychange();
  assert.equal(timers.size, 0);
  run('Date.now = () => 1e15;');
  document.hidden = false;
  events.visibilitychange();
  assert.equal(pending.length, 3);
});

test('expert activity stays hidden without a saved profile, and a requested expert view expands the Monitor card', async () => {
  const { run, pending } = page();
  run(source('experts.js'));
  const app = source('app.js');
  // Run the shipping connect/disconnect logic rather than matching a DOM source string.
  run(app.slice(app.indexOf('function connectExperts()'), app.indexOf('}', app.indexOf('function connectExperts()')) + 1));
  run(`let tab = "monitor", requestedView = "monitor", expertReady = true;
       const card = $("monitor-experts"); card.querySelector = id => $(id);
       StrataExperts.init({model:"model", headers:()=>({})}); connectExperts();`);
  pending[0].reply({ configured: false });
  await tick();
  assert.equal(run('card.hidden'), true);
  run('StrataExperts.reset(); StrataExperts.init({model:"next"}); requestedView = "experts"; card.closest = () => null; card.scrollIntoView = () => {}; connectExperts()');
  pending[1].reply({ configured: true, layers: 1, experts: 1, rank: [0], ranked: 1 });
  await tick();
  assert.equal(run('card.hidden'), false);
  assert.equal(run('$("expert-detail").hidden'), false);
  run('tab = "chat"; connectExperts()');
  assert.equal(run('card.hidden'), true);
});

test('speed backfill from a previous server run must not contaminate the next run', async () => {
  const { run, pending } = page();
  const app = source('app.js');
  run(app.slice(app.indexOf('const SPEED_KEPT'), app.indexOf('const HW_GAP_S')));
  const stale = run('speedWinSince = 1; pullSpeedWindow()');
  run('speedWinSince = 2; speedWin = new Map()');
  pending[0].reply({ totals: { since: 1 }, requests: [{ id: 1, decode_tok_s: 1000 }] });
  await stale;
  assert.equal(run('speedWin.size'), 0);
});

test('rolling monitor aggregates equal full replay after eviction, idle, and model change', () => {
  const { run } = page();
  const app = source('app.js');
  run(app.slice(app.indexOf('const HW_GAP_S'), app.indexOf('function renderMonitor(')));
  run(`
    let now = 0;
    Date.now = () => now;
    for (let i = 0; i < 22000; ++i) {
      now += (i % 3) * 570 + 11;
      sampleHw({gpu_power: i % 9 ? 15 + i % 115 : null, gpus:[{name:'GPU0', temp:i % 3 ? 71 : null}, {name:'GPU1', temp:40 + i%5}]}, true, 'k', now / 1000);
    }
    renderHwAverages();
  `);
  assert.ok(run("$('sr-power').textContent").includes('W'));
  assert.ok(run("$('sr-temp').textContent").startsWith('avg '));
  assert.ok(run("sampleHw({gpu_power:80, gpus:[{name:'GPU0', temp:60}]},true,'new', now / 1000 + 1); renderHwAverages(); $('sr-power').textContent").includes('80 W'));
});

test('blocked storage does not break monitor startup or user controls', async () => {
  const { get, pending, run, document } = page();
  run('for (const s of [sessionStorage,localStorage]) s.getItem = s.setItem = () => { throw Error("blocked"); };');
  run(source('monitor.js'));
  assert.equal(document.documentElement.dataset.theme, 'light');
  get('api-key').value = 'temporary';
  const submit = get('auth').onsubmit({ preventDefault() {} });
  pending[2].reply(status('new')); pending[3].reply(history);
  await submit;
  pending[0].reject(new Error('old')); pending[1].reply(history);
  await tick();
  assert.equal(get('model').textContent, 'new');
  assert.equal(get('notice').textContent, '');
  assert.equal(run('averageDecodeSpeed([{timings:{predicted_n:Infinity,predicted_ms:4}}])'), null);
});
