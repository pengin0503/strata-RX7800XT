// Browser lifecycle regressions using the shipped scripts with manually ordered fetches.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const source = file => readFileSync(new URL('../terminal/serve/web/' + file, import.meta.url), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));
function page() {
  const events = {}, elements = {}, pending = [], timers = new Set();
  const element = () => ({dataset:{}, children:[], value:'', textContent:'', setAttribute() {},
    replaceChildren() { this.children = []; }, append(...children) { this.children.push(...children); }, addEventListener() {}});
  const get = id => elements[id] ??= element();
  get('filter').value = 'all';
  const addEventListener = (name, cb) => { events[name] = cb; };
  const document = { hidden:false, documentElement:element(), getElementById:get,
    createElement:element, querySelectorAll:()=>[], addEventListener };
  const schedule = cb => { timers.add(cb); return cb; };
  const clear = cb => timers.delete(cb);
  const storage = {getItem:()=>null, setItem() {}};
  const context = vm.createContext({
    fetch: url => new Promise((resolve,reject) => pending.push({url, reject, reply:json=>resolve({ok:true,json:async()=>json})})),
    sessionStorage:storage, localStorage:storage, document, window:{addEventListener}, addEventListener,
    setTimeout:schedule, clearTimeout:clear, setInterval:schedule, clearInterval:clear,
    AbortController, $:get, fmt:String, headers:()=>({}),
  });
  const run = s => vm.runInContext(s, context);
  return { get, events, pending, timers, document, run };
}
const status = model => ({model,activity:{in_flight:0}});
const record = id => ({id,path:'/chat',started_at:10,finished_at:11,state:'completed',input:'test '+id});
const history = {requests:[record('A'),record('B')]};

test('monitor ignores slower old status responses; pagehide stops polling even during a fetch', async () => {
  const {get, pending, run, timers, events} = page();
  run(source('monitor.js'));
  const latest = run('refresh()');
  pending[2].reply(status('new')); pending[3].reply(history);
  await latest;
  events.pagehide();
  pending[0].reply(status('old')); pending[1].reply(history);
  await tick();
  assert.equal(get('model').textContent, 'new');
  assert.equal(timers.size, 0);
  events.pageshow({persisted:true});
  assert.equal(pending.length, 6);
});

test('monitor discards late A/B/A detail replies and does not poll immutable captures', async () => {
  const {get, pending, run} = page();
  run(source('monitor.js'));
  pending[0].reply(status('live')); pending[1].reply(history);
  await tick();
  const click = n => get('requests').children[n].onclick();
  const a = click(0), b = click(1), c = click(0);
  pending[4].reply(record('A'));
  await c;
  pending[3].reject(new Error('expired'));
  pending[2].reply({...record('A'),input:'older'});
  await Promise.all([a,b]);
  assert.equal(get('content').textContent, 'test A');
  const next = run('refresh()');
  pending[5].reply(status('live')); pending[6].reply(history);
  await tick();
  assert.equal(pending.length, 7, 'finished detail was downloaded again');
  await next;
  const gone = click(1);
  assert.equal(get('selection').hidden, true);
  pending[7].reject(new Error('not retained'));
  await gone;
  assert.equal(get('error').textContent, 'not retained');
  assert.equal(get('model').textContent, 'live');
});

test('experts: no overlapping tab/visibility refreshes or stale draws after stop and restart', async () => {
  const {get, events, pending, timers, run, document} = page();
  run(source('experts.js'));
  const start = () => run('StrataExperts.start({dataset:{},querySelector: id => $(id)})');
  start();
  events.visibilitychange();
  assert.equal(pending.length, 1);
  run('StrataExperts.stop()');
  assert.equal(timers.size, 0);
  start();
  pending[1].reply({error:'current'});
  await tick();
  pending[0].reply({error:'stale'});
  await tick();
  assert.equal(get('#experts-error').textContent, 'current');
  document.hidden = true;
  events.visibilitychange();
  assert.equal(timers.size, 0);
  document.hidden = false;
  events.visibilitychange();
  assert.equal(pending.length, 3);
});

test('speed backfill from a previous server run must not contaminate the next run', async () => {
  const {run,pending} = page();
  const app = source('app.js');
  run(app.slice(app.indexOf('const SPEED_KEPT'), app.indexOf('const HW_GAP_S')));
  const stale = run('speedWinSince = 1; pullSpeedWindow()');
  run('speedWinSince = 2; speedWin = new Map()');
  pending[0].reply({totals:{since:1},requests:[{id:1,decode_tok_s:1000}]});
  await stale;
  assert.equal(run('speedWin.size'),0);
});

test('rolling monitor aggregates equal full replay after eviction, idle, and model change', () => {
  const {run} = page();
  const app = source('app.js');
  run(app.slice(app.indexOf('const HW_GAP_S'), app.indexOf('function renderMonitor(')));
  run(`
    let now = 0;
    Date.now = () => now;
    for (let i = 0; i < 22000; ++i) {
      now += (i % 3) * 570 + 11;
      sampleHw({gpu_power: i % 9 ? 15 + i % 115 : null, gpus:[{temp:i % 3 ? 71 : null}, {temp:40 + i%5}]}, true, 'k');
    }
  `);
  assert.equal(run("$('sr-power').textContent"), run("'avg '+fmt(hwAverages(hwWin).power)+' W'"));
  assert.equal(run("$('sr-temp').textContent"), run("'avg '+hwAverages(hwWin).temps.map(x=>fmt(x)).join(' / ')"));
  assert.equal(run("sampleHw({gpu_power:80},true,'new'); $('sr-power').textContent"), 'avg 80 W');
});

test('blocked storage does not break monitor startup or user controls', async () => {
  const {get, pending, run, document} = page();
  run('for (const s of [sessionStorage,localStorage]) s.getItem = s.setItem = () => { throw Error("blocked"); };');
  run(source('monitor.js'));
  get('theme').onclick();
  assert.equal(document.documentElement.dataset.theme, 'light');
  get('api-key').value = 'temporary';
  const submit = get('auth').onsubmit({preventDefault() {}});
  pending[2].reply(status('new')); pending[3].reply(history);
  await submit;
  pending[0].reject(new Error('old')); pending[1].reply(history);
  await tick();
  assert.equal(get('model').textContent,'new');
  assert.equal(get('error').hidden,true);
  assert.equal(run('averageDecodeSpeed([{timings:{predicted_n:Infinity,predicted_ms:4}}])'), null);
});
