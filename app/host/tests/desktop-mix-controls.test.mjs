import { test } from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';

// Exercise the bar's actual first render, mount effects and handlers in Node.
// The replacement hooks run effects immediately; no browser or GPU required.
const built = await build({
  entryPoints: ['src/components/rx7800xt/Rx7800XtMixDesktopBar.tsx'],
  bundle: true, platform: 'node', format: 'esm', write: false, jsx: 'transform',
  tsconfigRaw: { compilerOptions: { jsx: 'react', jsxFactory: 'element' } },
  // Keep the production copy hook and fallback, but never touch the OS clipboard or the app store.
  banner: { js: `
    const element = (type, props, ...children) => ({type, props, children});
    export const clip = { writes: [], legacy: [], toasts: [], timers: [], state: [], cursor: 0 };
    const navigator = { get clipboard() {
      if (clip.blocked) throw new Error('clipboard unavailable');
      return { async writeText(text) {
        clip.writes.push(text);
        if (clip.denied) throw new Error('permission denied');
      } };
    } };
    const document = {
      body: { appendChild() {} },
      createElement() { return { style: {}, setAttribute() {}, select() { clip.selected = this.value; }, remove() {} }; },
      execCommand(action) { clip.legacy.push([action, clip.selected]); return !clip.legacyDenied; },
    };
    const setTimeout = (fn, ms) => clip.timers.push({ fn, ms });
    const clearTimeout = id => { if (id) clip.timers[id - 1].cancelled = true; };
  ` },
  plugins: [{
    name: 'mount-hooks',
    setup(b) {
      b.onResolve({ filter: /^\.\/store$/ }, () => ({ path: 'store', namespace: 'toast' }));
      b.onLoad({ filter: /.*/, namespace: 'toast' }, () => ({
        contents: 'export const pushToast = (...args) => clip.toasts.push(args);',
      }));
      b.onResolve({ filter: /^react$/ }, () => ({ path: 'react', namespace: 'mount' }));
      b.onLoad({ filter: /.*/, namespace: 'mount' }, () => ({
        contents: [
          'export const useRef = current => ({ current });',
          'export const useEffect = run => { run(); };',
          'export const useMemo = run => run();',
          'export const useCallback = fn => fn;',
          'export function useState(v) {',
          '  const i = clip.cursor++;',
          '  if (!(i in clip.state)) clip.state[i] = typeof v === "function" ? v() : v;',
          '  return [clip.state[i], next => { clip.state[i] = typeof next === "function" ? next(clip.state[i]) : next; }];',
          '}',
        ].join('\n'),
      }));
    },
  }],
});
const { Rx7800XtMixDesktopBar, clip } = await import('data:text/javascript;base64,' + Buffer.from(built.outputFiles[0].text).toString('base64'));
function flatten(element) {
  return [element, ...(element?.children ?? []).flat().flatMap(flatten)];
}

test('mount is passive, and only the edited field applies to the current chat', () => {
  const changes = [];
  const controls = flatten(Rx7800XtMixDesktopBar({ onApplyConfig: (config, field) => changes.push([field, config]) }));
  const slider = key => controls.find(c => c?.props?.['data-testid'] === 'rx7800xt-' + key + '-slider').props;
  assert.equal(changes.length, 0, 'opening the bar must not set a chat budget');
  slider('temperature').onChange({ target: { value: '0' } });
  assert.equal(changes[0][0], 'temperature');
  assert.equal(changes[0][1].temperature, 0);
  slider('think-budget').onChange({ target: { value: '0' } });
  assert.equal(changes[1][0], 'thinkBudget');
  assert.equal(changes[1][1].thinkBudget, 0);
  controls.find(c => c?.props?.['aria-label'] === 'KVキャッシュ形式').props.onChange({ target: { value: 'int8' } });
  assert.equal(changes.length, 2, 'a load-time KV preference is not a sampling change');
  controls.find(c => c?.children?.includes('コード開発')).props.onClick();
  assert.equal(changes[2][0], 'preset');
  assert.equal(changes[2][1].thinkBudget, 1536);
  assert.equal(changes[2][1].temperature, 0.15);
});

test('no cap or a higher composer budget is never lowered by an Extend button', () => {
  for (const sessionThinkBudget of [0, 8192]) {
    const controls = flatten(Rx7800XtMixDesktopBar({ sessionThinkBudget }));
    for (const mode of ['step', 'double']) {
      const button = controls.find(c => c?.props?.['data-testid'] === 'rx7800xt-extend-think-' + mode);
      assert.equal(button.props.disabled, true);
    }
  }
});

test('the MIX copy button writes only on click, uses the fallback and reports a failed copy', async () => {
  clip.state = [];
  const render = () => { clip.cursor = 0; return flatten(Rx7800XtMixDesktopBar({})); };
  render().find(c => c?.props?.['data-testid'] === 'rx7800xt-lora-panel-toggle').props.onClick();
  const findRow = id => render().find(c => c?.props?.copyTestId === id);
  const row = findRow('rx7800xt-super-lora-copy');
  const button = flatten(row.type(row.props)).find(c => c?.props?.['data-testid'] === row.props.copyTestId);
  assert.ok(row.props.command);
  assert.deepEqual(clip.writes, []);
  assert.deepEqual(clip.legacy, []);
  await button.props.onClick();
  assert.deepEqual(clip.writes, [row.props.command]);
  assert.deepEqual(clip.legacy, []);
  assert.equal(findRow('rx7800xt-super-lora-copy').props.copied, true);
  assert.equal(findRow('rx7800xt-auto-tune-super-lora-copy').props.copied, false, 'feedback is per control');
  clip.timers[0].fn();
  assert.equal(findRow('rx7800xt-super-lora-copy').props.copied, false, 'the success indicator expires');
  clip.denied = true;
  await button.props.onClick();
  assert.deepEqual(clip.legacy, [['copy', row.props.command]]);
  assert.deepEqual(clip.toasts, []);
  assert.deepEqual(clip.timers.map(timer => timer.ms), [1800, 1800], 'both successful copies get feedback');
  clip.timers[1].fn();
  clip.blocked = clip.legacyDenied = true;
  await button.props.onClick();
  assert.equal(clip.legacy.length, 2, 'a refused clipboard getter still tries the fallback');
  assert.equal(clip.toasts.length, 1);
  assert.equal(clip.toasts[0][0], 'warn');
  assert.match(clip.toasts[0][2], /Ctrl\+C/);
  assert.equal(clip.timers.length, 2, 'a failure cannot trigger Copied');
  assert.equal(findRow('rx7800xt-super-lora-copy').props.copied, false);
});
