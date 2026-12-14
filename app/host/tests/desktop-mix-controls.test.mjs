import { test } from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';

// Exercise the bar's actual first render, mount effects and handlers in Node.
// The replacement hooks run effects on mount only, no browser or GPU required.
const built = await build({
  entryPoints: ['src/components/rx7800xt/Rx7800XtMixDesktopBar.tsx'],
  bundle: true, platform: 'node', format: 'esm', write: false, jsx: 'transform',
  tsconfigRaw: { compilerOptions: { jsx: 'react', jsxFactory: 'element' } },
  banner: { js: 'const element = (type, props, ...children) => ({type, props, children});' },
  plugins: [{
    name: 'mount-hooks',
    setup(b) {
      b.onResolve({ filter: /^react$/ }, () => ({ path: 'react', namespace: 'mount' }));
      b.onLoad({ filter: /.*/, namespace: 'mount' }, () => ({
        contents: [
          'export const useRef = current => ({ current });',
          'export const useEffect = run => { run(); };',
          'export const useMemo = run => run();',
          'export const useCallback = fn => fn;',
          'export const useState = v => [typeof v === "function" ? v() : v, () => {}];',
        ].join('\n'),
      }));
    },
  }],
});
const { Rx7800XtMixDesktopBar } = await import('data:text/javascript;base64,' + Buffer.from(built.outputFiles[0].text).toString('base64'));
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
