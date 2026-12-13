import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const componentsDir = path.resolve(__dirname, '../src/components');

const MAX_BYTES = 52 * 1024;

const FIXED_FILES = [
  'ArtifactPanel.tsx',
  'ComposerControls.tsx',
  'CopyBtn.tsx',
  'DictationControl.tsx',
  'DropZone.tsx',
  'EngineFirstRun.tsx',
  'FloatingMenu.tsx',
  'Markdown.tsx',
  'MathView.tsx',
  'NativeDelete.tsx',
  'NativeMonitor.tsx',
  'NativeOperations.tsx',
  'PdfPreview.tsx',
  'RunExpertEditor.tsx',
  'SettingsUpdates.tsx',
  'SubagentRow.tsx',
  'TaskBoard.tsx',
  'TaskDetail.tsx',
  'UsageDashboard.tsx',
  'VersionMemoryTooltip.tsx',
  'charts.tsx',
  'ui.tsx',
];

const read = (file) => fs.readFileSync(path.join(componentsDir, file), 'utf8');

test('all fixed component files stay strictly <= 52 KB', () => {
  for (const file of FIXED_FILES) {
    const stat = fs.statSync(path.join(componentsDir, file));
    assert.ok(stat.size <= MAX_BYTES, `${file} is ${stat.size} bytes (> ${MAX_BYTES})`);
  }
});

test('Japanese IME composition guards protect global and overlay keydown handlers', () => {
  const composer = read('ComposerControls.tsx');
  assert.match(composer, /event\.isComposing \|\| event\.keyCode === 229/);
  assert.match(composer, /e\.isComposing \|\| e\.keyCode === 229/);

  const menu = read('FloatingMenu.tsx');
  assert.match(menu, /e\.nativeEvent\.isComposing \|\| e\.keyCode === 229/);
  assert.match(menu, /if \(!nodes\.length\) return;/);

  const dictation = read('DictationControl.tsx');
  assert.match(dictation, /event\.isComposing \|\| event\.keyCode === 229/);

  const tooltip = read('VersionMemoryTooltip.tsx');
  assert.match(tooltip, /event\.isComposing \|\| event\.keyCode === 229/);
});

test('WebKitGTK blob download timing defers URL.revokeObjectURL and attaches anchor to DOM', () => {
  for (const file of ['NativeOperations.tsx', 'RunExpertEditor.tsx']) {
    const src = read(file);
    assert.doesNotMatch(src, /click\(\);\s*\n\s*URL\.revokeObjectURL\(url\);/, `${file} must not revoke blob URL synchronously after click`);
    assert.match(src, /document\.body\.appendChild\(/, `${file} should append download anchor to document.body`);
    assert.match(src, /setTimeout\(\(\) => URL\.revokeObjectURL\(url\), 1000\)/, `${file} should defer URL.revokeObjectURL`);
  }
});

test('Markdown, KaTeX, PDF, ArtifactPanel, and charts guard null/NaN/error payloads', () => {
  const math = read('MathView.tsx');
  assert.match(math, /err => \{ loading = null; throw err; \}/);
  assert.match(math, /typeof tex === 'string' \? tex : ''/);
  assert.match(math, /try \{[\s\S]*katex\.renderToString/);

  const pdf = read('PdfPreview.tsx');
  assert.match(pdf, /entries\[0\]\?\.contentRect\?\.width/);
  assert.match(pdf, /Number\.isFinite\(rawScale\) && rawScale > 0/);
  assert.match(pdf, /RenderingCancelledException/);
  assert.match(pdf, /e instanceof Error \? e\.message/);

  const md = read('Markdown.tsx');
  assert.match(md, /\(typeof text === 'string' \? text : ''\)\.split/);

  const panel = read('ArtifactPanel.tsx');
  assert.match(panel, /if \(!strip \|\| !tab \|\| !tab\.parentElement\)/);
  assert.match(panel, /if \(!tabs\.length\) return;/);

  const charts = read('charts.tsx');
  assert.match(charts, /typeof lastTs === 'number' && Number\.isFinite\(lastTs\)/);
  assert.match(charts, /validDomain = domain && Number\.isFinite\(domain\[0\]\) && Number\.isFinite\(domain\[1\]\)/);
  assert.match(charts, /safeSize = typeof size === 'number' && Number\.isFinite\(size\) && size > 0/);
});

test('Date and duration formatters guard against Invalid Date and NaN', () => {
  assert.match(read('NativeMonitor.tsx'), /const requestTime = \(t: unknown\) => typeof t === 'number' && Number\.isFinite\(t\)/);
  assert.match(read('NativeOperations.tsx'), /Number\.isFinite\(Date\.parse\(report\.at\)\)/);
  assert.match(read('SubagentRow.tsx'), /item\.at && Number\.isFinite\(Date\.parse\(item\.at\)\)/);
  assert.match(read('TaskDetail.tsx'), /Number\.isFinite\(d\.getTime\(\)\)/);
  assert.match(read('TaskBoard.tsx'), /if \(!Number\.isFinite\(ms\)\) return tr\('under 1 min'\);/);
  assert.match(read('TaskBoard.tsx'), /if \(!Number\.isFinite\(at\)\) return '';/);
  assert.match(read('SettingsUpdates.tsx'), /if \(!Number\.isFinite\(when\.getTime\(\)\)\) return '';/);
  assert.match(read('UsageDashboard.tsx'), /rawEarliest && Number\.isFinite\(rawEarliest\.getTime\(\)\)/);
  assert.match(read('UsageDashboard.tsx'), /usage\.peakHour === null \|\| !Number\.isFinite\(usage\.peakHour\)/);
});

test('Timers, async polling, and native drop rejections are cleaned up or caught', () => {
  const copy = read('CopyBtn.tsx');
  assert.match(copy, /clearTimeout\(timer\.current\)/);
  assert.match(copy, /mounted\.current = false/);

  const ui = read('ui.tsx');
  assert.match(ui, /copyTimer = useRef<ReturnType<typeof setTimeout> \| null>\(null\)/);
  assert.match(ui, /clearTimeout\(copyTimer\.current\)/);

  const del = read('NativeDelete.tsx');
  assert.match(del, /if \(!mounted\.current\) return;/);

  const firstRun = read('EngineFirstRun.tsx');
  assert.match(firstRun, /let alive = true;[\s\S]*if \(!alive\) return;/);
  assert.match(firstRun, /if \(mounted\.current\) setInfo/);

  const drop = read('DropZone.tsx');
  assert.match(drop, /fetchDropped\(refs\)\.then\([\s\S]*?\)\.catch\(/);
});
