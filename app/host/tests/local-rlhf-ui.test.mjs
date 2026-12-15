import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function resolveComponentPath(filename) {
  const candidates = [
    path.join(__dirname, filename),
    path.join(__dirname, '..', 'src', 'components', filename),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  return candidates[0];
}

const SETTING_PATH = resolveComponentPath('LocalRlhfSetting.tsx');
const COMPARE_PATH = resolveComponentPath('LocalRlhfCompareCard.tsx');

function stripCommentsAndStrings(source) {
  let out = '';
  let i = 0;
  const n = source.length;
  while (i < n) {
    const ch = source[i];
    const next = source[i + 1];
    if (ch === '/' && next === '/') {
      i += 2;
      while (i < n && source[i] !== '\n') i++;
      continue;
    }
    if (ch === '/' && next === '*') {
      i += 2;
      while (i < n && !(source[i] === '*' && source[i + 1] === '/')) i++;
      i += 2;
      continue;
    }
    if (ch === "'" || ch === '"' || ch === '`') {
      const quote = ch;
      i++;
      while (i < n && source[i] !== quote) {
        if (source[i] === '\\') {
          i += 2;
          continue;
        }
        if (quote === '`' && source[i] === '$' && source[i + 1] === '{') {
          out += '{';
          i += 2;
          let depth = 1;
          while (i < n && depth > 0) {
            if (source[i] === '{') depth++;
            else if (source[i] === '}') depth--;
            out += source[i];
            i++;
          }
          continue;
        }
        i++;
      }
      i++;
      continue;
    }
    out += ch;
    i++;
  }
  return out;
}

function assertBalancedDelimiters(source, label) {
  const cleaned = stripCommentsAndStrings(source);
  const stack = [];
  const pairs = { ')': '(', '}': '{', ']': '[' };
  for (let i = 0; i < cleaned.length; i++) {
    const ch = cleaned[i];
    if (ch === '(' || ch === '{' || ch === '[') {
      stack.push(ch);
    } else if (ch === ')' || ch === '}' || ch === ']') {
      assert.ok(stack.length > 0, `${label}: unmatched closing '${ch}' at offset ${i}`);
      const top = stack.pop();
      assert.equal(top, pairs[ch], `${label}: mismatched '${top}' and '${ch}' at offset ${i}`);
    }
  }
  assert.equal(stack.length, 0, `${label}: unclosed delimiters remaining: ${stack.join('')}`);
}

function assertBalancedJsxTags(source, label) {
  const tagNames = ['section', 'fieldset', 'label', 'article', 'header', 'strong', 'span', 'div', 'Btn'];
  for (const tag of tagNames) {
    const openRegex = new RegExp(`<${tag}(?=[\\s>])(?![^>]*\\/>)`, 'g');
    const closeRegex = new RegExp(`<\\/${tag}>`, 'g');
    const opens = (source.match(openRegex) ?? []).length;
    const closes = (source.match(closeRegex) ?? []).length;
    assert.equal(opens, closes, `${label}: unbalanced <${tag}> tags (open=${opens}, close=${closes})`);
  }
}

describe('PR #17 Package J4: Local RLHF UI Components', () => {
  test('LocalRlhfSetting.tsx exports named/default component, default-OFF guard, routes, and Japanese labels', () => {
    const src = fs.readFileSync(SETTING_PATH, 'utf8');

    assert.match(src, /export\s+function\s+LocalRlhfSetting\s*\(/);
    assert.match(src, /export\s+default\s+LocalRlhfSetting\s*;/);

    assert.match(src, /enabled:\s*false/);
    assert.match(src, /enabled\s*!==\s*true/);
    assert.match(src, /ΔKLD\s*=\s*0/);

    for (const route of [
      '/api/local-rlhf/status',
      '/api/local-rlhf/settings',
      '/api/local-rlhf/train',
      '/api/local-rlhf/rollback',
    ]) {
      assert.ok(src.includes(route), `LocalRlhfSetting.tsx must reference ${route}`);
    }

    for (const label of [
      'ローカル RLHF（A/B テスト＋軽量強化学習）',
      'コード自動テスト採点（RLVR）',
      '自動テスト重視',
      '日本語 A/B 評価重視',
      '蓄積ペア数',
      '報酬モデル状態',
      'lm_head',
      'LoRA',
      '今すぐ軽量学習（Reward + lm_head LoRA）',
      'アダプタ解除（ΔKLD=0 に戻す）',
    ]) {
      assert.ok(src.includes(label), `LocalRlhfSetting.tsx must include label: ${label}`);
    }

    assert.match(src, /hybridAlpha:\s*0\.6/);
    assert.match(src, /type="range"/);
    assert.match(src, /min=\{0(?:\.0)?\}/);
    assert.match(src, /max=\{1(?:\.0)?\}/);

    assertBalancedDelimiters(src, 'LocalRlhfSetting.tsx');
    assertBalancedJsxTags(src, 'LocalRlhfSetting.tsx');
  });

  test('LocalRlhfCompareCard.tsx exports named/default component, enforces enabled !== true null guard, route, and Japanese labels', () => {
    const src = fs.readFileSync(COMPARE_PATH, 'utf8');

    assert.match(src, /export\s+function\s+LocalRlhfCompareCard\s*\(/);
    assert.match(src, /export\s+default\s+LocalRlhfCompareCard\s*;/);

    assert.match(src, /if\s*\(\s*props\.enabled\s*!==\s*true\s*\)\s*return\s+null\s*;/);

    assert.ok(src.includes('/api/local-rlhf/vote'), 'LocalRlhfCompareCard.tsx must reference /api/local-rlhf/vote');

    assert.match(src, /repeat\(2,\s*minmax\(0,\s*1fr\)\)/);
    for (const token of ['PASS', 'FAIL', 'TIMEOUT', '警告', '報酬スコア', 'A が良い', '引き分け', 'B が良い']) {
      assert.ok(src.includes(token), `LocalRlhfCompareCard.tsx must include: ${token}`);
    }

    assertBalancedDelimiters(src, 'LocalRlhfCompareCard.tsx');
    assertBalancedJsxTags(src, 'LocalRlhfCompareCard.tsx');
  });
});
