/**
 * Run-config diagnostics promise "what is wrong in plain words, with the line".
 * Compact single-line configs and deeply indented keys must still report the line,
 * and nested objects must never be mistaken for top-level keys.
 * Pure offline: no sockets, no GPU, no host state.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { checkRunConfig, describeIssues } from '../server/run-config-check.mjs';

test('compact single-line JSON reports line 1 for errors, unknown keys and env warnings', () => {
  const result = checkRunConfig('{"parallel": 12, "paralel": 2, "env": {"STRATA_KV_FP8": "1"}}');
  assert.equal(result.ok, false);
  const by = code => result.issues.filter(i => i.code === code);
  assert.equal(by('whole-range')[0].line, 1);
  assert.equal(by('unknown-key-near')[0].line, 1);
  assert.equal(by('rx7800xt-env-invariant')[0].line, 1);
  for (const line of describeIssues(result.issues)) assert.match(line, /^Line 1: /);
});

test('keys indented deeper than eight spaces still report their true line', () => {
  const text = '{\n          "port": 70000,\n          "totally_made_up": 1\n}';
  const result = checkRunConfig(text);
  assert.deepEqual(result.issues.map(i => [i.code, i.line]), [
    ['number-range', 2],
    ['unknown-key', 3],
  ]);
});

test('nested keys with the same name as a top-level key do not steal its line', () => {
  const text = '{\n  "ui_resource_baseline": {\n    "parallel": 99\n  },\n  "parallel": 12\n}';
  const result = checkRunConfig(text);
  assert.deepEqual(result.issues.map(i => [i.code, i.line]), [['whole-range', 5]]);
});

test('BOM, escaped JSON key text and broken JSON keep accurate line reporting', () => {
  const withBom = '\uFEFF{"env": {"STRATA_DRIVE_TEMP": "/tmp"}}';
  assert.equal(checkRunConfig(withBom).issues[0].line, 1);
  const escaped = '{\n  "paral\\u006ce1": 2\n}';
  assert.equal(checkRunConfig(escaped).issues[0].code, 'unknown-key-near');
  assert.equal(checkRunConfig(escaped).issues[0].line, 2);
  const broken = '{\n  "args": ["--ple-io" "mmap"],\n  "port": 8080\n}';
  assert.equal(checkRunConfig(broken).issues[0].line, 2);
});

test('duplicate keys report the last decoded occurrence used by JSON.parse', () => {
  const text = '{\n"port": 8080,\n"p\\u006frt": 70000\n}';
  assert.deepEqual(checkRunConfig(text).issues.map(i => [i.code, i.line]), [['number-range', 3]]);
});

test('mixed CR, CRLF and LF each count as one line break', () => {
  const text = '{\r"ui_note": ["a",\r\n"b"],\n"port": 70000}';
  assert.equal(checkRunConfig(text).issues[0].line, 4);
});
