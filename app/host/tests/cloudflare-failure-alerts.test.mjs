// Cloudflare tunnel setup failures announce plain sentences; raw technical text stays under Details.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const dialog = readFileSync(new URL('../src/components/CloudflareDialog.tsx', import.meta.url), 'utf8');
const FALLBACK = 'Check your internet connection, then retry.';

test('tunnel errors go through guiFailureText with the catalogued fallback', () => {
  assert.match(dialog, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors';/);
  assert.ok(dialog.includes(`const TUNNEL_FAILURE_FALLBACK = '${FALLBACK}';`));
  assert.match(dialog, /const tunnelFailureText = \(raw: unknown\) => guiFailureText\(raw, tr\(TUNNEL_FAILURE_FALLBACK\)\);/);
  assert.match(dialog, /const rawFailure = error \|\| tunnel\?\.error \|\| '';/);
  assert.match(dialog, /const plainFailure = rawFailure \? tunnelFailureText\(rawFailure\) : '';/);
  assert.match(dialog, /<ErrorNotice message=\{plainFailure\} detail=\{plainFailure !== rawFailure \? rawFailure : undefined\} next=\{tr\(TUNNEL_FAILURE_FALLBACK\)\}\/>/);
  assert.equal((dialog.match(/setError\(e instanceof Error \? e\.message : String\(e\)\)/g) ?? []).length, 4);
});

test('browser fetch failures become the catalogued sentence and known connector rules stay intact', () => {
  assert.equal(guiFailureText(new Error('Failed to fetch'), FALLBACK), FALLBACK);
  assert.equal(
    guiFailureText('connector (cloudflared) is not installed on this computer', FALLBACK),
    'Strata could not find Cloudflare’s connector (cloudflared) on this computer.',
  );
});
