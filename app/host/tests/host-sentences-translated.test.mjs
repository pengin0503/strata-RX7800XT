// Owner 11-16: 0.2.16 ships with every language checked. Three older English sentences that this round's fixes show had no catalog key, so
// they stayed English in every language: the answer an approval card ends with when nothing waits for it any more (#5308), the toast when an
// answer was not delivered, and the context-size error whose number #4249 changed. Each now has a key and translations (drafts on the
// lane's [DRAFT] list), and the approval card passes an error result through tr().
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const src = p => readFileSync(new URL(p, import.meta.url), 'utf8');

test('the approval card shows an error result in the person\'s language; other results as the tool wrote them', () => {
  assert.ok(src('../src/components/ApprovalCard.tsx').includes("{t.result ? <p className=\"small\">{t.state === 'error' ? tr(t.result) : t.result}</p> : null}"));
});
