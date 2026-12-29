// The local KFD launcher reports an OOM kill as `exited early (137)` / `(SIGKILL)`;
// both the local launcher card and the chat error path must explain it as low memory.
import test from 'node:test';
import assert from 'node:assert/strict';
import { launchFailureMessage } from '../src/lib/local-launch.ts';
import { plainFailure, chatFailure } from '../src/lib/plain-errors.ts';

const MEMORY = 'The model stopped while starting, most likely because the PC ran low on memory.';

for (const detail of [
  'strata-glimmer-kfd exited early (137)',
  'strata-glimmer-kfd exited early (SIGKILL)',
  'strata-glimmer-kfd exited (137)',
]) {
  test(`plain errors explain ${detail} as low memory`, () => {
    const plain = plainFailure(detail);
    assert.equal(plain.kind, 'memory');
    assert.equal(plain.message, MEMORY);
    assert.equal(plain.detail, detail);
    assert.equal(chatFailure(detail).kind, 'memory');
    assert.match(launchFailureMessage(detail, 'kfd'), /メモリが不足/);
  });
}

test('a non-OOM early exit is not misreported as low memory', () => {
  const detail = 'strata-glimmer-kfd exited early (2)';
  assert.notEqual(plainFailure(detail).kind, 'memory');
  assert.doesNotMatch(launchFailureMessage(detail, 'kfd'), /メモリが不足/);
});
