import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createAgentAndOpenAiRoutes } from '../server/index-routes-agent.mjs';

/**
 * #7099, the second trigger: the chat toolbar's "Pause for update" button (and /pause-for-update) calls the same prepareForUpdate and had no way back.
 * The toolbar button now turns into "Resume agents" while the host is paused; /resume-agents does the same; the host refuses a resume while an update runs.
 */

const src = p => readFileSync(new URL(p, import.meta.url), 'utf8');

test('the host route resumes only when no "Update Strata" job is running; the page offers it as a button and as /resume-agents', async () => {
  const jobs = [{ kind: 'other', state: 'running' }, { kind: 'update-strata', state: 'running' }];
  let calls = 0;
  const { handleAgentApi } = createAgentAndOpenAiRoutes({
    shellNotifier: null, llmProxy: {}, native: { state: () => ({ jobs }) },
    agent: { async resumeAfterUpdate() { calls++; return { resumed: true }; } },
  });
  async function resume() {
    const res = { writeHead(status) { this.status = status; }, end(text) { this.body = JSON.parse(text); } };
    await handleAgentApi({}, res, '/api/chat/resume-after-update', 'POST');
    return res;
  }
  const blocked = await resume();
  assert.equal(blocked.status, 409);
  assert.match(blocked.body.error, /update is running/i);
  assert.equal(calls, 0, 'do not resume under an active update');
  jobs[1].state = 'done';
  const allowed = await resume();
  assert.equal(allowed.status, 200);
  assert.deepEqual(allowed.body, { resumed: true });
  assert.equal(calls, 1, 'an unrelated running job does not block resume');
  const chat = src('../src/screens/Chat.tsx'), pauseLib = src('../src/lib/agent-pause.ts'), card = src('../src/components/SidebarUpdateCard.tsx');
  assert.match(pauseLib, /api\.post\('\/api\/chat\/resume-after-update'/);
  assert.match(chat, /id: 'resume-agents', label: '\/resume-agents', hint: 'Let the paused agents work again'/);
  assert.match(card, /\/api\/agent\/status/);
  assert.match(card, /if \(paused\) \{ if \(await resumeAfterUpdate\(\)\) setPaused\(false\); \}/);
});
