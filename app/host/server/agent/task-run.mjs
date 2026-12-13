/**
 * A scheduled task as the agent: a Harness session of its own, under the mode the task was given, tools included.
 *
 * Nobody is at the screen when it runs, so a request for approval is answered "no" at once and reported in the result: nothing is
 * changed without a person saying yes. (Plan changes nothing; Manual therefore stops at the first change and says what it was; Bypass
 * is full access and asks nothing.) Every run starts a fresh session, so yesterday's run does not fill today's context.
 */
import { taskReport } from '../task-report.mjs';

const MAX_TEXT_CHARS = 512 * 1024;
const MAX_CARDS = 200;
const MAX_FILES = 30;

/**
 * @param {{agent: object, choice: () => ({instanceId:string}|{connectionId:string, modelId:string}|null), workspace: string}} deps `choice` names the model the task runs on
 * @returns {(task: object, signal?: AbortSignal) => Promise<{text:string, attention:string|null, demo:boolean}|null>} null = no local model is ready (the caller falls back)
 */
export function createAgentTaskRunner({ agent, choice, workspace }) {
  return async function runAgentTask(task, signal) {
    if (!task || typeof task !== 'object') throw new Error('Invalid task.');
    signal?.throwIfAborted();
    const model = choice();
    if (!model) return null;
    signal?.throwIfAborted();
    const chatId = `task:${task.id}`;
    const cards = new Map();
    const deniedCalls = new Set();
    let text = '', failure = null;
    const files = new Map();
    const stop = () => {
      try { void Promise.resolve(agent.stop?.(chatId)).catch(() => {}); } catch { /* best effort */ }
    };
    signal?.addEventListener('abort', stop, { once: true });
    try {
      await agent.runTurn({
        chatId, message: task.prompt, workspacePath: workspace, choice: model, mode: task.mode ?? 'plan', history: [],
        onFrame: frame => {
          if (!frame || typeof frame !== 'object') return;
          if (frame.type === 'delta') {
            const chunk = typeof frame.text === 'string' ? frame.text : '';
            if (chunk && text.length < MAX_TEXT_CHARS) text += chunk.slice(0, MAX_TEXT_CHARS - text.length);
          } else if (frame.type === 'error') {
            failure = String(frame.message ?? 'Task failed.');
          } else if (frame.type === 'deliverable' && frame.abs && (files.has(frame.abs) || files.size < MAX_FILES)) {
            files.set(frame.abs, { name: frame.name ?? frame.path, path: frame.abs });
          } else if (frame.type === 'agent-tool' && frame.tool && typeof frame.tool === 'object' && frame.tool.id) {
            if (cards.has(frame.tool.id) || cards.size < MAX_CARDS) {
              cards.set(frame.tool.id, { ...(cards.get(frame.tool.id) ?? {}), ...frame.tool });
            }
            if (frame.tool.state === 'proposed' && !deniedCalls.has(frame.tool.id)) {
              deniedCalls.add(frame.tool.id);
              try { void Promise.resolve(agent.approve?.({ chatId, callId: frame.tool.id, decision: 'deny' })).catch(() => {}); } catch { /* best effort */ }
            }
          }
        },
      });
    } finally {
      signal?.removeEventListener('abort', stop);
      try { await Promise.resolve(agent.forget?.(chatId)).catch(() => {}); } catch { /* best effort */ }
    }
    signal?.throwIfAborted();
    if (failure) throw new Error(failure);
    return { ...taskReport({ text, cards: [...cards.values()] }), files: [...files.values()] };
  };
}
