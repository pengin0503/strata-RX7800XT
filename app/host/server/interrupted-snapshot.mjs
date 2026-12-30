/**
 * X15: one request, two saves — generating on the host, interrupted in the page.
 *
 * When a page reloads or a second window catches a reply that was still streaming on the host, the local
 * copy marks the last assistant message as interrupted (`streaming` cleared, `error`/`errorCode` set) and
 * updates `updatedAt`, while the host file still says `streaming: true`. Both files describe the same
 * conversation and the same request, so overwriting one with the other must not create a conflict copy.
 *
 * Everything durable is compared: every past message and its words, tools and their results, permission
 * and approval state, attachments, photos, quotes, preferences, title and workspace. Only timing fields,
 * live tool drafts and the streaming/interruption markers of the last assistant message are ignored.
 * Any other difference keeps both versions as a conflict.
 */

const TIME_KEYS = new Set(['at', 'updatedAt', 'savedAt', 'ackedAt', 'lastReadAt', 'startedAt', 'endedAt', 'nextAt', 'createdAt']);
/** Live per-message measurements and streaming markers: they describe how the reply arrived, not what was said. */
const MESSAGE_VOLATILE = new Set([
  'at', 'streaming', 'error', 'errorCode', 'errorDetail', 'requestId', 'drafts',
  'ttftMs', 'tps', 'promptTps', 'durationMs', 'tokens', 'inputTokens',
  'contextUsed', 'usageSource', 'reasoningStartedAt', 'reasoningMs',
]);
const TOP_VOLATILE = new Set(['updatedAt', 'savedAt', 'ackedAt', 'lastReadAt']);

const isPlain = value => value !== null && typeof value === 'object' && !Array.isArray(value);

/** Stable JSON of a value, dropping only timing keys anywhere below the session's top level. */
function canonical(value) {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  if (!isPlain(value)) return JSON.stringify(value) ?? 'null';
  const keys = Object.keys(value).filter(k => !TIME_KEYS.has(k)).sort();
  return `{${keys.map(k => `${JSON.stringify(k)}:${canonical(value[k])}`).join(',')}}`;
}

function canonicalMessage(message) {
  if (!isPlain(message)) return canonical(message);
  const keys = Object.keys(message).filter(k => !MESSAGE_VOLATILE.has(k)).sort();
  return `{${keys.map(k => `${JSON.stringify(k)}:${canonical(message[k])}`).join(',')}}`;
}

function canonicalSession(session) {
  if (!isPlain(session) || typeof session.id !== 'string' || !Array.isArray(session.messages)) return null;
  const keys = Object.keys(session).filter(k => !TOP_VOLATILE.has(k) && k !== 'messages').sort();
  const head = keys.map(k => `${JSON.stringify(k)}:${canonical(session[k])}`).join(',');
  return `{${head}${head ? ',' : ''}"messages":[${session.messages.map(canonicalMessage).join(',')}]}`;
}

/** The last assistant message is the one that can be generating or interrupted. */
function lastAssistant(session) {
  const list = isPlain(session) && Array.isArray(session.messages) ? session.messages : null;
  if (!list) return null;
  for (let i = list.length - 1; i >= 0; i--) {
    if (isPlain(list[i]) && list[i].role === 'assistant') return list[i];
  }
  return null;
}

const generating = message => message?.streaming === true;
const interrupted = message => !!message && (message.streaming === false
  || typeof message.error === 'string' && message.error.trim() !== ''
  || typeof message.errorCode === 'string' && message.errorCode.trim() !== '');

/**
 * True when `stored` and `incoming` differ only by time and by a generating -> interrupted transition
 * of the same last assistant message. Returns false for malformed input or any durable difference.
 */
export function sameInterruptedSnapshot(stored, incoming) {
  if (!isPlain(stored) || !isPlain(incoming) || stored.id !== incoming.id) return false;
  const before = canonicalSession(stored), after = canonicalSession(incoming);
  if (!before || !after || before !== after) return false;
  const storedReply = lastAssistant(stored), incomingReply = lastAssistant(incoming);
  if (!storedReply || !incomingReply || storedReply.id !== incomingReply.id) return false;
  return (generating(storedReply) && interrupted(incomingReply))
    || (generating(incomingReply) && interrupted(storedReply));
}
