import { realpathSync } from 'node:fs';
import { isAbsolute, resolve } from 'node:path';

export const name = 'strata-edit-recovery';
export const inject = ['workingDirectory'];

const missingText = /^(?:Error: )?old_string was not found in "([^"\r\n]+)"/u;
const readXmlPath = /<path>([^<\r\n]+)<\/path>\s*<type>file<\/type>/u;
const guidance = 'Use Read on this file now. If the intended change is already present, verify it. Otherwise build the edit from the current contents and preserve other changes.';

const pathKey = path => {
  if (typeof path !== 'string' || !path.trim()) return null;
  const cleaned = path.replace(/\0/g, '');
  if (!cleaned.trim()) return null;
  let full = resolve(cleaned);
  try { full = realpathSync.native(full); } catch { /* file may not exist yet */ }
  return process.platform === 'win32' ? full.toLowerCase() : full;
};

function extractReadPath(data, message) {
  if (Array.isArray(data?.meta?.lines) && typeof data.meta.path === 'string' && !data.meta.path.includes('\0') && isAbsolute(data.meta.path)) {
    return data.meta.path;
  }
  if (Array.isArray(message?.content)) {
    for (const part of message.content) {
      if (part?.type !== 'text' || typeof part.text !== 'string') continue;
      const m = readXmlPath.exec(part.text);
      if (m && !m[1].includes('\0') && isAbsolute(m[1])) return m[1];
    }
  }
  return null;
}

function extractMissingEditPath(content) {
  if (!Array.isArray(content)) return null;
  for (const part of content) {
    if (part?.type !== 'text' || typeof part.text !== 'string') continue;
    const m = missingText.exec(part.text);
    if (m && !m[1].includes('\0') && isAbsolute(m[1])) return m[1];
  }
  return null;
}

/** Look for a real Edit conflict or a later successful Read in this session.
 * Match the resolved path reported by the filesystem, even after a cwd change. */
function needsRead(log, target) {
  if (!Array.isArray(log) || !target) return false;
  const outcomes = new Map();
  for (let i = log.length - 1; i >= 0; i--) {
    const entry = log[i];
    if (!entry || typeof entry !== 'object') continue;
    const { type, data } = entry;
    if (type === 'tool/result') {
      const message = data?.message;
      const id = message?.toolCallId;
      if (typeof id !== 'string' || !id) continue;
      const readFile = message.isError !== true ? extractReadPath(data, message) : null;
      if (readFile && pathKey(readFile) === target) {
        outcomes.set(id, 'read');
      } else if (message.isError === true) {
        const file = extractMissingEditPath(message.content);
        if (file && pathKey(file) === target) outcomes.set(id, 'edit');
      }
    } else if (type === 'tool/call' && typeof data?.callId === 'string' && outcomes.get(data.callId) === data?.name) {
      return data.name === 'edit';
    }
  }
  return false;
}

export function apply(ctx) {
  if (!ctx || typeof ctx.on !== 'function') return;

  ctx.on('tools/pre-execute', (exec, next) => {
    const session = exec?.agent?.session;
    const file = exec?.arguments?.file_path;
    if (!session || !['edit', 'write'].includes(exec.name) || typeof file !== 'string' || !file.trim() || exec.signal?.aborted) return next();
    const cleanedFile = file.replace(/\0/g, '');
    if (!cleanedFile.trim()) return next();
    const cwd = ctx.workingDirectory?.get?.(session);
    const target = pathKey(typeof cwd === 'string' && cwd ? resolve(cwd, cleanedFile) : resolve(cleanedFile));
    if (!needsRead(session.log, target)) return next();
    return { kind: 'deny', reason: 'A previous edit could not find its original text. ' + guidance };
  });

  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next();
    if (!decision || decision.kind !== 'accept' || exec?.name !== 'edit' || !result?.isError || exec.signal?.aborted
      || !missingText.test(String(result.error?.message ?? ''))) return decision;
    const baseContent = Array.isArray(decision.content) ? decision.content : Array.isArray(result.content) ? result.content : [];
    return { ...decision, content: [...baseContent, { type: 'text', text: guidance }] };
  });
}
