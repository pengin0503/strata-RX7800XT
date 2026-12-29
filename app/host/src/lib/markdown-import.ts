/**
 * Import a conversation exported as Markdown by Strata's "Export conversation"
 * (upstream v0.2.45 Web UI R4 Markdown import/export).
 * Pure parser: no DOM or store dependency.
 */
export interface ParsedMarkdownMessage {
  role: 'user' | 'assistant' | 'system';
  content: string;
}
export interface ParsedMarkdownConversation {
  title: string;
  messages: ParsedMarkdownMessage[];
}

const MAX_CHARS = 12 * 1024 * 1024;
const MAX_MESSAGES = 2000;
const MAX_MESSAGE_CHARS = 200_000;

/** Parse `# Title` + `## user` / `## assistant` / `## system` sections. */
export function parseMarkdownConversation(source: string): ParsedMarkdownConversation | null {
  if (typeof source !== 'string' || !source.trim() || source.length > MAX_CHARS) return null;
  const text = source.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n');
  const lines = text.split('\n');
  let title = '';
  const messages: ParsedMarkdownMessage[] = [];
  let current: ParsedMarkdownMessage | null = null;
  let body: string[] = [];
  let fence = '';

  const flush = () => {
    if (!current) return;
    const content = body.join('\n').trim();
    if (content) messages.push({ ...current, content: content.slice(0, MAX_MESSAGE_CHARS) });
    current = null;
    body = [];
  };

  for (const line of lines) {
    const marker = /^\s*(`{3,}|~{3,})/.exec(line);
    if (marker) {
      if (!fence) fence = marker[1][0].repeat(marker[1].length);
      else if (marker[1][0] === fence[0] && marker[1].length >= fence.length) fence = '';
    }
    if (fence && current) { body.push(line); continue; }
    const h2 = /^##\s+(user|assistant|system)\s*:?\s*$/i.exec(line.trim());
    if (h2) {
      flush();
      if (messages.length >= MAX_MESSAGES) break;
      current = { role: h2[1].toLowerCase() as ParsedMarkdownMessage['role'], content: '' };
      continue;
    }
    if (!current) {
      const h1 = /^#\s+(.+?)\s*#*$/.exec(line.trim());
      if (h1 && !title) title = h1[1].trim();
      continue;
    }
    body.push(line);
  }
  flush();
  if (!messages.length) return null;
  return {
    title: (title || 'Imported conversation').slice(0, 120),
    messages,
  };
}

/** Build a safe filename for a Markdown export (shared with the GUI export helper). */
export function markdownFilename(title: string): string {
  const safe = String(title ?? '').replace(/[\\/:*?"<>|\x00-\x1f\s]+/g, ' ').trim().slice(0, 60);
  return (!safe || safe === '.' || safe === '..' ? 'conversation' : safe) + '.md';
}
