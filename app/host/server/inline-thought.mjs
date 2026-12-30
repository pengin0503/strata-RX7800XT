/**
 * Leading inline `<think>...</think>` splitter for completion streams (X01/X02).
 *
 * Some local engines put structured reasoning into `reasoning_content`, others send one
 * `delta.content` text stream with `<think>` markup at the start. Structured reasoning wins
 * when present, so callers bypass this splitter entirely in that case. When a leading
 * `<think>` is present, everything up to the first `</think>` is a reasoning frame; text
 * after it is literal answer text, so code examples containing `<think>🎮</think>` stay
 * untouched. Split tags across reads are held back as incomplete prefixes only.
 *
 * Pure over two sinks: no sockets, no host state, no timers.
 */
const OPEN = '<think>';
const CLOSE = '</think>';

const asciiLower = s => s.replace(/[A-Z]/g, ch => String.fromCharCode(ch.charCodeAt(0) + 32));
const closeTag = /<\/think>/i;

export function createInlineThought(onReasoning, onAnswer) {
  let mode = 'start'; // 'start' (undecided), 'think' (inside <think>), 'answer' (literal)
  let held = '';

  function emitAnswer(text) {
    if (text) onAnswer(text);
  }
  function emitReasoning(text) {
    if (text) onReasoning(text);
  }
  function consumeAnswer(text) {
    mode = 'answer';
    emitAnswer(text);
  }
  function consumeThink(text) {
    const combined = held + text;
    // Search original text: Unicode case folding can change string length.
    if (!combined.includes('<')) {
      held = '';
      emitReasoning(combined);
      return;
    }
    const idx = asciiLower(combined).indexOf(CLOSE);
    if (idx >= 0) {
      held = '';
      emitReasoning(combined.slice(0, idx));
      consumeAnswer(combined.slice(idx + CLOSE.length));
      return;
    }
    const start = combined.lastIndexOf('<');
    const suffix = combined.length - start < CLOSE.length ? combined.slice(start) : '';
    held = suffix && CLOSE.startsWith(asciiLower(suffix)) ? suffix : '';
    emitReasoning(held ? combined.slice(0, start) : combined);
  }

  return {
    push(text) {
      if (!text) return;
      if (mode === 'answer') { emitAnswer(text); return; }
      if (mode === 'think') { consumeThink(text); return; }
      const combined = held + text;
      const prefix = asciiLower(combined.slice(0, OPEN.length));
      if (combined.length < OPEN.length && OPEN.startsWith(prefix)) {
        held = combined; // still might turn out to be a leading <think>
        return;
      }
      if (prefix === OPEN) {
        held = '';
        mode = 'think';
        consumeThink(combined.slice(OPEN.length));
        return;
      }
      held = '';
      consumeAnswer(combined);
    },
    /** False when the stream ended with an unclosed `<think>` tag (a preserved partial). */
    finish() {
      if (mode === 'think') {
        emitReasoning(held);
        held = '';
        return false;
      }
      if (mode === 'start' && held) {
        emitAnswer(held);
        held = '';
        return false;
      }
      return true;
    },
  };
}
