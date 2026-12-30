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

const isPrefixOf = (prefix, whole) =>
  prefix.length > 0 && prefix.length < whole.length &&
  whole.toLowerCase().startsWith(prefix.toLowerCase());

/** Trailing suffix of `text` that still might be the beginning of `CLOSE`. */
function heldCloseSuffix(text) {
  for (let n = Math.min(CLOSE.length - 1, text.length); n > 0; n--) {
    if (isPrefixOf(text.slice(-n), CLOSE)) return n;
  }
  return 0;
}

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
    const idx = combined.toLowerCase().indexOf(CLOSE.toLowerCase());
    if (idx >= 0) {
      held = '';
      emitReasoning(combined.slice(0, idx));
      consumeAnswer(combined.slice(idx + CLOSE.length));
      return;
    }
    const keep = heldCloseSuffix(combined);
    emitReasoning(combined.slice(0, combined.length - keep));
    held = combined.slice(combined.length - keep);
  }

  return {
    push(text) {
      if (!text) return;
      if (mode === 'answer') { emitAnswer(text); return; }
      if (mode === 'think') { consumeThink(text); return; }
      const combined = held + text;
      if (OPEN.toLowerCase().startsWith(combined.toLowerCase()) && combined.length < OPEN.length) {
        held = combined; // still might turn out to be a leading <think>
        return;
      }
      if (combined.toLowerCase().startsWith(OPEN.toLowerCase())) {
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
