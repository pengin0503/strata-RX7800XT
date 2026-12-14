/** The newest line of the model's reasoning, trimmed for one compact row (while it is still reasoning, the row shows what it is thinking about). */
export function lastReasoningLine(text: string | undefined, max = 110): string {
  const raw = String(text ?? '');
  if (max <= 0) return '';
  // The preview refreshes on every delta. Walk backward only as far as
  // necessary instead of splitting and formatting the full reasoning trace.
  for (let end = raw.length; end > 0;) {
    const start = raw.lastIndexOf('\n', end - 1) + 1;
    const line = raw.slice(start, end).replace(/^[\s>*#\-•\d.]+/, '').replace(/[*_`]/g, '')
      .replace(/([a-z])\.([A-Z])/g, '$1. $2').trim();
    if (line) {
      if (line.length <= max) return line;
      let cut = max - 1;
      if (cut > 0 && /[\uD800-\uDBFF]/.test(line[cut - 1])) cut--;
      return line.slice(0, cut) + '…';
    }
    end = start - 1;
  }
  return '';
}

/** "38s", "1m 04s": how long the model reasoned. null when it is too short to be worth saying. */
export function thoughtDuration(ms: number | undefined): string | null {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms < 1000) return null;
  const total = Math.round(ms / 1000);
  return total < 60 ? `${total}s` : `${Math.floor(total / 60)}m ${String(total % 60).padStart(2, '0')}s`;
}

/** Is a scrolling box at its bottom (within a few pixels)? Reasoning sticks to the bottom only while the person has not scrolled up. */
export function atBottom(el: { scrollHeight: number; scrollTop: number; clientHeight: number }, slack = 24): boolean {
  return el.scrollHeight - el.scrollTop - el.clientHeight <= slack;
}
