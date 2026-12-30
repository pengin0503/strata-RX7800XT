/**
 * D6 (second half): keep a long draft from taking over the chat.
 *
 * A draft taller than six lines plus 8 px of slack is folded to that height and scrolls inside the
 * textarea; a small button in the composer bar expands it and folds it back. The threshold is measured
 * in CSS pixels from the current computed line height, so Japanese line wrapping, browser zoom and
 * window resizes are all re-measured instead of assuming a fixed 20 px line.
 */
export const COLLAPSE_LINES = 6;
export const FOLD_SLACK_PX = 8;

export interface PromptFoldInput {
  /** Full, unconstrained height of the draft in CSS pixels. */
  scrollHeight: number;
  /** Current computed line height in CSS pixels (zoom-aware). */
  lineHeight: number;
  /** Maximum composer height allowed by the layout. */
  cap: number;
  /** The person asked to see the whole draft. */
  expanded?: boolean;
  maxLines?: number;
  slack?: number;
}

export interface PromptFoldResult {
  /** The draft passes the fold threshold and is worth a toggle button. */
  foldable: boolean;
  /** Currently folded to `height`. */
  folded: boolean;
  /** Target height when folded; null means use the normal full height. */
  height: number | null;
}

export function promptFold({ scrollHeight, lineHeight, cap, expanded = false, maxLines = COLLAPSE_LINES, slack = FOLD_SLACK_PX }: PromptFoldInput): PromptFoldResult {
  const ok = Number.isFinite(scrollHeight) && Number.isFinite(lineHeight) && Number.isFinite(cap)
    && scrollHeight > 0 && lineHeight > 0 && cap > 0 && maxLines >= 1 && slack >= 0;
  if (!ok) return { foldable: false, folded: false, height: null };
  const foldAt = maxLines * lineHeight + slack;
  // If the layout cap is already at or below the fold height, folding would not save any room.
  if (foldAt >= cap) return { foldable: false, folded: false, height: null };
  const foldable = scrollHeight > foldAt;
  const folded = foldable && !expanded;
  return { foldable, folded, height: folded ? Math.round(foldAt) : null };
}

/** Computed `line-height` is `normal` in some browsers: fall back to 1.4 x font size, then 20 px. */
export function promptLineHeight(style: { lineHeight?: string; fontSize?: string } | null | undefined): number {
  const px = (v: string | undefined) => {
    const n = typeof v === 'string' && /px\s*$/.test(v.trim()) ? parseFloat(v) : NaN;
    return Number.isFinite(n) && n > 0 ? n : NaN;
  };
  const direct = px(style?.lineHeight);
  if (Number.isFinite(direct)) return direct;
  const size = px(style?.fontSize);
  return Number.isFinite(size) ? size * 1.4 : 20;
}

export interface FoldableTextarea {
  isConnected?: boolean;
  scrollHeight: number;
  clientHeight: number;
  style: { maxHeight: string; height: string; overflowY: string };
}

/**
 * Measure the unconstrained draft, apply the fold (or the normal cap), and report the fold state.
 * Works with both `field-sizing: content` browsers and the requestAnimationFrame resize fallback.
 */
export function applyPromptHeight(
  el: FoldableTextarea,
  { cap, style = null, expanded = false, getComputedStyle = null }: {
    cap: number;
    style?: { lineHeight?: string; fontSize?: string } | null;
    expanded?: boolean;
    getComputedStyle?: ((el: FoldableTextarea) => { lineHeight?: string; fontSize?: string }) | null;
  },
): PromptFoldResult {
  if (cap <= 0) return { foldable: false, folded: false, height: null };
  const computed = style ?? (typeof getComputedStyle === 'function' ? getComputedStyle(el) : null);
  const lineHeight = promptLineHeight(computed);
  // Measure full content before any cap or fold constrains it.
  el.style.maxHeight = '';
  el.style.height = 'auto';
  const scrollHeight = Math.max(el.scrollHeight, el.clientHeight);
  const result = promptFold({ scrollHeight, lineHeight, cap, expanded });
  el.style.maxHeight = result.folded ? `${result.height}px` : `${cap}px`;
  el.style.overflowY = result.folded ? 'auto' : 'hidden';
  if (result.folded) {
    // Explicit height so browsers without `field-sizing: content` also show the full six lines before scrolling.
    el.style.height = `${result.height}px`;
  } else if (typeof CSS !== 'undefined' && typeof CSS.supports === 'function' && CSS.supports('field-sizing', 'content')) {
    el.style.height = 'auto';
  } else {
    el.style.height = `${Math.min(cap, scrollHeight)}px`;
  }
  return result;
}
