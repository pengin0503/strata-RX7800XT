/**
 * Composer focus when returning to an empty chat (upstream v0.2.46 #12255 / design D6).
 *
 * The chat screen used to focus the prompt textarea on every render where setup was hidden, a model was ready and
 * the chat had no messages. Returning from another screen (or finishing setup) therefore stole focus from another
 * input, from keyboard navigation, from an open menu or dialog, or cut an active IME composition short.
 * This pure decision leaves focus alone whenever anything other than the page body owns it.
 */

/** Surfaces that hold focus until they close; a dialog or menu must not be bypassed. */
export const OPEN_SURFACE_SELECTOR = '[role="dialog"][data-open="true"], [role="menu"][data-open="true"], [data-menu-open="true"], [aria-modal="true"]';

export interface FocusDocument {
  activeElement?: unknown;
  body?: unknown;
  documentElement?: unknown;
  querySelector?: (selector: string) => unknown;
}

export function shouldFocusComposerOnReturn(doc: FocusDocument | null | undefined, composer: unknown): boolean {
  if (!doc || !composer) return false;
  if (typeof doc.querySelector === 'function' && doc.querySelector(OPEN_SURFACE_SELECTOR)) return false;
  const active = doc.activeElement as { isComposing?: boolean; keyCode?: number } | null | undefined;
  if (active && (active.isComposing === true || active.keyCode === 229)) return false;
  // Only an unfocused page (body/documentElement, or nothing) should hand focus to the composer.
  if (active == null || active === doc.body || active === doc.documentElement) return true;
  return false;
}
