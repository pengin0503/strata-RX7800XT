/**
 * X19 (v0.2.45/46 download-state sharing): discard stale native-state snapshots by generation.
 *
 * The host pushes its whole native state on SSE at every progress step while the page also polls
 * `/api/native`. Two readers can therefore finish out of order: a slow poll or a delayed SSE frame
 * may carry an older job list and roll a newer state back (a paused install appearing to run again,
 * or a finished job losing its error). Every host emission carries a monotonic `generation`; the
 * page only accepts a snapshot whose generation is at least as new as what it already applied.
 *
 * Books without a generation (an older host) fall back to the existing request-revision ordering.
 */

/** Extract a usable monotonic generation, or null when the host did not provide one. */
export function nativeStateGeneration(value: unknown): number | null {
  if (!value || typeof value !== 'object') return null;
  const raw = (value as { generation?: unknown }).generation;
  return typeof raw === 'number' && Number.isSafeInteger(raw) && raw >= 0 ? raw : null;
}

/** True when `incoming` is older than the applied `current` state or any generation already seen. */
export function isStaleNativeState(
  current: unknown,
  incoming: unknown,
  seenGeneration = -1,
): boolean {
  const incomingGen = nativeStateGeneration(incoming);
  if (incomingGen === null) return false;
  if (incomingGen < seenGeneration) return true;
  const currentGen = nativeStateGeneration(current);
  return currentGen !== null && incomingGen < currentGen;
}
