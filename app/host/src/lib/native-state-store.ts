/**
 * Shared native-state store (X19): one snapshot at a time, ordered by host generation and request revision.
 *
 * The host pushes its whole state over SSE and also answers `/api/native` polls. Both readers can finish
 * out of order; the store keeps the newest generation so a delayed frame or a slow poll cannot roll a
 * newer job state backwards. Request revisions keep older readers out even when the host has no generation.
 */
import { isStaleNativeState, nativeStateGeneration } from './native-generation.ts';

export function createNativeStateStore() {
  let state: unknown = null;
  let lastStateJson = '';
  const listeners = new Set<() => void>();
  let issued = 0, accepted = 0, seenGeneration = -1;

  const subscribe = (fn: () => void) => {
    listeners.add(fn);
    return () => { listeners.delete(fn); };
  };
  const nextRevision = () => ++issued;
  const get = () => state;
  const acceptedRevision = () => accepted;
  const notify = () => { listeners.forEach(fn => fn()); };
  const put = (value: unknown, revision = ++issued): boolean => {
    if (revision < accepted) return false;
    if (isStaleNativeState(state, value, seenGeneration)) return false;
    accepted = revision;
    const generation = nativeStateGeneration(value);
    if (generation !== null) seenGeneration = generation;
    const nextJson = JSON.stringify(value);
    if (state && nextJson === lastStateJson) return false;
    lastStateJson = nextJson;
    state = value;
    notify();
    return true;
  };

  return { subscribe, nextRevision, get, acceptedRevision, notify, put };
}
