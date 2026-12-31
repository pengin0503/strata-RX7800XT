import { plainEngineError } from './update-messages.mjs';

/**
 * Settings > Engine: the engines installed on this computer, switched and deleted through Control (`strata components engines | use | remove`),
 * the same code the Terminal runs. This module only asks, and turns Control's answer into plain words; it never touches an engine folder itself.
 * Nothing here downloads: a switch uses what is installed.
 */

const FAMILIES = ['qwen'];
/** The engine of a Qwen4 model shape (strata_control/engine_library.py SHAPE_PREFIX, shape_engine.SHAPE_RE). */
const SHAPE_FAMILY = /^shape:[a-z][a-z0-9_]{1,21}[a-z0-9]$/;

/** { status, body } for GET /api/engines. Without Control (a source checkout) the list is not available and the page says so. */
const inventories = new WeakMap();
export function listEngines(control) {
  if (!control || typeof control.engines !== 'function') return readEngines(control);
  const pending = inventories.get(control);
  if (pending) return pending;
  const request = readEngines(control).finally(() => {
    if (inventories.get(control) === request) inventories.delete(control);
  });
  inventories.set(control, request);
  return request;
}

async function readEngines(control) {
  if (typeof control?.engines !== 'function') return { status: 200, body: { available: false, families: [], total_bytes: 0 } };
  try {
    const listing = await control.engines();
    const families = Array.isArray(listing?.families) ? listing.families : [];
    const bytes = Number(listing?.total_bytes);
    const total_bytes = Number.isFinite(bytes) && bytes >= 0 ? bytes : 0;
    return { status: 200, body: { available: true, families, total_bytes, serving: listing?.serving === true } };
  } catch (error) {
    return { status: 500, body: { error: "The installed engines couldn't be read.", details: String(error?.message ?? error) } };
  }
}

/**
 * { status, body } for POST /api/engines/use and /api/engines/remove. `modelsRunning()` says whether the app has a model loaded: a switch then
 * answers at once with the one next step (stop it first); a delete of an engine nothing uses is allowed, Control refuses the one in use.
 */
export async function changeEngine(control, action, body, { modelsRunning = () => false } = {}) {
  if (action !== 'use' && action !== 'remove') {
    return { status: 400, body: { error: 'Choose an engine from the list.' } };
  }
  const handler = action === 'use' ? control?.useEngine : control?.removeEngine;
  if (typeof handler !== 'function') return { status: 501, body: { error: 'Engines can be switched and deleted in the installed Strata app.' } };
  const family = body?.family, folder = body?.folder;
  if (typeof family !== 'string' || !(FAMILIES.includes(family) || SHAPE_FAMILY.test(family)) || typeof folder !== 'string' || !/^[0-9A-Za-z][\w.+-]*$/.test(folder)) {
    return { status: 400, body: { error: 'Choose an engine from the list.' } };
  }
  if (action === 'use' && modelsRunning()) {
    return { status: 409, body: { error: 'A model is running, so nothing was changed. Unload the model in Models, then try again.' } };
  }
  try {
    const result = await handler.call(control, { family, folder });
    // A list read started before this mutation no longer describes the installed set.
    inventories.delete(control);
    const payload = result && typeof result === 'object' && !Array.isArray(result) ? result : {};
    return { status: 200, body: { ok: true, ...payload } };
  } catch (error) {
    const plain = plainEngineError(error, action === 'use' ? 'switch' : 'delete');
    return { status: plain.message.startsWith('A model is running') ? 409 : 400, body: { error: plain.message, details: plain.details } };
  }
}
