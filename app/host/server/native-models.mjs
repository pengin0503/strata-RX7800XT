/** The native model list for GET /v1/models. meta.n_ctx is the context window in tokens, the key serve/server.py uses; it is left out when unknown, never 0 (#351, #3931).
 * #6180: the rows mirror the rest of the engine's /v1/models shape too — a status object, architecture modalities, and one entry per alias
 * (an alias row repeats its instance's entry with the id swapped and alias_of naming the canonical id), so a client that auto-detects
 * through the app sees the same thing as through the engine's private port. */
const tokens = value => Number.isSafeInteger(value) && value > 0 ? value : undefined;

export function nativeModelEntries(instances) {
  const rows = [];
  if (!Array.isArray(instances)) return rows;
  const valid=instances.filter(i=>i?.status==='ready'&&typeof i.apiModelId==='string'&&i.apiModelId.trim());
  const canonical=new Set(valid.map(i=>i.apiModelId.trim().toLowerCase()));
  const aliasOwners=new Map();
  for(const i of valid){for(const alias of new Set((Array.isArray(i.aliases)?i.aliases:[]).filter(a=>typeof a==='string'&&a.trim()).map(a=>a.trim().toLowerCase())))aliasOwners.set(alias,(aliasOwners.get(alias)??0)+1);}
  for (const i of valid) {
    if (!i || i.status !== 'ready' || typeof i.apiModelId !== 'string' || !i.apiModelId.trim()) continue;
    const n_ctx = tokens(i.metrics?.engine?.max_context) ?? tokens(i.context);
    const aliases=(Array.isArray(i.aliases)?i.aliases:[]).filter(a=>typeof a==='string'&&a.trim()&&(a.trim().toLowerCase()===i.apiModelId.trim().toLowerCase()||!canonical.has(a.trim().toLowerCase())&&aliasOwners.get(a.trim().toLowerCase())===1));
    // #5893: also as context_length, the field OpenAI-style clients read; a client that needs the window then has no reason to use the
    // engine's private port, whose key is new at every load
    const entry = {
      id: i.apiModelId,
      object: 'model',
      owned_by: 'strata',
      status: { value: 'loaded' },
      architecture: { input_modalities: i.vision ? ['text', 'image'] : ['text'], output_modalities: ['text'] },
      ...(n_ctx ? { context_length: n_ctx } : {}),
      meta: { instanceId: i.id, gpus:Array.isArray(i.gpus)?[...i.gpus]:i.gpus,label:i.label,aliases:[...aliases], ...(n_ctx ? { n_ctx } : {}) },
    };
    rows.push(entry);
    // Alias rows mirror the engine: full entries that name their canonical id. The app's default alias is often the model tag itself,
    // so an alias equal to the canonical id is skipped rather than duplicating the row.
    const seen=new Set([i.apiModelId.trim().toLowerCase()]);
    for (const alias of aliases) {
      if (typeof alias !== 'string' || !alias || seen.has(alias.trim().toLowerCase()))continue;
      seen.add(alias.trim().toLowerCase());
      rows.push({...entry,meta:{...entry.meta,gpus:Array.isArray(entry.meta.gpus)?[...entry.meta.gpus]:entry.meta.gpus,aliases:[...aliases]},id:alias,alias_of:i.apiModelId});
    }
  }
  return rows;
}

// A canonical name wins over an alias. Never advertise a shared alias as
// pointing at just one of its owners, or shadow a running model.
export function lazyModelEntries(models, existingIds = new Set()) {
  const key = id => id.trim().toLowerCase();
  const reserved = new Set([...existingIds].map(key));
  const ids = new Set(models.map(m => key(m.apiModelId)));
  const counts = new Map();
  for (const model of models) {
    for (const name of new Set(model.aliases.map(key))) counts.set(name, (counts.get(name) ?? 0) + 1);
  }
  const rows = [];
  for (const model of models) {
    const id = model.apiModelId;
    if (reserved.has(key(id))) continue;
    const n_ctx = tokens(model.context);
    const aliases = model.aliases.filter(a => !reserved.has(key(a)) && !ids.has(key(a)) && counts.get(key(a)) === 1);
    const entry = {
      id, object: 'model', owned_by: 'strata',
      status: { value: 'unloaded', lazy_load: true },
      architecture: { input_modalities: model.vision ? ['text', 'image'] : ['text'], output_modalities: ['text'] },
      ...(n_ctx ? { context_length: n_ctx } : {}),
      meta: { label: model.label, lazy_load: true, aliases, ...(n_ctx ? { n_ctx } : {}) },
    };
    rows.push(entry);
    reserved.add(key(id));
    for (const alias of aliases) {
      if (reserved.has(key(alias))) continue;
      reserved.add(key(alias));
      rows.push({ ...entry, id: alias, alias_of: id });
    }
  }
  return rows;
}

export function lazyTargets(models, asked) {
  if (asked === undefined) return models;
  const needle = asked.trim().toLowerCase();
  const exact = models.filter(m => m.apiModelId.toLowerCase() === needle);
  return exact.length ? exact : models.filter(m => m.aliases.some(a => a.toLowerCase() === needle));
}
