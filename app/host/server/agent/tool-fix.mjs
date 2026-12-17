/**
 * TOOLCALL-B: a reply whose tool call could not run does not end the agent's turn.
 *
 * Why: in one person's 499 agent turns, 43 ended as "completed" because the model's tool call could not run (a tool name it was never given,
 * such as exec or psh, or a call cut off before it closed). The person saw the agent stop. The Strata server already tries such a reply once
 * more by itself; when the reply it finally sends still carries `strata_rejected_tool_calls` or `strata_unread_tool_markup`, the app tells the
 * model what went wrong, as a tool error, and lets it go on. Nothing guessed ever runs: a close declared name is only named in the text.
 *
 * Pure (no I/O). The forwarder (llm-shape.mjs) reads the two fields from the reply and records them here; the bridge (agent-bridge.mjs) asks
 * at the end of a turn whether one belongs to that turn.
 *
 *   rejected   [{name, reason: "undeclared", closest_declared?}]
 *   unread     {reason: "cut_off" | "unreadable", chars}
 */

/** Corrections in a row per turn; a tool call that runs starts the count again. The next bad reply ends the turn with END_NOTE. */
export const MAX_TOOL_FIXES = 2;
/** Markers kept at most (oldest dropped first), and how long one stays usable. */
export const MARKERS_KEPT = 64;
export const MARKER_TTL_MS = 30 * 60_000;

/** The status line while the model is asked again (catalog key; guic family). */
export const FIXING_STATUS = 'Asking the model to fix its tool call…';
/** The sentence a turn ends with when the model wrote calls that could not run, twice in a row (catalog key; guic family). */
export const END_NOTE = 'The model wrote tool calls that Strata could not run, twice in a row, so Strata stopped this turn. Nothing was run. Send your message again, or choose another model.';

const WHITESPACE_RE = /\s+/g;
const CRLF_RE = /\r\n/g;

/** The `delta` frame the turn ends with (the page shows it as the assistant's own line and translates it by `key`, as the turn guard's notes). */
export function endNote() {
  return { type: 'delta', own: true, text: `\n\n${END_NOTE}`, key: END_NOTE, noteReason: 'tool-calls' };
}

function clean(s) {
  if (s == null) return '';
  const str = typeof s === 'string' ? s : String(s);
  return str.replace(WHITESPACE_RE, ' ').trim().slice(0, 200);
}

/**
 * The message the model reads (English, model-facing; not in the catalogs). One rejected name gets the whole sentence with the declared list;
 * every further name gets its own short line. A cut-off or unreadable call gets its own sentence.
 */
export function correctionText({ rejected = null, unread = null, declared = [] } = {}) {
  const lines = [];
  if (Array.isArray(rejected) && rejected.length > 0) {
    const seen = new Set();
    let declaredJoined = null;
    for (let i = 0; i < rejected.length; i++) {
      const r = rejected[i];
      const name = clean(r?.name);
      if (!name || seen.has(name)) continue;
      seen.add(name);
      const hint = clean(r?.closest_declared);
      let line = `Tool error: no such tool: ${name}. Nothing was run.`;
      if (seen.size === 1) {
        if (declaredJoined === null) {
          const uniqueDeclared = new Set();
          if (Array.isArray(declared)) {
            for (let j = 0; j < declared.length; j++) {
              const d = clean(declared[j]);
              if (d) uniqueDeclared.add(d);
            }
          }
          declaredJoined = uniqueDeclared.size ? [...uniqueDeclared].join(', ') : '(none)';
        }
        line += ` The tools you can call are: ${declaredJoined}.`;
      }
      if (hint) line += ` Did you mean ${hint}?`;
      lines.push(line);
    }
  }
  if (unread) lines.push('Tool error: your tool call could not be read (it was cut off or not complete), so nothing was run. Write the whole call again, or answer in plain text.');
  return lines.join('\n');
}

function norm(s) {
  if (s == null) return '';
  const str = typeof s === 'string' ? s : String(s);
  return (str.indexOf('\r') !== -1 ? str.replace(CRLF_RE, '\n') : str).trim();
}

function normalizeTexts(texts) {
  if (!texts || typeof texts === 'string' || typeof texts[Symbol.iterator] !== 'function') return null;
  const own = [];
  const ownSet = new Set();
  for (const raw of texts) {
    const t = norm(raw);
    if (t && !ownSet.has(t)) {
      ownSet.add(t);
      own.push(t);
    }
  }
  return own.length ? { own, ownSet } : null;
}

function normalizeUsers(users) {
  if (!Array.isArray(users) || !users.length) return null;
  const out = [];
  for (let i = 0; i < users.length; i++) {
    const t = norm(users[i]);
    if (t) out.push(t);
  }
  return out.length ? out : null;
}

function carriesNormalized(normUsers, normalized) {
  if (!normUsers || !normalized) return false;
  const { own, ownSet } = normalized;
  for (let i = 0; i < normUsers.length; i++) {
    const t = normUsers[i];
    if (ownSet.has(t)) return true;
    for (let j = 0; j < own.length; j++) {
      const x = own[j];
      if (t.length > x.length && t.includes(x)) return true;
    }
  }
  return false;
}

/** Does a request (its user-role texts) carry one of the texts a turn sent? */
export function carries(users, texts) {
  if (!Array.isArray(users) || !users.length) return false;
  const normalized = normalizeTexts(texts);
  if (!normalized) return false;
  const { own, ownSet } = normalized;
  for (let i = 0; i < users.length; i++) {
    const t = norm(users[i]);
    if (!t) continue;
    if (ownSet.has(t)) return true;
    for (let j = 0; j < own.length; j++) {
      const x = own[j];
      if (t.length > x.length && t.includes(x)) return true;
    }
  }
  return false;
}

/**
 * The markers the forwarder recorded, until a turn takes one. A marker belongs to a turn when (a) one of its request's user messages is a text
 * this turn sent (its prompt, a correction, a nudge, a queued message), which keeps parallel chats apart, and (b) it was recorded after the
 * turn's newest own event (`since`: the start, the last tool card, the last text sent, the last notice), which keeps out an earlier step's reply
 * whose valid call ran anyway and a helper's reply from before. A marker that fits more than one running turn is used by none.
 */
export class MarkerStore {
  constructor({ now = Date.now, kept = MARKERS_KEPT, ttlMs = MARKER_TTL_MS } = {}) {
    this.now = typeof now === 'function' ? now : Date.now;
    this.kept = Number.isFinite(kept) && kept >= 0 ? Math.floor(kept) : MARKERS_KEPT;
    this.ttlMs = Number.isFinite(ttlMs) && ttlMs >= 0 ? ttlMs : MARKER_TTL_MS;
    this.list = [];
  }

  add(marker) {
    if (!marker || typeof marker !== 'object') return;
    const hasRejected = Array.isArray(marker.rejected) ? marker.rejected.length > 0 : Boolean(marker.rejected);
    if (!hasRejected && !marker.unread) return;
    this.list.push({ ...marker, at: Number.isFinite(marker.at) ? marker.at : this.now() });
    if (this.list.length > this.kept) {
      if (this.kept === 0) this.list.length = 0;
      else this.list.splice(0, this.list.length - this.kept);
    }
  }

  #prune() {
    if (!this.list.length) return;
    const old = this.now() - this.ttlMs;
    let write = 0;
    for (let i = 0; i < this.list.length; i++) {
      const m = this.list[i];
      if (m.at >= old) {
        if (write !== i) this.list[write] = m;
        write++;
      }
    }
    this.list.length = write;
  }

  /**
   * The newest marker for `turn` ({texts, since}); `others` are the other running turns ({texts, since}). Returns {marker} (taken out of the
   * store), {ambiguous: marker} (taken out too, acted on by nobody), or null.
   */
  take(turn, others = []) {
    this.#prune();
    if (!turn || typeof turn !== 'object' || !this.list.length) return null;
    const turnTexts = normalizeTexts(turn.texts);
    if (!turnTexts) return null;
    const since = Number.isFinite(turn.since) ? turn.since : 0;
    const otherTurns = Array.isArray(others) ? others : [];
    for (let i = this.list.length - 1; i >= 0; i--) {
      const m = this.list[i];
      if (m.at < since) continue;
      const normUsers = normalizeUsers(m.users);
      if (!carriesNormalized(normUsers, turnTexts)) continue;
      this.list.splice(i, 1);
      let shared = false;
      for (let j = 0; j < otherTurns.length; j++) {
        const o = otherTurns[j];
        if (!o || m.at < (Number.isFinite(o.since) ? o.since : 0)) continue;
        if (carriesNormalized(normUsers, normalizeTexts(o.texts))) {
          shared = true;
          break;
        }
      }
      return shared ? { ambiguous: m } : { marker: m };
    }
    return null;
  }

  get size() { return this.list.length; }
}
