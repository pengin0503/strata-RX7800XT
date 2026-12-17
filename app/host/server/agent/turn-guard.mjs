/**
 * The turn guard: a turn that keeps failing the same way, or keeps rewriting the same thing, is stopped by the app and ends with a plain message.
 * Pure (no I/O); the bridge feeds it what the turn shows and acts on what it answers.
 *
 * Why: a search-heavy /plan on a small model searched again after every refusal and rewrote its plan after every search until the context
 * reached 100%, then the turn ended with no answer and no message. Nothing here relies on the model behaving: the app counts.
 *
 *   searches-failed   this many web searches in a row failed (web search was limited, or could not be reached)
 *   searches          this many searches in one turn (a plan or an ordinary answer needs a handful, not dozens)
 *   rewrites          a plan turn wrote its numbered plan from "1." again this many times
 *
 * What the person is told is `guardNote`: fixed English sentences that are also in the interface catalog in all nine languages (the page
 * translates a `delta` frame that carries `key`). Each says what happened and gives one next step.
 */

export const GUARD_LIMITS = Object.freeze({
  failedSearches: 3,
  searchesPlan: 10,
  searchesTurn: 25,
  planRewrites: 4,
  /** A goal (#4981): this many tool calls in a row failed, or one call (the same tool with the same arguments) failed this many times. */
  goalFailedInARow: 12,
  goalSameFailure: 4,
});

const SEARCH_TOOLS = new Set(['web_search']);
const SEARCH_FAILED = /web search is limited|search could not reach|could not reach the internet|WEB_RATE_LIMITED|WEB_PROVIDER_ERROR|did not accept the key|too many searches/i;
const NON_SPACE_RE = /\S/;
const MAX_GOAL_SEEN = 10_000;
const MAX_GOAL_BY_CALL = 5_000;

/** The plain sentences, keyed by reason. `values` are the slots the page fills in. */
const NOTES = {
  'searches-failed': 'Web search is limited right now, so I stopped searching and went on with what I have. Try again in a minute, or add a search key in Settings → Tools → Web search.',
  searches: 'I searched a lot and stopped so this chat does not fill up. This is what I have so far. Tell me what to look into next.',
  rewrites: 'I kept rewriting the plan, so I stopped here with the latest version. Tell me what to change, or approve it.',
  empty: 'I stopped without writing an answer. Send your message again, or say “continue”.',
  'work-only': 'The assistant stopped without a final answer. Its tool results are in the work log. Say “continue” to pick up from there.',
  'repeated-work': 'The assistant kept getting the same tool result, so Strata stopped this run. The work is kept. Say “continue” with the next step.',
  'no-progress': 'The assistant went several steps without a new result, so Strata stopped this run. The work is kept. Say “continue” with the next step.',
  'repeated-thinking': 'The assistant kept repeating the same reasoning, so Strata stopped this run. The work is kept. Say “continue” with the next step.',
  'recovery-limit': 'Strata stopped after two attempts to recover the reply. Any work already finished is kept. Say “continue” to go on.',
  'goal-failures': 'This goal kept running into the same errors, so I paused it. Look at the last steps, fix what is in the way, then resume the goal.',
};
export const GUARD_NOTES = Object.freeze({ ...NOTES });

/** A `delta` frame the page shows as ordinary assistant text and translates (`key` is the English sentence). */
export function guardNote(reason) {
  const text = Object.prototype.hasOwnProperty.call(NOTES, reason) ? NOTES[reason] : null;
  return text ? { type: 'delta', own: true, text: `\n\n${text}`, key: text, noteReason: reason } : null;
}

/**
 * Advance the incremental line-start matcher for /(?:^|\n)[ \t]{0,3}1[.)][ \t]+\S/g over `chunk`.
 * States:
 *   0..3 : saw `state` leading spaces/tabs on the current line
 *   4    : saw [ \t]{0,3}1
 *   5    : saw [ \t]{0,3}1[.)]
 *   6    : saw [ \t]{0,3}1[.)][ \t]+
 *  -1    : current line cannot match (or already matched); waiting for '\n'
 */
function scanRewriteMatches(chunk, state) {
  let matches = 0;
  for (let i = 0; i < chunk.length; i++) {
    const code = chunk.charCodeAt(i);
    if (code === 10) { // '\n'
      state = 0;
      continue;
    }
    if (state === -1) continue;
    if (state <= 3) {
      if (code === 32 || code === 9) { // ' ' or '\t'
        state = state < 3 ? state + 1 : -1;
      } else if (code === 49) { // '1'
        state = 4;
      } else {
        state = -1;
      }
    } else if (state === 4) {
      state = (code === 46 || code === 41) ? 5 : -1; // '.' or ')'
    } else if (state === 5) {
      state = (code === 32 || code === 9) ? 6 : -1;
    } else { // state === 6
      if (code === 32 || code === 9) continue;
      if ((code > 32 && code < 127) || (code >= 127 && NON_SPACE_RE.test(chunk[i]))) {
        matches += 1;
      }
      state = -1;
    }
  }
  return { matches, state };
}

export class TurnGuard {
  #lineState = 0;

  /**
   * @param {{plan?: boolean, limits?: Partial<typeof GUARD_LIMITS>}} [options]
   */
  constructor({ plan = false, limits = {} } = {}) {
    this.plan = plan;
    this.limits = { ...GUARD_LIMITS, ...limits };
    this.seen = new Set();
    this.searches = 0; this.failedInARow = 0; this.failedTotal = 0;
    this.rewrites = 0; this.written = '';
    this.reason = null;
  }

  #fire(reason) { this.reason ??= reason; return this.reason; }

  /** A tool card frame (`agent-tool`). Counts a search once, when it has finished. Returns the reason to stop, or null. */
  card(tool) {
    if (this.reason || !tool || !SEARCH_TOOLS.has(tool.name)) return this.reason;
    const state = tool.state;
    const done = state === 'done' || state === 'error' || state === 'denied';
    const id = tool.id ?? tool.callId;
    if (!done || id === undefined || this.seen.has(id)) return this.reason;
    this.seen.add(id);
    this.searches += 1;
    const failed = state === 'error' || SEARCH_FAILED.test(typeof tool.result === 'string' ? tool.result : String(tool.result ?? ''));
    if (failed) { this.failedInARow += 1; this.failedTotal += 1; } else this.failedInARow = 0;
    if (this.failedInARow >= this.limits.failedSearches) return this.#fire('searches-failed');
    if (this.searches >= (this.plan ? this.limits.searchesPlan : this.limits.searchesTurn)) return this.#fire(this.failedTotal >= this.searches / 2 ? 'searches-failed' : 'searches');
    return this.reason;
  }

  /** Text the assistant wrote (not our own lines). A plan turn that starts its numbered list again and again is rewriting. */
  text(delta) {
    if (this.reason || !this.plan || !delta) return this.reason;
    this.written += delta;
    if (this.written.length > 200_000) {
      this.written = this.written.slice(-100_000);
      const rescanned = scanRewriteMatches(this.written, 0);
      this.rewrites = rescanned.matches;
      this.#lineState = rescanned.state;
    } else {
      const step = scanRewriteMatches(delta, this.#lineState);
      this.rewrites += step.matches;
      this.#lineState = step.state;
    }
    if (this.rewrites >= this.limits.planRewrites) return this.#fire('rewrites');
    return this.reason;
  }

  /**
   * The turn is over. If the person has seen no words from it, which sentence do they get? `ended` is the Harness's turn end reason,
   * `wrote` whether any answer text was shown and `acted` whether tool cards were shown. Returns a reason or null.
   */
  silent({ ended, wrote, acted = false, stoppedByPerson = false } = {}) {
    if (this.reason) return this.reason;
    if (stoppedByPerson || wrote) return null;
    const kind = ended?.kind;
    if (kind !== 'completed' && kind !== 'max-tokens') return null;       // an error says why by itself; Stop is the person's own
    return acted ? 'work-only' : 'empty';
  }
}

/**
 * #4981: the guard of a goal run. A goal runs for hours across many rounds, so the per-turn limits (searches, plan rewrites) do not apply to it;
 * what stops it is failing: a goal whose tool calls kept failing ran 5 h 23 min (26 failed calls) before anyone saw it. The goal is paused
 * (stop() pauses it, Resume picks it up) with one sentence when this many calls in a row failed, or the same call failed this many times.
 * A call the person denied is their decision, not a failure.
 */
export class GoalGuard {
  /** @param {{limits?: Partial<typeof GUARD_LIMITS>}} [options] */
  constructor({ limits = {} } = {}) {
    this.limits = { ...GUARD_LIMITS, ...limits };
    this.seen = new Set();
    this.failedInARow = 0; this.failedTotal = 0;
    this.byCall = new Map();
    this.reason = null;
  }

  #fire(reason) { this.reason ??= reason; return this.reason; }

  /** A tool card frame (`agent-tool`), counted once when it has finished. Returns the reason to stop, or null. */
  card(tool) {
    if (this.reason || !tool) return this.reason;
    const state = tool.state;
    const done = state === 'done' || state === 'error' || state === 'denied';
    const id = tool.id ?? tool.callId;
    if (!done || id === undefined || this.seen.has(id)) return this.reason;
    if (this.seen.size >= MAX_GOAL_SEEN) this.seen.delete(this.seen.values().next().value);
    this.seen.add(id);
    if (state === 'denied') return this.reason;
    if (state !== 'error') { this.failedInARow = 0; return this.reason; }
    this.failedInARow += 1; this.failedTotal += 1;
    let key;
    try { key = `${tool.name}\u0000${JSON.stringify(tool.args ?? null)}`; } catch { key = `${tool.name}\u0000?`; }
    const same = (this.byCall.get(key) ?? 0) + 1;
    if (!this.byCall.has(key) && this.byCall.size >= MAX_GOAL_BY_CALL) this.byCall.delete(this.byCall.keys().next().value);
    this.byCall.set(key, same);
    if (this.failedInARow >= this.limits.goalFailedInARow || same >= this.limits.goalSameFailure) return this.#fire('goal-failures');
    return this.reason;
  }

  text() { return this.reason; }
  silent() { return this.reason; }
}
