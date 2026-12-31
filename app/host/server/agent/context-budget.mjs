/**
 * Token arithmetic for the agent's context, with no I/O (the Harness plugin `plugins/strata-context.mjs` and the host both use it).
 *
 * Why it exists. The Harness prices a conversation with a fixed 4 characters per token. Code, logs and JSON are about twice as dense
 * (2.09 characters per token in the 2026-10-22 hands-on test), so its pressure read 31,794 tokens while the engine had been sent 59,048,
 * and compaction waited until the window was already past full. The engine reports the real prompt size with every answer; this module
 * turns that report into the number compaction decides on, and splits a summarising request that would not fit the window.
 */

/** The Harness's own price of a text: characters over this, plus a fixed cost per block and per message. */
export const CHARS_PER_TOKEN = 4;
const INV_CHARS_PER_TOKEN = 1 / CHARS_PER_TOKEN;
const BLOCK_OVERHEAD = 4;
const MESSAGE_OVERHEAD = 4;
/** The most a real token can be worth in the Harness's units (one character per token is the worst a tokenizer does). */
export const MAX_DENSITY = 6;
/** Room kept free in a window for the engine's own framing and the chat template (the engine keeps 64 tokens of slack itself). */
export const WINDOW_SLACK = 1024;

const CONTEXT_OVERFLOW_RE = /request exceeds the context window|leaves no room to answer|context[_ ]length|context window|too many tokens|maximum context|exceeds the \d+ reserved positions|(?:exceeds?|exhausted|out of|not enough) (?:the )?(?:available )?context positions/i;

function strLen(value) {
  if (typeof value === 'string') return value.length;
  return value == null ? 0 : String(value).length;
}

function safeJsonLength(value) {
  try {
    const serialized = JSON.stringify(value ?? {});
    return typeof serialized === 'string' ? serialized.length : 0;
  } catch {
    return 0;
  }
}

function nonNegNumber(value) {
  const num = Number(value);
  return Number.isFinite(num) && num > 0 ? num : 0;
}

function finiteOr(value, fallback = 0) {
  return Number.isFinite(value) ? value : fallback;
}

function isTextBlock(block) {
  return (block?.type === 'text' || block?.type === 'reasoning') && typeof block.text === 'string';
}

function matchesOverflowField(value) {
  if (!value) return false;
  return CONTEXT_OVERFLOW_RE.test(typeof value === 'string' ? value : String(value));
}

/** The Harness's price (4 characters a token) of one message, the same arithmetic as its token meter. */
export function estimateMessage(message) {
  const content = Array.isArray(message?.content) ? message.content : null;
  if (message?.role === 'system') {
    if (!content || !content.length) return 0;
    let chars = 0;
    for (let i = 0; i < content.length; i++) {
      const block = content[i];
      chars += block?.type === 'text' ? strLen(block.text) : safeJsonLength(block);
    }
    return Math.ceil(chars * INV_CHARS_PER_TOKEN) + MESSAGE_OVERHEAD;
  }
  let tokens = MESSAGE_OVERHEAD;
  if (!content) return tokens;
  for (let i = 0; i < content.length; i++) {
    const block = content[i];
    const type = block?.type;
    if (type === 'text' || type === 'reasoning') {
      tokens += Math.ceil(strLen(block.text) * INV_CHARS_PER_TOKEN) + BLOCK_OVERHEAD;
    } else if (type === 'tool-call') {
      tokens += Math.ceil(strLen(block.name) * INV_CHARS_PER_TOKEN) + Math.ceil(strLen(block.arguments) * INV_CHARS_PER_TOKEN) + BLOCK_OVERHEAD;
    } else {
      tokens += BLOCK_OVERHEAD + Math.ceil(safeJsonLength(block) * INV_CHARS_PER_TOKEN);
    }
  }
  return tokens;
}

/** The Harness's price of the tool list of a request header. */
export function estimateTools(header) {
  const tools = header?.tools;
  if (!Array.isArray(tools) || !tools.length) return 0;
  return Math.ceil(safeJsonLength(tools) * INV_CHARS_PER_TOKEN) + BLOCK_OVERHEAD;
}

/**
 * How many real tokens one of the Harness's tokens is worth, from one measured request: the engine said the prompt was `real` tokens,
 * the Harness priced the same prompt at `estimated`. Never below 1 (a conversation of plain prose is priced about right, and a lower
 * number would only delay compaction) and never above MAX_DENSITY (a wild sample must not make every step compact).
 */
export function densityOf(real, estimated) {
  if (!Number.isFinite(real) || !Number.isFinite(estimated) || real <= 0 || estimated <= 0) return 1;
  return Math.min(MAX_DENSITY, Math.max(1, real / estimated));
}

/**
 * The prompt size compaction decides on. `sample` is the last measured request: `real` tokens for a prompt the Harness priced at
 * `estimated`. `now` is the Harness's price of the conversation now. What was added or removed since the sample is scaled by the sample's
 * density; the measured part is exact. Without a sample, or when the measurement is lower than the Harness's own price, the Harness's
 * price stands (it is never an underestimate that makes this smaller).
 */
export function pressureNow({ sample = null, now = 0 } = {}) {
  const safeNow = Number.isFinite(now) ? Math.max(0, now) : 0;
  if (!sample || !Number.isFinite(sample.real) || !Number.isFinite(sample.estimated) || sample.real <= 0 || sample.estimated <= 0) {
    return safeNow;
  }
  const density = densityOf(sample.real, sample.estimated);
  return Math.max(Math.round(safeNow), Math.round(sample.real + density * (safeNow - sample.estimated)));
}

/** The usage a finished model request reported, as the prompt side only: input plus the cache's reads and writes (output is not in the prompt). */
export function promptTokensOf(usage) {
  if (!usage || typeof usage !== 'object') return 0;
  return nonNegNumber(usage.inputTokens) + nonNegNumber(usage.cacheReadTokens) + nonNegNumber(usage.cacheWriteTokens);
}

/** The usage of a settled assistant event (a `usage` on the message, or the last usage chunk of its stream). */
export function usageOfEvent(event) {
  const data = event?.data;
  if (!data || typeof data !== 'object') return null;
  if (data.usage && typeof data.usage === 'object') return data.usage;
  const stream = Array.isArray(data.stream) ? data.stream : null;
  if (!stream) return null;
  for (let i = stream.length - 1; i >= 0; i--) {
    const item = stream[i];
    if (item?.type === 'chunk' && item.chunk?.type === 'usage') return item.chunk.usage ?? null;
  }
  return null;
}

/**
 * A summarising request is: the conversation's system prompt and tools, the messages to condense, then the instruction. This is how many
 * real tokens the messages may take in a window so that all of it, the summary and a safety margin fit.
 */
export function summaryBudget({ window = 0, summaryTokens = 0, toolsTokens = 0, systemTokens = 0, instructionTokens = 900, slack = WINDOW_SLACK } = {}) {
  return Math.floor(
    finiteOr(window) - finiteOr(summaryTokens) - finiteOr(toolsTokens) - finiteOr(systemTokens)
    - finiteOr(instructionTokens, 900) - finiteOr(slack, WINDOW_SLACK),
  );
}

function clipMessageWithEstimate(message, maxTokens, safeDensity, estimatedTokens) {
  if (!Number.isFinite(maxTokens) || estimatedTokens * safeDensity <= maxTokens) return message;
  const rawContent = Array.isArray(message?.content) ? message.content : null;
  if (!rawContent || !rawContent.length) return message;

  let totalChars = 0;
  let hasText = false;
  let otherTokens = 0;
  if (message?.role === 'system') {
    let otherCount = 0;
    let otherChars = 0;
    for (let i = 0; i < rawContent.length; i++) {
      const block = rawContent[i];
      if (isTextBlock(block)) {
        hasText = true;
        totalChars += block.text.length;
      } else {
        otherCount++;
        otherChars += block?.type === 'text' ? strLen(block.text) : safeJsonLength(block);
      }
    }
    otherTokens = otherCount > 0 ? Math.ceil(otherChars * INV_CHARS_PER_TOKEN) + MESSAGE_OVERHEAD : 0;
  } else {
    otherTokens = MESSAGE_OVERHEAD;
    for (let i = 0; i < rawContent.length; i++) {
      const block = rawContent[i];
      if (isTextBlock(block)) {
        hasText = true;
        totalChars += block.text.length;
      } else {
        const type = block?.type;
        if (type === 'text' || type === 'reasoning') {
          otherTokens += Math.ceil(strLen(block.text) * INV_CHARS_PER_TOKEN) + BLOCK_OVERHEAD;
        } else if (type === 'tool-call') {
          otherTokens += Math.ceil(strLen(block.name) * INV_CHARS_PER_TOKEN) + Math.ceil(strLen(block.arguments) * INV_CHARS_PER_TOKEN) + BLOCK_OVERHEAD;
        } else {
          otherTokens += BLOCK_OVERHEAD + Math.ceil(safeJsonLength(block) * INV_CHARS_PER_TOKEN);
        }
      }
    }
  }
  if (!hasText || totalChars <= 0) return message;

  const others = otherTokens * safeDensity;
  const room = Math.max(256, maxTokens - others);
  const share = Math.min(1, (room / totalChars / safeDensity) * CHARS_PER_TOKEN);   // characters kept per character
  const content = new Array(rawContent.length);
  for (let i = 0; i < rawContent.length; i++) {
    const block = rawContent[i];
    if (!isTextBlock(block)) {
      content[i] = block;
      continue;
    }
    const text = block.text;
    const keep = Math.max(200, Math.floor(text.length * share - 120));
    if (text.length <= keep) {
      content[i] = block;
      continue;
    }
    const head = Math.ceil(keep * 0.6);
    const tail = keep - head;
    const left = text.length - head - tail;
    content[i] = {
      ...block,
      text: `${text.slice(0, head)}\n\n[… ${left.toLocaleString('en-US')} characters from the middle are left out of this summary request …]\n\n${text.slice(text.length - tail)}`,
    };
  }
  return { ...message, content };
}

/**
 * One message cut down to `maxTokens` (in the Harness's price times `density`): the start and the end of its longest text are kept and
 * the middle is replaced by a line saying how much was left out. Only the copy sent to the summariser is cut; the conversation keeps
 * the whole message until the summary replaces it.
 */
export function clipMessage(message, maxTokens, density = 1) {
  const safeDensity = Number.isFinite(density) && density > 0 ? density : 1;
  if (!Number.isFinite(maxTokens)) return message;
  return clipMessageWithEstimate(message, maxTokens, safeDensity, estimateMessage(message));
}

/**
 * Split messages into runs that each fit `budget` real tokens (price `density`), cutting between a tool call's result and the next
 * message when it can. A message bigger than the budget by itself is clipped first. Order is kept.
 */
export function splitMessages(messages, budget, density = 1) {
  if (!Array.isArray(messages)) return [];
  const n = messages.length;
  if (n === 0) return [];
  const room = Number.isFinite(budget) ? Math.max(512, budget) : 512;
  const safeDensity = Number.isFinite(density) && density > 0 ? density : 1;
  const clipLimit = Math.floor(room * 0.8);

  const sized = new Array(n);
  const cost = new Float64Array(n);
  const prefixCost = new Float64Array(n + 1);
  const openBefore = new Int32Array(n + 1);

  let open = 0;
  for (let i = 0; i < n; i++) {
    const original = messages[i];
    const est = estimateMessage(original);
    const clipped = est * safeDensity > clipLimit
      ? clipMessageWithEstimate(original, clipLimit, safeDensity, est)
      : original;
    sized[i] = clipped;
    const msgCost = (clipped === original ? est : estimateMessage(clipped)) * safeDensity;
    cost[i] = msgCost;
    prefixCost[i + 1] = prefixCost[i] + msgCost;

    openBefore[i] = open;
    if (clipped?.role === 'assistant') {
      const content = clipped.content;
      if (Array.isArray(content)) {
        for (let j = 0; j < content.length; j++) {
          if (content[j]?.type === 'tool-call') open += 1;
        }
      }
    } else if (clipped?.role === 'tool') {
      open -= 1;
    }
  }
  openBefore[n] = open;

  const runs = [];
  let start = 0;
  let used = 0;
  for (let i = 0; i < n; i++) {
    if (i > start && used + cost[i] > room) {
      // Cut as late as possible, but never between a tool call and its result when a clean place exists inside the run.
      let cut = i;
      while (cut > start + 1 && openBefore[cut] > 0) cut--;
      if (openBefore[cut] > 0) cut = i;
      runs.push(sized.slice(start, cut));
      start = cut;
      used = prefixCost[i] - prefixCost[start];
    }
    used += cost[i];
  }
  if (start < n) runs.push(sized.slice(start));
  return runs;
}

/** Whether a failure is the model server saying the prompt does not fit its window. */
export function isContextOverflow(error) {
  if (!error) return false;
  if (error.code === 'CONTEXT_WINDOW_EXCEEDED') return true;
  return matchesOverflowField(error.message)
    || matchesOverflowField(error.cause?.message)
    || matchesOverflowField(error.failure?.message)
    || matchesOverflowField(error.failure?.code);
}

/** The Harness asks for "concise English engineering prose", so a Chinese or Russian chat came back summarised in English (#4750). One sentence is added to the
 *  summary request's last message: write it in the language the person used, organized as a structured state ledger so multi-hop compaction never drops paths or invariants. */
export const SUMMARY_LANGUAGE_RULE = 'Write in the language the person used, organized as a compact state ledger with sections: (1) Goal & Constraints, (2) Touched Files & Symbols, (3) Verified Checks & Evidence, (4) Dead Ends / Do Not Repeat, and (5) Next Step. Preserve exact paths, line numbers, commands, errors, identifiers and numbers. Distinguish actions that ran from proposed or incomplete calls so they are not replayed. Summarize conclusions without reproducing internal reasoning.';
export function withSummaryLanguage(messages) {
  if (!Array.isArray(messages) || !messages.length) return messages;
  const last = messages[messages.length - 1];
  if (!last || last.role !== 'user') return messages;
  const content = typeof last.content === 'string' ? last.content + ' ' + SUMMARY_LANGUAGE_RULE
    : Array.isArray(last.content) ? [...last.content, { type: 'text', text: SUMMARY_LANGUAGE_RULE }] : null;
  return content === null ? messages : [...messages.slice(0, -1), { ...last, content }];
}
