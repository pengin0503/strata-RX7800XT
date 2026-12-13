/**
 * The agent's own questions (the Harness's `ask_user_question` tool, #4244). The Harness raises the `user-questions/request` event with
 * `{ questions: [{ id, question, detail?, header?, options?: [{ label, description? }], multiSelect?, intent? }], wait?: { callId } }` and wants
 * `{ answers: [{ id, selected: string[], custom? }] }` back (AskUserQuestionRequestEvent / AskUserQuestionAnswer of the pinned Harness).
 * This file only reads the first into something the page can draw, and checks the second before it goes out.
 */
const text = (v, max) => (typeof v === 'string' ? v.trim().slice(0, max) : '');
const isMulti = v => v === true || v === 1 || (typeof v === 'string' && v.trim().toLowerCase() === 'true');

/** The questions of a request, bounded and plain; an empty list when the request carries nothing that can be shown. */
export function parseQuestions(raw) {
  const out = [];
  const seenIds = new Set();
  if (!Array.isArray(raw)) return out;
  for (const q of raw) {
    if (out.length >= 6) break;
    if (!q || typeof q !== 'object') continue;
    const baseId = text(q.id, 120), question = text(q.question, 800);
    if (!baseId || !question) continue;
    let id = baseId;
    for (let n = 2; seenIds.has(id); n++) id = `${baseId.slice(0, 112)}-${n}`;
    seenIds.add(id);
    const seenLabels = new Set();
    const options = [];
    if (Array.isArray(q.options)) {
      for (const o of q.options) {
        if (options.length >= 12) break;
        const label = text(o?.label, 200);
        if (!label || seenLabels.has(label)) continue;
        seenLabels.add(label);
        options.push({ label, description: text(o?.description, 400) || undefined });
      }
    }
    out.push({ id, question, detail: text(q.detail, 800) || undefined, header: text(q.header, 80) || undefined, options, multiSelect: isMulti(q.multiSelect) });
  }
  return out;
}

/**
 * The answer the person gave, checked against the questions that were asked: every question answered, only the offered labels (or the person's own
 * words), one choice for a single-select question. Throws a plain Error with a code on the first thing that does not fit.
 */
export function buildAnswer(questions, given) {
  if (!Array.isArray(questions) || !questions.length) return { answers: [] };
  const byId = new Map();
  if (Array.isArray(given)) {
    for (const a of given) {
      if (a && typeof a === 'object' && typeof a.id === 'string' && a.id) byId.set(a.id, a);
    }
  }
  const answers = [];
  for (const q of questions) {
    if (!q || typeof q !== 'object' || typeof q.id !== 'string' || !q.id) continue;
    const a = byId.get(q.id);
    const labels = new Set((Array.isArray(q.options) ? q.options : []).map(o => o?.label).filter(Boolean));
    const selected = [...new Set(
      (Array.isArray(a?.selected) ? a.selected : [])
        .filter(s => typeof s === 'string')
        .map(s => s.trim())
        .filter(s => labels.has(s)),
    )];
    const custom = text(a?.custom, 2000);
    if (!selected.length && !custom) throw Object.assign(new Error('Answer every question, or skip them.'), { code: 'question-incomplete' });
    if (!q.multiSelect && selected.length > 1) throw Object.assign(new Error('Choose one answer for each question.'), { code: 'question-invalid' });
    answers.push({ id: q.id, selected, ...(custom ? { custom } : {}) });
  }
  return { answers };
}
