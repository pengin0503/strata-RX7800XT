/**
 * What a task that ran as the agent shows in Tasks ("Last result"): the agent's own answer, then a short plain list of what it
 * did, then - if it hit something that needed a person's yes - exactly what that was. Pure, so it is tested without an agent.
 */
const clip = (value, max) => {
  const limit = Number.isFinite(max) && max > 0 ? Math.floor(max) : 0;
  if (!limit) return '';
  const text = String(value ?? '').replace(/\s+/g, ' ').trim();
  if (text.length <= limit) return text;
  return limit === 1 ? '…' : `${text.slice(0, limit - 1)}…`;
};

/** One card as a line a person can read. */
export function cardLine(card) {
  const c = card && typeof card === 'object' ? card : {};
  const what = clip(c.effect || c.preview || c.name, 140);
  const detail = c.preview && c.effect && c.preview !== c.effect ? ` (${clip(c.preview, 100)})` : '';
  if (c.state === 'denied') return `- Could not do this by itself: ${what}${detail}. Nothing was changed.`;
  if (c.state === 'error') return `- Tried: ${what}${detail}. It did not work.`;
  return `- ${what}${detail}`;
}

/**
 * @param {{text:string, cards:Array}} run
 * @returns {{text:string, attention:string|null, demo:boolean}}
 */
export function taskReport(run) {
  const { text = '', cards } = run && typeof run === 'object' ? run : {};
  const list = Array.isArray(cards) ? cards.filter(c => c && typeof c === 'object') : [];
  const done = list.filter(c => c.state !== 'proposed');
  const refused = list.filter(c => c.state === 'denied');
  const lines = done.map(cardLine);
  const answer = String(text ?? '').trim();
  let out = answer || (list.length ? 'The task ran.' : 'The task ran and had nothing to report.');
  if (lines.length) out += `\n\n---\n\n**What it did**\n\n${lines.join('\n')}`;
  const attention = refused.length
    ? `This task wanted to change something and needed a yes, which nobody could give while it ran by itself: ${refused.map(c => clip(c.effect || c.name, 100)).join('; ')}. Nothing was changed. Edit the task and let it make changes if you want it to.`
    : null;
  if (attention) out += `\n\n> ${attention}`;
  return { text: out, attention, demo: false };
}

/**
 * One plain line for a board card: the first sentence of the answer, with the markdown taken off and the "What it did" list and the
 * "needed a yes" note left out. '' when there is nothing to say.
 */
export function lastLine(text, max = 160) {
  const limit = Number.isFinite(max) && max > 0 ? Math.floor(max) : 0;
  if (!limit) return '';
  let body = String(text ?? '').replace(/\r\n?/g, '\n').split(/\n\n---\n\n/)[0].replace(/\n\n> [\s\S]*$/, '');
  body = body.replace(/```[\s\S]*?```/g, ' ').replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1').replace(/^\s*(#{1,6}|[-*+]|\d+[.)]|>)\s+/gm, '').replace(/[*_`~]/g, '');
  body = body.replace(/\s+/g, ' ').trim();
  if (!body) return '';
  const window = body.slice(0, Math.max(limit * 4, 2000));
  const sentence = /^.*?[.!?](?=\s|$)/.exec(window)?.[0] ?? window;
  // A very short first sentence ("Done.") says nothing: take the next one too.
  const two = /^.*?[.!?](?=\s|$)\s*.*?[.!?](?=\s|$)/.exec(window)?.[0] ?? window;
  const pick = sentence.length < 24 && window.length > sentence.length ? two : sentence;
  return clip(pick, limit);
}
