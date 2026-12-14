import type { MonitorState, Session } from './types';

const finNonNeg = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : 0);
const finOpt = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null);

// Session totals bill the same prompt again on every turn. The context
// ring and next-request tuner need the footprint of the latest reply instead.
export function sessionContextUsed(session?: Session | null): number {
  const messages = session?.messages ?? [];
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m.role !== 'assistant' || m.timeSkipId || m.remoteModel) continue;
    const used = finOpt(m.contextUsed);
    if (used !== null && used > 0) return used;
    const input = finOpt(m.inputTokens);
    if (input !== null) return input + finNonNeg(m.tokens);
  }
  // Older saved sessions may have totals but no per-request usage.
  return finNonNeg(session?.tokensIn) + finNonNeg(session?.tokensOut);
}

export function chatMetrics(session:Session|null, monitor:MonitorState|null, configuredContext?:number, now:number=Date.now()) {
  const safeNow=Number.isFinite(now)?now:Date.now();
  const messages=session?.messages??[];
  // This runs on every monitor tick, including during long reasoning turns.
  // Keep one pass over history, without per-tick copies of replies or timings.
  type Reply = Session['messages'][number];
  let last: Reply | undefined, latest: Reply | undefined, streaming: Reply | undefined;
  let turnUsed: number | null = null;
  let turns = 0, steps = 0, toolMs = 0, ttftSum = 0, ttftCount = 0;
  let llmTotal = 0, thinkTotal = 0, example = !!session?.showcase;
  let historyTokens: number | null = session?.statsAvailable === undefined ? 0 : null;
  for (const m of messages) {
    if (m.role === 'user') turns++;
    steps += m.tools?.length ?? 0;
    if (m.role !== 'assistant' || m.timeSkipId) continue;
    last = m;
    if (m.inputTokens !== undefined) latest = m;
    if (m.usageSource === 'demo') example = true;
    if (m.streaming) {
      streaming ??= m;
      if (turnUsed === null && Number.isFinite(m.contextUsed) && m.contextUsed! > 0) turnUsed = m.contextUsed!;
    }
    if (historyTokens !== null) {
      if (Number.isFinite(m.inputTokens) && Number.isFinite(m.tokens)) historyTokens += m.inputTokens! + m.tokens!;
      else historyTokens = null;
    }
    if (Number.isFinite(m.durationMs)) llmTotal += Math.max(0, m.durationMs!);
    else if (m.streaming) {
      const started = Date.parse(m.at);
      if (Number.isFinite(started)) llmTotal += Math.max(0, safeNow - started);
    }
    if (Number.isFinite(m.reasoningMs)) thinkTotal += Math.max(0, m.reasoningMs!);
    else if (m.streaming && Number.isFinite(m.reasoningStartedAt)) thinkTotal += Math.max(0, safeNow - m.reasoningStartedAt!);
    const ttft = finOpt(m.ttftMs);
    if (ttft !== null) { ttftSum += ttft; ttftCount++; }
    if (m.tools?.length) {
      let toolTotal = 0;
      for (const tool of m.tools) toolTotal += finNonNeg(tool.durationMs);
      toolMs += toolTotal;
    }
  }
  const remote = last?.remoteModel === true;
  const working = !!streaming;
  // The Monitor's reading belongs to this chat when it names it, and also while this chat is the one working: a goal or an agent runs under its own
  // session ids, so matching on the chat id alone left the numbers frozen during a goal.
  const active=!remote&&!!session&&!!monitor&&(monitor.context?.sessionId===session.id||(working&&['reading','thinking','generating'].includes(monitor.phase)));
  // One source: what the context held after the last reply (the engine's own count for that request); the monitor's live figure only while a reply streams.
  const finished=latest?(finOpt(latest.contextUsed)??(Number.isFinite(latest.inputTokens)?latest.inputTokens!+finNonNeg(latest.tokens):null)):null;
  const liveUsed=active&&Number.isFinite(monitor!.context?.usedTokens)&&monitor!.context!.usedTokens>0?monitor!.context!.usedTokens:null;
  const live=working||(active&&['reading','thinking','generating'].includes(monitor!.phase));
  // While a turn runs, its own figure comes first: the host reports what the context holds after each model request of the turn. The engine's live
  // figure belongs to the request in flight (a small one between two tools read as 1%), and `finished` to an earlier reply.
  const used=live?(turnUsed??liveUsed??finished):(finished??liveUsed);
  const max=remote?(last?.contextMax||null):configuredContext??(active?(monitor!.context?.maxTokens??null):latest?.contextMax??null);
  // Answer speed: everything the model generated over its decode time. While a reply streams it is that reply's; after it, the LAST reply's own
  // (never an older reply's number under the words "last reply").
  const lastReply=streaming??last;
  const speed=finOpt(lastReply?.tps),promptSpeed=finOpt(lastReply?.promptTps);
  const hasUsage=session?.statsAvailable===true;
  const liveSpeed=active&&['generating','thinking'].includes(monitor?.phase??'')&&Number.isFinite(monitor!.outputTps)&&monitor!.outputTps>0?monitor!.outputTps:speed;
  const total = hasUsage
    ? finNonNeg(session.tokensIn) + finNonNeg(session.tokensOut) + finNonNeg(streaming?.tokens) + finNonNeg(streaming?.inputTokens)
    : historyTokens;
  return {streaming:working,writeMs:Math.max(0,llmTotal-thinkTotal),estimated:streaming?.usageSource==='estimated',hasReplies:!!last,example,
    speed:liveSpeed,promptSpeed,
    total,
    input:hasUsage?finNonNeg(session.tokensIn):null,output:hasUsage?finNonNeg(session.tokensOut):null,
    llmMs:llmTotal,
    thinkMs:thinkTotal,
    toolMs,
    ttft:ttftCount ? ttftSum / ttftCount : null,
    used,max,pct:used!==null&&Number.isFinite(used)&&typeof max==='number'&&Number.isFinite(max)&&max>0?Math.max(0,Math.min(100,100*used/max)):null,
    turns, steps};
}
const compactFmt=new Intl.NumberFormat('en',{notation:'compact',maximumFractionDigits:1});
export const compactTokens=(n:number|null)=>n===null||!Number.isFinite(n)?'—':compactFmt.format(n);
export function elapsed(ms:number){if(!Number.isFinite(ms)||ms<0)return '—';if(ms<1000)return `${Math.round(ms)} ms`;const sec=Math.round(ms/1000);return sec<60?`${sec}s`:`${Math.floor(sec/60)}m ${sec%60}s`;}
