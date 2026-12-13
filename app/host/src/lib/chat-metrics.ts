import type { MonitorState, Session } from './types';

const finNonNeg = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : 0);
const finOpt = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null);

export function chatMetrics(session:Session|null, monitor:MonitorState|null, configuredContext?:number, now:number=Date.now()) {
  const safeNow=Number.isFinite(now)?now:Date.now();
  const messages=session?.messages??[];
  const replies=messages.filter(m=>m.role==='assistant'&&!m.timeSkipId);
  const latest=[...replies].reverse().find(m=>m.inputTokens!==undefined);
  const remote=replies.at(-1)?.remoteModel===true;
  const working=replies.some(m=>m.streaming);
  // The Monitor's reading belongs to this chat when it names it, and also while this chat is the one working: a goal or an agent runs under its own
  // session ids, so matching on the chat id alone left the numbers frozen during a goal.
  const active=!remote&&!!session&&!!monitor&&(monitor.context?.sessionId===session.id||(working&&['reading','thinking','generating'].includes(monitor.phase)));
  // One source: what the context held after the last reply (the engine's own count for that request); the monitor's live figure only while a reply streams.
  const finished=latest?(finOpt(latest.contextUsed)??(Number.isFinite(latest.inputTokens)?latest.inputTokens!+finNonNeg(latest.tokens):null)):null;
  const liveUsed=active&&Number.isFinite(monitor!.context?.usedTokens)&&monitor!.context!.usedTokens>0?monitor!.context!.usedTokens:null;
  const live=working||(active&&['reading','thinking','generating'].includes(monitor!.phase));
  // While a turn runs, its own figure comes first: the host reports what the context holds after each model request of the turn. The engine's live
  // figure belongs to the request in flight (a small one between two tools read as 1%), and `finished` to an earlier reply.
  const turnUsed=replies.find(m=>m.streaming&&Number.isFinite(m.contextUsed)&&m.contextUsed!>0)?.contextUsed??null;
  const used=live?(turnUsed??liveUsed??finished):(finished??liveUsed);
  const max=remote?(replies.at(-1)?.contextMax||null):configuredContext??(active?(monitor!.context?.maxTokens??null):latest?.contextMax??null);
  const streaming=replies.find(m=>m.streaming);
  // Answer speed: everything the model generated over its decode time. While a reply streams it is that reply's; after it, the LAST reply's own
  // (never an older reply's number under the words "last reply").
  const lastReply=streaming??replies.at(-1);
  const speed=finOpt(lastReply?.tps),promptSpeed=finOpt(lastReply?.promptTps);
  const ttfts=replies.flatMap(m=>typeof m.ttftMs==='number'&&Number.isFinite(m.ttftMs)&&m.ttftMs>=0?[m.ttftMs]:[]);
  const hasUsage=session?.statsAvailable===true;
  const llmTotal=replies.reduce((n,m)=>n+(typeof m.durationMs==='number'&&Number.isFinite(m.durationMs)?Math.max(0,m.durationMs):(m.streaming?Math.max(0,safeNow-(Date.parse(m.at)||safeNow)):0)),0);
  const thinkTotal=replies.reduce((n,m)=>n+(typeof m.reasoningMs==='number'&&Number.isFinite(m.reasoningMs)?Math.max(0,m.reasoningMs):(m.streaming&&typeof m.reasoningStartedAt==='number'&&Number.isFinite(m.reasoningStartedAt)?Math.max(0,safeNow-m.reasoningStartedAt):0)),0);
  const liveSpeed=active&&['generating','thinking'].includes(monitor?.phase??'')&&Number.isFinite(monitor!.outputTps)&&monitor!.outputTps>0?monitor!.outputTps:speed;
  const total=session?.statsAvailable===false?null:hasUsage?finNonNeg(session.tokensIn)+finNonNeg(session.tokensOut)+finNonNeg(streaming?.tokens)+finNonNeg(streaming?.inputTokens):replies.every(m=>typeof m.inputTokens==='number'&&Number.isFinite(m.inputTokens)&&typeof m.tokens==='number'&&Number.isFinite(m.tokens))?replies.reduce((n,m)=>n+m.inputTokens!+m.tokens!,0):null;
  return {streaming:!!streaming,writeMs:Math.max(0,llmTotal-thinkTotal),estimated:streaming?.usageSource==='estimated',hasReplies:replies.length>0,example:!!session?.showcase||replies.some(m=>m.usageSource==='demo'),
    speed:liveSpeed,promptSpeed,
    total,
    input:hasUsage?finNonNeg(session.tokensIn):null,output:hasUsage?finNonNeg(session.tokensOut):null,
    llmMs:llmTotal,
    thinkMs:thinkTotal,
    toolMs:replies.reduce((n,m)=>n+(m.tools??[]).reduce((v,t)=>v+finNonNeg(t.durationMs),0),0),
    ttft:ttfts.length?ttfts.reduce((n,v)=>n+v,0)/ttfts.length:null,
    used,max,pct:used!==null&&Number.isFinite(used)&&typeof max==='number'&&Number.isFinite(max)&&max>0?Math.max(0,Math.min(100,100*used/max)):null,
    turns:messages.filter(m=>m.role==='user').length,
    steps:messages.reduce((n,m)=>n+(m.tools?.length??0),0)};
}
const compactFmt=new Intl.NumberFormat('en',{notation:'compact',maximumFractionDigits:1});
export const compactTokens=(n:number|null)=>n===null||!Number.isFinite(n)?'—':compactFmt.format(n);
export function elapsed(ms:number){if(!Number.isFinite(ms)||ms<0)return '—';if(ms<1000)return `${Math.round(ms)} ms`;const sec=Math.round(ms/1000);return sec<60?`${sec}s`:`${Math.floor(sec/60)}m ${sec%60}s`;}
