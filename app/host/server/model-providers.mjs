/** Saved API connections. Secrets never leave the host's private credentials file. */
import { modelReadsPictures, modelSupportsReasoning } from './vision-probe.mjs';
import { connectionReasoningEfforts, connectionReasoningFormat, REASONING_FORMATS } from './agent/profile.mjs';
import { validateChatImages } from './chat-images.mjs';
import { existsSync, readFileSync, writeFileSync, renameSync, mkdirSync, unlinkSync } from 'node:fs';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { makePrivate } from './private-file.mjs';
import { cancelOnAbort } from './stream-abort.mjs';

export const PROVIDER_CATALOG = [
  { id: 'strata-glimmer', name: 'Strata Glimmer · Muse 1.5-30B (Local)', baseUrl: 'http://127.0.0.1:8088/v1', protocol: 'openai-chat', localNoKey: true },
  { id: 'strata-plamo3', name: 'PLaMo 3 Translate (Local RX 7800 XT)', baseUrl: 'http://127.0.0.1:8097/v1', protocol: 'openai-chat', localNoKey: true },
  { id: 'openai', name: 'OpenAI', baseUrl: 'https://api.openai.com/v1', protocol: 'openai-responses' },
  { id: 'anthropic', name: 'Anthropic', baseUrl: 'https://api.anthropic.com/v1', protocol: 'anthropic' },
  { id: 'deepseek', name: 'DeepSeek', baseUrl: 'https://api.deepseek.com', protocol: 'openai-chat' },
  { id: 'openrouter', name: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1', protocol: 'openai-chat' },
  { id: 'baseten', name: 'Baseten', baseUrl: 'https://inference.baseten.co/v1', protocol: 'openai-chat' },
  { id: 'cerebras', name: 'Cerebras', baseUrl: 'https://api.cerebras.ai/v1', protocol: 'openai-chat' },
  { id: 'fireworks', name: 'Fireworks', baseUrl: 'https://api.fireworks.ai/inference/v1', protocol: 'openai-chat' },
  { id: 'google', name: 'Google Gemini', baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai', protocol: 'openai-chat' },
  { id: 'groq', name: 'Groq', baseUrl: 'https://api.groq.com/openai/v1', protocol: 'openai-chat' },
  { id: 'huggingface', name: 'Hugging Face', baseUrl: 'https://router.huggingface.co/v1', protocol: 'openai-chat' },
  { id: 'minimax', name: 'MiniMax', baseUrl: 'https://api.minimax.io/v1', protocol: 'openai-chat' },
  { id: 'mistral', name: 'Mistral', baseUrl: 'https://api.mistral.ai/v1', protocol: 'openai-chat' },
  { id: 'moonshotai', name: 'Moonshot AI · Kimi', baseUrl: 'https://api.moonshot.ai/v1', protocol: 'openai-chat' },
  { id: 'nvidia', name: 'NVIDIA', baseUrl: 'https://integrate.api.nvidia.com/v1', protocol: 'openai-chat' },
  { id: 'qwen', name: 'Qwen · Model Studio', baseUrl: '', protocol: 'openai-chat', baseUrlHint: 'Paste the OpenAI compatible base URL for your workspace and region from Model Studio.' },
  { id: 'qwen-us', name: 'Qwen · US', baseUrl: 'https://dashscope-us.aliyuncs.com/compatible-mode/v1', protocol: 'openai-chat' },
  { id: 'together', name: 'Together AI', baseUrl: 'https://api.together.ai/v1', protocol: 'openai-chat' },
  { id: 'vercel-ai-gateway', name: 'Vercel AI Gateway', baseUrl: 'https://ai-gateway.vercel.sh/v1', protocol: 'openai-chat' },
  { id: 'xai', name: 'xAI', baseUrl: 'https://api.x.ai/v1', protocol: 'openai-responses' },
  { id: 'zai', name: 'Z.AI', baseUrl: 'https://api.z.ai/api/paas/v4', protocol: 'openai-chat' },
];
const PROTOCOLS = ['openai-chat', 'openai-responses', 'anthropic'];
const fail = message => { throw new Error(message); };
const text = (value,max=160)=>typeof value==='string'?value.trim().slice(0,max):'';
const exactText=value=>typeof value==='string'?value.trim():'';
const modelIdText=value=>{const id=exactText(value);return /[\x00-\x1f\x7f]/.test(id)?'':id;};
const tokenCount=value=>Number.isSafeInteger(value)&&value>=0?value:null;
/** The answer speed of a model API's reply: the tokens it reports over the time from its first streamed token to the end, never over the whole
 *  wait (that would put the time to the first token, often seconds of prompt reading, into the speed). null when it reported no tokens;
 *  with no usable first-token time (or under a quarter of a second) the whole time is the best there is. */
export function answerSpeed(tokensOut, durationMs, firstTokenMs) {
  if (!Number.isFinite(tokensOut) || tokensOut <= 0) return null;
  if (!Number.isFinite(durationMs) || durationMs < 0) return null;
  const decodeMs = Number.isFinite(firstTokenMs) && firstTokenMs >= 0 ? durationMs - firstTokenMs : NaN;
  const ms = Number.isFinite(decodeMs) && decodeMs >= 250 ? decodeMs : durationMs;
  const tps = Number((tokensOut / Math.max(0.001, ms / 1000)).toFixed(1));
  return Number.isFinite(tps) ? tps : null;
}

export function normalizeBaseUrl(value) {
  let url; try { url = new URL(exactText(value)); } catch { fail('Enter a full http:// or https:// API address.'); }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) fail('Use an HTTP or HTTPS base URL without credentials, a query, or a fragment.');
  if (/\/(chat\/completions|responses|messages|models)\/?$/.test(url.pathname)) fail('Enter the API base URL, without /chat/completions, /responses, /messages, or /models.');
  return url.href.replace(/\/+$/, '');
}
function isNumericLoopback(baseUrl) {
  try {
    const url=new URL(baseUrl);
    return ['http:','https:'].includes(url.protocol)&&['127.0.0.1','[::1]'].includes(url.hostname);
  }catch{return false;}
}
export function withTimeoutSignal(signal, ms, {idle=false}={}) {
  const controller = new AbortController();
  const onAbort = () => controller.abort(signal.reason);
  if (signal?.aborted) {
    onAbort();
    return { signal: controller.signal, cleanup: () => {}, activity:()=>{} };
  }
  if (signal) signal.addEventListener('abort', onAbort, { once: true });
  const timer = setTimeout(() => controller.abort(new Error('The model API request timed out.')), ms);
  timer.unref?.();
  return { signal: controller.signal, activity:()=>{if(idle&&!controller.signal.aborted)timer.refresh();},
    cleanup: () => { clearTimeout(timer); signal?.removeEventListener?.('abort', onAbort); } };
}
const publicConnection = ({ apiKey, ...connection }) => ({ ...connection, models:connection.models.map(m=>({...m})), apiKeySet: !!apiKey });
const numeric = value => typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;

/**
 * The history an API model gets. The UI replays earlier pictures as OpenAI content blocks (#4311): their words always go, and to a model
 * that reads pictures over the OpenAI protocol their pixels go too, so a follow-up question can still be answered after a model change.
 * An earlier picture never stops the chat: one that is not a PNG, JPEG or WebP data URL (a remote or file address is never sent), or is
 * over 6 MB, is left out, and when the earlier pictures and this message's together are more than four, the newest are kept.
 */
export const HISTORY_PICTURES_MAX = 4;
function historyPicture(url) {
  try { return validateChatImages([{ url }])[0].url; } catch { return null; }
}
function providerHistory(history, protocol, vision, currentPictures,{limit=40}={}) {
  const picturesAllowed=protocol==='openai-chat'&&vision!==false;
  const source=Array.isArray(history)?history:[];
  let room=Math.max(0,HISTORY_PICTURES_MAX-currentPictures),accepted=0;
  const rows=[];
  // Traverse newest first. A remote's bounded history does not scan older
  // discarded strings or validate their base64 pictures. Local text keeps all
  // supplied turns and relies on the real server context contract, not a
  // hardcoded message count unrelated to token length.
  for(let i=source.length-1;i>=0&&accepted<limit;--i){
    const m=source[i];if(!m||!['user','assistant'].includes(m.role))continue;
    if(typeof m.content==='string'){rows.push({role:m.role,content:m.content});accepted++;continue;}
    if(!Array.isArray(m.content))continue;
    const parts=[];
    let hasValid=false;
    for(let k=m.content.length-1;k>=0;--k){
      const part=m.content[k];
      if(!part||typeof part!=='object'||Array.isArray(part))continue;
      if(part.type==='text'&&typeof part.text==='string'){parts.push({type:'text',text:part.text});hasValid=true;}
      else if(part.type==='image_url'&&picturesAllowed&&m.role==='user'){
        // In bounded legacy history an image-only turn used to count toward
        // the last 40 even if the pixels were removed. Preserve that policy
        // for remote APIs. Unlimited local history can skip unused old pixels.
        if(!room&&limit===Infinity)continue;
        const url=historyPicture(part.image_url?.url);if(!url)continue;
        hasValid=true;
        if(room){--room;parts.push({type:'image_url',image_url:{url}});}
      }
    }
    if(!hasValid)continue;
    accepted++;
    parts.reverse();
    if(parts.some(p=>p.type==='image_url'))rows.push({role:m.role,content:parts});
    else{
      const words=parts.map(p=>p.text).join('\n');
      if(words)rows.push({role:m.role,content:words});
    }
  }
  return rows.reverse();
}

export function createModelProviders({ directory, changed = () => {}, fetchImpl = fetch, knownThinks = () => null, localIdleMs=10*60*1000 }) {
  mkdirSync(directory, { recursive: true });
  const file = join(directory, 'model-providers.json');
  let connections = [];
  if (existsSync(file)) {
    // Do not silently erase connections if a credentials file needs repair.
    let saved;
    try { saved = JSON.parse(readFileSync(file, 'utf8')); } catch { fail('The model connections file is invalid.'); }
    if (!Array.isArray(saved)) fail('The model connections file is invalid.');
    connections = saved; makePrivate(file);
  }
  function list() { return { catalog: PROVIDER_CATALOG, connections: connections.map(publicConnection) }; }
  function persist(next) {
    const temp = `${file}.${randomUUID()}.tmp`;
    try {
      writeFileSync(temp, JSON.stringify(next, null, 2), { mode: 0o600 });
      makePrivate(temp); renameSync(temp, file); makePrivate(file);
    } catch (err) {
      try { unlinkSync(temp); } catch { /* best effort */ }
      throw err;
    }
    connections = next; changed(list()); return list();
  }
  function draft(body) {
    if (!body || typeof body !== 'object' || Array.isArray(body)) fail('Invalid connection payload.');
    const existing = body.id ? connections.find(c => c.id === body.id) : null;
    if (body.id && !existing) fail('This connection no longer exists. Close the editor and try again.');
    const kind = body.kind === 'custom' ? 'custom' : 'provider';
    const catalog = kind === 'provider' ? PROVIDER_CATALOG.find(p => p.id === body.provider) : null;
    if (kind === 'provider' && !catalog) fail('Choose a model provider.');
    const protocol = body.protocol ?? catalog?.protocol;
    if (!PROTOCOLS.includes(protocol)) fail('Choose a supported API protocol.');
    const reasoningFormat = protocol === 'openai-chat' ? (body.reasoningFormat ?? existing?.reasoningFormat ?? 'auto') : 'auto';
    if (!REASONING_FORMATS.includes(reasoningFormat)) fail('Choose a supported reasoning format.');
    const name = text(body.name) || catalog?.name;
    if (!name) fail('Give this connection a display name.');
    const baseUrl = normalizeBaseUrl(body.baseUrl || catalog?.baseUrl);
    const sameDestination = existing && existing.baseUrl === baseUrl && existing.protocol === protocol;
    // An unchanged blank key means keep it; changing the destination requires a new key.
    const apiKey = body.clearKey ? '' : exactText(body.apiKey) || (sameDestination ? existing.apiKey : '') || '';
    if (/[\r\n]/.test(apiKey)) fail('The API key contains an invalid character.');
    if (kind === 'provider' && !catalog?.localNoKey && !apiKey) fail('Enter this provider’s API key.');
    const rows = Array.isArray(body.models) ? body.models : [];
    const models = rows.map(row => {
      if (!row || typeof row !== 'object') fail('Every model needs a model ID.');
      const id = modelIdText(row.id); if (!id) fail('Every model needs a model ID.');
      return { id, name: row.name===id?id:text(row.name) || id, contextMax: numeric(row.contextMax), maxOutput: numeric(row.maxOutput), vision: row.vision === true ? true : row.vision === false ? false : null, reasoning: row.reasoning === true ? true : row.reasoning === false ? false : null };
    });
    if (new Set(models.map(m => m.id)).size !== models.length) fail('Each model ID must be unique within this connection.');
    const streamUsage=isNumericLoopback(baseUrl)&&protocol==='openai-chat'&&
      (body.streamUsage===true||(body.streamUsage===undefined&&sameDestination&&existing?.streamUsage===true));
    return { id: existing?.id ?? randomUUID(), kind, provider: catalog?.id ?? null, name, baseUrl, protocol, apiKey, models,
      ...(streamUsage?{streamUsage:true}:{}),...(reasoningFormat !== 'auto' ? { reasoningFormat } : {}) };
  }
  function save(body) {
    const connection = draft(body);
    if (!connection.models.length) fail('Choose at least one model or add its ID.');
    const previous=connections.find(c=>c.id===connection.id);
    if(previous&&JSON.stringify(previous)===JSON.stringify(connection))return list();
    return persist(previous ? connections.map(c => c.id === connection.id ? connection : c) : [...connections, connection]);
  }
  function remove(id) { return connections.some(c=>c.id===id)?persist(connections.filter(c => c.id !== id)):list(); }
  function resolve(selection) {
    const connection = connections.find(c => c.id === selection?.connectionId);
    const model = connection?.models.find(m => m.id === selection?.modelId);
    if (!connection || !model) fail('This API model is no longer available. Choose another model in the chat picker.');
    return { connection, model };
  }
  function headers(connection) {
    return {
      'content-type': 'application/json',
      ...(connection.protocol === 'anthropic' ? { 'anthropic-version': '2023-06-01', ...(connection.apiKey ? { 'x-api-key': connection.apiKey } : {}) } : connection.apiKey ? { authorization: `Bearer ${connection.apiKey}` } : {}),
    };
  }
  async function request(connection, path, { signal, ...options } = {}) {
    let res;
    try {
      res = await fetchImpl(`${connection.baseUrl}/${path}`, { ...options, headers: headers(connection), redirect: 'error', signal });
    } catch (err) {
      if (signal?.aborted) throw signal.reason;
      fail('Could not reach the model API. Check the address and whether the server is running.');
    }
    if (!res.ok) {
      // Provider errors can echo credentials/request bodies. Report status, not their raw body.
      await res.body?.cancel?.().catch(() => {});
      fail(res.status === 401 || res.status === 403 ? 'The model API rejected the credentials. Check the API key.' : res.status === 404 ? 'The model API could not find this endpoint or model. Check the base URL and model ID.' : res.status === 429 ? 'The model API is rate limited or out of credit. Try again later.' : `The model API returned HTTP ${res.status}. Check the connection and try again.`);
    }
    return res;
  }
  async function discover(body, signal) {
    const connection = draft(body);
    const { signal: requestSignal, cleanup } = withTimeoutSignal(signal, 20000);
    let data, rows = new Map(), after = null;const seenCursors=new Set();let incomplete=false;
    try {
      // Anthropic paginates /models. Most compatible APIs return the list in one page.
      for (let page = 0; page < 20; page++) {
        const path = connection.protocol === 'anthropic' ? `models?limit=100${after ? `&after_id=${encodeURIComponent(after)}` : ''}` : 'models';
        const res = await request(connection, path, { signal: requestSignal });
        try { data = await res.json(); } catch { fail('The API did not return a model list. You can add a model ID manually.'); }
        if (!data || typeof data !== 'object' || !Array.isArray(data.data)) fail('The API did not return a model list. You can add a model ID manually.');
        for(const row of data.data){
          const id=row&&typeof row==='object'?modelIdText(row.id):'';
          if(id)rows.set(id,row);
        }
        if (connection.protocol !== 'anthropic' || !data.has_more) break;
        after = data.last_id; if (typeof after!=='string'||!after||seenCursors.has(after)){incomplete=true;break;}
        seenCursors.add(after);if(page===19)incomplete=true;
      }
    } finally { cleanup(); }
    const models = [...new Map([...rows.values()].map(m => [modelIdText(m.id), { id: modelIdText(m.id), name: text(m.display_name ?? m.name) || modelIdText(m.id), contextMax: numeric(m.context_length ?? m.max_context_length ?? m.context_window), maxOutput: numeric(m.max_output_tokens ?? m.max_completion_tokens ?? m.top_provider?.max_completion_tokens), vision: modelReadsPictures(m), reasoning: modelSupportsReasoning(m) }])).values()];
    return { models: models.sort((a, b) => a.name.localeCompare(b.name)),...(incomplete?{incomplete:true}:{}) };
  }
  async function stream({ selection, message, history = [], systemPrompt = '', images = [], thinking, maxTokens, signal, onFrame }) {
    const { connection, model } = resolve(selection);
    const started = Date.now();
    // Pictures only go to OpenAI-style servers (the one protocol every local server shares); other protocols keep the text.
    const safeImages = Array.isArray(images) ? images : [];
    const pics = connection.protocol === 'openai-chat' ? safeImages : [];
    const loopback=isNumericLoopback(connection.baseUrl);
    const messages = providerHistory(history, connection.protocol, model.vision, pics.length,{limit:loopback?Infinity:40});
    messages.push({ role: 'user', content: pics.length ? [{ type: 'text', text: message }, ...pics.map(i => ({ type: 'image_url', image_url: { url: i?.url } }))] : message });
    const protocol = connection.protocol;
    const payload = protocol === 'anthropic'
      ? { model: model.id, messages, system: systemPrompt, max_tokens: 8192, stream: true }
      : protocol === 'openai-responses'
        ? { model: model.id, input: messages, instructions: systemPrompt, stream: true, store: false }
        : { model: model.id, messages: [...(systemPrompt ? [{ role: 'system', content: systemPrompt }] : []), ...messages], stream: true, ...((connection.streamUsage===true&&loopback||['openai', 'deepseek', 'openrouter', 'google', 'moonshotai', 'strata-glimmer', 'strata-plamo3'].includes(connection.provider)) ? { stream_options: { include_usage: true } } : {}) };
    // Never silently cap an explicit output budget; the selected backend
    // decides whether it can honor it. Preserve existing unspecified defaults.
    if(maxTokens!==undefined){
      if(!Number.isSafeInteger(maxTokens)||maxTokens<0)fail('Invalid output token budget.');
      if(maxTokens>0)payload[protocol==='openai-responses'?'max_output_tokens':'max_tokens']=maxTokens;
    }
    // Match the native composer's effort names. Unknown support and other protocols keep provider defaults.
    const choice = typeof thinking === 'string' ? thinking.toLowerCase() : '';
    const efforts = connectionReasoningEfforts(connection, { reasoning: model.reasoning ?? knownThinks(connection, model.id) });
    if (efforts && Object.hasOwn(efforts, choice)) {
      const effort = efforts[choice];
      switch (connectionReasoningFormat(connection)) {
        case 'strata':
          payload.chat_template_kwargs = { enable_thinking: choice !== 'off', ...(effort ? { reasoning_effort: effort } : {}) };
          break;
        case 'openrouter':
          payload.reasoning = { effort };
          break;
        case 'deepseek':
          payload.thinking = { type: choice === 'off' ? 'disabled' : 'enabled' };
          if (choice !== 'off') payload.reasoning_effort = effort;
          break;
        default:
          payload.reasoning_effort = effort;
      }
    }
    const { signal: requestSignal, cleanup: cleanupSignal, activity } = withTimeoutSignal(
      signal,loopback?localIdleMs:10*60*1000,{idle:loopback});
    let res;
    try {
      res = await request(connection, protocol === 'anthropic' ? 'messages' : protocol === 'openai-responses' ? 'responses' : 'chat/completions', { method: 'POST', body: JSON.stringify(payload), signal: requestSignal });
    } catch (err) { cleanupSignal(); throw err; }
    if (!res.body) { cleanupSignal(); fail('The model API returned an empty response.'); }
    onFrame({ type: 'start', model: model.name, contextMax: model.contextMax, demo: false });
    let tokensIn = null, tokensOut = null, textLength = 0, firstToken = null, finished = false, serverTiming=null;
    function emit(type, value) {
      if (typeof value !== 'string' || !value) return;
      if (firstToken === null) firstToken = Date.now() - started;
      if (type === 'delta') textLength += value.length;
      onFrame({ type, text: value });
    }
    function usage(value) {
      if (!value) return;
      tokensIn = tokenCount(value.prompt_tokens ?? value.input_tokens) ?? tokensIn;
      tokensOut = tokenCount(value.completion_tokens ?? value.output_tokens) ?? tokensOut;
    }
    function consume(data) {
      if (!data || typeof data !== 'object' || Array.isArray(data)) return;
      if (data.error || data.type === 'error' || data.type === 'response.failed') fail('The model API could not complete this response. Check the provider and try again.');
      if (protocol === 'anthropic') {
        if (data.type === 'message_start') usage(data.message?.usage);
        if (data.type === 'content_block_delta') { emit('delta', data.delta?.text); emit('reasoning', data.delta?.thinking); }
        if (data.type === 'message_delta') usage(data.usage);
        if (data.type === 'message_stop') finished = true;
      } else if (protocol === 'openai-responses') {
        if (['response.output_text.delta', 'response.refusal.delta'].includes(data.type)) emit('delta', data.delta);
        if (data.type === 'response.reasoning_summary_text.delta') emit('reasoning', data.delta);
        if (data.type === 'response.completed') { usage(data.response?.usage); finished = true; }
        if (data.type === 'response.incomplete') fail('The API stopped before completing the response. Partial output is preserved.');
      } else {
        const choice = data.choices?.find(c => c.index === 0) ?? data.choices?.[0];
        emit('delta', choice?.delta?.content ?? choice?.delta?.refusal);
        emit('reasoning', choice?.delta?.reasoning_content ?? choice?.delta?.reasoning);
        usage(data.usage);
        if(loopback&&data.timings&&typeof data.timings==='object')serverTiming=data.timings;
        if (choice?.finish_reason) finished = true;
      }
    }
    const reader = res.body.getReader(), decoder = new TextDecoder();
    const stopListening = cancelOnAbort(reader, requestSignal);   // the connection closes when the person leaves, even if fetch's own abort is not heard (stream-abort.mjs)
    const MAX_STREAM_EVENT_CHARS = 4 * 1024 * 1024;
    let buffer = '', eventData = [], eventDataChars = 0;
    const line = value => {
      if (!value) {
        if (!eventData.length) return;
        const raw = eventData.join('\n'); eventData = []; eventDataChars = 0;
        if (raw === '[DONE]') { finished = true; return; }
        let data; try { data = JSON.parse(raw); } catch { fail('The model API sent an invalid stream event. Partial output is preserved.'); }
        consume(data);
      } else if (value.startsWith('data:')) {
        const piece = value.slice(5).trimStart();
        eventDataChars += piece.length + 1;
        if (eventDataChars > MAX_STREAM_EVENT_CHARS) fail('The model API sent an oversized stream event.');
        eventData.push(piece);
      }
    };
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if(value?.byteLength)activity();
        buffer += decoder.decode(value, { stream: true });
        let end,start=0;
        while ((end = buffer.indexOf('\n',start)) >= 0) {
          if(end-start>MAX_STREAM_EVENT_CHARS)fail('The model API sent an oversized stream event.');
          line(buffer.slice(start,end).replace(/\r$/,''));start=end+1;
        }
        if(start)buffer=buffer.slice(start);
        if(buffer.length>MAX_STREAM_EVENT_CHARS)fail('The model API sent an oversized stream event.');
      }
      buffer += decoder.decode();
      if (buffer) line(buffer.replace(/\r$/, '')); line('');
      requestSignal.throwIfAborted();
      if (!finished) fail('The API connection ended early. Partial output is preserved; try again.');
      if (!textLength) fail('The model returned no text. Choose a model that supports text chat.');
    } finally {
      cleanupSignal();
      stopListening();
      try { await reader.cancel().catch(() => {}); } catch { /* already closed */ }
      try { reader.releaseLock(); } catch { /* already released */ }
    }
    const durationMs = Math.max(0, Date.now() - started);
    const serverRate=(count,ms)=>Number.isSafeInteger(count)&&count>0&&Number.isFinite(ms)&&ms>0?count*1000/ms:null;
    const decode=serverTiming?.predicted_n===tokensOut?serverRate(tokensOut,serverTiming?.predicted_ms):null;
    const prefill=Number.isSafeInteger(tokensIn)&&serverTiming?.prompt_n<=tokensIn?serverRate(serverTiming?.prompt_n,serverTiming?.prompt_ms):null;
    const result = { tokensIn, tokensOut, usageSource: tokensIn !== null && tokensOut !== null ? 'reported' : 'unavailable', durationMs, ttftMs: firstToken, tps: decode??answerSpeed(tokensOut, durationMs, firstToken),...(decode!==null?{tpsSource:'server-timing'}:{}),...(prefill!==null?{promptTps:prefill}:{}) };
    onFrame({ type: 'done', ...result }); return result;
  }
  /** Connections WITH their keys, for the host's own agent bridge only; never serialised to a client. */
  function withSecrets() { return connections.map(c => ({ ...c, models: c.models.map(m => ({ ...m })) })); }
  return { list, save, remove, discover, resolve, stream, withSecrets };
}
