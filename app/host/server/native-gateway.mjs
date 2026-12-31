/** Preserve native protocol events and tool payloads; the gateway owns identity and cancellation. */
import { once } from 'node:events';
import { cancelOnAbort } from './stream-abort.mjs';
import { looksLikeStrataModelId, matchesLoadedInstance, notLoadedMessage } from './model-ids.mjs';

const MAX_INSPECT_LINE = 2 * 1024 * 1024;

/** FIX-APP A4: more than one model is loaded and the request named none of them: say which names work (the same IDs /v1/models lists). The engine's own sentence stays when there is nothing to list. */
export function unknownModelMessage(error,asked,control){
 const msg=error?.message??'';
 let ids=[];try{ids=(control.state?.().instances??[]).filter(i=>i.status==='ready').map(i=>i.apiModelId).filter(Boolean);}catch{ids=[];}
 if(ids.length<2||typeof asked!=='string'||!asked||msg!=='Choose a loaded model ID.')return msg;
 return `The model "${asked.slice(0,80)}" is not loaded. Loaded models: ${ids.join(', ')}. Use one of these names as "model".`;
}
/* #5661: mcpAllowed(model) says whether this request may use the model's MCP tools (serving.mjs mcpToolsAllowed); without it they stay off. */
export async function nativeGateway({req,res,path,body,control,serving,fetcher=fetch,mcpAllowed=()=>false}){
 const reqBody=body&&typeof body==='object'?body:{};
 const refuse = (message, status = 400) => {
   if (res.destroyed || res.writableEnded) return;
   res.writeHead(status, { 'content-type': 'application/json' });
   res.end(JSON.stringify({ error: {
     message, type: 'invalid_request_error', param: 'model',
     code: status === 404 ? 'model_not_found' : null,
   } }));
 };
 if (reqBody.model != null && (typeof reqBody.model !== 'string' || !reqBody.model.trim())) {
   return refuse('The model must be a non-empty string.');
 }
 const asked = reqBody.model?.trim();
 let instance;
 try {
   instance = control.resolveInstance(asked);
 } catch (error) {
   // Ambiguity, loading and engine errors must not be retried as an unnamed
   // request. The one-model fallback is for unknown vendor placeholders only.
   if (error?.message !== 'Choose a loaded model ID.' || !asked) {
     return refuse(unknownModelMessage(error, asked, control));
   }
   if (looksLikeStrataModelId(asked)) {
     let ready = [];
     try {
       ready = control.readyInstances?.() ?? control.state?.().instances?.filter(i => i.status === 'ready') ?? [];
     } catch {}
     const matches = ready.filter(i => matchesLoadedInstance(asked, i));
     if (matches.length > 1) return refuse(`This alias matches more than one instance. Choose an exact model ID: ${matches.map(i => i.apiModelId).join(', ')}.`);
     if (!matches.length) return refuse(notLoadedMessage(asked, ready.map(i => i.apiModelId)), 404);
     try { instance = control.resolveInstance(matches[0].id); }
     catch (e) { return refuse(unknownModelMessage(e, asked, control)); }
   } else {
     // #5312 / FIX-APP A4: Claude Desktop, gpt-4o, x, etc.
     try { instance = control.resolveInstance(undefined); }
     catch { return refuse(unknownModelMessage(error, asked, control)); }
   }
 }
 if(typeof path!=='string'||!path.startsWith('/')||path.startsWith('//')||path.includes('\0'))return refuse('Invalid inference endpoint path.',400);
 const abort=new AbortController(),started=Date.now();let sawDone=false;
 /* #4690: a client that hangs up after `data: [DONE]` (the OpenAI SDK does) has the whole answer: that is not a cancel. */
 const onClose=()=>{if(!res.writableEnded)abort.abort();};
 res.on('close',onClose);
 if(res.destroyed||res.closed)onClose();
 const entry=serving.open({client:req.headers['user-agent']?.slice(0,100)??'API client',endpoint:String(path??'').slice(3),model:instance.apiModelId,instanceId:instance.id,gpuIds:(instance.gpus??[]).map(String),cancel:()=>abort.abort()});
 let tokensIn=null,tokensOut=null,tps=null,promptTps=null;
 const observe=value=>{if(!value||typeof value!=='object')return;/* Anthropic's stream carries the prompt count in message_start (message.usage) and only the output count in message_delta (usage): both are read (#4678). */for(const usage of [value.message?.usage,value.usage??value.response?.usage])if(usage){tokensIn=usage.prompt_tokens??usage.input_tokens??tokensIn;tokensOut=usage.completion_tokens??usage.output_tokens??tokensOut;}if(value.timings){tps=value.timings.predicted_per_second??tps;promptTps=value.timings.prompt_per_second??promptTps;}};
 let endEvent = false, protocolEvent='', sawFinish=false, streamFailure=null;
 const inspectOutcome=(value, event='')=>{
   if(!value||typeof value!=='object')return;
   const kind=value.type??event;
   if(value.error||kind==='error'||kind==='response.failed'||value.response?.status==='failed'){
     const failure=value.error??value.response?.error;
     streamFailure=typeof failure==='string'?failure:failure?.message??'Engine reported inference failure.';
   }
   if(kind==='message_stop'||kind==='response.completed'||kind==='response.incomplete')sawDone=true;
   if(value.choices?.some?.(c=>c?.finish_reason!=null)||(kind==='message_delta'&&value.delta?.stop_reason))sawFinish=true;
 };
 const inspectLine = raw => {
   if (raw === '' || raw === '\r') {
     if(sawDone||streamFailure)endEvent=true;
     protocolEvent='';
     return;
   }
   const line = raw.trimStart();
   if(line.startsWith('event:')){protocolEvent=line.slice(6).trim();return;}
   if (!line.startsWith('data:')) return;
   const payload = line.slice(5).trim();
   if (payload === '[DONE]') sawDone = true;
   else try { const value=JSON.parse(payload);observe(value);inspectOutcome(value,protocolEvent); } catch {}
 };
 try{
  const response=await fetcher(`http://127.0.0.1:${instance.port}${path}`,{method:'POST',headers:{'content-type':'application/json',authorization:`Bearer ${instance.key}`},signal:abort.signal,body:JSON.stringify({...reqBody,model:instance.apiModelId,strata_mcp:reqBody.strata_mcp===true&&mcpAllowed(instance.apiModelId)===true})});
  if(!response.ok){const content=await response.text();serving.finish(entry.id,{durationMs:Date.now()-started,error:`Engine returned ${response.status}`});if(!res.destroyed&&!res.writableEnded){res.writeHead(response.status,{'content-type':response.headers.get('content-type')??'application/json'});res.end(content);}return;}
  if(reqBody.stream===true&&!response.body)throw new Error('Engine returned an empty stream body.');
  serving.mark(entry.id,{state:'generating'});
  if(!res.destroyed&&!res.writableEnded)res.writeHead(response.status,{'content-type':response.headers.get('content-type')??'application/json','cache-control':'no-cache','x-strata-request-id':entry.id,'x-accel-buffering':'no'});
  if (reqBody.stream === true) {
    let buffer = '', skipLine = false, streamDone = false;
    const decoder = new TextDecoder();
    const reader = response.body.getReader();
    const stopListening = cancelOnAbort(reader, abort.signal);
    try {
      while (!endEvent) {
        const { done, value: chunk } = await reader.read();
        if (done) {
          streamDone = true;
          if (!skipLine) {
            buffer += decoder.decode();
            if (buffer) inspectLine(buffer);
          }
          break;
        }
        const decoded = decoder.decode(chunk, { stream: true });
        let pos = 0, nl;
        while ((nl = decoded.indexOf('\n', pos)) >= 0) {
          if (!skipLine && buffer.length + nl - pos <= MAX_INSPECT_LINE) inspectLine(buffer + decoded.slice(pos, nl));
          buffer = '';
          skipLine = false;
          pos = nl + 1;
        }
        if (pos < decoded.length && !skipLine) {
          if (buffer.length + decoded.length - pos > MAX_INSPECT_LINE) {
            buffer = '';
            skipLine = true;
          } else buffer += decoded.slice(pos);
        }
        // Forward the complete event delimiter (possibly a separate chunk).
        // res.end flushes the final write; do not wait for upstream EOF or drain.
        if (!res.destroyed && !res.writableEnded && !res.write(chunk) && !endEvent) {
          await once(res, 'drain', { signal: abort.signal });
        }
      }
      abort.signal.throwIfAborted();
      if(streamFailure)throw new Error(streamFailure);
      if(!sawDone&&!sawFinish)throw new Error('Incomplete native stream: terminal event missing.');
    } catch (error) {
      // #4690: still release the transport after a post-DONE client hangup,
      // without turning the completed request into an error in the monitor.
      if (streamFailure || !sawDone || !abort.signal.aborted) throw error;
    } finally {
      stopListening();
      if (!streamDone) {
        try { void Promise.resolve(reader.cancel()).catch(() => {}); } catch {}
      }
      try { reader.releaseLock(); } catch {}
    }
  }
  else{const text=await response.text();try{const v=JSON.parse(text);observe(v);inspectOutcome(v);}catch{}if(!res.destroyed&&!res.writableEnded)res.write(text);if(streamFailure)throw new Error(streamFailure);}
  serving.mark(entry.id,{tokensIn,tokensOut,tps,promptTps,usageSource:tokensIn===null||tokensOut===null?'unavailable':'reported'});serving.finish(entry.id,{tokensOut,durationMs:Date.now()-started});if(!res.destroyed&&!res.writableEnded)res.end();
 }catch(e){const errMsg=e?.message??String(e??'Internal error');serving.finish(entry.id,{tokensOut,durationMs:Date.now()-started,error:abort.signal.aborted?'Request cancelled.':errMsg});if(!res.destroyed&&!res.writableEnded){if(!res.headersSent){res.writeHead(502,{'content-type':'application/json'});res.end(JSON.stringify({error:{message:errMsg,type:'server_error'}}));}else res.end();}}
 finally{res.off?.('close',onClose)??res.removeListener?.('close',onClose);}
}
