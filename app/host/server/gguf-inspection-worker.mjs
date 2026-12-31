/** Isolate cold GGUF directory scans from the host's HTTP/SSE event loop. */
import { parentPort } from 'node:worker_threads';
import { inspectGgufSet } from './local-models.mjs';
parentPort.on('message',({id,file})=>{
 try {
   // The main process owns the shared, identity-checked summary cache.
   const model=inspectGgufSet(file,{cache:false});
   parentPort.postMessage({id,ok:true,model});
 }catch(err){
   parentPort.postMessage({id,ok:false,error:String(err?.message??err).slice(0,2048)});
 }
});
