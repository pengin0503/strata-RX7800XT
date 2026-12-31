import { Worker } from 'node:worker_threads';
const MAX_PENDING=32, DEADLINE_MS=120000;
let worker=null, nextId=1, active=null, terminating=false;
const jobs=new Map();

function settle(job,error,model){
 clearTimeout(job.timer);
 jobs.delete(job.file);
 for(const subscriber of job.subscribers){
   subscriber.signal?.removeEventListener('abort',subscriber.abort);
   if(error)subscriber.reject(error);else subscriber.resolve(model);
 }
 job.subscribers.clear();
}
function loseWorker(proc,reason){
 if(worker!==proc)return;
 worker=null;
 if(active){settle(active,reason);active=null;}
 // Wait for termination before allowing another worker to read headers.
 terminating=true;
 void proc.terminate().catch(()=>{}).finally(()=>{terminating=false;dispatch();});
}
function createWorker(){
 if(worker)return worker;
 const proc=new Worker(new URL('./gguf-inspection-worker.mjs',import.meta.url),{execArgv:[]});
 worker=proc;
 proc.on('message',msg=>{
   if(worker!==proc||!active||msg?.id!==active.id)return;
   const job=active;active=null;
   if(msg.ok===true&&msg.model)settle(job,null,msg.model);
   else settle(job,new Error(msg?.error||'GGUF inspection worker returned an invalid result.'));
   dispatch();
 });
 proc.on('error',err=>loseWorker(proc,new Error('GGUF inspection worker failed: '+err.message)));
 proc.on('exit',code=>loseWorker(proc,new Error('GGUF inspection worker exited: '+code)));
 proc.unref();
 return proc;
}
function dispatch(){
 if(active||terminating)return;
 const job=jobs.values().next().value;
 if(!job){worker?.unref();return;}
 let proc;
 try{proc=createWorker();}catch(err){
   settle(job,new Error('Cannot start GGUF inspection worker: '+err.message));
   dispatch();return;
 }
 active=job;
 // Time spent waiting behind a large, valid model is not that model's
 // execution deadline. Only the active worker consumes the deadline.
 job.timer=setTimeout(()=>{if(active===job)loseWorker(proc,new Error('GGUF inspection worker exceeded its deadline.'));},DEADLINE_MS);
 job.timer.unref?.();
 proc.ref();
 try{proc.postMessage({id:job.id,file:job.file});}catch(err){loseWorker(proc,err);}
}

// Only one message is posted to the worker at a time: cancelling the last
// consumer of a queued job removes it before IO. An active job without
// subscribers is cancelled after a microtask; other jobs remain queued.
export function inspectInWorker(file,{signal}={}){
 if(signal?.aborted)return Promise.reject(signal.reason);
 let job=jobs.get(file);
 if(!job){
   if(jobs.size>=MAX_PENDING)return Promise.reject(new Error('Too many pending GGUF inspections. Try again shortly.'));
   job={id:nextId++,file,subscribers:new Set(),timer:null};
   jobs.set(file,job);

 }
 return new Promise((resolve,reject)=>{
   const subscriber={resolve,reject,signal,abort:null};
   subscriber.abort=()=>{
     if(!job.subscribers.delete(subscriber))return;
     reject(signal.reason??new Error('GGUF inspection cancelled.'));
     if(!job.subscribers.size){
       if(active===job){
         // Give an already-scheduled coalescing consumer a chance to join,
         // then cancel the orphaned disk scan so the queue can move on.
         queueMicrotask(()=>{if(active===job&&!job.subscribers.size)loseWorker(worker,signal.reason??new Error('GGUF inspection cancelled.'));});
       }else{clearTimeout(job.timer);jobs.delete(file);}
     }
   };
   job.subscribers.add(subscriber);
   signal?.addEventListener('abort',subscriber.abort,{once:true});
   dispatch();
 });
}
