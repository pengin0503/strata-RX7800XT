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
 proc.ref();
 try{proc.postMessage({id:job.id,file:job.file});}catch(err){loseWorker(proc,err);}
}

// Only one message is posted to the worker at a time: cancelling the last
// consumer of a queued job removes it before any IO. Running work may finish
// and admit a new subscriber; neither cancellation nor a timed-out queued
// request terminates unrelated inspections.
export function inspectInWorker(file,{signal}={}){
 if(signal?.aborted)return Promise.reject(signal.reason);
 let job=jobs.get(file);
 if(!job){
   if(jobs.size>=MAX_PENDING)return Promise.reject(new Error('Too many pending GGUF inspections. Try again shortly.'));
   job={id:nextId++,file,subscribers:new Set(),timer:null};
   jobs.set(file,job);
   job.timer=setTimeout(()=>{
     const reason=new Error('GGUF inspection worker exceeded its deadline.');
     if(active===job)loseWorker(worker,reason);else settle(job,reason);
   },DEADLINE_MS);
   job.timer.unref?.();
 }
 return new Promise((resolve,reject)=>{
   const subscriber={resolve,reject,signal,abort:null};
   subscriber.abort=()=>{
     if(!job.subscribers.delete(subscriber))return;
     reject(signal.reason??new Error('GGUF inspection cancelled.'));
     if(!job.subscribers.size&&active!==job){clearTimeout(job.timer);jobs.delete(file);}
   };
   job.subscribers.add(subscriber);
   signal?.addEventListener('abort',subscriber.abort,{once:true});
   dispatch();
 });
}
