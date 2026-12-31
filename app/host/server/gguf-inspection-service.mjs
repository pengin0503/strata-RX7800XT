import { Worker } from 'node:worker_threads';
const MAX_PENDING=32, DEADLINE_MS=120000;
let worker=null, nextId=1;
const jobs=new Map(), byFile=new Map();

function settle(job,error,model){
 clearTimeout(job.timer);
 jobs.delete(job.id);byFile.delete(job.file);
 if(error)job.reject(error);else job.resolve(model);
 if(jobs.size===0)worker?.unref();
}
function abortWorker(proc,reason){
 if(worker!==proc)return;
 worker=null;
 for(const job of [...jobs.values()])settle(job,reason);
 void proc.terminate().catch(()=>{});
}
function createWorker(){
 if(worker)return worker;
 const proc=new Worker(new URL('./gguf-inspection-worker.mjs',import.meta.url),{execArgv:[]});
 worker=proc;
 proc.on('message',msg=>{
   if(worker!==proc)return;
   const job=jobs.get(msg?.id);
   if(!job)return;
   if(msg.ok===true&&msg.model)settle(job,null,msg.model);
   else settle(job,new Error(msg?.error||'GGUF inspection worker returned an invalid result.'));
 });
 proc.on('error',err=>abortWorker(proc,new Error('GGUF inspection worker failed: '+err.message)));
 proc.on('exit',code=>abortWorker(proc,new Error('GGUF inspection worker exited: '+code)));
 proc.unref();
 return proc;
}

// One in-flight scan per lexical set. Queue and deadline are bounded; an
// individual cancelled consumer should not terminate other consumers' work.
export function inspectInWorker(file){
 const existing=byFile.get(file);
 if(existing)return existing.promise;
 if(jobs.size>=MAX_PENDING)return Promise.reject(new Error('Too many pending GGUF inspections. Try again shortly.'));
 let proc;
 try{proc=createWorker();}catch(err){return Promise.reject(new Error('Cannot start GGUF inspection worker: '+err.message));}
 const job={id:nextId++,file,promise:null,resolve:null,reject:null,timer:null};
 job.promise=new Promise((resolve,reject)=>{job.resolve=resolve;job.reject=reject;});
 jobs.set(job.id,job);byFile.set(file,job);proc.ref();
 job.timer=setTimeout(()=>abortWorker(proc,new Error('GGUF inspection worker exceeded its deadline.')),DEADLINE_MS);
 job.timer.unref?.();
 try{proc.postMessage({id:job.id,file});}catch(err){abortWorker(proc,err);}
 return job.promise;
}

export async function withInspectionSignal(promise,signal){
 if(!signal)return promise;
 if(signal.aborted){void promise.catch(()=>{});signal.throwIfAborted();}
 let abort;
 try{
   return await Promise.race([promise,new Promise((_,reject)=>{
      abort=()=>reject(signal.reason??new Error('GGUF inspection cancelled.'));
      signal.addEventListener('abort',abort,{once:true});
      if(signal.aborted)abort();
   })]);
 }finally{if(abort)signal.removeEventListener('abort',abort);}
}
