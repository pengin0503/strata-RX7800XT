import test from 'node:test';
import assert from 'node:assert/strict';
import { RequestQueue } from '../server/request-queue.mjs';

test('large mixed FIFO cancellations keep exact admission and waiting counts',async()=>{
 const queue=new RequestQueue();
 let release;
 const first=queue.run(new AbortController().signal,()=>new Promise(r=>{release=r;}));
 const n=12000,seen=[],pending=[],controllers=[];
 for(let i=0;i<n;i++){
  const c=new AbortController();controllers.push(c);
  pending.push(queue.run(c.signal,()=>{seen.push(i);return i;}).catch(e=>{assert.equal(e.name,'AbortError');return -1;}));
 }
 assert.equal(queue.waiting,n);
 for(let i=n-1;i>=0;i-=3)controllers[i].abort();
 assert.equal(queue.waiting,n-n/3);
 release();await first;
 const result=await Promise.all(pending);
 const expected=Array.from({length:n},(_,i)=>i).filter(i=>(n-1-i)%3!==0);
 assert.deepEqual(seen,expected);
 assert.deepEqual(result.filter(i=>i>=0),expected);
 assert.equal(queue.waiting,0);
});

test('queue telemetry errors do not cancel inference or leave the queue active',async()=>{
 const queue=new RequestQueue(()=>{throw new Error('observer unavailable');});
 assert.equal(await queue.run(new AbortController().signal,()=>42),42);
 assert.equal(await queue.run(new AbortController().signal,()=>43),43);
});
