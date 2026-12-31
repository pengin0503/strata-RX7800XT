import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync,rmSync } from 'node:fs';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { nativeGgufFixture } from './helpers/local-gguf.mjs';
import { inspectGgufSetAsync,inspectGgufSet } from '../server/local-models.mjs';

test('large cold GGUF scans are asynchronous, coalesced and warm the launcher cache',async t=>{
 const dir=mkdtempSync(join(tmpdir(),'gguf-worker-'));t.after(()=>rmSync(dir,{recursive:true,force:true}));
 const p=join(dir,'native.gguf');nativeGgufFixture(p,'glimmer');
 const a=inspectGgufSetAsync(p),b=inspectGgufSetAsync(p);
 let completed=false;a.then(()=>{completed=true;});
 await new Promise(r=>setImmediate(r));
 assert.equal(completed,false,'cold metadata scan must not block the host event loop');
 const [one,two]=await Promise.all([a,b]);
 assert.deepEqual(one.files,two.files);assert.equal(one.nativeRoles.size,two.nativeRoles.size);
 one.nativeRoles.clear();assert.ok(two.nativeRoles.size>0);
 const read=fs.readSync;fs.readSync=()=>{throw new Error('warm launch unexpectedly reread GGUF');};syncBuiltinESMExports();
 try{assert.equal(inspectGgufSet(p).nativeRoles.size,two.nativeRoles.size);}
 finally{fs.readSync=read;syncBuiltinESMExports();}
});

test('cancelling one consumer does not poison a coalesced scan',async t=>{
 const dir=mkdtempSync(join(tmpdir(),'gguf-worker-cancel-'));t.after(()=>rmSync(dir,{recursive:true,force:true}));
 const p=join(dir,'native.gguf');nativeGgufFixture(p,'glimmer');
 const abort=new AbortController(),cancelled=inspectGgufSetAsync(p,{signal:abort.signal}),survivor=inspectGgufSetAsync(p);
 abort.abort();
 await assert.rejects(cancelled,{name:'AbortError'});
 assert.equal((await survivor).arch,'muse-glimmer');
});
