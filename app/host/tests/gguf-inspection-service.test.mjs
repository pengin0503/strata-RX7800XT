import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync,rmSync } from 'node:fs';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { ggufFixture, nativeGgufFixture } from './helpers/local-gguf.mjs';
import { analyzeGlimmerProfile } from '../server/gguf-native-profile.mjs';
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


test('local GGUF inspection uses declared wire alignment, not a desktop packing limit',async t=>{
 const dir=mkdtempSync(join(tmpdir(),'gguf-wire-alignment-'));t.after(()=>rmSync(dir,{recursive:true,force:true}));
 for(const alignment of [24,16384,24576,2**21]){
   const file=join(dir,`align-${alignment}.gguf`);
   const opts={arch:'uncatalogued_fixture',extra:[['general.alignment',4,alignment]],paddingAlignment:alignment};
   ggufFixture(file,opts);
   const result=await inspectGgufSetAsync(file);
   assert.equal(result.m['general.alignment'],alignment);
   assert.equal(result.arch,'uncatalogued_fixture');
   assert.equal(result.otherWireBytes,64);
   assert.equal(inspectGgufSet(file).parameters,16);
   // Non-native alignments remain importable; a native-only probe must not
   // promise the current Glimmer reader can load them.
   if(alignment!==16384)assert.match(analyzeGlimmerProfile(result).mismatch,/compatible external engine/);
   const truncated=join(dir,`truncated-${alignment}.gguf`);
   ggufFixture(truncated,{...opts,truncate:1});
   assert.throws(()=>inspectGgufSet(truncated),/incomplete/);
 }
 for(const value of [0,7,16385]){
   const file=join(dir,`invalid-${value}.gguf`);
   ggufFixture(file,{extra:[['general.alignment',4,value]]});
   assert.throws(()=>inspectGgufSet(file),/alignment is invalid/);
 }
});
