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

test('ordinary multi-hop symlink into blob-backed split set scans asynchronously and pins alias',async t=>{
 const {mkdirSync,symlinkSync,unlinkSync}=await import('node:fs');
 const dir=mkdtempSync(join(tmpdir(),'gguf-worker-alias-'));t.after(()=>rmSync(dir,{recursive:true,force:true}));
 const blobs=join(dir,'blobs'),snap=join(dir,'snapshot');mkdirSync(blobs);mkdirSync(snap);
 const first=join(blobs,'aa'),second=join(blobs,'bb');
 ggufFixture(first,{splitCount:2,splitNo:0,tensorName:'a.weight'});
 ggufFixture(second,{splitCount:2,splitNo:1,tensorName:'b.weight'});
 const a=join(snap,'m-00001-of-00002.gguf'),b=join(snap,'m-00002-of-00002.gguf');symlinkSync(first,a);symlinkSync(second,b);
 const hop=join(dir,'hop.gguf'),entry=join(dir,'entry.gguf');symlinkSync(b,hop);symlinkSync(hop,entry);
 const promise=inspectGgufSetAsync(entry);let done=false;promise.then(()=>done=true);
 assert.equal(done,false);const model=await promise;assert.equal(model.count,2);assert.equal(model.file,a);assert.ok(model.files[1].aliases.includes(entry));
 unlinkSync(hop);symlinkSync(a,hop);
 assert.equal(inspectGgufSet(entry).files[0].aliases.includes(entry),true);
});

test('orphaned running inspection is cancelled without poisoning subsequent queued requests',async t=>{
 const dir=mkdtempSync(join(tmpdir(),'gguf-worker-orphan-'));t.after(()=>rmSync(dir,{recursive:true,force:true}));
 const a=join(dir,'a.gguf'),b=join(dir,'b.gguf');nativeGgufFixture(a,'glimmer');nativeGgufFixture(b,'glimmer');
 const controller=new AbortController(),abandoned=inspectGgufSetAsync(a,{signal:controller.signal}),queued=inspectGgufSetAsync(b);
 controller.abort();
 await assert.rejects(abandoned,{name:'AbortError'});
 assert.equal((await queued).file,b);
 assert.equal((await inspectGgufSetAsync(a)).file,a);
});

test('retargeting an ordinary alias to another split set sharing the same first inode invalidates its lexical binding',async t=>{
 const {mkdirSync,symlinkSync,unlinkSync}=await import('node:fs');
 const {createLocalModels,inspectLocalModel}=await import('../server/local-models.mjs');
 const dir=mkdtempSync(join(tmpdir(),'gguf-shared-first-'));t.after(()=>rmSync(dir,{recursive:true,force:true}));
 const first=join(dir,'blob-first'),a=join(dir,'blob-a'),b=join(dir,'blob-b');
 ggufFixture(first,{splitCount:2,splitNo:0,tensorName:'header.weight'});ggufFixture(a,{splitCount:2,splitNo:1,tensorName:'a.weight'});ggufFixture(b,{splitCount:2,splitNo:1,tensorName:'b.weight'});
 for(const [name,last] of [['one',a],['two',b]]){
  const sub=join(dir,name);mkdirSync(sub);symlinkSync(first,join(sub,'m-00001-of-00002.gguf'));symlinkSync(last,join(sub,'m-00002-of-00002.gguf'));
 }
 const alias=join(dir,'selected.gguf');symlinkSync(join(dir,'one','m-00001-of-00002.gguf'),alias);
 const model=await inspectGgufSetAsync(alias);assert.equal(model.files[1].path,a);
 const refs=createLocalModels(join(dir,'data'));refs.add(inspectLocalModel(alias));assert.equal(refs.ready(refs.list()[0]),true);
 unlinkSync(alias);symlinkSync(join(dir,'two','m-00001-of-00002.gguf'),alias);
 assert.equal(refs.ready(refs.list()[0]),false);assert.equal((await inspectGgufSetAsync(alias)).files[1].path,b);
});
