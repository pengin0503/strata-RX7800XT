import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { ggufFixture, nativeGgufFixture } from './helpers/local-gguf.mjs';
import { previewDesktopModel } from '../server/desktop-model-picker.mjs';

function dir(t) {const p=mkdtempSync(join(tmpdir(),'strata-intake-'));t.after(()=>rmSync(p,{recursive:true,force:true}));return p;}
const pick=async path=>(await previewDesktopModel(path,()=>assert.fail('not an importer'))).localModel;
test('Glimmer name and architecture with incompatible decoder geometry cannot select native',async t=>{
 const file=join(dir(t),'Muse-Glimmer-Q4_K_M.gguf');ggufFixture(file,{arch:'muse-glimmer'});
 const m=await pick(file);assert.equal(m.engine,'llama');assert.equal(m.route.evidence,'candidate');assert.match(m.engineWarning,/geometry/i);
});
test('unknown architecture exposes actual storage encodings across shards, never native support',async t=>{
 const p=dir(t), first=join(p,'g-00001-of-00002.gguf');ggufFixture(first,{arch:'future',splitNo:0,splitCount:2});
 ggufFixture(join(p,'g-00002-of-00002.gguf'),{arch:'future',splitNo:1,splitCount:2,tensorType:399});
 const m=await pick(first);assert.deepEqual(m.route.tensorTypes,[0,399]);assert.equal(m.route.evidence,'candidate');assert.equal(m.engine,'llama');
});
test('a correct family and geometry cannot admit an unsupported per-layer codec',async t=>{
 const file=join(dir(t),'renamed.gguf');
 nativeGgufFixture(file,'glimmer',row=>row[0]==='blk.51.ffn_down.weight'?[row[0],8,row[2]]:row);
 const m=await pick(file);assert.equal(m.engine,'llama');assert.match(m.engineWarning,/blk\.51\.ffn_down/);
});
test('a different attention schedule cannot inherit the same-shape native implementation',async t=>{
 const file=join(dir(t),'alternate.gguf');
 nativeGgufFixture(file,'glimmer',undefined,{'attention.sliding_window':4096});
 const m=await pick(file);assert.equal(m.engine,'llama');assert.match(m.engineWarning,/sliding_window/);
});
