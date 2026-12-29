import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFile } from 'node:fs/promises';
import { transform } from 'esbuild';
async function moduleAt(path) { const {code}=await transform(await readFile(new URL(path,import.meta.url),'utf8'),{loader:'ts',format:'esm'}); return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`); }
const {memoryInventory}=await moduleAt('../src/lib/hardware-summary.ts');
test('memory inventory counts shared memory once and includes each dedicated GPU',()=>{
  assert.deepEqual(memoryInventory({memory:{totalGb:16},accelerator:{unified:true},gpus:[{vramGb:16,unified:true,backend:'metal'}]}),{ram:16,vram:0,total:16,shared:true});
  assert.deepEqual(memoryInventory({memory:{totalGb:32},accelerator:{unified:false},gpus:[{vramGb:24,unified:false,backend:'cuda'},{vramGb:12,unified:false,backend:'cuda'}]}),{ram:32,vram:36,total:68,shared:false});
  assert.equal(memoryInventory({memory:{totalGb:32},accelerator:{unified:false},gpus:[]}).total,32);
});
