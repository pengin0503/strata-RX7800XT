import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { randomUUID } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { listEngines, changeEngine } from '../server/engine-library.mjs';
import { readShellPrefs, writeShellPrefs } from '../server/shell-prefs.mjs';
import { createAppUi } from '../server/app-ui.mjs';
import { isContextOverflow } from '../server/agent/context-budget.mjs';

test('inventory reads share work but never cross an engine switch or another control', async () => {
  const reads = [];
  const control = { engines: () => new Promise(resolve => reads.push(resolve)), useEngine: async () => ({}) };
  const old = listEngines(control);
  assert.equal(listEngines(control),old);
  assert.equal((await listEngines({engines: async () => ({total_bytes:42})})).body.total_bytes,42);
  assert.equal((await changeEngine(control,'use',{family:'qwen',folder:'next'})).status,200);
  const fresh = listEngines(control);
  assert.notEqual(fresh,old);
  reads[0]({total_bytes:1});
  await old;
  assert.equal(listEngines(control),fresh,'an old response must not evict the current read');
  reads[1]({total_bytes:2});
  assert.equal((await fresh).body.total_bytes,2);
  assert.equal(reads.length,2);
});
test('failed inventory reads can retry immediately', async () => {
  let n=0;
  const control={engines:async()=>{ if(!n++) throw Error('unavailable'); return {total_bytes:4}; }};
  assert.equal((await listEngines(control)).status,500);
  assert.equal((await listEngines(control)).body.total_bytes,4);
});
test('linux minimized preference persists across unrelated saves without changing the legacy default', () => {
  const dir=mkdtempSync(join(tmpdir(),'strata-v247-shell-'));
  try {
    const file=join(dir,'prefs.json');
    assert.equal('startMinimized' in readShellPrefs(file),false);
    writeShellPrefs({startMinimized:true},file);writeShellPrefs({port:4000},file);
    assert.equal(readShellPrefs(file).startMinimized,true);
    writeShellPrefs({startMinimized:false},file);
    assert.equal(readShellPrefs(file).startMinimized,false);
  } finally {rmSync(dir,{force:true,recursive:true});}
});
test('monitor window uses the local shell bridge, not a desktop call when in browser mode',async()=>{
  for(const mode of ['window','browser']){
    let n=0;const ui=createAppUi({env:{STRATA_UI_MODE:mode},createUpdater:()=>({openMonitorWindow:async()=>({opened:++n>0})})});
    assert.equal((await ui.openMonitorWindow()).opened,mode==='window');
    assert.equal(n,mode==='window'?1:0);
  }
});
test('reserved position overflow uses the context retry, while normal position status does not',()=>{
  assert.equal(isContextOverflow(Error('prompt exceeds the 4096 reserved positions')),true);
  assert.equal(isContextOverflow({cause:{message:'not enough context positions'}}),true);
  assert.equal(isContextOverflow(Error('available context positions: 4096')),false);
});

test('real Linux HTTP host sends Monitor to the registered native bridge and saves its startup preference', {skip: process.platform!=='linux',timeout:30000}, async () => {
  const dir=mkdtempSync(join(tmpdir(),'strata-monitor-launch-'));
  const key=randomUUID(), calls=[];
  const shell=createServer((req,res)=>{
    calls.push([req.method,req.url,req.headers.authorization===`Bearer ${key}`]);
    res.writeHead(200,{'content-type':'application/json'});res.end('{"opened":true}');
  });
  const bind=s=>new Promise(resolve=>s.listen(0,'127.0.0.1',resolve));
  const probe=createServer(); let child;
  try {
    await bind(shell);await bind(probe);const port=probe.address().port;await new Promise(r=>probe.close(r));
    writeFileSync(join(dir,'index.html'),'<html><head></head><body><div id="root"></div></body></html>');
    child=spawn(process.execPath,[fileURLToPath(new URL('../server/index.mjs',import.meta.url)),'--dist',dir],{
      env:{...process.env,HOME:dir,XDG_CONFIG_HOME:dir,XDG_DATA_HOME:dir,STRATA_COMPONENTS_DIR:join(dir,'components'),STRATA_HOME:dir,STRATA_WORKSPACE:dir,STRATA_REAL_ENGINE:'0',STRATA_NO_BUNDLED_ENGINE:'1',STRATA_UI_MODE:'window',STRATA_PORT:String(port),
        STRATA_SHELL_BRIDGE:`http://127.0.0.1:${shell.address().port}`,STRATA_SHELL_TOKEN:key},stdio:['ignore','ignore','ignore','ipc']});
    const [ready]=await once(child,'message',{signal:AbortSignal.timeout(15000)});assert.equal(ready.type,'strata-ready');
    const base=`http://127.0.0.1:${port}`, page=await (await fetch(base+'/?monitorWindow=1')).text();
    const token=/<meta name="strata-token" content="([^"]+)"/.exec(page)?.[1];assert.ok(token);
    const get=async p=>{const r=await fetch(base+p);assert.equal(r.status,200,p);return r.json();};
    const post=async (p,b)=>{const r=await fetch(base+p,{method:'POST',headers:{origin:base,'x-strata-token':token,'content-type':'application/json'},body:JSON.stringify(b)});assert.equal(r.status,200,p);return r.json();};
    assert.equal((await get('/api/shell')).startMinimized,false);
    assert.equal((await post('/api/shell/prefs',{startMinimized:true})).startMinimized,true);
    assert.deepEqual(await post('/api/shell/monitor-window',{}),{opened:true});
    assert(calls.some(x=>x[0]==='POST'&&x[1]==='/shell/monitor-window'&&x[2]));
    for(const p of ['/api/monitor?drives=1','/api/hardware','/api/runtime','/api/serving']) await get(p);
  } finally {
    if(child && child.exitCode===null && child.signalCode===null){const done=once(child,'exit');child.kill('SIGTERM');await done;}
    if(shell.listening) await new Promise(r=>shell.close(r));
    if(probe.listening) await new Promise(r=>probe.close(r));
    rmSync(dir,{force:true,recursive:true});
  }
});
