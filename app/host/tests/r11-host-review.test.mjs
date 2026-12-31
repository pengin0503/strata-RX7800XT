import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,mkdirSync,writeFileSync,rmSync,statSync,readFileSync,existsSync,symlinkSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join,dirname} from 'node:path';
import {openHistoryDb} from '../server/history-db.mjs';
import {createChatStore} from '../server/chat-store.mjs';
import {indexChat,searchChatIndex,syncChatIndex} from '../server/chat-search.mjs';
import {discoverLinuxModels,matchDiscoveredPathsForPreset} from '../server/rx7800xt/linux-model-discovery.mjs';
import {getAutostartStatus,setAutostartEnabled,buildAutostartDesktopEntry} from '../server/rx7800xt/linux-gui-actions.mjs';
const tmp=t=>{const p=mkdtempSync(join(tmpdir(),'strata-r11-'));t.after(()=>rmSync(p,{recursive:true,force:true}));return p;};
const fixture=t=>{const dir=tmp(t),history=openHistoryDb(dir),store=createChatStore({dir});t.after(()=>history.close());return {history,store,dir};};
const message=(id,content,role='user')=>({id,role,content});
const session=(id,messages,title='chat')=>JSON.stringify({id,title,updatedAt:'2026-12-31T00:00:00Z',messages});
const raw=(id,messages,rev=1,title='chat')=>JSON.stringify({v:1,rev,session:JSON.parse(session(id,messages,title))});

test('history startup sync repairs changed revisions after SQLite update was interrupted',async t=>{
 const {history,store}=fixture(t);
 await store.save('c',session('c',[message('m','old needle')]));
 await syncChatIndex(history,store);
 await store.save('c',session('c',[message('m','new needle')]));
 const result=await syncChatIndex(history,store);
 assert.equal(result.indexed,1);assert.equal(searchChatIndex(history,'old needle').length,0);assert.equal(searchChatIndex(history,'new needle').length,1);
});
test('multipart exact history verification tries later message in same chat when first candidate fails',t=>{
 const {history}=fixture(t);
 indexChat(history,'c',raw('c',[message('wrong','longestneedle'),message('right','longestneedle and ok')]));
 assert.equal(searchChatIndex(history,'longestneedle ok')[0]?.messageId,'right');
});
test('short history query treats Unicode codepoints not UTF16 units as FTS trigrams',t=>{
 const {history}=fixture(t);indexChat(history,'c',raw('c',[message('m','before 😁🔥 after')]));
 assert.equal(searchChatIndex(history,'😁🔥').length,1);
});
test('short Unicode case-insensitive exact queries are searchable',t=>{
 const {history}=fixture(t);indexChat(history,'c',raw('c',[message('m','ÉT voilà')]));
 assert.equal(searchChatIndex(history,'ét').length,1);
});
test('history index never exposes hidden tool/system content or mismatched chat identity',t=>{
 const {history}=fixture(t);indexChat(history,'c',raw('c',[message('m','visible'),message('tool','internal-secret','tool'),message('sys','system-secret','system')]));
 assert.equal(searchChatIndex(history,'internal-secret').length,0);assert.equal(searchChatIndex(history,'system-secret').length,0);
 assert.equal(indexChat(history,'other',raw('c',[message('x','wrong ownership')])),false);
});
test('history sync limits attempted repairs and reports true pending count after bounded removals',async t=>{
 const {history,store}=fixture(t);
 for(const id of ['a','b','c']){await store.save(id,session(id,[message('x','old')]));}
 await syncChatIndex(history,store);
 for(const id of ['a','b','c'])await store.remove(id);
 await store.save('new',session('new',[message('x','new')]));
 const first=await syncChatIndex(history,store,{limit:1});
 assert.equal(first.removed,1);assert.equal(first.pending,1);
 const second=await syncChatIndex(history,store,{limit:1});
 assert.equal(second.removed,1);assert.equal(second.pending,1);
});
test('history sync does not mark incompatible/newer files permanently deleted',async t=>{
 const {history}=fixture(t);indexChat(history,'c',raw('c',[message('x','old')]));
 await syncChatIndex(history,{list:()=>({chats:[],newer:['c']})});
 assert.equal(searchChatIndex(history,'old').length,0);assert.equal(history.isDeleted('c'),false);
});
test('history synchronization does not resurrect a concurrently deleted file',async t=>{
 const {history}=fixture(t);
 const store={list:()=>({chats:[{id:'c',rev:1}]}),read:async()=>raw('c',[message('x','vanished')]),rev:()=>0};
 await syncChatIndex(history,store);assert.equal(searchChatIndex(history,'vanished').length,0);
});
test('title-only changes and append-only checkpoints preserve existing FTS rows',t=>{
 const {history}=fixture(t),db=history.db;
 indexChat(history,'c',raw('c',[message('m1','first'),message('m2','second')]));
 db.exec('CREATE TABLE changes(n INTEGER); INSERT INTO changes VALUES(0); CREATE TRIGGER changed AFTER DELETE ON chat_messages BEGIN UPDATE changes SET n=n+1; END;');
 indexChat(history,'c',raw('c',[message('m1','first'),message('m2','second'),message('m3','third')],2,'renamed'));
 assert.equal(db.prepare('SELECT n FROM changes').get().n,0);
 assert.equal(searchChatIndex(history,'third')[0]?.title,'renamed');
});
test('older same-chat snapshots cannot overwrite newer indexed revision',t=>{
 const {history}=fixture(t);
 indexChat(history,'c',raw('c',[message('x','new')],2));assert.equal(indexChat(history,'c',raw('c',[message('x','stale')],1)),false);
 assert.equal(searchChatIndex(history,'new').length,1);
});
const put=(dir,name,s='weights')=>{const p=join(dir,name);mkdirSync(dirname(p),{recursive:true});writeFileSync(p,s);return p;};
test('discovery honors depth budget independently for nested explicit roots',t=>{
 const root=tmp(t),file=put(root,'a/b/c/d/model.gguf');
 const results=discoverLinuxModels({dirs:[root,join(root,'a','b')],maxDepth:2});
 assert.ok(results.some(m=>m.path===file));
});
test('discovery excludes zero-byte files and projector auxiliaries but recognizes arbitrary DF2P files',t=>{
 const root=tmp(t);put(root,'bad.gguf','');put(root,'mmproj.gguf');put(root,'custom.df2p');
 assert.deepEqual(discoverLinuxModels({dirs:[root]}).map(m=>[m.name,m.kind]),[['custom.df2p','drafter']]);
});
test('split discovery preserves distinct lexical sets sharing physical first shard',t=>{
 const root=tmp(t),head=put(root,'head.hidden'),one=put(root,'one.hidden'),two=put(root,'two.hidden');
 for(const [name,last] of [['x',one],['y',two]]){mkdirSync(join(root,name));symlinkSync(head,join(root,name,'qwen4-00001-of-00002.gguf'));symlinkSync(last,join(root,name,'qwen4-00002-of-00002.gguf'));}
 assert.equal(discoverLinuxModels({dirs:[root]}).filter(x=>x.kind==='model').length,4);
});
test('preset suggestions never point at incomplete split or a non-first shard',()=>{
 const set=[{kind:'model',family:'qwen4',name:'qwen4-35b-00002-of-00002.gguf',path:'/x/qwen4-35b-00002-of-00002.gguf',sizeBytes:1000}];
 const pick=()=>matchDiscoveredPathsForPreset(set,'qwen4_35b_k5v4_262k').model;
 assert.equal(pick(),null);
 set.push({kind:'model',family:'qwen4',name:'qwen4-35b-00001-of-00002.gguf',path:'/x/qwen4-35b-00001-of-00002.gguf',sizeBytes:100});
 assert.equal(pick(),set[1].path);
});
test('autostart obeys explicit XDG config and identical enable is no-write',t=>{
 const root=tmp(t),xdg=join(root,'xdg'),opts={enabled:true,workspaceRoot:'/opt/strata',homeDir:root,env:{XDG_CONFIG_HOME:xdg}};
 const started=setAutostartEnabled(opts);assert.equal(started.ok,true);assert.equal(dirname(started.desktopPath),join(xdg,'autostart'));
 const a=statSync(started.desktopPath,{bigint:true});const again=setAutostartEnabled(opts);assert.equal(again.changed,false);
 assert.equal(statSync(started.desktopPath,{bigint:true}).mtimeNs,a.mtimeNs);
});
test('malformed autostart file is not shown as enabled',t=>{
 const root=tmp(t),file=put(root,'autostart/strata-rx7800xt.desktop','not a desktop entry');
 const status=getAutostartStatus({desktopPath:file,homeDir:root});assert.equal(status.desktopPath,file);assert.equal(status.enabled,false);
});
test('literal percent is escaped in desktop Exec and newline rejected',()=>{
 assert.match(buildAutostartDesktopEntry({workspaceRoot:'/opt/my%folder'}),/my%%folder/);
 assert.throws(()=>buildAutostartDesktopEntry({workspaceRoot:'/opt/bad\npath'}));
});

test('destructive history migration removes old hidden FTS content from existing database once',async t=>{
 const {history,dir}=fixture(t),db=history.db;
 db.prepare('INSERT INTO chat_index(id,rev,title,digest) VALUES(?,?,?,?)').run('legacy',1,'legacy','old');
 db.prepare('INSERT INTO chat_messages VALUES(?,?,?,?,?)').run('legacy',0,'system','hidden','prior hidden text');
 db.prepare('INSERT INTO chat_fts(id,seq,content) VALUES(?,?,?)').run('legacy',0,'prior hidden text');
 db.exec('PRAGMA user_version=1');history.close();
 const reopened=openHistoryDb(dir);t.after(reopened.close);
 assert.equal(searchChatIndex(reopened,'prior hidden').length,0);
 assert.equal(reopened.db.prepare('PRAGMA user_version').get().user_version,3);
});
test('chat file identity defeats same-size replacement with a preserved old mtime',async t=>{
 const dir=tmp(t),store=createChatStore({dir});
 await store.save('c',session('c',[message('m','hello')],'OLD'));
 const path=join(dir,'chats','c.json'),index=join(dir,'chats','index.json');
 const {utimesSync,renameSync}=await import('node:fs');
 const time=new Date(Date.now()-10000);
 utimesSync(path,time,time);
 const replacement=join(dir,'replacement');writeFileSync(replacement,readFileSync(path,'utf8').replace('"OLD"','"NEW"'));utimesSync(replacement,time,time);renameSync(replacement,path);
 assert.ok(statSync(path).mtimeMs<statSync(index).mtimeMs);
 assert.equal(createChatStore({dir}).list().chats[0]?.title,'NEW');
});
test('a list response cannot alter stored revision or summary',async t=>{
 const dir=tmp(t),store=createChatStore({dir});await store.save('c',session('c',[message('m','content')]));
 const row=store.list().chats[0];row.rev=100;row.title='mutated';assert.equal(store.rev('c'),1);assert.equal(store.list().chats[0].title,'chat');
});
test('concurrent imports of same ID do not overwrite winning chat',async t=>{
 const dir=tmp(t),store=createChatStore({dir});
 const a=JSON.parse(session('c',[message('m','one')])),b=JSON.parse(session('c',[message('m','two')]));
 const result=await Promise.all([store.importMany([a]),store.importMany([b])]);
 assert.equal(result.flatMap(x=>x.imported).length,1);assert.equal(result.flatMap(x=>x.skipped).length,1);
 assert.equal(store.rev('c'),1);assert.match(await store.read('c'),/one/);
});
test('deleting a missing chat does not rewrite authoritative index',async t=>{
 const dir=tmp(t),store=createChatStore({dir});await store.save('c',session('c',[]));
 const path=join(dir,'chats','index.json'),before=statSync(path,{bigint:true});await store.remove('absent');
 assert.equal(statSync(path,{bigint:true}).ino,before.ino);
});
test('history search filters deleted IDs before consuming ranked hit quota',t=>{
 const {history}=fixture(t);indexChat(history,'x',raw('x',[message('m','exact needle')]));
 indexChat(history,'y',raw('y',[message('m','exact needle longer')]));
 assert.deepEqual(searchChatIndex(history,'exact needle',{limit:1,allowId:id=>id==='y'}).map(x=>x.id),['y']);
});
test('metadata index receipt uses actual committed envelope without response exposing whole chat',async t=>{
 const dir=tmp(t),store=createChatStore({dir});const result=await store.save('c',session('c',[message('m','secret chat')]),{returnIndexText:true});
 assert.equal(result.indexText,await store.read('c'));
 assert.equal(JSON.stringify(result).includes('secret chat'),false);
});
test('atomic autostart update replaces dedicated symlink only, never its unrelated target',t=>{
 const dir=tmp(t),target=put(dir,'not-autostart','original'),path=join(dir,'strata-rx7800xt.desktop');symlinkSync(target,path);
 const r=setAutostartEnabled({enabled:true,desktopPath:path,workspaceRoot:'/opt/strata'});
 assert.equal(r.ok,true);assert.equal(readFileSync(target,'utf8'),'original');assert.equal(getAutostartStatus({desktopPath:path}).enabled,true);
});

test('same-revision source replacement refreshes the derived search index after restart',async t=>{
 const {history,store,dir}=fixture(t);await store.save('c',session('c',[message('m','oldterm')]));
 await syncChatIndex(history,store);
 const p=join(dir,'chats','c.json');writeFileSync(p,readFileSync(p,'utf8').replace('oldterm','newterm'));
 const restarted=createChatStore({dir});
 assert.equal(restarted.rev('c'),1);
 assert.equal((await syncChatIndex(history,restarted)).indexed,1);
 assert.equal(searchChatIndex(history,'oldterm').length,0);assert.equal(searchChatIndex(history,'newterm').length,1);
});
test('startup during a save preserves the live writer temporary file',async t=>{
 const dir=tmp(t),{realIo}=await import('../server/chat-store.mjs');
 let release,ready;const entered=new Promise(r=>{ready=r;});
 const store=createChatStore({dir,io:{...realIo,async writeFile(path,body,opts){
   await realIo.writeFile(path,body,opts);
   if(path.includes('/c.json.tmp-')){ready(path);await new Promise(r=>{release=r;});}
 }}});
 const saving=store.save('c',session('c',[]));const temporary=await entered;
 createChatStore({dir});assert.equal(existsSync(temporary),true);release();assert.equal((await saving).rev,1);
});

test('system-wide swap use must not hide the actual model startup error',async t=>{
 const {default:fs}=await import('node:fs/promises');
 const {syncBuiltinESMExports}=await import('node:module');
 const original=fs.readFile;
 const mock=t.mock.method(fs,'readFile',async(path,...args)=>{
   if(path==='/proc/swaps')return 'Filename Type Size Used Priority\n/swapfile file 4096 512 -2\n';
   return original(path,...args);
 });
 syncBuiltinESMExports();
 t.after(()=>{mock.mock.restore();syncBuiltinESMExports();});
 const root=tmp(t),{createGlimmerLauncher}=await import('../server/glimmer-launcher.mjs');
 const launcher=createGlimmerLauncher({rootDir:root});
 await assert.rejects(launcher.start({backend:'kfd',modelPath:join(root,'missing.gguf'),gpu2:'off'}),/Glimmer KFD が見つかりません|GGUF model not found/);
});
test('long fragmented diagnostic line cannot be reinterpreted as valid offload receipt',async()=>{
 const {createOffloadReceipt}=await import('../server/llama-target-plan.mjs');
 const proof=createOffloadReceipt(['ROCm0']);
 proof.push('offloaded 2/2 layers to GPU\n');
 proof.push('x'.repeat(5000)+' ROCm0 model buffer size = 100 MiB');
 proof.push('\n');assert.equal(proof.result(),null);
 proof.push('ROCm0 model buffer size = 100 MiB\n');assert.ok(proof.result());
});
test('Swift preparation binds model pack inputs to verified preflight before release/spawn',async t=>{
 const dir=tmp(t),{nativeGgufFixture}=await import('./helpers/local-gguf.mjs'),{truncateSync,chmodSync}=await import('node:fs');
 const {swiftLaunch}=await import('../server/swift-desktop.mjs');
 const modelPath=join(dir,'s','heretic-iq3xxs-trunk40.gguf');
 mkdirSync(dirname(modelPath));nativeGgufFixture(modelPath,'swift');truncateSync(modelPath,15051128064);
 const index=put(dir,'s/pack-heretic-iq3xxs/native_experts.txt','# absolute offsets in heretic-iq3xxs-trunk40.gguf,');
 for(const name of ['build-linux-gfx1101-q4lite/strata','terminal/serve/server.py','qwen4-mix-s/Qwen4-35B-A3B-PLE-Q8_0.gguf','s/expert-profile-swift-heretic.bin',...['index.txt','dense.bin','tokenizer/vocab.json','tokenizer/merges.txt'].map(n=>'s/pack-heretic-iq3xxs/'+n)])put(dir,name);
 chmodSync(join(dir,'build-linux-gfx1101-q4lite/strata'),0o755);
 const plan=swiftLaunch(dir,{modelPath,preset:'off'});t.after(plan.cleanup);
 assert.equal(typeof plan.assertCurrent,'function');plan.assertCurrent();writeFileSync(index,'modified after validation');
 assert.throws(plan.assertCurrent,/changed|Swift/);
});

test('candidate cap cannot hide valid multi-term short search among over 600 partials',t=>{
 const {history}=fixture(t),messages=Array.from({length:601},(_,i)=>message('bad'+i,'ab'));
 messages.push(message('hit','ab cd'));
 indexChat(history,'c',raw('c',messages));
 assert.equal(searchChatIndex(history,'ab cd')[0]?.messageId,'hit');
});
test('history search retrieves candidate message and title in one query, not per-row lookup',t=>{
 const {history}=fixture(t);for(let i=0;i<10;i++)indexChat(history,'chat'+i,raw('chat'+i,[message('m','common text')]));
 let gets=0;
 const db={prepare(sql){const q=history.db.prepare(sql);return {all:(...a)=>q.all(...a),get:(...a)=>{gets++;return q.get(...a);}};}};
 assert.equal(searchChatIndex({db},'common').length,10);assert.equal(gets,0);
});
test('startup stale search rows removed in one transaction within budget',async t=>{
 const {history}=fixture(t);for(let i=0;i<5;i++)indexChat(history,'gone'+i,raw('gone'+i,[message('m','stale text')]));
 let begins=0;
 const db={prepare:sql=>history.db.prepare(sql),exec:sql=>{if(sql.startsWith('BEGIN'))begins++;return history.db.exec(sql);}};
 assert.equal((await syncChatIndex({db,markDeleted:history.markDeleted},{list:()=>({chats:[]})},{limit:5})).removed,5);
 assert.equal(begins,1);
});
test('autostart does not take Exec from unrelated desktop action section',t=>{
 const dir=tmp(t),path=put(dir,'entry.desktop','[Desktop Entry]\nType=Application\n[Desktop Action Other]\nExec=/bin/true\n');
 assert.equal(getAutostartStatus({desktopPath:path}).enabled,false);
});
