/** The engine options a person set by hand in a model's run config (strata_control/user_args.py is the same rule in Python).
 *  "user_args" holds them; "args_written" is the whole "args" as setup or the app last wrote it, so an option in "args" that is not in
 *  that copy was added or changed by hand since. Every load and every write puts the person's options over the generated ones. */
export const USER_KEY='user_args',WRITTEN_KEY='args_written';
/** Options the app or setup choose from their own answers (context, KV type, pictures, draft layer, layer split): never taken from "args" as hand edits. */
export const CHOICE_FLAGS=new Set(['--max-context','--kv','--vision','--mtp','--spec-min-p','--batch-mtp','--layer-split']);
const SAFE_FLAG=/^--[A-Za-z0-9][A-Za-z0-9._-]*$/;
const UNSAFE_ARG_CHARS=/[\0\r\n]/;

export function groups(args){
 const out=[];
 for(const raw of Array.isArray(args)?args:[]){
  if(raw===null||raw===undefined)continue;
  const a=String(raw);
  if(UNSAFE_ARG_CHARS.test(a))continue;
  if(a.startsWith('--')||!out.length)out.push([a]);else out[out.length-1].push(a);
 }
 return out;
}
export const flat=gs=>gs.flat();
export const flagOf=g=>{
 const head=g?.[0];
 if(typeof head!=='string'||head.length<=2||!head.startsWith('--'))return '';
 const eq=head.indexOf('=');
 return eq>2?head.slice(0,eq):head;
};
/** `args` with every option the person set replaced by theirs (appended after the generated ones). */
export function merge(args,user){
 const ug=groups(user),mine=new Set(ug.map(flagOf).filter(Boolean));
 return flat([...groups(args).filter(g=>!mine.has(flagOf(g))),...ug]);
}
function byFlag(gs){const m=new Map();for(const g of gs){const f=flagOf(g);if(!m.has(f))m.set(f,[]);m.get(f).push(g);}return m;}
const same=(a,b)=>JSON.stringify(a??null)===JSON.stringify(b??null);
/** The person's options of a config: its user_args, with the options of "args" that differ from "args_written" on top. */
export function capture(cfg,skip=CHOICE_FLAGS){
 const mine=byFlag(groups(cfg?.[USER_KEY]));
 if(Array.isArray(cfg?.[WRITTEN_KEY])&&Array.isArray(cfg?.args)){
  const cur=byFlag(groups(cfg.args)),was=byFlag(groups(cfg[WRITTEN_KEY]));
  for(const [flag,gs] of cur)if(flag&&!skip.has(flag)&&!same(was.get(flag),gs))mine.set(flag,gs);
  for(const flag of [...mine.keys()])if(was.has(flag)&&!cur.has(flag))mine.delete(flag);
 }
 return flat([...mine.values()].flat());
}
export function setFlag(user,flag,value){
 if(typeof flag!=='string'||!SAFE_FLAG.test(flag))return flat(groups(user));
 const rest=groups(user).filter(g=>flagOf(g)!==flag);
 if(value!==null&&value!==undefined){
  const str=String(value);
  if(!UNSAFE_ARG_CHARS.test(str))rest.push([flag,str]);
 }
 return flat(rest);
}
export function flagValue(args,flag){
 if(typeof flag!=='string'||!flag)return null;
 const list=(Array.isArray(args)?args:[]).filter(v=>v!==null&&v!==undefined).map(String);
 for(let i=list.length-1;i>=0;i--){
  const item=list[i];
  if(item===flag)return i+1<list.length&&!list[i+1].startsWith('--')?list[i+1]:null;
  if(item.startsWith(`${flag}=`))return item.slice(flag.length+1);
 }
 return null;
}
// Setup must not restore its default context when it rewrites a model's run config to add an MTP layer.
export function contextForDrafter(requested, config) {
 const args=merge(config?.args,capture(config));
 for(const value of [requested,flagValue(args,'--max-ctx'),flagValue(args,'--max-context'),flagValue(args,'--ctx')]){
  if(!/^\d+$/.test(String(value??'')))continue;
  const context=Number(value);
  if(Number.isSafeInteger(context)&&context>0)return context;
 }
}
/** `config` with the person's options merged into "args", recorded in "user_args", and "args_written" refreshed (only when the config has one). */
export function stamped(config,user){
 const base=config&&typeof config==='object'?config:{};
 const list=Array.isArray(user)?user:[];
 const next={...base};
 if(list.length){next.args=merge(next.args,list);next[USER_KEY]=list;}else delete next[USER_KEY];
 if(WRITTEN_KEY in base)next[WRITTEN_KEY]=[...(next.args??[])];
 return next;
}
