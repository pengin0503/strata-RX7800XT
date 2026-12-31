/** Tiny, structurally valid fixtures. They are never real inference weights. */
import { truncateSync, writeFileSync } from 'node:fs';
import { tensorSizes } from '../../server/gguf-wire-registry.mjs';
const u32=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);return b;};
const u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b;};
const string=s=>Buffer.concat([u64(Buffer.byteLength(s)),Buffer.from(s)]);
export function ggufFixture(file,{arch='qwen3next',name='OrcaRouter fixture',context=32768,fileType=15,splitNo,splitCount,splitTotal=splitCount,tensorName=splitCount ? 'test.'+splitNo+'.weight' : 'test.weight',tensorType=0,tensorCount=1,version=3,extra=[],truncate=0,paddingAlignment=32}={}) {
 const entries=[['general.architecture',8,arch],['general.name',8,name],['general.type',8,'model'],['general.file_type',4,fileType],[`${arch}.context_length`,4,context],[`${arch}.block_count`,4,48],[`${arch}.embedding_length`,4,1024],[`${arch}.attention.head_count`,4,16],[`${arch}.attention.head_count_kv`,4,2],[`${arch}.expert_count`,4,128],['tokenizer.ggml.model',8,'gpt2'],['tokenizer.ggml.tokens',9,['token']],['tokenizer.chat_template',8,'fixture only; no instructions'],...extra];
 if(splitCount!==undefined)entries.push(['split.count',2,splitCount],['split.no',2,splitNo]);
 if(splitTotal!=null)entries.push(['split.tensors.count',5,splitTotal]);
 const scalar=(type,value)=>type===8?string(value):type===9?Buffer.concat([u32(8),u64(value.length),...value.map(string)]):type===2?(()=>{const b=Buffer.alloc(2);b.writeUInt16LE(value);return b;})():type===5?(()=>{const b=Buffer.alloc(4);b.writeInt32LE(value);return b;})():u32(value);
 const header=Buffer.concat([Buffer.from('GGUF'),u32(version),u64(tensorCount),u64(entries.length),...entries.map(([key,type,value])=>Buffer.concat([string(key),u32(type),scalar(type,value)])),...(tensorCount?[Buffer.concat([string(tensorName),u32(1),u64(16),u32(tensorType),u64(0)])]:[])]);
 const bytes=Buffer.concat([header,Buffer.alloc((paddingAlignment-header.length%paddingAlignment)%paddingAlignment),Buffer.alloc(tensorCount?64:0)]);
 writeFileSync(file,truncate?bytes.subarray(0,bytes.length-truncate):bytes);return bytes;
}

// Sparse real-size tensor spans. Write no weights and allocate only a small header.
export function nativeGgufFixture(file,kind,change = t => t, overrides = {}) {
  const swift = kind === 'swift', arch = swift ? 'qwen4exp' : 'muse-glimmer';
  const kv = [], tensors = [];
  const field = (key,t,buf) => kv.push(Buffer.concat([string(key),u32(t),buf]));
  const dimensions = swift ? {block_count:40,embedding_length:2048,expert_count:256,expert_used_count:8}
    : {block_count:52,embedding_length:6656,feed_forward_length:19968,'attention.head_count':32,'attention.head_count_kv':2};
  field('general.architecture',8,string(arch));field('general.file_type',4,u32(swift?23:15));
  for(const [k,n] of Object.entries({...dimensions,...overrides})) {
    if(Array.isArray(n)) field(arch+'.'+k,9,Buffer.concat([u32(7),u64(n.length),Buffer.from(n)]));
    else field(arch+'.'+k,4,u32(n));
  }
  field('tokenizer.ggml.tokens',9,Buffer.concat([u32(8),u64(202048),Buffer.alloc(8*202048)]));
  if (swift) {
    for(let i=0;i<40;i++)for(const role of ['gate','up','down'])
      tensors.push([`blk.${i}.ffn_${role}_exps.weight`,18,role==='down'?[512,2048,256]:[2048,512,256]]);
  } else {
    tensors.push(['output_norm.weight',0,[6656]]);
    for(let i=0;i<52;i++)for(const [role,width] of Object.entries({
      attn_norm:6656,post_attention_norm:6656,ffn_norm:6656,post_ffw_norm:6656,attn_q_norm:128,attn_k_norm:128}))
      tensors.push([`blk.${i}.${role}.weight`,0,[width]]);
    tensors.push(['token_embd.weight',21,[6656,202048]],['output.weight',14,[6656,202048]]);
    for(let i=0;i<52;i++)for(const [role,shape] of Object.entries({
      attn_q:[6656,4096],attn_k:[6656,256],attn_v:[6656,256],attn_gate:[6656,4096],attn_output:[4096,6656],
      ffn_gate:[6656,19968],ffn_up:[6656,19968],ffn_down:[19968,6656]}))tensors.push([`blk.${i}.${role}.weight`,12,shape]);
  }
  let offset=0;
  const dir=tensors.map(change).map(([name,type,dims])=>{
    const entry=Buffer.concat([string(name),u32(dims.length),...dims.map(u64),u32(type),u64(offset)]);
    const [width,bytes]=tensorSizes[type]??[1,1];
    offset=Math.ceil((offset+dims.reduce((a,b)=>a*b,1)/width*bytes)/32)*32;
    return entry;
  });
  const header=Buffer.concat([Buffer.from('GGUF'),u32(3),u64(dir.length),u64(kv.length),...kv,...dir]);
  writeFileSync(file,header);truncateSync(file,Math.ceil(header.length/32)*32+offset);
}
