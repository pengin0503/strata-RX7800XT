/** Bounded metadata/tensor-directory reader. Tensor weights are never read into memory. */
import { closeSync, constants, fstatSync, openSync, readSync, statSync } from 'node:fs';
import { isUtf8 } from 'node:buffer';

const MAX_SAFE_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
const MIN_SAFE_BIGINT = BigInt(Number.MIN_SAFE_INTEGER);
const widths = Object.assign(Object.create(null), { 0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8 });
import { tensorSizes, ggufLimits as limits } from './gguf-wire-registry.mjs';
// Full descriptor identity: milliseconds alone can miss a same-size atomic
// replacement. Bigint timestamps and inode/device are serialized as strings.
export function ggufStatIdentity(s) {
 return [s.dev,s.ino,s.size,s.mtimeNs,s.ctimeNs].map(String).join(':');
}
export function readGGUF(file, names = new Set(), observe = null) {
 const fd=openSync(file,constants.O_RDONLY | constants.O_NONBLOCK);
 try {
  const exact=fstatSync(fd,{bigint:true}), identity=ggufStatIdentity(exact);
  if(!exact.isFile())throw new Error('Choose a GGUF file.');
  if(exact.size>MAX_SAFE_BIGINT)throw new Error('GGUF file is too large for metadata inspection.');
  // Convert the same descriptor snapshot, rather than a second fstat that
  // can disagree with the identity if the file changes between calls.
  const ms=ns=>Number(ns/1000000n)+Number(ns%1000000n)/1000000;
  const stat={size:Number(exact.size),mtimeMs:ms(exact.mtimeNs),ctimeMs:ms(exact.ctimeNs)};
  // Every exposed byte is covered by readSync's returned count; no readable
  // part of these scratch buffers relies on zero initialization.
  let p=0,cacheStart=-1,cacheBytes=0;const cache=Buffer.allocUnsafe(65536);
  const bounded=n=>{if(!Number.isSafeInteger(n)||n<0||n>stat.size-p||n>limits.MAX_HEADER_BYTES-p)throw new Error('The GGUF header is truncated or exceeds the supported metadata size.');};
  function readExact(buf,len,pos){let got=0;while(got<len){const r=readSync(fd,buf,got,len-got,pos+got);if(r<=0)throw new Error('Could not read GGUF metadata.');got+=r;}}
  function bytes(n){bounded(n);if(n===0)return Buffer.alloc(0);if(n>cache.length){const b=Buffer.allocUnsafe(n);readExact(b,n,p);p+=n;return b;}if(p<cacheStart||p+n>cacheStart+cacheBytes){cacheStart=p;const want=Math.min(cache.length,stat.size-p);cacheBytes=readSync(fd,cache,0,want,p);while(cacheBytes<n){const r=readSync(fd,cache,cacheBytes,want-cacheBytes,p+cacheBytes);if(r<=0)throw new Error('Could not read GGUF metadata.');cacheBytes+=r;}}const b=cache.subarray(p-cacheStart,p-cacheStart+n);p+=n;return b;}
  // Tokenizer vocabularies contain hundreds of thousands of length prefixes.
  // Read these directly from the current window without a Buffer view or BigInt per token.
  function u64() {
    bounded(8);
    const offset = p - cacheStart;
    const hit = offset >= 0 && offset + 8 <= cacheBytes;
    const buf = hit ? cache : bytes(8);
    const at = hit ? offset : 0;
    if (hit) p += 8;
    const high = buf.readUInt32LE(at + 4);
    if (high > 0x1fffff) throw new Error('GGUF metadata contains an unsupported integer.');
    return high * 0x100000000 + buf.readUInt32LE(at);
  }
  function u32() {
    bounded(4);const offset=p-cacheStart;
    if(offset>=0&&offset+4<=cacheBytes){p+=4;return cache.readUInt32LE(offset);}
    return bytes(4).readUInt32LE();
  }
  function string(keep=true,limit=limits.MAX_STRING_BYTES,identityKey=false){
    const n=u64();if(n>limit)throw new Error('GGUF metadata contains an oversized string.');
    if(!keep){bounded(n);p+=n;return null;}
    const raw=bytes(n);
    if(identityKey&&(!n||!isUtf8(raw)))throw new Error('GGUF contains an empty or invalid UTF-8 identity.');
    return raw.toString('utf8');
  }
  function skipStrings(count){
    // Omitted tokenizer strings need only length prefixes; no generic value
    // dispatch, temporary view or UTF-8 decode for each body.
    for(let i=0;i<count;i++){
      const n=u64();if(n>limits.MAX_STRING_BYTES)throw new Error('GGUF metadata contains an oversized string.');
      bounded(n);p+=n;
    }
  }
  // Limit aggregate decoded JS array storage, not model depth. Descriptors
  // exceeding the preview budget remain importable with an unknown estimate.
  let remainingGeometry=limits.MAX_ARRAY_ITEMS;
  function value(type,keep,depth=0,layerKey=''){
   if(type===8)return string(keep);
   if(type===9){if(depth>0)throw new Error('GGUF metadata nested arrays are not supported.');const element=u32(),count=u64();if(element===9)throw new Error('GGUF metadata nested arrays are not supported.');if(element!==8&&!Object.hasOwn(widths,element))throw new Error('GGUF metadata uses an unsupported array element type.');if(count>limits.MAX_ARRAY_ITEMS)throw new Error('GGUF metadata array is too large.');const ew=Object.hasOwn(widths,element)?widths[element]:0;
    // A sliding-window map is a BOOL array, not a vector of head counts.
    const slidingMap=layerKey.endsWith('.sliding_window_pattern');
    const numericLayer=layerKey&&!slidingMap&&[0,1,2,3,4,5,10,11].includes(element);
    if((slidingMap&&element===7)||numericLayer){
      bounded(count*ew);
      if(count>remainingGeometry){p+=count*ew;return {count,geometryOmitted:true};}
      remainingGeometry-=count;
    }
    if(slidingMap && element===7)
      return {count,values:Array.from(bytes(count))};
    if(numericLayer){
      bounded(count*ew);const values=[];for(let i=0;i<count;i++)values.push(value(element,true,depth+1));
      return {count,values};
    }
    if(ew){bounded(count*ew);p+=count*ew;}else skipStrings(count);return {count};}
   const w=Object.hasOwn(widths,type)?widths[type]:0;if(!w)throw new Error('GGUF metadata uses an unsupported value type.');if(!keep){bounded(w);p+=w;return null;}const b=bytes(w);
   if(type===0||type===7)return b.readUInt8();if(type===1)return b.readInt8();if(type===2)return b.readUInt16LE();if(type===3)return b.readInt16LE();if(type===4)return b.readUInt32LE();if(type===5)return b.readInt32LE();if(type===6)return b.readFloatLE();if(type===10){const n=b.readBigUInt64LE();if(n>MAX_SAFE_BIGINT)throw new Error('GGUF integer is too large.');return Number(n);}if(type===11){const n=b.readBigInt64LE();if(n>MAX_SAFE_BIGINT||n<MIN_SAFE_BIGINT)throw new Error('GGUF integer is too large.');return Number(n);}return b.readDoubleLE();
  }
  if(bytes(4).toString()!=='GGUF')throw new Error('This is not a GGUF model file.');
  const version=u32();if(version<2||version>16)throw new Error('This GGUF version or byte order is not supported.');
  const tensorCount=u64(),count=u64();if(tensorCount>limits.MAX_TENSORS-names.size||count>limits.MAX_METADATA_KEYS)throw new Error('GGUF metadata contains too many entries.');
  const metadata=Object.create(null),keys=new Set();
  for(let i=0;i<count;i++){
   const key=string(true,65535,true);if(keys.has(key))throw new Error('GGUF metadata contains a duplicate key.');keys.add(key);
   const keep=/^(general\.(architecture|name|type|file_type|alignment|size_label)|split\.(no|count|tensors\.count)|tokenizer\.(ggml\.model|ggml\.tokens|chat_template))$/.test(key)||/\.(context_length|block_count|embedding_length|expert_count|expert_used_count|feed_forward_length|final_logit_softcapping|logit_scale|rope\.freq_base|attention\.(head_count|head_count_kv|key_length|value_length|sliding_window|sliding_window_pattern|layer_norm_rms_epsilon))$/.test(key);
   const type = u32();
   if(key==='general.alignment'&&![0,1,2,3,4,5,10,11].includes(type))
     throw new Error('GGUF alignment metadata must contain an integer.');
   if (key.startsWith('split.') && keep && ![0,1,2,3,4,5,10,11].includes(type)) {
     throw new Error('GGUF split metadata must contain integers.');
   }
   // Only the presence of a chat template is consumed by the picker. Avoid
   // decoding or allocating the (possibly very large) template body.
   if(key==='tokenizer.chat_template'&&type===8){
     const n=u64();if(n>limits.MAX_STRING_BYTES)throw new Error('GGUF metadata contains an oversized string.');
     bounded(n);p+=n;metadata[key]=n>0;
   }else{
     const layerKey=/\.attention\.(head_count|head_count_kv|key_length|value_length|sliding_window_pattern)$/.test(key)?key:'';
     const item=value(type,keep,0,layerKey);
     if(keep)metadata[key]=key==='tokenizer.chat_template'?!!item:item;
   }
  }
  const alignment=metadata['general.alignment']??32;if(!Number.isInteger(alignment)||alignment<8||alignment>limits.MAX_ALIGNMENT||alignment%8)throw new Error('GGUF tensor alignment is invalid.');
  let tensorEnd=0,parameters=0,previousEnd=0,ordered=true;
  const directoryStart=p;
  function checkedEnd(block,offset,firstDim,elements){
    if(offset%alignment)throw new Error('GGUF tensor layout is invalid.');
    if(!block){
      if(offset>=stat.size)throw new Error('The GGUF file is incomplete. Download all of its weights before adding it.');
      return offset+1; // unknown encoding: only a lower bound
    }
    const [blockElems,blockBytes]=block;
    if(firstDim%blockElems!==0)throw new Error('GGUF tensor layout is invalid.');
    const blocks=elements/blockElems;
    if(offset>stat.size||blocks>Math.floor((stat.size-offset)/blockBytes))throw new Error('The GGUF file is incomplete. Download all of its weights before adding it.');
    const end=offset+blocks*blockBytes;
    if(!Number.isSafeInteger(end)||end>stat.size)throw new Error('The GGUF file is incomplete. Download all of its weights before adding it.');
    return end;
  }
  const unknownTypes=new Set(), tensorTypes=new Set(), nativeRoles=new Map(), layerWireBytes=new Map();
  const directory = observe ? [] : null; // ordinary previews retain only profiled roles
  let otherWireBytes=0;
  for(let i=0;i<tensorCount;i++){
   const name=string(true,1024,true);if(names.has(name))throw new Error('GGUF contains duplicate tensor names.');names.add(name);
   const dims=u32();if(dims<1||dims>limits.MAX_TENSOR_DIMS)throw new Error('GGUF tensor dimensions are invalid.');// Keep only the bounded profile inputs; do not retain every shape in a large directory.
   const role = /^(?:token_embd|output(?:_norm)?|blk\.(?:[0-9]|[1-4][0-9]|5[01])\.(?:attn_norm|post_attention_norm|ffn_norm|post_ffw_norm|attn_[qk]_norm|ffn_(?:gate|up|down)(?:_exps)?|attn_(?:q|k|v|gate|output)))\.weight$/.test(name);
   const shape=role||directory?[]:null;
   let firstDim=0, elements=1;for(let d=0;d<dims;d++){const size=u64();if(size<1||size>Math.floor(Number.MAX_SAFE_INTEGER/elements))throw new Error('GGUF tensor dimensions are invalid.');if(d===0)firstDim=size;if(shape)shape.push(size);elements*=size;if(!Number.isSafeInteger(elements))throw new Error('GGUF tensor dimensions are invalid.');}
   const type=u32(),offset=u64(),block=Object.hasOwn(tensorSizes,type)?tensorSizes[type]:null;
   tensorTypes.add(type);if(role)nativeRoles.set(name,{type,shape});
   if(directory)directory.push({name,type,shape,offset});
   if(!block)unknownTypes.add(type);
   const end=checkedEnd(block,offset,firstDim,elements);
   if(end>tensorEnd)tensorEnd=end;
   if(block){
    // Record compact on-wire bytes by GGUF logical block, not a GPU
    // allocation estimate. No second tensor-directory pass or weight read.
    const layer=name.match(/^blk\.(\d+)\./);
    const n=end-offset;
    if(layer){const l=Number(layer[1]);layerWireBytes.set(l,(layerWireBytes.get(l)??0)+n);}
    else otherWireBytes+=n;
   }
   if(offset<previousEnd)ordered=false;
   previousEnd=end;
   parameters+=elements;if(!Number.isSafeInteger(parameters))throw new Error('GGUF tensor dimensions are invalid.');
  }
  const directoryEnd=p;
  if(!ordered){
   // Only a disordered directory needs 16 bytes/tensor of sortable extent
   // storage. Re-read its bounded directory (not the tokenizer or weights).
   p=directoryStart;
   const extents=new Float64Array(tensorCount*2);
   for(let i=0;i<tensorCount;i++){
    string(false,1024);
    const dims=u32();
    if(dims<1||dims>limits.MAX_TENSOR_DIMS)throw new Error('GGUF tensor dimensions are invalid.');
    let firstDim=0,elements=1;
    for(let d=0;d<dims;d++){
     const size=u64();
     if(size<1||size>Math.floor(Number.MAX_SAFE_INTEGER/elements))throw new Error('GGUF tensor dimensions are invalid.');
     if(d===0)firstDim=size;elements*=size;
    }
    const type=u32(),offset=u64(),block=Object.hasOwn(tensorSizes,type)?tensorSizes[type]:null;
    extents[2*i]=offset;extents[2*i+1]=checkedEnd(block,offset,firstDim,elements);
   }
   if(p!==directoryEnd)throw new Error('GGUF changed during metadata inspection; try again.');
   const order=new Uint32Array(tensorCount);for(let i=0;i<tensorCount;i++)order[i]=i;
   order.sort((a,b)=>extents[2*a]-extents[2*b]);
   let end=0;
   for(const i of order){if(extents[2*i]<end)throw new Error('GGUF tensor byte ranges overlap.');end=extents[2*i+1];}
  }
  const dataOffset=Math.ceil(directoryEnd/alignment)*alignment;
  // A metadata-only split shard has no tensor data to align (native GgufFile
  // accepts these unpadded headers). A shard containing tensors still must fit.
  if(tensorCount>0&&(dataOffset>stat.size||tensorEnd>stat.size-dataOffset))throw new Error('The GGUF file is incomplete. Download all of its weights before adding it.');
  if(ggufStatIdentity(fstatSync(fd,{bigint:true}))!==identity||ggufStatIdentity(statSync(file,{bigint:true}))!==identity)throw new Error('GGUF changed during metadata inspection; try again.');
  if(directory)for(const row of directory)observe(row); // no publication before the complete validated directory
  return {metadata,version,tensorCount,parameters:Number(parameters),size:stat.size,mtimeMs:stat.mtimeMs,ctimeMs:stat.ctimeMs,identity,unknownTypes:[...unknownTypes],tensorTypes:[...tensorTypes],nativeRoles,layerWireBytes,otherWireBytes};
 } finally {try{closeSync(fd);}catch{/* never mask original error */}}
}
