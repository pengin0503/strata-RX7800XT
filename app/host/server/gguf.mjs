/** Bounded metadata/tensor-directory reader. Tensor weights are never read into memory. */
import { closeSync, fstatSync, openSync, readSync } from 'node:fs';
const MAX_HEADER = 256 * 1024 ** 2, MAX_COUNT = 2_000_000;
const MAX_SAFE_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
const MIN_SAFE_BIGINT = BigInt(Number.MIN_SAFE_INTEGER);
const widths = Object.assign(Object.create(null), { 0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8 });
// ggml block width / bytes. See gguf-py/gguf/constants.py, GGML_QUANT_SIZES and terminal/tools/gguf_reader.py.
const tensorSizes = Object.assign(Object.create(null), {
  0:[1,4], 1:[1,2], 2:[32,18], 3:[32,20], 6:[32,22], 7:[32,24], 8:[32,34], 9:[32,36],
  10:[256,84], 11:[256,110], 12:[256,144], 13:[256,176], 14:[256,210], 15:[256,292],
  16:[256,66], 17:[256,74], 18:[256,98], 19:[256,50], 20:[32,18], 21:[256,110],
  22:[256,82], 23:[256,136], 24:[1,1], 25:[1,2], 26:[1,4], 27:[1,8], 28:[1,8],
  29:[256,56], 30:[1,2], 31:[32,18], 32:[32,18], 33:[32,18], 34:[256,54], 35:[256,66],
  36:[32,18], 37:[32,18], 38:[32,18], 39:[32,17], 40:[64,36], 41:[128,18], 42:[64,18], 43:[1,1],
  143:[128,28], 144:[128,34], 145:[128,26], 146:[128,30], 147:[128,42], 148:[128,50], 149:[128,58],
});
export function readGGUF(file, names = new Set()) {
 const fd=openSync(file,'r');
 try {
  const stat=fstatSync(fd);if(!stat.isFile())throw new Error('Choose a GGUF file.');
  let p=0,cacheStart=-1,cacheBytes=0;const cache=Buffer.alloc(65536);
  const bounded=n=>{if(!Number.isSafeInteger(n)||n<0||n>stat.size-p||n>MAX_HEADER-p)throw new Error('The GGUF header is truncated or exceeds the supported metadata size.');};
  function readExact(buf,len,pos){let got=0;while(got<len){const r=readSync(fd,buf,got,len-got,pos+got);if(r<=0)throw new Error('Could not read GGUF metadata.');got+=r;}}
  function bytes(n){bounded(n);if(n===0)return Buffer.alloc(0);if(n>cache.length){const b=Buffer.alloc(n);readExact(b,n,p);p+=n;return b;}if(p<cacheStart||p+n>cacheStart+cacheBytes){cacheStart=p;const want=Math.min(cache.length,stat.size-p);cacheBytes=readSync(fd,cache,0,want,p);while(cacheBytes<n){const r=readSync(fd,cache,cacheBytes,want-cacheBytes,p+cacheBytes);if(r<=0)throw new Error('Could not read GGUF metadata.');cacheBytes+=r;}}const b=cache.subarray(p-cacheStart,p-cacheStart+n);p+=n;return b;}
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
  const u32=()=>bytes(4).readUInt32LE();
  function string(keep=true,limit=8*1024**2){const n=u64();if(n>limit)throw new Error('GGUF metadata contains an oversized string.');bounded(n);if(!keep){p+=n;return null;}return bytes(n).toString('utf8');}
  function value(type,keep,depth=0){
   if(type===8)return string(keep);
   if(type===9){if(depth>0)throw new Error('GGUF metadata nested arrays are not supported.');const element=u32(),count=u64();if(element===9)throw new Error('GGUF metadata nested arrays are not supported.');if(count>MAX_COUNT)throw new Error('GGUF metadata array is too large.');const ew=Object.hasOwn(widths,element)?widths[element]:0;if(ew){bounded(count*ew);p+=count*ew;}else for(let i=0;i<count;i++)value(element,false,depth+1);return {count};}
   const w=Object.hasOwn(widths,type)?widths[type]:0;if(!w)throw new Error('GGUF metadata uses an unsupported value type.');const b=bytes(w);if(!keep)return null;
   if(type===0||type===7)return b.readUInt8();if(type===1)return b.readInt8();if(type===2)return b.readUInt16LE();if(type===3)return b.readInt16LE();if(type===4)return b.readUInt32LE();if(type===5)return b.readInt32LE();if(type===6)return b.readFloatLE();if(type===10){const n=b.readBigUInt64LE();if(n>MAX_SAFE_BIGINT)throw new Error('GGUF integer is too large.');return Number(n);}if(type===11){const n=b.readBigInt64LE();if(n>MAX_SAFE_BIGINT||n<MIN_SAFE_BIGINT)throw new Error('GGUF integer is too large.');return Number(n);}return b.readDoubleLE();
  }
  if(bytes(4).toString()!=='GGUF')throw new Error('This is not a GGUF model file.');
  const version=u32();if(version<2||version>16)throw new Error('This GGUF version or byte order is not supported.');
  const tensorCount=u64(),count=u64();if(tensorCount>MAX_COUNT-names.size||count>100_000)throw new Error('GGUF metadata contains too many entries.');
  const metadata=Object.create(null),keys=new Set();
  for(let i=0;i<count;i++){
   const key=string(true,65535);if(keys.has(key))throw new Error('GGUF metadata contains a duplicate key.');keys.add(key);
   const keep=/^(general\.(architecture|name|type|file_type|alignment|size_label)|split\.(no|count|tensors\.count)|tokenizer\.(ggml\.model|ggml\.tokens|chat_template))$/.test(key)||/\.(context_length|block_count|embedding_length|expert_count|expert_used_count|feed_forward_length|final_logit_softcapping|logit_scale|rope\.freq_base|attention\.(head_count|head_count_kv|key_length|value_length|sliding_window|sliding_window_pattern|layer_norm_rms_epsilon))$/.test(key);
   const type = u32();
   if (key.startsWith('split.') && keep && ![0,1,2,3,4,5,10,11].includes(type)) {
     throw new Error('GGUF split metadata must contain integers.');
   }
   const item=value(type,keep);if(keep)metadata[key]=key==='tokenizer.chat_template'?!!item:item;
  }
  const alignment=metadata['general.alignment']??32;if(!Number.isInteger(alignment)||alignment<1||alignment>4096||(alignment&(alignment-1)))throw new Error('GGUF tensor alignment is invalid.');
  let tensorEnd=0n,parameters=0n;const unknownTypes=new Set(), tensorTypes=new Set(), nativeRoles=new Map();
  for(let i=0;i<tensorCount;i++){
   const name=string(true,1024);if(names.has(name))throw new Error('GGUF contains duplicate tensor names.');names.add(name);
   const dims=u32();if(dims<1||dims>4)throw new Error('GGUF tensor dimensions are invalid.');// Keep only the bounded profile inputs; do not retain every shape in a large directory.
   const role = /^(?:token_embd|output(?:_norm)?|blk\.(?:[0-9]|[1-4][0-9]|5[01])\.(?:attn_norm|post_attention_norm|ffn_norm|post_ffw_norm|attn_[qk]_norm|ffn_(?:gate|up|down)(?:_exps)?|attn_(?:q|k|v|gate|output)))\.weight$/.test(name);
   const shape=role?[]:null;
   let firstDim=0, elements=1n;for(let d=0;d<dims;d++){const size=u64();if(size<1)throw new Error('GGUF tensor dimensions are invalid.');if(d===0)firstDim=size;if(shape)shape.push(size);elements*=BigInt(size);if(elements>MAX_SAFE_BIGINT)throw new Error('GGUF tensor dimensions are invalid.');}
   const type=u32(),offset=u64(),block=Object.hasOwn(tensorSizes,type)?tensorSizes[type]:null;
   tensorTypes.add(type);if(shape)nativeRoles.set(name,{type,shape});
   if(offset%alignment)throw new Error('GGUF tensor layout is invalid.');
   if(block){
    const blockElems=BigInt(block[0]),blockBytes=BigInt(block[1]);
    if(firstDim%block[0]!==0||elements%blockElems!==0n)throw new Error('GGUF tensor layout is invalid.');
    const end=BigInt(offset)+(elements/blockElems)*blockBytes;
    if(end>tensorEnd)tensorEnd=end;
   }else{
    unknownTypes.add(type);
    const start=BigInt(offset)+1n; // even an unknown encoding needs nonempty payload
    if(start>tensorEnd)tensorEnd=start;
   }
   parameters+=elements;if(parameters>MAX_SAFE_BIGINT)throw new Error('GGUF tensor dimensions are invalid.');
  }
  const dataOffset=BigInt(Math.ceil(p/alignment)*alignment);
  if(tensorEnd+dataOffset>BigInt(stat.size))throw new Error('The GGUF file is incomplete. Download all of its weights before adding it.');
  return {metadata,version,tensorCount,parameters:Number(parameters),size:stat.size,mtimeMs:stat.mtimeMs,ctimeMs:stat.ctimeMs,unknownTypes:[...unknownTypes],tensorTypes:[...tensorTypes],nativeRoles};
 } finally {try{closeSync(fd);}catch{/* never mask original error */}}
}
