// Metadata graph admission only. The actual compiled adapter and runtime
// gate remain independent from structurally recognized wire formats.
import { nativeExperimentalWires } from './native-projection-capabilities.mjs';
const measuredWires=new Set([12,13,14,18,21]);
const optionalWires=new Set(nativeExperimentalWires);
const expected=Object.entries({block_count:52,embedding_length:6656,feed_forward_length:19968,
  'attention.head_count':32,'attention.head_count_kv':2});
const semantics=Object.entries({'attention.key_length':128,'attention.value_length':128,
 'attention.sliding_window':2048,
 'attention.layer_norm_rms_epsilon':Math.fround(1e-5),'rope.freq_base':500000,
 final_logit_softcapping:20,logit_scale:Math.fround(0.19611613513818404)});
const norms=Object.entries({attn_norm:6656,post_attention_norm:6656,ffn_norm:6656,post_ffw_norm:6656,
 attn_q_norm:128,attn_k_norm:128});
const projections=Object.entries({attn_q:[6656,4096],attn_k:[6656,256],attn_v:[6656,256],attn_gate:[6656,4096],
 attn_output:[4096,6656],ffn_gate:[6656,19968],ffn_up:[6656,19968],ffn_down:[19968,6656]});

// KLDQ-v4 exports ggml's four axes even for vectors and matrices.
const shapeMatches=(t,shape)=>Array.isArray(t?.shape)&&t.shape.length<=4&&
  shape.every((v,i)=>v===t.shape[i])&&t.shape.slice(shape.length).every(v=>v===1);

function matchesSlidingPattern(pattern) {
  // GlimmerConfig::is_global_layer: every fourth layer is global.
  if(pattern===undefined || pattern===4)return true;
  return pattern?.count===52 && Array.isArray(pattern.values) && pattern.values.length===52 &&
    pattern.values.every((flag,i)=>flag===(i%4===3?0:1));
}
function mismatch(message){return {mismatch:message,experimentalWires:[],experimentalFfnWires:[],firstExperimentalRole:null};}

// One shape/role traversal for both installed-default and experimental
// candidate classification. Never use file-level quantization labels.
export function analyzeGlimmerProfile({m,arch,version,nativeRoles:roles}) {
 if(version!==2&&version!==3)return mismatch('This GGUF version has not been qualified for native inference.');
 const alignment=m['general.alignment']??32;
 // The native Glimmer reader currently uses power-of-two offsets up to 1 MiB.
 // This is a backend capability, not a limit on inspecting or importing a GGUF.
 if(alignment>2**20||(alignment&(alignment-1))!==0)return mismatch('The native Glimmer reader needs power-of-two alignment up to 1 MiB; use a compatible external engine.');
 if(expected.some(([key,v])=>m[arch+'.'+key]!==v))return mismatch('Glimmer decoder geometry does not match the native 52-layer profile.');
 if(!matchesSlidingPattern(m[arch+'.attention.sliding_window_pattern']))
   return mismatch('Native Glimmer graph mismatch: attention.sliding_window_pattern');
 for(const [key,v] of semantics){
  const observed=m[arch+'.'+key];
  if(observed!==undefined&&observed!==v)return mismatch(`Native Glimmer graph mismatch: ${key}`);
 }
 const vocab=m['tokenizer.ggml.tokens']?.count,embed=roles?.get('token_embd.weight'),head=roles?.get('output.weight');
 if(!Number.isInteger(vocab)||vocab<=200092||vocab%16||![21,12].includes(embed?.type)||
    !shapeMatches(embed,[6656,vocab])||head?.type!==14||!shapeMatches(head,[6656,vocab]))
   return mismatch('Glimmer vocabulary tensors do not match the native embedding and Q6_K head.');
 const out=roles.get('output_norm.weight');
 if(out?.type!==0||!shapeMatches(out,[6656]))return mismatch('Native output normalization requires a 6656-wide F32 vector.');
 const found=new Set(),ffn=new Set();let firstExperimentalRole=null;
 for(let l=0;l<52;l++){
   for(const [role,width] of norms){
     const name=`blk.${l}.${role}.weight`,t=roles.get(name);
     // The actual native layer prebind accepts trailing singleton dimensions
     // but never allows a flattened/transposed non-singleton norm.
     if(t?.type!==0||!shapeMatches(t,[width]))
       return mismatch(`Native normalization shape/encoding mismatch: ${name}`);
   }
   for(const [role,shape] of projections){
     const name=`blk.${l}.${role}.weight`,t=roles.get(name);
     if(!shapeMatches(t,shape)||(!measuredWires.has(t.type)&&!optionalWires.has(t.type)))
       return mismatch(`Native projection shape/encoding mismatch: ${name}`);
     if(optionalWires.has(t.type)){
       found.add(t.type);
       if(role.startsWith('ffn_'))ffn.add(t.type);
       firstExperimentalRole??=name;
     }
   }
 }
 return {mismatch:null,experimentalWires:[...found].sort((a,b)=>a-b),experimentalFfnWires:[...ffn].sort((a,b)=>a-b),firstExperimentalRole};
}

export function glimmerProfileMismatch(model,{experimentalWires=[]}={}) {
 const result=analyzeGlimmerProfile(model);
 if(result.mismatch)return result.mismatch;
 const admitted=new Set(experimentalWires);
 if(result.experimentalWires.some(w=>!admitted.has(w)))return `Native projection shape/encoding mismatch: ${result.firstExperimentalRole}`;
 return null;
}
export function experimentalGlimmerWires(model){
 return analyzeGlimmerProfile(model).experimentalWires;
}
