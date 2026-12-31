// This is a metadata preflight, never proof of correct output, runtime support,
// or speed. The compiled loader and the actual device still have the last word.
export function glimmerProfileMismatch({m,arch,version,nativeRoles: roles}, {experimentalWires=[]}={}) {
  if(version!==2 && version!==3)return 'This GGUF version has not been qualified for native inference.';
  const alignment=m['general.alignment']??32;
  if((alignment&(alignment-1))!==0)return 'This GGUF alignment requires external engine validation.';
  const expected = {block_count:52, embedding_length:6656, feed_forward_length:19968,
    'attention.head_count':32, 'attention.head_count_kv':2};
  if (Object.entries(expected).some(([key,v])=>m[arch+'.'+key]!==v))
    return 'Glimmer decoder geometry does not match the native 52-layer profile.';
  // Some older converters omit these keys. Never accept a declared graph
  // variant that disagrees with the built-in GlimmerConfig constants.
  const semantics={'attention.key_length':128,'attention.value_length':128,
    'attention.sliding_window':2048,'attention.sliding_window_pattern':4,
    'attention.layer_norm_rms_epsilon':Math.fround(1e-5),'rope.freq_base':500000,
    final_logit_softcapping:20,logit_scale:Math.fround(0.19611613513818404)};
  for(const [key,v] of Object.entries(semantics)) {
    const observed=m[arch+'.'+key];
    if(observed!==undefined && observed!==v)return `Native Glimmer graph mismatch: ${key}`;
  }
  const match=(name,types,shape)=>{
    const t=roles.get(name);
    return t && types.includes(t.type) && t.shape.length===shape.length && shape.every((v,i)=>v===t.shape[i]);
  };
  const vocab=m['tokenizer.ggml.tokens']?.count;
  if (!Number.isInteger(vocab) || vocab <= 200092 || vocab % 16 || !match('token_embd.weight',[21,12],[6656,vocab]) || !match('output.weight',[14],[6656,vocab]))
    return 'Glimmer vocabulary tensors do not match the native embedding and Q6_K head.';
  if (!match('output_norm.weight',[0],[6656])) return 'Native output normalization requires a 6656-wide F32 vector.';
  const normWidths={attn_norm:6656,post_attention_norm:6656,ffn_norm:6656,post_ffw_norm:6656,
    attn_q_norm:128,attn_k_norm:128};
  for (let l=0;l<52;l++) for (const [role,width] of Object.entries(normWidths)){
    const name=`blk.${l}.${role}.weight`;
    if (!match(name,[0],[width]))return `Native normalization shape/encoding mismatch: ${name}`;
  }
  const shapes={attn_q:[6656,4096],attn_k:[6656,256],attn_v:[6656,256],attn_gate:[6656,4096],
    attn_output:[4096,6656],ffn_gate:[6656,19968],ffn_up:[6656,19968],ffn_down:[19968,6656]};
  const projectionTypes=[12,13,14,18,21,...experimentalWires.filter(w=>w===2||w===8)];
  for(let l=0;l<52;l++) for(const [role,shape] of Object.entries(shapes)){
    const name=`blk.${l}.${role}.weight`;
    if(!match(name,projectionTypes,shape))return `Native projection shape/encoding mismatch: ${name}`;
  }
  return null;
}

// Recognizing a graph with a new projection codec does not admit it to a
// runtime. Callers must independently check the compiled capability receipt.
export function experimentalGlimmerWires(model) {
  if(glimmerProfileMismatch(model)===null||glimmerProfileMismatch(model,{experimentalWires:[2,8]})!==null)return [];
  const found=new Set();
  for(const [name,row] of model.nativeRoles) {
    if(/^blk\.\d+\.(?:attn_(?:q|k|v|gate|output)|ffn_(?:gate|up|down))\.weight$/.test(name)&&[2,8].includes(row.type))found.add(row.type);
  }
  return [...found].sort((a,b)=>a-b);
}
