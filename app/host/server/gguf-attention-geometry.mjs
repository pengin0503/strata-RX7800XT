// One source for preview (INT8 payload) and the external planner (FP16).
// Missing/unrepresentable geometry is not evidence that a model cannot run.
export function attentionGeometry({m,arch,knownWire,layerWireBytes},{perLayer=false,strict=false}={}) {
 const get=s=>m[arch+'.'+s];
 const layers=get('block_count'), embedding=get('embedding_length');
 const fail=role=>{if(strict)throw new Error('Missing or invalid '+arch+'.'+role+' metadata. This model cannot be configured safely.');return null;};
 if(layers!==undefined&&(!Number.isSafeInteger(layers)||layers<1))return fail('block_count');
 if(embedding!==undefined&&(!Number.isSafeInteger(embedding)||embedding<1))return fail('embedding_length');
 let vector=false, unavailable=false;
 const geometry=[];
 for(const role of ['head_count','head_count_kv','key_length','value_length']){
   const key='attention.'+role, v=get(key);
   if(v===undefined){geometry.push(undefined);continue;}
   if(Number.isSafeInteger(v)&&v>=0){geometry.push(v);continue;}
   if(v&&typeof v==='object'&&(!Number.isSafeInteger(layers)||v.count===undefined||v.count===layers)){
     if(v.geometryOmitted===true){unavailable=true;geometry.push(undefined);continue;}
     const a=v.values;
     if(Array.isArray(a)&&(layers===undefined||a.length===layers)&&a.every(n=>Number.isSafeInteger(n)&&n>=0)){
       geometry.push(a);vector=true;continue;
     }
   }
   return fail(key);
 }
 if(unavailable||layers===undefined||geometry[0]===undefined)return null;
 // Never allocate a vector from a declared block_count. Callers may request
 // it only with a matching physically observed, complete layer-byte ledger.
 const byLayer=perLayer&&knownWire===true&&Array.isArray(layerWireBytes)&&layerWireBytes.length===layers?[]:null;
 const at=(field,i)=>Array.isArray(field)?field[i]:field;
 let sum=0, recurrent=false;
 for(let i=0,n=vector?layers:1;i<n;i++){
   const h=at(geometry[0],i), kv=at(geometry[1],i)??h;
   const k=at(geometry[2],i)??(h&&embedding!==undefined&&embedding%h===0?embedding/h:undefined);
   const v=at(geometry[3],i)??k;
   if(kv>0&&(!h||k===0||v===0))return fail('attention');
   if(kv>0&&(k===undefined||v===undefined))return null;
   const cells=kv===0?0:kv*(k+v);
   if(!Number.isSafeInteger(cells))return null;
   sum+=cells;if(!Number.isSafeInteger(sum))return null;
   recurrent ||= kv===0;
   if(byLayer&&vector)byLayer.push(cells);
 }
 if(!vector)sum*=layers;
 if(!Number.isSafeInteger(sum))return null;
 if(byLayer&&!vector){const cells=sum/layers;for(let i=0;i<layers;i++)byLayer.push(cells);}
 return {cellsPerToken:sum,layerCells:byLayer,recurrent};
}
