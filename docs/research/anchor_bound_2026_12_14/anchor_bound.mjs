// AnchorBound: exact-integer reference for a certified greedy output head.
// No HIP, model assets, or dependencies. Run: node anchor_bound.mjs
const assert=(ok,msg)=>{if(!ok)throw Error(msg);};
const dot=(a,b)=>a.reduce((s,x,j)=>s+x*b[j],0);
const finiteInt=(a,limit)=>a.every(x=>Number.isSafeInteger(x)&&Math.abs(x)<=limit);
function arg(v){let i=0;for(let j=1;j<v.length;j++)if(v[j]>v[i])i=j;return i;}
function ceilSqrt(x){
  assert(Number.isSafeInteger(x)&&x>=0,"unsafe squared norm");
  let r=Math.ceil(Math.sqrt(x));
  while(r&&((r-1)*(r-1)>=x))r--;
  while(r*r<x)r++;
  return r;
}
function norms(v,B){
 const r=[];for(let lo=0;lo<v.length;lo+=B){
   let n=0;for(let j=lo;j<Math.min(v.length,lo+B);j++)n+=v[j]*v[j];
   r.push(ceilSqrt(n));
 }
 return r;
}
// Model domain ensures norms and sums remain safe integers: D<=2048,
// |w|,|center|<=1024; |x|<=16384 so |delta|<=32768.
function metadata(W,B,tile,centers=null,tileMap=null) {
  const D=W[0].length,V=W.length;
  assert(D>0&&D<=2048&&W.every(w=>w.length===D&&finiteInt(w,1024)),"weight domain");
  assert(Number.isInteger(B)&&B>0&&Number.isInteger(tile)&&tile>0,"geometry");
  const nt=Math.ceil(V/tile);
  if(!centers){centers=[Array(D).fill(0)];tileMap=Array(nt).fill(0);}
  assert(centers.every(c=>c.length===D&&finiteInt(c,1024))&&tileMap.length===nt&&tileMap.every(i=>Number.isInteger(i)&&i>=0&&i<centers.length),"bad centers");
  const norm=W.map((w,i)=>norms(w.map((z,j)=>z-centers[tileMap[Math.floor(i/tile)]][j]),B));
  return {D,V,B,tile,centers,tileMap,norm};
}
function bound(config,x,a) {
  const {D,B,centers,tileMap,tile,norm}=config;
  const dx=x.map((z,j)=>z-a.x[j]), nd=norms(dx,B);
  const shifts=centers.map(c=>dot(c,dx));
  return a.logits.map((l,i)=>{
    const u=l+shifts[tileMap[Math.floor(i/tile)]]+dot(norm[i],nd);
    assert(Number.isSafeInteger(u)&&a.x.length===D,"unsafe bound");return u;
  });
}
function choose(W,x,anchors,c,witness=-1,fallbackLimit=1) {
  assert(x.length===c.D&&finiteInt(x,16384)&&W.length===c.V,"activation domain");
  const exact=()=>{const v=W.map(w=>dot(w,x));const id=arg(v);return {id,value:v[id],rows:c.V,tiles:Math.ceil(c.V/c.tile),fallback:true,asked:c.V};};
  if(!anchors.length)return exact();
  for(const a of anchors)
    assert(a.x.length===c.D&&finiteInt(a.x,16384)&&a.logits.length===c.V&&finiteInt(a.logits,34359738368),"anchor domain");
  const U=anchors.map(a=>bound(c,x,a)).reduce((p,n)=>p.map((u,i)=>Math.min(u,n[i])));
  let id=-1,val=-Infinity,rows=0,asked=0;
  const visited=new Set();
  function visit(t){
    if(visited.has(t))return;
    visited.add(t);
    for(let j=t*c.tile;j<Math.min(W.length,(t+1)*c.tile);j++){
      const q=dot(W[j],x);rows++;
      if(q>val||(q===val&&j<id)){id=j;val=q;}
    }
  }
  // Simulate coalesced refinement: if one row is needed, the entire tile is read.
  visit(Math.floor(arg(anchors[0].logits)/c.tile));
  if(witness>=0&&witness<c.V)visit(Math.floor(witness/c.tile));
  function canWin(i){return U[i]>val||(U[i]===val&&i<id);}
  const hopeful=Array.from({length:c.V},(_,i)=>i).filter(i=>!visited.has(Math.floor(i/c.tile))&&canWin(i));
  if(new Set(hopeful.map(i=>Math.floor(i/c.tile))).size+visited.size>Math.ceil(c.V/c.tile)*fallbackLimit){
    const r=exact(); return {...r,probeRows:rows,asked:hopeful.length};
  }
  hopeful.sort((i,j)=>U[j]-U[i]||i-j);
  for(const i of hopeful){if(!canWin(i))break;asked++;visit(Math.floor(i/c.tile));}
  return {id,value:val,rows,tiles:visited.size,fallback:false,asked};
}

function contract(cert){
 const W=[[3,0],[3,0],[-3,0],[0,2]],x=[1,1];
 const a={x:[1,0],logits:[3,3,-3,0]};
 const cfg=metadata(W,1,2);
 assert(cert(W,x,[a],cfg,1).id===0,"wrong lower-ID tie");
 assert(cert(W,[0,3],[a],cfg,1).id===3,"new winner not refined");
 assert(cert(W,[0,3],[],cfg,1).id===3,"missing-anchor fallback");
}
contract(choose);

let rngState=0xa2026121;
function rng(n){rngState^=rngState<<13;rngState^=rngState>>>17;rngState^=rngState<<5;return (rngState>>>0)%n;}
const range=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
const rad=r=>rng(2*r+1)-r;
let boundsChecked=0,solves=0;
const buckets={};
function vector(n,r){return range(n,()=>rad(r));}
function bump(x,r){return x.map(v=>v+rad(r));}
const configs=["plain1","center1","center2"];
for(const kind of ["persistent","switches-anchor","decorrelated","flat"]){
 const z=buckets[kind]={};
 for(const name of configs)z[name]={q:0,tiles:0,full:0,max:0,min:Infinity};
 for(let trial=0;trial<120;trial++){
   const D=128,V=768,T=16,B=16;
   const centers=range(8,()=>vector(D,32)), idx=range(V/T,i=>i%8);
   const W=range(V,i=>kind==="flat"?Array(D).fill(0):bump(centers[idx[Math.floor(i/T)]],4));
   const cfg=metadata(W,B,T,kind==="flat"?[Array(D).fill(0)]:centers,kind==="flat"?Array(V/T).fill(0):idx);
   const plain=metadata(W,B,T);
   const x0=vector(D,32),x1=vector(D,32);
   const A=[x0,x1].map(x=>({x,logits:W.map(w=>dot(w,x))}));
   const x=kind==="persistent"?bump(x0,1):kind==="switches-anchor"?bump(x1,1):vector(D,32);
   const ref=W.map(w=>dot(w,x)),winner=arg(ref);
   for(const [m,aa] of [[plain,A.slice(0,1)],[cfg,A]]){
     for(const a of aa){
       const u=bound(m,x,a);
       for(let i=0;i<V;i++){assert(u[i]>=ref[i],"unsafe residual bound");boundsChecked++;}
     }
   }
   const witness=(trial%3===0?rng(V):-1);
   for(const [name,m,aa] of [["plain1",plain,[A[0]]],["center1",cfg,[A[0]]],["center2",cfg,A]]){
     const got=choose(W,x,aa,m,witness);
     assert(got.id===winner&&got.value===ref[winner],"wrong greedy output");
     const b=z[name], frac=got.tiles/(V/T);
     b.q++;b.tiles+=got.tiles;b.max=Math.max(b.max,frac);b.min=Math.min(b.min,frac);
     if(got.tiles===V/T)b.full++;
     solves++;
   }
 }
 for(const v of Object.values(z))v.fraction=v.tiles/(v.q*48);
}
// Independent, wide-magnitude/signed trials and explicit smaller-ID ties.
for(let trial=0;trial<544;trial++){
 const D=9+rng(57),V=7+rng(46),T=1+rng(11),B=1+rng(D);
 const W=range(V,()=>vector(D,1024));W[1]=W[0].slice();
 const c=metadata(W,B,T);
 const x0=vector(D,16384),x=vector(D,16384),a={x:x0,logits:W.map(w=>dot(w,x0))};
 const ans=choose(W,x,[a],c,rng(V),.7), actual=W.map(w=>dot(w,x)),u=bound(c,x,a);
 for(let i=0;i<V;i++){assert(u[i]>=actual[i],"wide bound");boundsChecked++;}
 assert(ans.id===arg(actual)&&ans.value===actual[arg(actual)],"wide argmax");solves++;
}
// Agility / safety gates. Provenance cannot be inferred from numeric arrays.
const negW=[[3,0],[4,0]],negX=[1,0];
const fake={x:[0,0],logits:[100,-100]};
assert(choose(negW,negX,[fake],metadata(negW,2,1)).id!==arg(negW.map(w=>dot(w,negX))),"stale anchor test didn't falsify");
assert(choose(negW,negX,[],metadata(negW,2,1)).id===1,"stale-anchor safe with lease guard");
const V=248058,D=2048,blocks=D/256;
const model={vocab:V,weightBytes:V*blocks*210,metadataBytes:V*blocks*2,anchorLogitBytes:V*4,
  centers16Bytes:16*D*2,groupCount:Math.ceil(V/32)};
console.log(JSON.stringify({solves,boundsChecked,buckets,negativeStale:1,model},null,2));
