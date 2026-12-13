// Acceptance-cut state reference. No HIP, weights, or dependencies.
// Run: node frontier_slot.mjs
const f = Math.fround;
function insist(ok, message) { if (!ok) throw new Error(message); }
function same(a, b) { return a.length === b.length && a.every((x,i)=>Object.is(x,b[i])); }
function mod(x,n) { return ((x % n) + n) % n; }

// PLE rows are opaque tokens/word IDs. idx input is supplied after
// the baseline's rounding; the ordered mean is a stand-in for norm+RoPE.
class FrontierSlot {
  constructor(L,W,R=4) {
    insist(Number.isInteger(L)&&L>0&&Number.isInteger(W)&&W>0&&Number.isInteger(R)&&R>1,"geometry");
    this.L=L; this.W=W; this.R=R;
    this.ple=Array(L+W); this.tail=Array(R-1+W);
    this.reset();
  }
  reset() {
    this.u=0; this.pending=null; this.dead=undefined;
    this.pool=[]; this.ple.fill(undefined); this.tail.fill(undefined);
    for(let p=-this.L;p<0;p++)this.ple[mod(p,this.ple.length)]=0;
  }
  begin(n) {
    insist(!this.pending&&Number.isInteger(n)&&n>=0&&n<=this.W,"start window");
    const ticket=Object.freeze({base:this.u,n});
    this.pending={ticket,count:0,zero:undefined};
    return ticket;
  }
  active(t) { insist(this.pending?.ticket===t,"stale window"); return this.pending; }
  push(t,row,x) {
    const w=this.active(t);
    insist(w.count<t.n&&row!==undefined&&typeof x==="number","push outside window");
    const p=t.base+w.count,k=p%this.R;
    this.ple[mod(p,this.ple.length)]=row; // no separate history snapshot
    if(k!==this.R-1)this.tail[p%this.tail.length]=x;
    if(p===0){
      let z=x; for(let j=1;j<this.R;j++)z=f(z+x);
      w.zero=f(z/this.R); // actual kernel's post-mean steps are not modeled
    }
    if(k===this.R-1){
      let z=this.tail[(p-this.R+1)%this.tail.length];
      insist(z!==undefined,"invalid open-group tail");
      for(let j=p-this.R+2;j<p;j++){
        const y=this.tail[j%this.tail.length];insist(y!==undefined,"invalid open-group tail");
        z=f(z+y);
      }
      this.pool[Math.floor(p/this.R)]=f(f(z+x)/this.R);
    }
    w.count++;
  }
  aperture(cut) {
    return Array.from({length:this.L},(_,j)=>this.ple[mod(cut-this.L+j,this.ple.length)]);
  }
  window(t,a) {
    const w=this.active(t);insist(Number.isInteger(a)&&a>=0&&a<=w.count,"window prefix");
    return this.aperture(t.base+a);
  }
  committed() { return this.aperture(this.u); }
  #indexAt(cut,zero=this.dead) {
    const n=Math.floor(cut/this.R);
    const groups=Array.from({length:n},(_,i)=>this.pool[i]);
    insist(groups.every(x=>x!==undefined),"unwritten visible group");
    // Existing scorer's dead row at b=floor(cut/R) is virtual.
    return {groups,dead:cut?zero:undefined,tailWeight:cut%this.R};
  }
  indexFor(t,a) {
    const w=this.active(t);insist(Number.isInteger(a)&&a>=0&&a<=w.count,"index prefix");
    return this.#indexAt(t.base+a,this.dead===undefined?w.zero:this.dead);
  }
  committedIndex(){ return this.#indexAt(this.u); }
  commit(t,a) {
    const w=this.active(t);insist(Number.isInteger(a)&&a>=0&&a<=w.count,"bad acceptance");
    // A real GPU must publish this only after producer/reader completion.
    if(t.base===0&&a>0)this.dead=w.zero;
    this.u=t.base+a; // metadata only; no history-row copy
    this.pending=null;
  }
}

{
const check=(x,s)=>{if(!x)throw new Error(s);};
const same=(a,b)=>a.length===b.length&&a.every((x,i)=>Object.is(x,b[i]));
function contract(make){
 const p=make(3,4);
 const old=p.committed();
 const w=p.begin(3);
 p.push(w,21,1);p.push(w,22,2);p.push(w,23,3);
 check(same(p.committed(),old),"proposal leaked");
 check(same(p.window(w,2),[0,21,22]),"aperture after two");
 p.commit(w,2);
 check(same(p.committed(),[0,21,22]),"accepted prefix wrong");
 let stale=false;try{p.push(w,99,99);}catch{stale=true;}
 check(stale,"stale ticket accepted");
}
contract((L,W)=>new FrontierSlot(L,W));
}

// Independent oracle recomputes every window from sequence history.
function oracle(L,R,rows,idx) {
  const history=Array(L).fill(0).concat(rows).slice(-L);
  const groups=[];
  for(let p=0;p+R<=idx.length;p+=R){
    let s=idx[p]; for(let i=1;i<R;i++)s=f(s+idx[p+i]);
    groups.push(f(s/R));
  }
  let dead;
  if(idx.length){dead=idx[0];for(let j=1;j<R;j++)dead=f(dead+idx[0]);dead=f(dead/R);}
  return {history,index:{groups,dead,tailWeight:idx.length%R}};
}
let checks=0, taps=0, comparedRanks=0, transactions=0;
const bv=new DataView(new ArrayBuffer(4));
function ordered(x){
 if(Number.isNaN(x))return 0;
 bv.setFloat32(0,x+0,true);const z=bv.getUint32(0,true);
 return z>>>31?(~z)>>>0:(z|0x80000000)>>>0;
}
function ids(v,R,budget,q) {
  const k=v.groups.map((z,i)=>({i,w:R,s:ordered(f(q*z))}));
  if(v.tailWeight)k.push({i:k.length,w:v.tailWeight,s:ordered(f(f(q*v.dead)+1e9))});
  return k.flatMap(z=>Array.from({length:z.w},(_,j)=>({i:z.i*R+j,s:z.s})))
          .sort((a,b)=>b.s-a.s||a.i-b.i).slice(0,budget).map(x=>x.i).sort((a,b)=>a-b);
}
function compare(history,index,ref,R,rank){
  insist(same(history,ref.history),"committed/speculative history mismatch");
  insist(same(index.groups,ref.index.groups)&&Object.is(index.dead,ref.index.dead)&&index.tailWeight===ref.index.tailWeight,"group/virtual sentinel mismatch");
  const tapIndices=[0,Math.floor(history.length/3),Math.floor(2*history.length/3)];
  for(const j of tapIndices){insist(Object.is(history[j],ref.history[j]),"tap mismatch");taps++;}
  if(rank){const budget=Math.min(13,1+rank%15);insist(same(ids(index,R,budget,rank%4-2),ids(ref.index,R,budget,rank%4-2)),"rank mismatch");comparedRanks++;}
  checks++;
}
function turn(s,base,ix,vals,next,keep,seed){
  const t=s.begin(vals.length);
  for(let j=0;j<vals.length;j++)s.push(t,vals[j],next[j]);
  compare(s.committed(),s.committedIndex(),oracle(s.L,s.R,base,ix),s.R,seed);
  for(let j=0;j<=vals.length;j++){
    const o=oracle(s.L,s.R,base.concat(vals.slice(0,j)),ix.concat(next.slice(0,j)));
    compare(s.window(t,j),s.indexFor(t,j),o,s.R,seed&&j===keep?seed:0);
  }
  s.commit(t,keep);
  base.push(...vals.slice(0,keep));ix.push(...next.slice(0,keep));
  compare(s.committed(),s.committedIndex(),oracle(s.L,s.R,base,ix),s.R,seed);
  transactions++;
}
for (let L=1;L<=10;L++) for(let R=2;R<=6;R++)for(let W=1;W<=10;W++){
  for(let a=0;a<=W;a++)for(let b=0;b<=W;b++){
    const s=new FrontierSlot(L,W,R), rows=[], ix=[];
    const vals=Array.from({length:W},(_,i)=>10+i);
    turn(s,rows,ix,vals,vals.map((x)=>f(x/17)),a,0);
    turn(s,rows,ix,vals.map(x=>x+100),vals.map(x=>f(-x/19)),b,0);
  }
}
let rs=0x12c5bc03;
function rng(){rs^=rs<<13;rs^=rs>>>17;rs^=rs<<5;return rs>>>0;}
for(let j=0;j<768;j++){
 const L=j%3===0?9:1+rng()%15,W=1+rng()%16,R=j%2?4:2+rng()%7;
 const s=new FrontierSlot(L,W,R),rows=[],ix=[];
 for(let i=0;i<32;i++){
   const n=rng()%(W+1), a=rng()%(n+1);
   // PLE words are opaque even for NaN payloads. QSA arithmetic includes
   // ties, signed zero, cancellation, and nonfinite stress for the abstract score.
   const vals=Array.from({length:n},()=>rng());
   const next=Array.from({length:n},()=>{
     const q=rng()%97;
     return q===0?NaN:q===1?Infinity:q===2?-Infinity:q===3?-0:f((q-48)/19);
   });
   turn(s,rows,ix,vals,next,a,(i%7===0)?j+1:0);
 }
 const q=s.begin(1);s.push(q,99,0);s.reset();
 let failed=false;try{s.commit(q,1);}catch{failed=true;}
 insist(failed,"pre-reset ticket committed");
}
let negative=0;
for(let L=1;L<=17;L++)for(let W=1;W<=17;W++){
 const ring=new FrontierSlot(L,W,4);
 // Reduce the capacity by one, leaving every other operation untouched.
 ring.ple.pop();
 const t=ring.begin(W);for(let j=0;j<W;j++)ring.push(t,j+1,j+1);
 if(!same(ring.committed(),Array(L).fill(0)))negative++;
}
insist(negative===289,"undersized capacity mutation not detected");
const rowBytes=4*2048*4,L=9,W=3;
// Representation writes only, separate from numerical producer traffic.
// Snapshot invokes an auxiliary all-row history write and commit copy.
// Journal invokes live-history write and commit copy. Frontier stages
// normalized rows in their final home, or copies once in the fallback ABI.
const writes={
 snapshotAux:(L*W+L+L)*rowBytes,
 journalAux:(W+L+L)*rowBytes,
 frontierDirectAux:0,
 frontierCopyFallbackAux:W*rowBytes,
 ringReservation:(L+W)*rowBytes,
 legacyHistAndSnapshots:(L+L*W)*rowBytes
};
console.log(JSON.stringify({checks,transactions,taps,comparedRanks,negative,writes},null,2));
