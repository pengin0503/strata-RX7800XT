// Critical-Path Exchange (CPX): deterministic synthetic reference.
// Run: node critical_path_exchange.mjs. No GPU, model, or dependencies.
const check=(ok,msg)=>{if(!ok)throw Error(msg);};
function pop(x){let n=0;for(;x;x&=x-1)n++;return n;}
function demand(r){return r.rows.reduce((m,n,e)=>n>0?m|(1<<e):m,0);}
function work(r,mask){return r.rows.reduce((s,n,e)=>s+((mask&(1<<e))?n:0),0);}
function* subsets(mask){for(let x=mask;;x=(x-1)&mask){yield x;if(!x)break;}}
function timeOf(C,r,cfg,X){
  const D=demand(r),cpu=D&~(C|X),g=D&(C|X), n=pop(X);
  const cpuTime=cpu?Math.max(pop(cpu)*cfg.cpuByte,work(r,cpu)*cfg.cpuRow)+n*cfg.interfere:0;
  const gpuTime=cfg.gpuBase+cfg.gpuRow*work(r,g)+n*cfg.pcie;
  return Math.max(cpuTime,gpuTime);
}
function partitions(C,r,cfg){
  const missing=demand(r)&r.pin&~C;
  return [...subsets(missing)].filter(x=>pop(x)<=cfg.staging)
    .map(x=>({x,time:timeOf(C,r,cfg,x)}))
    .sort((a,b)=>a.time-b.time||pop(a.x)-pop(b.x)||a.x-b.x);
}
const service=(C,r,cfg)=>partitions(C,r,cfg)[0].time;
function targets(C,r,cfg,maxMoves){
  const allowed=C|(demand(r)&r.pin), locked=(cfg.locked??0);
  return [...subsets(allowed)].filter(q=>pop(q)===cfg.caps&&(q&locked)===locked&&pop(q&~C)<=maxMoves);
}
function copyCost(C,Q,X,cfg) {
  return cfg.copyGpu*pop(Q&~C&X)+cfg.copyCpu*pop(Q&~(C|X));
}
function optimal(trace,start,cfg,maxMoves){
  let dp=new Map([[start,0]]);
  for(const r of trace){
    const next=new Map();
    for(const [C,cost] of dp)for(const action of partitions(C,r,cfg))for(const Q of targets(C,r,cfg,maxMoves)){
      const v=cost+action.time+copyCost(C,Q,action.x,cfg);
      if(v<(next.get(Q)??Infinity))next.set(Q,v);
    }
    dp=next;
  }
  return Math.min(...dp.values());
}
function run(policy,trace,start,cfg,options){
 let C=start,all=0,migration=0,moves=0,hits=0,need=0;const spans=[];
 const history=[];
 for(const r of trace){
   hits+=pop(demand(r)&C);need+=pop(demand(r));
   history.push(r);if(history.length>options.hist)history.shift();
   const action=partitions(C,r,cfg)[0]; // same immediate policy in all causal baselines
   const plans=targets(C,r,cfg,policy==="single"?1:options.moves);
   let Q=C,score=0;
   const repeated=history.length>=3&&history.slice(-3).every(h=>h.pin===r.pin&&h.rows.every((v,e)=>v===r.rows[e]));
   if(policy!=="static"&&(policy!=="guarded"||repeated)){
     for(const z of plans){
       if(z===C)continue;
       const cost=copyCost(C,z,action.x,cfg);
       let rank;
       if(policy==="frequency"||policy==="frequencyCost"){
         // same candidate and maxMoves; comparison uses token frequency, not the path objective.
         const byRows=history.reduce((n,d)=>n+work(d,z)-work(d,C),0);
         rank=policy==="frequency"? (byRows>=options.frequencyHyst?byRows:0): options.horizon*byRows/history.length*cfg.gpuRow-cost;
       }else{
         const scenarios=policy==="robust"?options.scenarios:[cfg];
         const sample=policy==="guarded"?history.slice(-3):history;
         rank=Math.min(...scenarios.map(s=>options.horizon*sample.reduce((g,d)=>g+service(C,d,s)-service(z,d,s),0)/sample.length
           -copyCost(C,z,action.x,s)))-options.margin*pop(z&~C);
       }
       if(rank>score) {Q=z;score=rank;}
     }
   }
   const move=copyCost(C,Q,action.x,cfg);
   check(pop(Q)===cfg.caps&&!(Q&~(C|(demand(r)&r.pin)))&&pop(Q&~C)<=options.moves,"invalid cache publication");
   spans.push(action.time+move);all+=action.time+move;migration+=move;moves+=pop(Q&~C);C=Q;
 }
 spans.sort((a,b)=>a-b);return {all,migration,moves,hits,need,p95:spans[Math.ceil(.95*spans.length)-1]};
}

function contract(){
 const cfg={cpuByte:6,cpuRow:4,interfere:1,gpuBase:2,gpuRow:1,pcie:8,copyGpu:2,copyCpu:6,staging:1,caps:2};
 const r={rows:[4,3,2,0],pin:0b0011}, C=0b1100;
 const opts=partitions(C,r,cfg);
 check(opts.every(h=>(h.x&~r.pin)===0&&(h.x&C)===0&&pop(h.x)<=1),"unsafe transfer");
 check(opts.some(h=>h.x===0b0001)&&!opts.some(h=>h.x===0b0100),"pinned and resident gating");
 check(!targets(C,r,cfg,2).some(c=>(c&~(C|r.pin))!==0||pop(c)!==2),"unsafe retention");
 check(service(C,r,cfg)===Math.min(...opts.map(a=>a.time)),"partition oracle");
}
contract();

// Equal inputs and migration costs for every policy; times are synthetic ticks.
const cfg={cpuByte:6,cpuRow:4,interfere:0,gpuBase:2,gpuRow:1,pcie:4,copyGpu:2,copyCpu:6,staging:1,caps:2};
const options={moves:2,hist:5,horizon:6,margin:1,frequencyHyst:2,
 scenarios:[cfg,{...cfg,pcie:7,interfere:2,copyCpu:8},{...cfg,cpuRow:3,gpuRow:2,copyCpu:7}]};
const make=(rows,pin=63)=>({rows,pin});
const motif=make([1,1,3,7,0,0]);
const singles=[5,9,6,10].map(s=>service(s,motif,cfg)), pair=service(12,motif,cfg), initial=service(3,motif,cfg);
check(initial===15&&pair===12&&singles.every(t=>t>=initial),"pair counterexample");
const skew=make([1,1,3,0,0,0]);
const hitCounter={hit2:service(3,skew,cfg),hit1:service(12,skew,cfg)};
check(hitCounter.hit2===11&&hitCounter.hit1===10,"hit count counterexample");
const target=partitions(3,motif,cfg)[0], promote=copyCost(3,12,target.x,cfg);
const seq=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
let state=0xbad513cd;
function rand(k){state^=state<<13;state^=state>>>17;state^=state<<5;return(state>>>0)%k;}
const traces={
 stable:seq(64,()=>motif),
 phases:seq(72,t=>make(t<24?[1,1,3,7,0,0]:t<48?[4,6,0,0,1,2]:[0,1,3,0,7,4])),
 rapid:seq(72,t=>make(t%2===0?[1,1,3,7,0,0]:[7,4,0,1,3,0])),
 jitter:seq(72,()=>make(seq(6,()=>rand(8)))),
 pinnedOnly:seq(72,t=>make(t<36?[3,1,4,7,1,0]:[2,1,0,1,7,4],0b010111))
};
const gpuPressure={...cfg,gpuRow:2};
const pressureTrace=seq(64,()=>make([7,5,3,3,3,0]));
check(service(3,pressureTrace[0],gpuPressure)===36&&service(24,pressureTrace[0],gpuPressure)===32,"GPU pressure example");
const policies=["static","frequency","frequencyCost","single","nominal","robust","guarded"];
const results={};
for(const [name,trace] of Object.entries(traces)){
 const off=optimal(trace,3,cfg,options.moves), out={off};
 for(const p of policies){
   out[p]=run(p,trace,3,cfg,options);
   check(out[p].all>=off,"online beat exact oracle");
 }
 results[name]=out;
}
// Independent exhaustive path enumeration for tiny horizons.
function brute(tr,t,C,cfg,M){
 if(t===tr.length)return 0;
 const r=tr[t],D=demand(r),N=1<<r.rows.length;
 let best=Infinity;
 for(let X=0;X<N;X++)if(!(X&~(D&r.pin&~C))&&pop(X)<=cfg.staging){
   const cpu=D&~(C|X), gpu=D&(C|X), np=pop(X);
   const ticks=Math.max(cpu?Math.max(pop(cpu)*cfg.cpuByte,work(r,cpu)*cfg.cpuRow)+np*cfg.interfere:0,cfg.gpuBase+cfg.gpuRow*work(r,gpu)+np*cfg.pcie);
   for(let Q=0;Q<N;Q++)if(!(Q&~(C|(D&r.pin)))&&pop(Q)===cfg.caps&&pop(Q&~C)<=M){
     const delta=Q&~C, writes=pop(delta&X)*cfg.copyGpu+pop(delta&~X)*cfg.copyCpu;
     best=Math.min(best,ticks+writes+brute(tr,t+1,Q,cfg,M));
   }
 }
 return best;
}
let oracleChecks=0;
for(let i=0;i<96;i++){
 const tr=seq(3,()=>make(seq(4,()=>rand(7)),rand(16)));
 const cf={...cfg,staging:rand(3),interfere:rand(4),copyCpu:1+rand(8),copyGpu:1+rand(3)};
 check(optimal(tr,3,cf,2)===brute(tr,0,3,cf,2),"DP vs independent brute");
 oracleChecks++;
}
const pressure={off:optimal(pressureTrace,3,gpuPressure,options.moves)};
const po={...options,scenarios:[gpuPressure,{...gpuPressure,pcie:7,interfere:2,copyCpu:8},{...gpuPressure,cpuRow:3,copyCpu:7}]};
for(const p of policies){pressure[p]=run(p,pressureTrace,3,gpuPressure,po);check(pressure[p].all>=pressure.off,"pressure oracle");}
results.gpuPressure=pressure;
console.log(JSON.stringify({oracleChecks,example:{initial,singles,pair,promote,hitCounter},results},null,2));
