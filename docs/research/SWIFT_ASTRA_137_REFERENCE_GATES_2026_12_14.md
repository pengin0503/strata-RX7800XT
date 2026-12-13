# Swift / RX 7800 XT：137案の次工程・GPU不要の反証

[137案の採否レビュー](SWIFT_ASTRA_137_CANDIDATE_REVIEW_2026_12_14.md) の次工程。基準 `d7cd5e1`。**5系統の最小参照テストをDotで実行し、先行46案の検証順を整理。エンジン変更・実機測定・既定値変更なし。** 参照モデルを通しても採用済みではない。理論値を実VRAMや速度に換算しない。

## 今回実行した検証

| 候補 | 結果 | 次の判定 |
|---|---|---|
| **3-K01 長文QSAの分割統合** | [FP32の順位キー](https://github.com/pengin0503/strata-RX7800XT/blob/d7cd5e146e2a3b1de751d2c6425738964c7a125d/engine/src/kernels/cuda/qsa_select_common.cuh#L177-L185) を写したモデル。NaN、±∞、±0、同点、部分tail、最大262,147セルまでで **840ケース一致**。セルを直接全整列する独立小規模参照も **2,184ケース一致**。513→512候補、tail破棄の陰性対照はどちらも不一致。 | **次の本命。** score計算とHIPの算術は未検証。64K/256Kで選択IDとarena、merge費込みprefillを計測。 |
| **3-K02 上下界による枝刈り** | 32ブロック×64群、4頭×128次元、上位513ブロック相当。正確な閾値が既知という有利な条件でも、散った分布と幅広い残りを持つ分布はともに **0/64群**。低振幅の群が分離した陽性対照は **40/64群**。 | **条件待ちへ。** 通常HIPの実score・群min/max・同点を採り、閾値を作る費用と丸め余白込みで除外が出なければ着手しない。 |
| **3-D01 教師ログTop-128＋tail** | KL分解を **128分布対**で確認。tail質量10%の内訳を反転した例は、集約KL=0なのに全KL=0.689 nats。[旧レコード](https://github.com/pengin0503/strata-RX7800XT/blob/d7cd5e146e2a3b1de751d2c6425738964c7a125d/terminal/tools/mtp_distill.py#L26-L37) の教師部分381,296→1,028 B、レコード全体383,612→3,344 Bは見積もり（追加ヘッダ・固定基底別）。 | **既定化しない。** 先に無損失の1-D11（同じ語彙/基底の重複排除）を比較。教師圧縮は実験用に限り、別の非圧縮holdoutで全KLと連続採択を確認。 |
| **1-M01 / 1-M06 PLEの前提** | [現在のguardと呼出順](https://github.com/pengin0503/strata-RX7800XT/blob/d7cd5e146e2a3b1de751d2c6425738964c7a125d/engine/src/prefill/prefill_run_chunk_setup.inl#L143-L192) の8条件を再現。早期upload不可だと、成功3条件でコピー0回のまま成功、失敗3条件でもgatherのエラー未取得。pending解除を後にする参照対照は全8条件でgatherを1回、成功時だけコピー1回。 | **転送の高速化より先に確認。** GPU・future・eventを動かした試験ではない。slow gather・pageable fallback・短読・2 chunkの世代・layer 1の入力を実エンジンで確認する。 |
| **2-Q10 HC BF16可逆圧縮** | 2要素を3 bytesに詰める参照で **65,536種類のBF16ビット列**を往復。指数幅≤15の256値で512→384 B（header外）。幅広型・特殊指数・離れたゼロ1個を含めた例はraw。 | **実Swift資産の指数分布待ち。** 適格率pならheader等前の削減上限128p B/タイル。実資産の足切りを先に行う。 |

### 3-K01の作業領域：行あたりの理論値

[現行score領域](https://github.com/pengin0503/strata-RX7800XT/blob/d7cd5e146e2a3b1de751d2c6425738964c7a125d/engine/src/prefill/prefill_init.inl#L330-L355) は `(max_cells/4 + 2) × 4 B`。案は512件の一時score、(key, index) 513件のリスト2面、tail 8 B。下表は仮のGPU scratch設計で、実際に割り当てた量ではない。

| max context | 現行score B/行 | 案 B/行 | 差 B/行 |
|---:|---:|---:|---:|
| 32768 | 32776 | 10264 | 22512 |
| 65536 | 65544 | 10264 | 55280 |
| 131072 | 131080 | 10264 | 120816 |
| 262144 | 262152 | 10264 | 251888 |

GDN/MoE/HC側が共用arenaの最大を決めていれば、peak削減はゼロもあり得る。IDはscore順でなく時系列順に戻す。tailを別に持っても無条件採択はしない。GPUで追加launchが支配するなら候補を見送る。

## 先行46案の次の振り分け

| 段階 | ID | 進行条件 |
|---|---|---|
| PLEの正常性を先に | `1-M01` `1-M02` | 遅延時のlayer 1入力とgatherエラーを先に検証。正常確認まで転送速度は比較しない。 |
| 長文QSA・KV | `1-G02` `1-G03` `1-G04` `1-G07` `1-G12` `1-K07` `3-G03` `3-K01` `3-K02` | 選択IDとstate。1-G02は短文のみ、3-K01は長文、3-K02は実データの除外率が先。 |
| MTP・capture | `1-D01` `1-D02` `1-D03` `1-D04` `1-D11` `1-D12` `3-D01` `3-D09` | 全幅診断→capture固定部→教師圧縮。Q6、Q4、sampleを分け、KV追付き込みms/確定token。 |
| MoEとHC | `1-M07` `1-M12` `1-M13` `2-H01` `2-H06` `2-H07` `2-H09` `3-G01` `3-M05` `3-M06` `3-M08` | 実H11P/CPU mode7/全hitを確認。GPUに隠れた待ちは数えず、失敗注入と露出時間を優先。 |
| 資産と起動 | `2-Q01` `2-Q03` `2-Q10` `2-R01` `2-R03` `2-R06` `2-R08` `3-Q03` | 指数の実分布、LoRAの同一条件、Q8残差をCPUで判定。cold READY・RSS/pinned・VRAMに差が出る案を実機へ。 |
| 再開／端末 | `1-K09` `1-K11` `1-K12` `2-S01` `2-S03` `2-S05` `2-S11` `2-S12` | 単一serve枠・実辞書と履歴。payload／ID／DOMの一致後、TTFT/UI遅延を別計測。 |

上の振り分けは46案の試験完了を意味しない。既存の条件待ち・見送りは再評価に足るデータがない限り実装しない。実機は [Swift A/B](../SWIFT_Q4LITE_AB.md) の同一資産、品質ゲート、無意図spill／swap 0を守る。

## 再現コード

このブロックを `swift_reference.mjs` として保存し `node swift_reference.mjs` で実行。依存モジュール、GPU、モデルファイル不要。今回の実行はDotのJS環境。

```javascript
"use strict";
const assert=(cond,label)=>{if(!cond)throw Error(label);};
const f32=Math.fround;
const buf=new DataView(new ArrayBuffer(4));
function key(x){
  x=f32(f32(x)+0);
  if(Number.isNaN(x))return 0;
  buf.setFloat32(0,x,true);
  const b=buf.getUint32(0,true);
  return b>=0x80000000?(~b)>>>0:(b|0x80000000)>>>0;
}
const order=(a,b)=>b.k-a.k||a.i-b.i;
const width=2051,topBlocks=Math.ceil(width/4);
const eq=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i]);
function emit(blocks,n,k=width){
  if(n<=k)return Array.from({length:n},(_,i)=>i);
  const ids=[];
  for(const b of blocks.slice().sort(order)){
    for(let j=0;j<b.w&&ids.length<k;j++)ids.push(4*b.i+j);
    if(ids.length===k)break;
  }
  return ids.sort((a,b)=>a-b);
}
function stream(blocks,n,tile,cap=topBlocks,killTail=false){
  let best=[];
  for(let i=0;i<blocks.length;i+=tile){
    const full=blocks.slice(i,i+tile).filter(x=>x.w===4);
    best=best.concat(full).sort(order).slice(0,cap);
  }
  if(!killTail)best=best.concat(blocks.filter(b=>b.w!==4));
  return emit(best,n);
}
let seed=0x38a5df29;
function rng(){seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return seed>>>0;}
const specials=[-Infinity,-3,-0,0,3,Infinity,NaN,1e9];
const dims=[0,1,3,4,5,127,128,1023,2047,2048,2049,2050,2051,2052,2053,2054,2055,2056,4095,4096,4097,8191,8192,32767,32768,65536,65537,262147];
function batch(n,mode){
  return Array.from({length:Math.ceil(n/4)},(_,i)=>{
    const w=Math.min(4,n-4*i);
    let x=mode===0?1:mode===1?i:mode===2?(i%16)-8:mode===3?specials[rng()%specials.length]:mode===4?(rng()%20)*1e8:i%4?-0:0;
    if(w<4)x=f32(f32(x)+f32(1e9));
    return {i,k:key(x),w};
  });
}
let exact=0;
for(const n of dims)for(let m=0;m<6;m++){
  const blocks=batch(n,m), ref=emit(blocks,n);
  for(const size of [64,257,512,769,2048]){
    assert(eq(ref,stream(blocks,n,size)),"scaled QSA "+[n,m,size]);exact++;
  }
}
let tiny=0;
for(let n=0;n<26;n++)for(let k=1;k<=12;k++)for(let w=0;w<7;w++){
  const b=Array.from({length:Math.ceil(n/4)},(_,i)=>({i,k:key(specials[(i*i+3*w*i+w)%specials.length]),w:Math.min(4,n-4*i)}));
  // Independent slow reference ranks individual active cells, then restores ascending ID.
  const ref=b.flatMap(a=>Array.from({length:a.w},(_,j)=>({id:a.i*4+j,k:a.k}))).sort((a,c)=>c.k-a.k||a.id-c.id).slice(0,Math.min(n,k)).map(a=>a.id).sort((a,c)=>a-c);
  assert(eq(ref,emit(b,n,k)),"weighted cell selection");
  let best=[];
  for(let j=0;j<b.length;j+=3)best=best.concat(b.slice(j,j+3).filter(x=>x.w===4)).sort(order).slice(0,Math.ceil(k/4));
  best=best.concat(b.filter(x=>x.w<4));
  assert(eq(ref,emit(best,n,k)),"small split");tiny++;
}
assert(!eq(stream(batch(2052,0),2052,512,512),emit(batch(2052,0),2052)),"negative: cap 512");
assert(!eq(stream(batch(2053,0),2053,512,513,true),emit(batch(2053,0),2053)),"negative: dropped tail");
assert(key(-0)===key(0)&&key(NaN)<key(-Infinity),"source float ordering");

// KL(P||Q) = KL(TopK+tail) + P_tail * KL(P|tail || Q|tail).
const KL=(p,q)=>p.reduce((s,x,i)=>x===0?s:s+x*Math.log(x/q[i]),0);
const norm=a=>{const z=a.reduce((x,y)=>x+y,0);return a.map(x=>x/z);};
const distCases=[];
for(const t of [.05,.10,.20,.40]){
  const p=[1-t,t*.999,t*.001], q=[1-t,t*.001,t*.999];
  const agg=KL([1-t,t],[1-t,t]), full=KL(p,q);
  distCases.push({tail:t,agg,full});
}
let klCases=0;
for(let j=0;j<128;j++){
  const p=norm(Array.from({length:16},()=>1+rng()%500)),q=norm(Array.from({length:16},()=>1+rng()%500));
  const ids=[...p.keys()].sort((a,b)=>p[b]-p[a]||a-b);const head=ids.slice(0,4), tail=ids.slice(4);
  const pt=tail.reduce((s,i)=>s+p[i],0),qt=tail.reduce((s,i)=>s+q[i],0);
  const agg=KL([...head.map(i=>p[i]),pt],[...head.map(i=>q[i]),qt]);
  const residual=pt*KL(tail.map(i=>p[i]/pt),tail.map(i=>q[i]/qt));
  assert(Math.abs(KL(p,q)-agg-residual)<1e-12,"KL decomposition");klCases++;
}

// Relevant PLE control flow only. No GPU, I/O or future semantics are executed.
function ple(side,ready,ok,fix){
  let pending=true,uploaded=false, copies=0,gets=0;
  function upload(wait){
    if(!pending||uploaded)return true;
    if(!wait&&(!side||!ready))return true;
    gets++;
    if(!ok)return false;
    copies++;uploaded=true;return true;
  }
  let passed=upload(false);
  if(passed){
    if(!fix)pending=false;
    passed=upload(true);
    if(fix)pending=false;
  }
  return {passed,copies,gets};
}
const pleCases=[];
for(const side of [false,true])for(const ready of [false,true])for(const ok of [false,true]){
  const current=ple(side,ready,ok,false),orderOnly=ple(side,ready,ok,true);
  assert(orderOnly.copies===+ok&&orderOnly.gets===1&&orderOnly.passed===ok,"modeled order change");
  pleCases.push({side,ready,ok,current,orderOnly});
}

// Capacity upper bound for 3-K01, not the allocated arena. Two rolling lists and a packed-key score tile.
const scoreRow=[];
for(const context of [32768,65536,131072,262144]){
  const old=(Math.floor(context/4)+2)*4, proposed=2*topBlocks*8+512*4+8;
  scoreRow.push({context,old,proposed,saving:old-proposed});
}
const out={qsa:{exact,tiny,negativeControls:2,topBlocks,scoreRow},kl:{klCases,distCases,teacherBytes:[381296,1028],recordBytes:[383612,3344]},ple:{count:pleCases.length,currentSilentNoCopy:pleCases.filter(s=>s.ok&&s.current.passed&&s.current.copies===0).length,currentSwallowedError:pleCases.filter(s=>!s.ok&&s.current.passed).length,cases:pleCases}};

function encodeBf16(tile){
  assert(tile.length===256,"BF16 tile size");
  let low=255, high=0, special=false;
  for(const v of tile){const e=(v>>>7)&255;low=Math.min(low,e);high=Math.max(high,e);if(e===255)special=true;}
  if(high-low>15||special)return {raw:true,data:[...tile]};
  const words=tile.map(v=>((((v>>>8)&128)|(v&127))<<4)|(((v>>>7)&255)-low));
  const packed=[];
  for(let i=0;i<words.length;i+=2){
    const n=words[i]|(words[i+1]<<12);
    packed.push(n&255,(n>>>8)&255,(n>>>16)&255);
  }
  return {raw:false,low,packed};
}
function decodeBf16(e){
  if(e.raw)return e.data;
  const o=[];
  for(let i=0;i<e.packed.length;i+=3){
    const n=e.packed[i]|(e.packed[i+1]<<8)|(e.packed[i+2]<<16);
    for(const x of [n&4095,n>>>12]) {
      const sm=x>>>4, exp=e.low+(x&15);
      o.push(((sm&128)<<8)|(exp<<7)|(sm&127));
    }
  }
  return o;
}
let bf16Patterns=0, compressedUniformTiles=0;
for(let exp=0;exp<256;exp++){
  const t=Array.from({length:256},(_,i)=>((i&128)<<8)|(exp<<7)|(i&127));
  const e=encodeBf16(t);
  assert(eq(t,decodeBf16(e)),"BF16 round-trip "+exp);
  if(!e.raw){assert(e.packed.length===384,"BF16 compact bytes");compressedUniformTiles++;}
  bf16Patterns+=t.length;
}
const clustered=Array.from({length:256},(_,i)=>((i&128)<<8)|((112+i%16)<<7)|(i&127));
const spread=Array.from({length:256},(_,i)=>((i&128)<<8)|((i%254)<<7)|(i&127));
const clusterZero=clustered.slice();clusterZero[93]=0;
const e1=encodeBf16(clustered),e2=encodeBf16(spread),e3=encodeBf16(clusterZero);
assert(!e1.raw&&e2.raw&&e3.raw,"BF16 distribution controls");
assert([clustered,spread,clusterZero].every(t=>eq(t,decodeBf16(encodeBf16(t)))),"BF16 extra cases");
out.bf16={bf16Patterns,compressedUniformTiles,clusteredBytes:e1.packed.length,withSingleZeroRaw:e3.raw,spreadRaw:e2.raw};

// Synthetic pruning ceiling: ideal double-precision bound, not a GPU f32 certificate.
// Fixed pooled-key groups, identical exact scores for the threshold and reference.
function probeBounds(mode){
  const groups=64, count=32, heads=4, dims=128;
  const queries=Array.from({length:heads},()=>Array.from({length:dims},()=>rng()&1?1:-1));
  const blocks=[];
  for(let gi=0;gi<groups;gi++){
    const min=Array(dims).fill(Infinity),max=Array(dims).fill(-Infinity),scores=[];
    for(let row=0;row<count;row++){
      const v=Array.from({length:dims},(_,d)=>mode!==0&&gi<24?queries[0][d]*4+(rng()%3)-1:mode===2?(rng()%3)-1:(rng()%7)-3);
      const sk=queries.reduce((z,h)=>z+Math.max(0,v.reduce((acc,x,d)=>acc+x*h[d],0)),0);
      scores.push(sk);
      for(let d=0;d<dims;d++){min[d]=Math.min(min[d],v[d]);max[d]=Math.max(max[d],v[d]);}
    }
    const bound=queries.reduce((z,h)=>z+Math.max(0,h.reduce((acc,x,d)=>acc+Math.max(x*min[d],x*max[d]),0)),0);
    assert(scores.every(s=>s<=bound),"ideal min/max bound");
    blocks.push({scores,bound});
  }
  const all=blocks.flatMap(b=>b.scores).sort((a,b)=>b-a),threshold=all[topBlocks-1]; // 513 full blocks at the modeled width
  return {groups,threshold,idealPrunable:blocks.filter(b=>b.bound<threshold).length,scoredBlocks:all.length};
}
out.bounds={spread:probeBounds(0),mixed:probeBounds(1),positiveControl:probeBounds(2)};
assert(out.bounds.positiveControl.idealPrunable===40,"pruning positive control");

console.log(JSON.stringify(out,null,2));
```
