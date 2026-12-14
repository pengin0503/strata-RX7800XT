# Hinge4 v3：RankFork-513 — 末尾だけを閾値決定から外す

設計・参照試作の作成: Dot内の6.3 Astra XHigh

対象は Linux native strata / q4_lite / Swift IQ3_XXS / RX 7800 XT gfx1101 / 9700X・32 GB。INT8 KV、PLE Q8_0 direct、MTP Q4・95,324語・spec 3・greedy。研究用の参照試作であり、エンジン変更・実機計測なし。[Round 15+16 @099eee80](https://github.com/pengin0503/strata-RX7800XT/tree/099eee80e9d3d002dfaac272265cd6d15d55a1ab)で再照合。旧版から[register本体](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/kernels/cuda/qsa_select_topk_kernels.cuh#L77-L199)と[単発verifyの選択](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/core/verify_record_qsa.inl#L271-L280)は同じ。Wave32共通化はこの選択の桁数を変えていない。

## なぜ513位だけで決まるか

可視n≤2,051なら旧来の連番。以降は F=⌊n/4⌋≥513 個の完全ブロックと t=n mod 4 個の末尾セル。F個を**元と同じ順序キー降順、同点は若いブロックID順**に並べ、513位のキーをP、末尾キーをTとする。上位512完全ブロックは必ず全部採る。末尾が割り込んでも512×4+t≤2,051だからだ。T>Pのときだけ末尾の全tセル、その他は末尾0セルとし、この数をxとする。同点なら末尾は最後なので負ける。残り3−xセルを513位の先頭から取れば厳密に従来通り。末尾加点を絶対優先と誤解しない。選択後の出力は**順位順でなく時系列順**。

従って閾値は重みのない513位だけを探索すればよい。513個の上位候補自体を配列として書き出さない。先行する[3-K01の513候補＋独立tail](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/docs/research/SWIFT_ASTRA_137_REFERENCE_GATES_2026_12_14.md#L9-L17)を前提とする。**513という数や分割top-kの再提案ではない。** ここで利用するのは、順位の探索を無重み1本にして1回のLDS加算に2種類の集計を載せ、出力prefixも1回にまとめられる性質である。

## 1キー1回のatomicで二つの順位表を作る

対象：[HIPのdispatch](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/kernels/cuda/qsa_select.cu#L450-L536)で実際に1024 threads, PER=33のregister版に入る行だけ。active数なしのdecodeは容量側max_blocks≤33,792、active数つきprefillは既定でreach 7,168～22,528の範囲を確認する。active数ありの16K prefillにこの差を乗せない。別のref・wide・66個版、CPU fallback、短い応答のgraphは元のまま。実機でスイッチが違えば対象から外す。QSAの選択幅、全履歴の採点、FP32加算、数値KV、attention・出力、MTPの受理判定は不変とする。

[order_key](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/kernels/cuda/qsa_select_common.cuh#L169-L175)を変更せずに得たuint32を k とし、b=k>>24、u=(k>>16)&255。hotの b=192 はスコア[2,8)の例で、実Swiftの帯を既知とはしない。標準の32×256個のLDS dwordをそのまま使う。

```text
if b == 192: atomicAdd(hist[wave][u], 65536u)
else:        atomicAdd(hist[wave][b],     1u)
```

二つの独立表は同じ物理アドレスに重なってよい。上16 bitはhot内の第2 byte、下16 bitは他の全上位byte。**16 bit幅のカウンタであって65,536 binsはない**。F≤33,791なので同じbinのwave間fold、各32 binsのDPP scan、8 waveの集計のいずれでも総数が16 bitに収まり、片方から他方への桁上がりがない。32,768 Bのhistと既存s_warp[33]、勝者/残数/区間等の少数dword。最大occupancyはこれだけで決めない。既存の32×256が64KiBの半分に見えても補助領域やVGPR・1024 threads制約がある。

最上位から32列ずつ走査。上側2 waveの累積の下16 bitをG、全8 waveの累積の上16 bitをHとする。cold[192]=0なのでGはb>192の総数。残順位R=513が G 以下なら下半ワードでR位、G < R ≤ G+Hなら上半ワードでR−G位、それ以外は下半ワードでR−H位を求める。各threadは既存のwave合計からG,Hを算出し、同じ走査結果から使う側を選ぶ。追加の全CTA同期を必要としない設計だが、G,Hを得るための読出し・整数比較とbroadcast費用は別。以後hotは残り16 bit、他は24 bitを上位から8ずつ処理。**負閾値でも第1桁から分離済みなので最大4桁**。

* **fork9** は第2桁以降に9 bit以上残っていれば、8 bitのbinに1加算し、9 bit目が1の時は同じ加算値に65,536を足す。下位に合計、上位に奇数側だけが入り、勝者だけを2分する。hotは9+7、coldは9+9+6。残りが短い桁の有効histだけ縮める（32列未満は32列、最大予約は同じ）。処理数減に比べてmask・シフトが増えるので別採否。
* 順位を含む区間を [L,U)、より上の完全ブロック数をg、区間内の残順位を r=513−g とする。U=2^32は上位なしとして扱う。区間が単一キーなら終了。区間の要素が1個でも **同じ区間に末尾キーがあるなら未確定** なので続行。末尾が無い・下にある・上にあると確定していれば1個で終了。さらに r=1、t=3、T≥Uなら区間から採るのは0セルで即終了。xが確定したとき区間から必要なセル数は E=4r−1−x。上側を全採用、同区間を時系列先頭からE個、最後に末尾x個を出す。
* **skipF**：第1桁でcoldのb=191（[0.5,2)）だけatomicを打たず、他の累積が得られたときにその個数を F−実測cold総数−実測hot総数 として復元する。下位の走査で191以下の累積にのみ加え、191のbin自身の質量も復元する。hotのu=191は別集計で絶対に抜かない。該当帯が空、全件該当、そこが閾値の場合でも欠落なし。重み付きHingeで同じ操作をする **skipH** の復元はn−実測重み総和。これは高速化の保証ではなく、更新集中が支配的な時だけの候補。

### まず試す単独の変更：出力scanを2→1へ

1 threadが連続して持つ範囲の上側セル数をa、選択区間内のセル数をeとする。**重み付きのままでも**以下が使える。

```text
p = block_excl_scan(a + (e << 12))
A = p & 4095; B = p >> 12
start = A + min(E, B)
take_from_interval = min(e, max(0, E - B))
```

上側セルは全体で2,051以下、区間全体でも135,168未満なので桁上がり・符号付き32 bit溢れはない。累積採用数は「上側の全て＋必要数以下の区間先頭」に等しい。各threadは元の昇順のまま書ける。RankForkだけ末尾を出力の最後のx位置へ別書込みする。[既存のblock_excl_scan](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/kernels/cuda/qsa_select_topk_kernels.cuh#L77-L92)をそのまま呼ぶ場合、全採用でない行ごとに**CTA同期3個分**を外せる。これは先行案にも適用できるため、下記ではreg4以外すべてに同じ1 scanを与えた。末尾が含まれるかを推定で決めない。

### 強い対照と反例

* **reg4** は4桁＋2 scan、**early** は従来キー＋重み付き区間確定、**zoom1/hinge1** は[前案](https://github.com/pengin0503/strata-RX7800XT/tree/be7e8cd277082b02ed90c0737ca0502381cf9b51/docs/research/swift_deep_long_2026_12_14)のhot 128分割と末尾bit証明。いずれも同じ原キーを使う。参照はIEEE RN・非FTZ、NaN最下位、±0同値、±∞とsubnormalを含む。GPUでは元と同一のキー生成、NaN・FTZ・fast-math設定が必須。FTZ有無を越えた一致は主張しない。
* **wide512** はhotを256分割する同じ511個の論理binを一度に物理展開する強い並列基準。32×512だと補助領域込みで64KiBを超える。代わりに2 waveで1行を共有し、16×512として同じ32KiB。初期化後の同期1個、同じアドレスへの競合と512列scanが必要。**dualW** は末尾も含む重み付きのまま同じ2面を一度に引く。n≤65,535なら16 bit×2で済む。超えた場合、warp内は32×33×4以下なのでpackできるが、CTAへのfold時は**両方を別の32 bitに展開**してから2系列の並列scanを行う。参照はその理想的な集計を別配列で表す。例として重み65,536と1を誤って一つのwordに加えると0と2になる。Fを使う版は分岐不要。
* 生スコア読みは全て1回のregister常駐を想定。総桁数はレジスタにあるキーを再検査する回数で、全入力のDRAM往復やkernel起動回数ではない。既存の [RadiK](https://arxiv.org/abs/2501.14336)、[rocPRIMのhistogram](https://rocm.docs.amd.com/projects/rocPRIM/en/docs-6.3.2/block_ops/ops_classes/histogram.html)、[PyTorchの一意候補終了](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/SortingRadixSelect.cuh)と同様の一般原理を新規としない。

## CPU参照とgfx1101コード生成で何が残ったか

```sh
python3 -B rank_fork.py > replay.json
cmp result.json replay.json
python3 -B rank_fork.py --llvm > codegen.json   # 任意、libLLVM-19.so
cmp probe.json codegen.json
```

Python 3.10以上の標準ライブラリ。境界350行はn=1、2,048～2,055、同点部分切り、末尾0～3、非有限値・±0・subnormal、最大135,167セル、2面が同じdwordに集まる例、重み付きカウント溢れ等。末尾が低い/同点/高い×残長1/2/3の9例はセルを直接整列した対照でも全ID一致。その他は安定なブロック整列＋重み付き先頭切りと比較。ID・順位の参照試験でありモデル出力の実機保証ではない。

合成分布はv2の全512行を再生成した。開始29、16,384、32,768、65,536セル × 出力8区間（各1,024）× 各区間の509～512番目の4点。各分布128行、全採用8行を除く120行が対象。4頭の簡易ReLU和、256倍の帯域外、1/8刻み、同点0.25。実モデル由来のスコアはない。新規の実スコアは `--scores rows.json`、形式は `[{"n":5,"fp32_bits":[1065353216,1073741824]}]`。順序キー化の**前**の32 bit整数、件数はn//4+1（t=0でも末尾ダミー1個）。GPU採取自体は含めない。

|合成対象・総桁数|reg4|early|zoom1|hinge1|wide512 / dualW / fork|fork9|
|---|---:|---:|---:|---:|---:|---:|
|連続風 全128行|480|360|274|268|264|260|
|うち29開始|96|67|67|67|67|65|
|うち16K開始|128|97|69|67|65|65|
|うち32K開始|128|98|71|68|66|65|
|うち64K開始|128|98|67|66|66|65|
|帯域外 全128行|480|360|360|360|360|355|
|1/8刻み 全128行|480|480|480|384|384|384|
|全同点 全128行|480|480|480|480|480|480|

* **強い対照と同数のケースを隠さない。** 32Kの32行でforkはhinge1からわずか2桁、ヒストグラムの初期化対象557,056→540,672 dword、LDS atomic更新295,788→295,322、出力scan込みのCTA同期436→426。dualWは同じ66桁・426同期で、atomic差は末尾24件だけ。wide512は458同期。64KでdualWのfold分離が必要になる一方、forkの桁数はhinge1と同じ。負の閾値例はhinge1の5桁に対しforkは4桁だが、実際の4頭ReLU和が負になることを期待した最適化ではない。
* **atomic更新数だけで採用しない。** 32Kの第1桁でfork→skipFは294,888→131,154更新。だが1個以上のlaneが有効な(wave, 反復j)は9,312→9,312。各箇所で同一dwordに集中した最大lane数を足すと163,745→38,507。この指標は競合候補で、bank conflict数・実発行数・直列サイクル数ではない。帯域外の全128行では同じ指標583,296→583,296。全同点0.25でも変化なし。
* **第一桁以外も含めた損益。** 32Kでzoom等に比べて増える初回変換・fold・追加制御の総費用は、hinge1比で1行平均0.0625桁分しかない削減余地と、更新密度・競合差による実測短縮の和を下回る必要がある。桁コストが等しいと仮定した目安で、平均値だけでGPUの支配waveの時間は決まらない。実際の区間別の待ちを測る。

### LLVM 19.1.7、gfx1101での反証

手書きIR、default O3、1024-thread制約、各laneに連続するp個の整列済みuint32順序キーを読み、すべて実データとして第1桁のLDS atomicまで。実ELFの.textハッシュを保存。実HIPのキー生成、端数predicate、hist初期化、DPP fold、残り桁、emit、実際のregister生存長は含まない。wideは2 wave共用、adjacentは隣接する2論理binの合計と奇数側を同じwordに入れる対照。全実装でISA上のstatic ds_addはp個。各列はVOPDを1行とした命令行数。環境が違えばバイナリhashやスケジューリングは変わりうる。

|p|単純byte|旧zoom分岐式|zoom_opt|wide|adjacent|fork|skipH|skipF|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|5|45|80|63|63|82|71|114|99|
|9|73|137|102|102|137|112|198|171|
|11|87|165|122|122|165|134|240|207|
|17|130|254|183|183|250|199|367|316|
|33|242|518|345|344|473|375|705|606|

**速い旧方式を新たに対照に入れた。** zoom1の同じbinを `max(0,b−127) + clamp((k>>17)−(192<<7),0,127)`（差はsigned32）で出すのがzoom_opt。負・NaNのbin0も維持。p=9で旧137行/38 VGPR→102行/20 VGPR、forkは112行/19 VGPR、skipFは171行/13 VGPR。全断片でprivate segment 0だが本体spillなしの証明ではない。pは実行時のキー数に応じた**別々の静的断片**。本体はPER=33の展開と動的なper上限を持つので、p=9を32Kの実ISAと読み替えない。

## 判断

1. **第一候補は、単独の出力scan一本化。次にearly＋zoom_opt。** 従来4桁のままのscan融合と早期終了だけも個別に残す。forkは両方の強い対照へ勝てるかを確認する条件付き第3候補。ほぼ同じ桁数・余計な整数演算のため、単なる負値例の改善では採用しない。fork9の追加処理も同じ。skipF/Hは更新集中が実機で主要待ちと判明するまで見送る。LayerLoanは前回の同予算3相と358/358で同転送、再利用負けもあるため停止を維持。
2. 既存最速と各変更の実ビルドでキー、全選択ID、末尾、emit順、KV・logit・採択列の**全bit**を検査。各条件で1,000実窓以上のscore、実効PER、閾値帯、最遅wave、VGPR、LDS、scratch、露出時間、受理率を測る。選択だけが消えてもwallの1/101以下なら単独で+1%速度に届かず停止。たとえば露出部分を20%時間短縮なら追加費用0でも全体の4.95%超が必要。採点そのものは全履歴のままで、生成の末尾速度維持までは保証しない。
3. 短文JA/Code、16K prefill、32K Needle、29・16K・32K・64Kからそれぞれ2K/8Kの採択出力を同一問題・時計・pack・graph条件で比較。32K+8Kは40,960、64K+8Kは73,728以上にlookaheadの余裕を両側同じに取る。EOS未達は継ぎ足さず、思考も履歴も切らない。常駐とstreamedは別。予熱後のAB/BA最低10対、実行対単位の再標本化で対象総速度比の片側95%下限>1.01、各1Kと全対照の中央値・P95時間悪化なし、区間同時下限0.99未満なら保留。先頭対末尾の速度と旧版対比は別判定。Needle 3/3、既存KLDゲート、VRAM 15,360 MiB以下、32GB RAM内、swap・SSD spill 0。PLE directは別。条件不成立なら旧版を保つ。
