# CellLoom: 長文の INT8 QSA で V の転置と FP16 復号を一手順にする

設計・参照試作の作成: Dot内の6.3 Astra XHigh

対象: [rx7800xt-opt 5277adf5](https://github.com/pengin0503/strata-RX7800XT/tree/5277adf5bdfc2744217365f72d0f05d9e83f2c62) の Linux/gfx1101 native strata、q4_lite、Swift IQ3_XXS、INT8 KV。設計とCPU参照。エンジン変更なし、RX 7800 XT実測なし。目標は16K以降の長文prefillのwall短縮。**長い回答の生成そのものは別カーネル**で、そこが速くなったとは言わない。

## 変えないもの

QSA選択、ID順、各行のpage解決、マスク、K/Vの保存形式、scale、exp・softmax、FP16 hi/lo分割、WMMAのk順とFP32累積、出力gate、KV更新、GDN・PLE・MoE・MTP、思考量・最大長はそのまま。K8V4、FP16 KV、BF16注意、GPUフォールバック・短文で別dispatchなら対象外。

## 着眼点

Wave32で1グループ64次元を扱う。現行はVをLDSへ書き、32セル×4出力列の各byteを取り出す。列の数学的な独立性を使い、出力4断片の次元を `16*j+col` から `4*col+j` に変更。選択順に隣接する**2セル**の各4連続byteから、転置済みのINT8中間を作らず、WMMAの同列2個のhalfに直結する。元トークン位置は隣接不要。

### 合成の仕方

wave内 `col=lane&15`、グループ起点 `64*warp` とする。Kでは `u = packed ^ 0x80808080` を作り、`perm(0x64646464,u,0x07010700)` と `0x07030702` の2個をそれぞれhalf2と解釈して1152を引く（FP16）。AMDの表記で `perm(hi,lo,mask)` はselector 0..3がlo、4..7がhi、12がゼロ。Vでは選択リスト上のセル `2r,2r+1` から `x,y = load_u32(Vlds[cell][4*col:4*col+4])` を1度ずつ読み、

```
for j = 0..3:
  pair = perm(y,x, 0x0c040c00 + j*0x00010001) ^ 0x64806480
  B[j][2*r:2*r+2] = bitcast_half2(pair) + half2(-1152)
```

これで4列を同時に準備でき、4×4 byte転置の中間値を作らない。両半waveで同じA,Bを用意。出力は必ず新しい `d=64*warp+4*col+j` でgate読出し・保存の両方を行う。隣接した4次元のvector storeはアラインメントが許すときだけ。64次元ごとのV最大scale・有効マスク・qdown/alphaは不変。既存TR2の72 B行・全CTA同期・K/V本体を変えず、追加globalバイトもLDS予約も不要。行が不在なら元通りコードとscaleをゼロにした選択位置を残し、詰め替えない。

符号付き整数 `q∈[-128,127]` の符号bitを反転したbyteは `q+128`。FP16の生bit `0x6400 | (q+128)` は [1024,1279] の整数 `q+1152` で減算は厳密。K順、16セルごとの p(high), p(low) とVの積和順、m/lの更新は変えず、Vの独立な出力次元だけを並べ替える。**ハードウェアで列番号が変わったときにも同じ内積が同じ丸めで返ること**、コード生成でgate/softmaxの丸めが変わらないことはGPU差分試験が必要。

### 長い回答: 別仮説 K-affine

verify側の INT8 K は `load8_q8` で同じbinary16 scaleの連続8コードをFP32に戻す。ここではhalfに戻してscaleを掛けるのでなく、上記のKの `u=q+1152` を差引き前に渡す。1個のFP32 `c=-1152.0f*s` を8回使い、各要素で `fmaf(float(u),s,c)` を計算。その後の元の各頭の `dot8_q4` は同じFP32値・順序で行う。scaleをqueryやsoftmaxに移さず、量子化や注意スコアも変更しない。

`s>0` の有限binary16なら、仮数は最大11 bit、`q+1152` も11 bit。積と補正はいずれもFP32で厳密（最大22 bit、指数範囲内）。差は `q*s` で厳密、0の丸めもRNでは+0。正のsubnormal scaleも両入力で全bitを保持することが前提。実装は [kv_q8.cu:115–124](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/kv_q8.cu#L115-L124) のproducer等、同じ不変条件を保証する経路だけを許す。ここは保存scale=+0ならコードも0、正なら±127内。他のproducer・外部pool・復元cacheも検査条件を満たせなければ未適用。負scaleでコード0、+0 scaleで負コードでは元の−0を+0に変える。NaN/Inf、片方だけのhalf flush、非RN、危険なfast-math再結合も不可。実機モードで保証できなければ元を使う。各laneに分岐を追加してまで採用しない。

## 対象と既存案との差

* [prefill_run_qsa.inl:265–305](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/prefill/prefill_run_qsa.inl#L265-L305) → [INT8 HIP dispatch](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/qsa_prompt_attn.cu#L649-L675) → [WMMA本体](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh#L101-L387)。Q/KV=16/2でG=8、128 threads、4 waves、head dim 256。ここで比較するのはTR=2・RPF有効・SPLITのFP16 WMMA。gated/ungatedは別々に確認する。fully residentは直接、streamedも**全stageが揃い同経路を通るprefill**のみ対象。コピーの前倒しやページ数削減はしない。[`hip_wmma_usable`](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh#L443-L488)、環境変数、サイズ条件、起動失敗を含め実行カーネルが違えばこの評価を当てない。
* [verify_record_qsa.inl:589–604](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/core/verify_record_qsa.inl#L589-L604) の通常単発verifyでは [batchのdispatch](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/qsa_decode_attn.cu#L552-L623) → [load8_q8](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh#L167-L176)。K-affineはこの復号に限定。標準の[1セル内積](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh#L421-L456)と [NC=4等](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh#L695-L753) を混同しない。DPPの有無、NC、slot、page解決、Vのfold・mergeは固定。最初は常駐のみ。streamedは別試験でresolve後の同じproducer由来データに限る。
* [既存の2個のint8→half2](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/qsa_prompt_attn.cu#L130-L142)、[H11P](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/prefill/moe_fused_iq_hip_h11p.cuh)の符号bias、[CUDA IMMA v3](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/qsa_prompt_attn_imma_v70.cuh#L264-L291)の並べ替え・4×4転置は先行例。Kの並列化自体は移植。Wave 3 G04はKの半wave交換、Wave 4 K06はKの展開共有、Wave 5 K01はKV自体の4セル配置変更。本案の差は**選択済み任意2行から直接、ゼロのbyte selector＋一回のXORで転置とhalf2の指数・符号を同時構成するV経路**、およびDecodeで同じ中間値をFP32混合積和に入れた別仮説。新しい魔法定数・汎用転置法・世界初とは主張しない。
* 外部原典: [AMDのRDNA3 WMMA fragment配置](https://gpuopen.com/learn/wmma_on_rdna3/)、[RDNA3 ISAガイド](https://gpuopen.com/news/rdna3-isa-guide-now-available/)、[LLVMのPERM byte selectorと0xc](https://reviews.llvm.org/D48099?id=151065)、[CUTLASS numeric conversion](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/numeric_conversion.h)。他の機種での速度を移植していない。

## 参照実験

```sh
python3 -B cell_loom.py | cmp - result.json
# 任意: 先頭2048 Bの公開GGUFメタデータを併せて確認
python3 -B cell_loom.py --header "$SWIFT_HEADER" | cmp - result.json
# 任意: 当方は Linux x86-64, libLLVM-19.so 19.1.7、実機不要
python3 -B cell_loom.py --llvm | cmp - probe.json
```

Python 3.10+標準ライブラリ。最初の実験はLLVMも実機も不要。公開[Swift GGUF](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/tree/6e756eda6afacf513878395e435ba72364288f1d)の `Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`、当該revisionの先頭2048 B、SHA256 `434010215b25dd7a98171ce44de15e9c4310657b960e44d0d73d42511735f6c7` で形状確認済み。41層からnextnの1層を除き40層、10 QSA。実データはヘッダのみ、KVや受理列は未入手。

* CPU: 4列それぞれ全65,536対、穴・端数・非連続row・両半wave込み425,984要素と6,656列の順序付き整数mock一致。出力だけ旧添字に戻す負対照では217,920要素不一致。K-affineは正の有限half 31,743通り×全256コード＝8,126,208例でFP32ビット一致。signed zero反例と片側FTZ反例はJSONに保存。WMMAの浮動小数点エミュレーションや実モデルの差分試験ではない。
* `--llvm`: 手書きのLLVM IR→default<O3>→gfx1101のアセンブリと実ELFオブジェクト、`.text`のhash。K/Vは各32セル×64次元の1 wave相当、hi/lo両方の実WMMA命令16個を含む。DはKの1セル×8頭・各laneの8項の積和まで。目的は**同一断片の中で**対照を替えること。Kの入力は簡略化した整列済みVMEM、Vは書込み済み72 B stride LDS、Q/Pはkernel引数、DのQはLDS。実際の非連続ページ・softmax・同期・マスク・gate・Dのwave還元やNCの重ね合わせは含まない。出力を残すためのstore、引数準備、ドライバでないLLVMのwait等は含む。IR構築・レジスタ選択は実HIPのものとは異なる。行数はVOPDを1発とした命令行であって、実行サイクル・バイト数・wallではない。

|断片|命令行|VGPR|注記|
|---|---:|---:|---|
|K scalar / byte抽出 / 明示符号抽出|530 / 530 / 563|148 / 147 / 113|実コンパイラがshift+bfeを整理すれば差は縮小|
|K packed|273|93|64 perm、64 pk_add、32 XOR。**これだけ先に測る**|
|V scalar|430|94|128 ds_load_i8|
|V tr4＋packed / tr2＋packed|340 / 306|85 / 83|既存法から構成した比較実装であり現HIPの実行結果ではない|
|V CellLoom|303|83|16 ds_load_2addr_b32、64 perm、64 XOR、64 pk_add|
|D scalar / bfe / unsigned補正 / K-affine|180 / 167 / 163 / 162|81 / 81 / 82 / 82|後二者は8 v_fma_mix_f32。unsignedはq+128から補正|

**反証側:** tr2とLoomのVOPDを分解すればどちらも316演算。Loomはperm 32個をXOR 32個へ変えたに近く、どちらが速いか断定しない。Loom VのSGPR 52はscalar 32、tr2 45より多い。VだけならVALU行数は240→246に増える。LDS命令は減るが、旧128×1 Bに対し新16×2×4 Bでlaneあたり論理読出しは同じ128 B。旧は列4 laneの同一dwordを含み、新は連続16 dwordを2半waveで複製。ハードのbroadcast・bank/phase、二重アドレス、即値の費用により短縮は保証されない。V単独の優位もDの強い対照163→162行も採用根拠にならない。実機でpacked Kのみ、V tr2、V Loom、組合せを分離して測り、良い方だけ残す。

## 長さ別の見立てと棄却基準

[形状定義](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/include/strata/kernels/qsa.hpp#L131-L164)で `w(t)=min(t,2051)`、tはそのqueryが見られるセル数。新規prompt Nなら、全対象時の本体wave反復は `10×2×4×Σ ceil(w(t)/32)`。16,384で79,872,000回、32,768で165,068,800回、65,536で335,462,400回。16Kで上記断片通りのV読出し命令を機械的に適用すると102.24億→12.78億。これに対しK/Vとscaleは1セル・1層1,056 B、16Kの入力論理量332.65 GBは**そのまま**。重複load、cache再利用・帯域・実際のDRAMトラフィックは数えていない。非対象タイル・chunkがあれば除外する。

[旧Swift Linuxの記録](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/docs/NEXT_ACTION.md#L12-L17)で16Kはchunk 4,278.3、overhead込み4,046.9 tok/s。32K Needleはchunk 4,211.6、短い続き150.97 tok/sで長考の記録ではない。過去の[別モデル・別条件の96K](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/docs/research/qwen4-wave8-results.md#L29-L60)ではQSA attnが5.5%、select 4.0%、MoE 67.0%。Swiftへ外挿はしない。wallで測った対象部分比率 f、対象**時間**短縮率 r、追加露出時間 d、元時間 T なら、1%超の速度向上には `f*r-d/T>1/101` が必要。旧16K条件だと4,048.53 msから正味40.08 ms超。d=5 ms、r=15%なら f>7.42%、r=20%でも f>5.57%。VMEM待ちや他streamに完全に隠れた時間は対象に入れない。5.5%しか露出しないと仮に20%削っても5 ms負担なら届かない。**測る価値はあるが、達成の証拠なし**。

### 長考の後半に何が増えるか

32K入力+8K生成では、1K区間ごとの**採択経路だけ**を1トークン1queryと置くと、QSA 1層の選択セルは全区間2,100,224、各KV headの64セルchunkは33,792。対して採点対象 `Σ(floor(t/4)+1)` は先頭8,520,448→末尾10,355,456（+21.5%）。短文29開始なら139,264→1,974,272。グラフ上の固定枠、棄却行、draft、active判定はこの数え上げとは別。K-affineで**幅固定部分**を軽くできても、増加する全履歴のindexer・top-k、KV miss、expert waitやMTP受理率低下は解消しない。Dだけで1%を超えるには仮に実効5%速く時間短縮できても露出割合19.8%超が必要。新規HIP実装前に同じ長考でindexerに [既存のSTRATA_QSA_ROWS=1](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/qsa_select_scores_warp.cuh#L101-L184) を単独比較する。`scores_multi_on`かつactive countなし、nq≤4等[条件付き](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/engine/src/kernels/cuda/qsa_select.cu#L117-L145)。既定が既に同経路なら比較不要。遅い区間でここが支配的ならDを後回しにする。PLE/CPU expert転送やhost KV解決が支配的なら両方とも見送る。

純prefillだけが1%時間短縮したと仮定しても、旧16Kと仮想80/160 tok/sの8K生成を合わせた改善は約0.038%/0.073%。長考の実測ではない。**長い回答を速くする課題は未解決**。

### 実機A/B

1. [Swift手順](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/docs/SWIFT_Q4LITE_AB.md)を基礎に同一ビルド、同一pack、PLE Q8_0 direct、MTP Q4・95,324語、spec 3、greedy、同一時計/電力/チューニング、15,360 MiB、32 GB。JA/Code短文、16K、32,511 Needle +256と、29・16,384・32,768・65,536入力からそれぞれ2,048/8,192生成を別測定。32K+8Kには少なくとも40,960、64K+8Kには73,728、さらにgraph/lookaheadに必要な余白を両側同じだけ取る。EOSが早い場合は継ぎ足さず未達。長い応答を生む固定問題に替えてやり直す。上限、思考量、履歴や品質を削らない。
2. fully resident KVと明示的streamed KVは別集計。同じmax_context、prefill chunk列、実expert slots、cache温冷、ページ配置条件で比較。結果に最初の出力まで、prefill全体・chunk、decode単独と総wall、1,024採択token区間ごとのwall、verify回数・実評価行数・採択長、select・attn・resolve・PLE・expert・GDN・MTPの露出待ち、GPU scratch/spill・帯域・VGPR/LDS・出力hashを付ける。プロファイルは別走、タイム測定でtokenごとに同期しない。実機K/V復号・P・merge・gate・全logit・採択列のビット不一致、Needle 3/3未達、KLD異常、swap・expert SSD・KFD退避、dispatch不明なら失格。意図したPLE direct readは別計上。
3. 予熱後AB/BA交互で各条件最低10対、事前指定した対象でwall速度比の片側95%下限>1.01が採用条件。現行最速で同品質の構成をAとする。全対照条件と1K各区間で中央値の悪化なし、P95の時間悪化なし、遅い側の不確実性が1%を超えれば保留。多区間の同時区間はpair単位で再標本化し同時下限で確認。A/Bで後半比が乖離した場合、総平均が上がっても棄却する。**Aに対する非劣化**と**同じrunで1K目から最終1Kまで速度維持**を別判定する。後者は末尾/先頭の速度比が1以上か、途中の各binも含めて調べる。

`python3 -B cell_loom.py --bins paired.json` は手元の確認用。下記は入力形式の略記（hashは64桁小文字hexに置換）。各境界を越えた最初の完了roundで累積msと実採択行数を記す。同じround列・同じtoken列の比較だけを許し、区間速度比の中央値と各armの末尾/先頭を分ける。hashは収集者が実際に計算すること。これは計測器・CI判定器ではない。既存A/Bの短いKLD試験だけでも不十分。

```json
{"prompt":32768,"n":2048,"max_context":40960,"mode":"resident","pairs":[
 {"order":"AB",
  "A":{"ids_sha256":"...","rounds_sha256":"...","end_rows":[0,1024,2048],"ms":[0,100,200]},
  "B":{"ids_sha256":"...","rounds_sha256":"...","end_rows":[0,1024,2048],"ms":[0,80,190]}}]}
```

この合成負対照は総速度比1.053でも後半は0.909、Bの末尾/先頭は0.727。合計だけ見れば誤採用する。
