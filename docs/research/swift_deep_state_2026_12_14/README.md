# PrefixEscrow / QuarterDot：1窓の臨界時間で再設計

Linux / 9700X / 32 GB / RX 7800 XT / 16 GB、native q4_lite・Swift IQ3_XXS・PLE Q8_0 direct・greedy spec3、単一要求を前提とする設計検証。実行本体、設定、モデル、GitHubは未変更。参照先は [c34508cd](https://github.com/pengin0503/strata-RX7800XT/tree/c34508cde367318239bac4f26ffb8aaa53c35860/docs/research)、[Round14差分](https://github.com/pengin0503/strata-RX7800XT/compare/c34508cde367318239bac4f26ffb8aaa53c35860...628b6afbe97814b9b2b3fc89d27f1ec926f965c0) を別途確認。先行版は [PrefixEscrow](https://github.com/pengin0503/strata-RX7800XT/tree/c34508cde367318239bac4f26ffb8aaa53c35860/docs/research/prefix_escrow_2026_12_14) と [QuarterDot](https://github.com/pengin0503/strata-RX7800XT/tree/c34508cde367318239bac4f26ffb8aaa53c35860/docs/research/quarter_dot_2026_12_14)。

GDNは「状態の保存を毎窓必須とするか」と「検証内で既に求めた差分を再利用するか」を分離する。headは、独立Q4、同一Q6を部分参照、Q4とQ6の共有、の3通りを比較する。移動量だけでなく実行経路に露出する転送待ち時間と比較して採否を決める。どちらも現状のGPU実測による採用判定ではない。

## 1. PrefixEscrow：当てるより、2窓で元の方式に合流させる

**先に評価する順番**は、①現行rolling/fused commit、②[G01](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/docs/research/SWIFT_ASTRA_OPTIMIZATION_DESIGN_2026_12_14.md#L28)のみ、③旧根固定、④根固定＋G01、⑤その上で「書かない窓と次の根固定」を一組にする、の順。⑤を①だけと比べない。②は検証時のdeltaとdecayを使って確定時の内積を除くが、全行列の再読込・書戻しを行うため、追加60 MiBの作業行列を必要としない。**④に対する⑤の差分だけ**が今回の提案。[SpecLA](https://arxiv.org/abs/2607.16673)のfactor再利用、[ReplaySSM](https://arxiv.org/abs/2610.13778)のバッファ・checkpoint間引き自体は既存。

### 1.1 確定済みの行を再生する強い対照

[当該HIP検証](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L556-L606) と [rolling commit](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L257-L304) は列ごとに `delta=(v−g·kv_col)·beta`、`s[r]=fmaf(g,s[r],k[r]·delta)`。元の検証が実際に使った **post-expのg・K・deltaをFP32** で保留。Kは正規化後、deltaは列ごと。gやdeltaを再計算しない。各waveの重複storeを避け、例えばKは共有先V head群の代表かつ先頭column tileだけ、gは各V headの先頭laneだけ、deltaはrg=0だけが書く。Kに代表を使えるのは実dispatchのK head写像と一致した場合だけ。保留分の適用は1要素ごとに丸め順を変えず `fmaf(g,s,round32(k·delta))`。K内積、4群の縮約とそのLDS同期は保留列についてだけ消える。新しい3行の通常検証・出力計算は従来どおり。

1行の記録量は30×(128×(16+32)+32)×4＝**741,120 B**。再生1行で全30層の15,728,640個の状態要素について内積側のFMAを省くが、更新側の乗算とFMAは同じ数だけ残る。根固定では1列目のfactorを出さずに済み、未知の採択を待たず2、3列目だけを記録する。保留H=3と仮記録3行、作業行列W込みで追加 **67,361,280 B**＋メタデータ・整列。現行バッファと共有しない上限案。全層の行列は60 MiB。元の検証とcommitで読2書1、根固定は読1書1、今回のS窓だけ読1書0。末尾の保留反映が必要なら読1書1を改めて加算する。60 MiBはVRAM論理量であってメモリバスの実測ではない。

### 1.2 2窓の契約

Aは**根を含む確定入力数**（1..3）、hは以前からの未反映確定行数。Mは公開済みの基準行列、Uは確定factor列。公開状態は順番どおりのfold(M,U)。p=1,2,3 では採択前にp行目でWを仮保存する。A≥pならWを公開して h'=A−p、他は元のMにUと先頭A個のfactorを紐付け h'=h+A とする。**Sはp=0の特別な命令**で、旧版の「前窓の確定分を保存するp=0」と違い、何も書かず常に h'=h+A とする。全てのAで h'≤3 が必要なのでSは **h=0のみ**。Sでも当窓の状態をレジスタで通常どおり全行計算し、3行のfactorを出す。

1. 通常は根固定。Sまたはp>1を選んだら次の窓は必ず根固定。その次から再び選択可能。先頭も根固定。
2. 同じA列なら、次窓の確定数をBとしたとき、その終端の保留は両者とも B−1。つまり根固定×2と**同じ論理状態、同じ保留列に合流**する。物理バッファ番号は異なり得る。後続で異なるコストを生む場合は次の評価区間まで伸ばす。
3. Sを選べば間違いなく1回の60 MiB書込みを止め、追加でfactorを1行書き、次回1行だけ多く適用する。1行目を当てるための履歴やMTPの確率は不要。p>1で外すと元のhも負担するため、平均採択率だけでは許可しない。公開後に仮記録の先頭/長さとbank世代を切り替え、コピーを省く。旧M・旧Uを公開完了まで上書きしない。
4. 中断時は仮記録ごと破棄。h>0で終端、T変化、QFUSE、park/fork、保存・再開・slot移動、他の状態読者に渡す際には反映してから移る。Sの直後A=1で中断・保存になると、根固定はh'=0で済むのにSだけ末尾120 MiBが必要。旧commit内のConv、QSA、PLEなどは残す。[一括commit](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/engine/src/core/verify_capture.inl#L231-L325) は行列とConvを同じstrideに収めている。状態だけのbankを用意しstride丸ごと交換しない。残るConv側のlaunchを必ず課金する。

### 1.3 行数の担保から露出時間の下限へ

同じ文脈長・実行条件で窓の**クリティカルパス**の下限/上限を L(h,p,A), U(h,p,A)、末尾反映を DL(h), DU(h) とする。候補の次の保留n＝h'、基準m＝A−1。各アクションの採用前に次を求める。

```
Gpair = min_{A,B} { L(h,1,A) − U(h,p,A) + L(m,1,B) − U(n,1,B) }
Gtail = min_A     { L(h,1,A) − U(h,p,A) + DL(m) − DU(n) }
```

Gpair>0のみ試す。合流までに分岐1回なので完了した組のGpairを足せる。突然の終了で未完になるのは末尾1組だけで、代わりにGtailを課す。これは**指定したコスト範囲の中だけの保証**で、標本分位点をハードウェアの絶対下限とはみなさない。末尾赤字も許せない用途なら、過去の確定した余裕＋Gtailが負の間は禁止する。初回の余裕ゼロかつ全てGtail<0なら根固定のみになる。この最後の厳格化は参照集計には入れていない。旧「根固定より超過3行以内」とは交換条件が違い、今回のSは回数分だけ余計に更新する。

**仮定の感度。** 一例として1回の行列読/書を各60、記録1行をr=0.7068、再生1行をλ（読出し込み、単位はすべてMiB相当）と置くと、SのGpairは59.2932−λ、Gtailはそこから120を引く。λ=20なら+39.29 / −80.71、λ=60ならSは全て停止。これは換算例で、μsや実測値ではない。λ=20、96窓の合成A列で [1,3] 交互は48回、1と3を各48窓固めると24回しかSを挿入できない。

[公開step4のMTPのみ](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/bench-results/step4_drafter_ab/summary.json) はWindows IQ3_Sの**集計**。先頭T1、以降T3とした全順序のDPで、λ=20ならJA（136窓、119 draft採択）ではSが8〜68回、上の保守的な下限の範囲は+233.64〜+2632.65、Code（101窓、156採択）では0〜23回、−80.71〜+903.74。λ=55でJAの下限も−81.36まで落ちる。これは**下限値の幅**であり、観測された利得の幅ではない。公開[Swift 5090長文ログ](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/docs/bench-results/2026-10-09-community-rtx5090-9800x3d-swift-1m/data/engine-timing-lines.txt) もsuffix等を含むリクエスト集計で、今回の窓順序や確定GPU時間を復元できない。対象の実機traceが確認できないためμsは未判定。

**本線の落とし穴。** [単一GPUでは非同期commitを指定](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/engine/src/program/generate.cpp#L5945) し、[runtime](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/engine/src/core/verify_runtime.inl#L228-L294) は同期強制とeventの両経路を持つ。HIPが待つとのコメントだけでも、非同期指定だけでも重なり率は決まらない。STRATA_COMMIT_TIMING=1 はグラフ全体のGPU平均（300件ごと）で、露出の測定ではない。診断runで GPU timeline の verify終端→commit/次draft→次verify開始、依存イベントとCPUのjoin、expert待ちを記録。重なりを二重に足さず、窓境界を同一にして2窓の総経過差と照合する。データ欠落・時間帯のずれ・当該dispatch不明ならGpairを作らない。通常runでは診断を切る。

**再現。** Python 3.12、Linux glibcのlibm。1列128要素、gateは指数化後、4分割内積、FP32/FMAで4窓7,287経路、論理状態8,263回、abort 2,754回を照合。入力不一致delta、順序違い、FMA縮約違いの3負例を検出。6窓3^6の列挙でDPを検算。GPU上の指数、FTZ、全列norm、非有限、異なるdispatchが生成するdeltaの一致は未証明。

```sh
python3 escrow.py | cmp - escrow.json
python3 escrow.py --template
python3 escrow.py --trace "$native_trace" --table "$measured_costs"
```

最後の行は任意。[非serveのSTRATA_SPEC_TRACE](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/engine/src/program/generate.cpp#L24767-L24820) 1要求の連続した `3 採択draft数 0 ms p1 p2` のみ。最初の非計測窓、EOS記録前breakは区間外。別幅・suffix混在は連結せず拒否。`--template` の数値を独立測定の [下限,上限] に全置換し units=us とする。windowキーは「h,p」（0=書込なし）、各配列はA=1,2,3順、drainはh=0..3順。テーブルなしは仮定λ=20であり、ログのmsは判定に使わない。after_32_reset は32記録窓を外し通常確定済みの状態から開始する境界案。短文では①を維持し、実際に長く続いた場合のみ切替。確保・初回capture・末尾反映・状態引継ぎまでE2Eに入れる。

## 2. QuarterDot：行ごとに補正の開始値を選ぶ小さな辞書

**第一候補は独立したpacked Q4か、同じQ6を直接参照する対照。** QuarterDotを速度目的の既定にはしない。旧案の「内部符号を共有してVRAMを空ける」だけではSLAを満たさない。新案はQ4ドラフトをそのまま維持し、ターゲットの余分な読出しを減らす。GPUでは未測定。

### 2.1 条件と公平な比較

[NativeHead](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/engine/src/core/native_head.cpp#L172-L189) でoutput.weight型14、2048×248,320を確認する。IQ3_XXSはheadの型の保証にならない。[実際のMTP変換](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/engine/src/core/mtp_load_bind.inl#L43-L139) と [部分行の確保](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/engine/src/core/mtp_load_bind.inl#L833-L946) を確認。mtp-rt-q4ディレクトリだけでhead量子化の発火を判断しない。Q4対照では `--mtp-q4 head` と `STRATA_MTP_Q4_PACKED=1` と実ログの「Q4_0 packed Wave32」を照合。同じ95,324 ID・順序・世代、同一デバイス、追加headなしが条件。重複・別Q4・蒸留・LoRA・split・host・別packed副本・異なる量子化ルートではまず中止する。既存shared drafter間の共有分を二重計上しない。

| 対照 | 必要な重みB（ID表等は別） | target全1回＋draft2回の固有payload合計B |
|---|---:|---:|
| Q6 target＋部分Q6を別コピー | 577,321,920 | 737,466,240 |
| 同じQ6を部分参照・コピーなし（設計対照） | 417,177,600 | 737,466,240 |
| Q6 target＋独立packed Q4 | 526,990,848 | 636,804,096 |

同型Q6の新対照は、(a) 既存ID表で行を間接参照、(b) 部分語彙を先頭に可逆置換して連続読みにし、target logitを元token IDに戻してから既存tie/非有限検査に渡す、の速い方。実装済みの共有drafterとは別。削減は別コピーQ6比152.73 MiB、**独立Q4比では104.73 MiB**。独立Q4よりdraft走査1回ごとに48.00 MiB余計に読む。さらにdraftが変わり採択率も変わるため実際の通過数・窓数・確定tokenを測る。表の「2回」は仮定で、spec3という文字列だけでは決めない。[検証側](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/engine/src/core/verify_record_post.inl#L370-L515) ではT3のQ6でbitplaneの条件は成立しないが、native MMVQとIL、他幅、prefill時の読者には対応が必要。

### 2.2 量子化をやり直さず、16要素ごとに区間を選ぶ

旧版は16要素ごとに1 Bの傾き＋幅を持つ。新案は **Q4の生nibble Dから元Q6の符号付き整数vが取り得る区間を返す辞書** を共通化し、16要素の各組に3〜6 bitの辞書番号だけを持つ。各辞書項目は幅wと16個のsigned int8開始値b。選べる条件は全要素で `0≤v−b[D]<2^w`。残差eをちょうどw bitで置く。復号は `v=b[D]+e`、必ず元の−32..31。どの項目も不適合なら専用のw=6,b=−32を使う。signed int8に加算する前に幅を確保し、byte間の桁上がりを混ぜない。

- 事前候補は w∈{2,3,4}, a∈[−32,31], r∈{0,1,2,3}、`b[D]=clip(floor((a(D−8)+r)/4)−2^(w−1),−32,32−2^w)`。端で区間をずらすため、単一の直線にはならない。既に公開されていた192行だけで、rawから始めて現在の残差bitを最も減らす項を一つずつ貪欲追加。P4なら先頭16項、P5なら先頭32項を凍結。最適性は主張しない。
- 行は8個の16-bit相対offset、8ブロック各々に元Q6 scale群18 B、16個の辞書ID計2b B（bはID bit幅）、残差を下位から格納。行末だけ16 B整列。`z=align16(16+8(18+2b)+2Σw)`。P5なら辞書512 B＋幅32 Bを64 B整列して576 B、旧全体directoryはF=1,986,816 Bのまま。各256の16組の開始位置は幅から排他的prefix和で決める。次の行を過読しない。
- T3では**一度4個のvを復元して3列で共有し、各列sdot4を1回**とする経路が本命。分離したdot4(b,x)+dot4(e,x)は整数参照兼対照。旧版の直接方式、旧復号先行、固定幅対照と比較する。辞書を常時VRAMから引くのではなく、4bitなら16×16のbyte表、5bitなら32×16のbyte表をキャッシュあるいはLDSに置く。VGPR、LDS、prefix和、table gatherによる占有・命令時間を別記。元のsubscale・FP16 scale・Q8 scale、還元順を維持する。[BitNest](https://arxiv.org/abs/2610.02800)、[BS-Spec](https://arxiv.org/abs/2610.22877) も低精度との共有を扱う。ここでは既存の2種のバイト列を変えずに表す小辞書と不採用条件を扱った。

### 2.3 公開Swiftでの追加試験

[公開GGUFの固定revision](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) から範囲取得。先頭offset=11,006,688、行1,680 B、ファイル全長15,537,914,080 B。既報のID 0,124128,248256から各64行を辞書選定に使用。別に8層化区間の中央付近、ID 15488,46528,77568,108608,139648,170688,201728,232768から各64行を**評価専用**に取得（計512行）。HTTP 206・Content-Range・長さ、旧192行のSHA-256と旧符号化185,328 B、旧Q4ハッシュを照合。2回の測定で共通の全指標とハッシュが一致。元Q6だけは実重み、Q4はCPU生成、活性は合成。個人の資産、実使用の部分語彙、GPU実測ではない。連続64行は独立標本とはせず、母集団への外挿・有意差の主張はしない。

| 評価512行 | target残差等z合計B | 独立Q4/Q6比で余計なtarget読出しB | 旧版より小/同/大の行数 |
|---|---:|---:|---:|
| 旧QuarterDot | 493,856 | +157,984 | 基準 |
| P3 | 492,224 | +156,352 | 196 / 216 / 100 |
| P4 | 469,280 | +133,408 | 512 / 0 / 0 |
| P5 | 467,616 | +131,744 | 512 / 0 / 0 |
| P6 | 473,664 | +137,792 | 512 / 0 / 0 |

表は共通のdirectory・辞書・allocator・キャッシュ再読出し前。P5で旧版の**余計な分を16.61%削減**、該当512行のtarget読出し全体に対しては**2.58%**。速度の改善率ではない。1行32〜80 B、64行区間で3,168〜3,344 B縮小したが、P4との差は平均3.25 B/行だけ。64 B単位でzを各行切り上げるとP5の旧版比は平均51.25→34.875 B/行。P3は1区間で48 B増え、64 B単位では2区間で増えた。各辞書幅で512行全Q6バイト再pack・3種の活性で786,432件の整数dot4を照合。独立・退化符号の負例もrawに戻した。**P5でも独立Q4/Q6より重く、512行では固定費を回収できず採用0行。** 丸め順・tie・非有限・採択・次状態・GPU速度の検証は別途必要。

### 2.4 容量でなく露出時間を最適化する

P5共有をn行に限定する。Dは既存packed Q4の先頭1,024 B、scaleはtargetでは読まない。n=0なら追加費用なし。n>0の最も楽観的な読みは、

```
G = Σ(1680−z) − F − 576        解放B
R = Σ(z−656) + F + 576         target走査あたり追加B（表を1回だけ読む場合）
```

**反例を先に測る。** packed Q4の8つの256要素tileは2組ずつ同じ領域の隙間を使う。64 B区画で固有16本だが、各tileが独立に取り直せば合計32本。実際の要求・命中率は別。対応tile 0/2、1/3、4/6、5/7のロードを同一CTA内でまとめ、元のlaneへ渡す案を単独比較。LDS同期費を加え、算術順は変えない。P5の辞書を1要素1 B＋各組の幅1 Bずつ引く仮定なら2,176 B/行。このうち51.25 B/行（2.36%）が追加の外部読出しになるだけで旧版への理想上の差は消える。これをGPUの実命中率と混同しない。

**仮の寸法感度。** 全95,324行が一様にz=912 Bと仮定した場合だけ、G=67.92 MiB、R=25.17 MiB。上記GDNの64.24 MiBを使うと残りは3.68 MiBしかない。z=960なら残り−0.68 MiB。両者に同じexpert常駐改善を二重計上しない。仮に有効400 GB/sで帯域差がそのまま露出し、復号等に50 μs追加、回避するH2Dが有効20 GB/sなら次の閾値になる。

| 仮定 | 追加時間/窓 | 均衡に必要な完全に露出したH2D削減量 | 18 ms窓を1%短縮するには |
|---|---:|---:|---:|
| Q4固有分だけ、z=912 | 116 μs | 2.21 MiB | 5.65 MiB |
| zを64 B単位で読出し | 127 μs | 2.43 MiB | 5.86 MiB |
| Q4のtile間再利用なし | 360 μs | 6.87 MiB | 10.30 MiB |

帯域と復号時間は仮定で、実際にカーネル内で重なる費用を別々に加算しない。zの実分布を実IDで測り、割当丸め・scratch・起動ピーク・graph寿命・他方式の追加消費も引いた後で、expertの**増やせる枠数**ごとに次の手順で止める。

1. 通常headのまま同じexpert枠候補を比較できる範囲で実測し、各枠で本当に消えた待ち時間（stream依存とGPU/CPUの重なりを差し引いた量）を測る。枠を増やせない場合に限り、現行で露出する**全待ち**を楽観的な上限とする。待ちゼロ、枠増加なし、全待ちを消しても費用と目標を回収できないなら停止。論理miss削減量を転送帯域で割っただけの値を使わない。
2. 同じreader費で回避待ちが解放容量に対して非減少ならz昇順で検査。固定nでG最大・R最小なので各prefixで十分。実運用では「使わない」も選べる枠数について独立測定の保守的下限を取り、余分な枠を強制利用しない。枠を使い切らせると非単調になる負例ではprefixの利得0に対し非prefixが+3.8仮単位。行ごとにreader費が違えば同じ最適性はない。タイル/形式別に候補を分けて測り直す。
3. 目標は **回避した露出待ちの下限 − 増えたhead・起動償却・切替費の上限 − 目標短縮時間** を最大化。比較基準を勝手に変更しない。Q6共有とQ4は採択列が違い得るので最後は同一入力・同じ確定出力長の総経過時間で決める。同じreaderのP4/P5と独立Q4、Q6直参照の全対照で勝たない限り本線には入れない。

### 2.5 再現方法

Python 3.12 + NumPy 2.3.5。通常は収録済みの集計だけで帯域閾値と行選択を再計算可能。publicはcurlで上記の公開範囲だけを読み、重みを保存しない。追試にはオフラインの同一shardでもよい。**実際の95,324 IDに対する全検証は未実行**。最後の任意コマンドは信頼済みの同じ型・寸法を別途確認した場合のみ。確認用データにはユーザーの重みもIDも含まれない。

```sh
python3 -B exposure.py | cmp - exposure.json
python3 -B verify_local.py --smoke
python3 -B palette.py --public | cmp - palette.json
# または
python3 -B palette.py --same-shard "$public_shard" | cmp - palette.json
# 任意：raw Q6先頭のbyte位置を指定、IDはlittle endian int32、Q4は正規版（packed不可）
python3 -B verify_local.py --q6 "$trusted_file" --offset "$offset" --ids "$ids" --q4 "$observed_canonical"
```

verify_local.py は64行ずつ検査し、ID範囲・重複、Q4バイト不一致、短過ぎる行を拒否。hashと集計のみ出力する。任意のGGUFの型・offset・世代を自動判定しない。合成正例とID順・重複・範囲の負例で動作を確認。exposure.py は単調な32条件について全256部分集合と照合した。

## 3. 統合時に両方を止める条件

- [SwiftのA/B手順](https://github.com/pengin0503/strata-RX7800XT/blob/c34508cde367318239bac4f26ffb8aaa53c35860/docs/SWIFT_Q4LITE_AB.md) を基準に、固定prompt・温度0・同じseedと出力長・同じ常駐条件でJA/Code別に短文と後半を分ける。最初の32窓のほか、128/512/2048確定tokenまで、最後の256 token、16K prefill、32K Needle 3/3も確認。時間で先に終わる方式を長い出力と比較しない。無効時は既存経路を完全維持。先に各方式単独、次に両方の二要因比較。窓の検証用ログ・全logit dumpは本計測から切る。
- 同一表現間でstate/logit bit・非有限flag・tie・採択結果・停止・中断復帰に1件でも違いが出たら厳密案は不採用。Q6とQ4のdraft自体の差だけは記録し、targetの正解・採択後状態を確認。実機のVGPR spill、KLD、起動ピーク、RAM、PCIeとexpert待ちの露出量、allocator粒度を記録。[Round14 Linuxの表示判定](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/core/arch_defaults.cpp#L140-L170) で表示あり15,360 MiB、headless確認済みだけ15,872 MiBを上限とし、不明なら前者。自動的な強制制限と仮定せず監視。swap・意図しないSSD退避なし。新旧全表を同時に作れない場合は2パスでサイズ確定後、少量ずつ配置する。参照1本でも通常の連続Q6副本を要求するなら共有案を止める。
- 対照との順を交替し各条件最低7組は探索、採否の最終候補は異なるpromptで再測定。確認用は最低30組、prompt単位の対応差とその95%区間を出し、短文の中央値は退行なし・P95退行2%以内、後半の確定token当たり時間と総時間は最良の適格対照比でJA/Codeとも中央値1%以上短縮を暫定基準にする。差が計測ノイズ内なら保留。現状は全GPU判定が未実施。
- c34508cd→628b6afbでは対象のGDN verify/commit・Q6 MMVQ・MTP load/packの中心部は不変。MTP末尾同期のmutex、LoRA寿命、CLIのエラー処理、VRAM上限関連は変更。Q8_K参照側の変更をQ4_0の証明には使わない。タイミングは使用版で取り直す。
