# PrefixEscrow v3｜採択が分かってから確定処理を2窓まとめる

[rx7800xt-opt 099eee80](https://github.com/pengin0503/strata-RX7800XT/tree/099eee80e9d3d002dfaac272265cd6d15d55a1ab) 固定。対象はLinux / 9700X / RX 7800 XT 16 GB / RAM 32 GB、単一slot、Swift IQ3_XXS・q4_lite native・PLE Q8_0 direct・greedy spec3。設計とCPU参照のみ。本体、モデル、設定は変更しない。

[v2](https://github.com/pengin0503/strata-RX7800XT/tree/be7e8cd277082b02ed90c0737ca0502381cf9b51/docs/research/swift_deep_state_2026_12_14) では先にsnapshotを省くか決め、次窓は根固定として合流した。v3では検証で投機状態を全く書かず、採択後に「通常commit」または「GDN行列だけ次のcommitに併合」を選ぶ。残すのは既存scratchの先頭1行だけ。次窓の入力を1行ずらして保持し、再帰行列用の別bank 60 MiBも、全行のdelta記録も要らない。遅延適用は[SpecLA](https://arxiv.org/abs/2607.16673)、入力保留は[ReplaySSM](https://arxiv.org/abs/2610.13778)、deltaとdecayは[G01](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/docs/research/SWIFT_ASTRA_OPTIMIZATION_DESIGN_2026_12_14.md#L28) が先行。ここで試すのは**採択を見てからの非隣接な2窓の選択と、Strataの既存入力をずらすだけの配置**。実機で速いことは未確認。

## 結論：まず「この方法が絶対に届かない条件」を絞る

最初の窓の確定行数 A=1（根のみ、draft全拒否）のあと、次の窓の確定行数B=1..3を待って **1+B行の行列更新を一括で行う**。2窓の論理行列I/Oは360→240 MiB。候補 **Raw** の追加scratchは990,720 B、後述の **Late** は1,486,080 B。v2の上限案67,361,280 Bとは大きく違う。一方、検証の臨界経路に1行分の再帰計算を余計に入れる。**v2より行列I/Oが減るわけではない。** 成否を分けるのは、待ちが消えたか、常駐expertを失わなかったかである。

現時点では**本線に採用しない**。同じ総採択数でも実行可能な組数は変わる。合成シナリオで現行を1%超えた場合でも、より強い早期factorやv2がさらに速い場合がある。QuarterDotは独立Q4/Q6よりtarget走査が重いという[v2の保留理由](https://github.com/pengin0503/strata-RX7800XT/tree/099eee80e9d3d002dfaac272265cd6d15d55a1ab/docs/research/swift_deep_state_2026_12_14)が解消していない。両案の容量効果を足さない。

## 1. 遅延は「1行だけ・次の窓で必ず終わる」

**通常時**、行列Mは確定済み。T=3の検証は今と同じ。採択数が決まったら次のどちらかを選ぶ。

- A≠1、対象外、終端予告、条件不足なら通常のcommit。次の判定へ。
- A=1かつ採用条件を満たす場合は、**再帰行列だけ**更新を待つ。履歴Conv、QSA、PLE、その他確定処理は通常どおりA=1。元のh、gate、betaの行0はそのまま残す。行列Mはまだ一つ前、論理状態は `step(M,row0)`。未反映があることを世代番号つきで公開する。外部読者には未公開。

**次の窓**は必ず解消側。T=3の入力出力・token番号は従来の0,1,2。GDNに入る行だけ、各層のh・gate・betaを `[1..3]` へ書く。行0に前の確定済み入力が残る。この行をまずレジスタ上で1回更新し、出力を求めずに通常の3行を続ける。y/z等に過去1行は存在しない。Bが決まったら、Mから `[0..B]` の順で行列更新を1パス実施する。Convと他状態はあくまで今回のB行だけ。行列解消が完了してから次のペアを開始する。

**証明。** 1行遷移をfとする。前窓は行0のみ確定なので次の検証が最初に参照すべき状態は f(M,row0)。旧入力を同じ精度・同じ順序で計算した直後の値がこれであり、以降の現窓出力も同じ。併合commitの `fold(M,row0||current[:B])` は逐次commitの `fold(f(M,row0),current[:B])` と同じ順番。逆遷移も、累積gateをまとめる代数変換も使わない。FP32格納の有無でFTZ・縮約・丸めが変わる場合には成立しない。Bが1でも次へ再保留しないため、未完了の組は最大一つ。

| 2窓の行列処理（平常部） | 論理MiB | 検証での余計な状態更新 | 追加行列W |
|---|---:|---|---|
| 現行、またはG01のみ | 360 | なし | なし |
| v2 毎回根固定 | 240 | 前窓の保留を反映 | 60 MiB |
| v2 S→根固定 | 180 | S窓の確定行を反映 | 60 MiB |
| v3 併合 | 240 | 既確定の1行 | なし |

v2は末尾保留があれば別途120 MiB。v3は途中で打ち切れば1行だけの解消が別途必要で、この組でのI/O節約は基本的になくなる。行列は30×32×128×128×4 B=60 MiB。v3では新しい窓の入力をずらすだけでD2Dコピー不要。層間padding、graph、付随scratch費は見積もり外。

## 2. 3通りの時間・算術対照

- **Raw**：既存の [rolling](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L248-L285) の順に過去1行を再生。新しいfactor書込みゼロ。Qは過去入力のhに含まれるが再生では使わない。追加1行の `30×(8192+2×32)×4=990,720 B` は元のMTが3かつ専用余白のない場合。MT≥4でも他の利用者が重なるなら予約不要とは言えない。1組に追加の内積FMAが15,728,640回、状態更新FMAも同数、さらにkey×deltaの乗算・gate・LDS還元がある。
- **Early（強い対照）**：G01のgとdeltaを、ペアを開始し得る窓の検証中に根1行だけ先に記録。採択がA=2,3でも記録費が発生する。A=1なら次の検証と併合commit双方の先頭行はK・g・deltaを使って再生し、内積を計算しない。Kは既存の保持行。追加記録は30×(4096+32)×4=495,360 B。G01自体の再発明ではない。
- **Late**：A=1と判明後、次の検証が古い1行を再生する時だけg・deltaを別領域に記録。併合commitの先頭行だけは内積なし。Rawの併合commitで使う計算がdraftと完全に重なっているなら、Lateの追加storeが損。逆にEarlyがほぼ無償ならLateを採用する理由は乏しい。古いVやgateへの上書きは他waveの読出しに衝突する可能性があるため禁止。過去行は複数回再生し得るので別領域を使う。

通常窓n、実際の組数p、Earlyの先行記録費e、Lateの追加記録費l、旧行をfactorで検証した際の1組の削減v、併合commitで削減できる露出費kとすれば、単純な加法モデルではLateがRawに勝つ条件は **k>l**、Earlyにも勝つには **e(n−p)>p(v+l)**。前者のkが小さく、後者のvが大きい場合はLateを速くできない。実際には各費用の相互作用があるので同時に測る。常時G01、v2根固定、v2 S→根固定も比較対象に残す。

## 3. 実装に移る前に確認する差分

be7e8cd2→[099eee80](https://github.com/pengin0503/strata-RX7800XT/compare/be7e8cd277082b02ed90c0737ca0502381cf9b51...099eee80e9d3d002dfaac272265cd6d15d55a1ab) は対象GDNのLDS同期を[共通プリミティブ](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/include/strata/core/hip_wave32_primitives.cuh#L90-L108)に移した。LDS同期だけをglobalバッファ公開やcommitの完了判定に使わない。

1. **入力とgraphキー**：[verify_record.inl](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/core/verify_record.inl#L447-L453) はh/gate/betaとqkvを同じMTから計算する。新案はh/gate/betaのstrideだけ `S=max(MT,4)` 以上とし、書込開始をh=0/1で選ぶ。専用余白を保証できないなら無効。qkvにはオフセットを足さない。[現行capture](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/core/verify_capture.inl#L15-L25) のT=3だけでは通常と解消側を区別できない。dispatch・世代・余白・h・ルート別に事前captureするか、同一kernel内で検証済みのフラグを用いる。退避や再captureが発生した時間も含める。
2. **y/z領域外を防ぐ**：[HIP split](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L547-L597) は t_out_begin を上げても出力を `y[t]` に書く。[norm側](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L718-L777)もy/zはt、xqだけ t−t_out_begin。単にT=4、t_out_begin=1と渡すと既存3行領域に対してindex 3を使ってしまう。**行0の状態だけのプロローグ＋通常T3** とし出力は0..2、古いQ/出力は計算しない。rolling側の「最初のbarrier省略」は境界越しに流用しない。先行するred_kvを全waveが読み終える前に次のscratchで上書きしない。
3. **keepの分離**：[capture_commit](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/core/verify_capture.inl#L229-L255)、[fused commit](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L835-L879) は同じn_keepを共有。通常commitに0やB+1を渡す変更は不可。`keep_other=AまたはB` と `keep_matrix=DEFER/通常A/併合1+B/単独解消1` を分け、初期版は独立したConvとstate replayで比較する。n_maxも行列用に4以上を検証し、元のMT=3を流用しない。fusedを外して失う時間を含める。
4. **状態の実際の読み手**：[CLI](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/program/generate.cpp#L24778-L24847) ではcommitがEOS検査より先。既に決まっている出力列・残予算・EOS IDを副作用なしで先読みし、確定した最後の窓は遅延しない。判定不能なら通常commit。初期は単一要求の非serveだけ。phase変更、lookup、suffix、DFlash、batch、split、QFUSE変更、T≠3は対象外。次のMTPがtargetの再帰行列を読まないことをdispatchごとに確認できなければ無効。

### 3.1 全境界を通す必須関数の契約

「GPUの完了eventを待つ」と「論理状態を物理行列に反映する」は別。[wait_commit](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/core/verify_runtime.inl#L228-L319) だけでは未発行の更新は反映されない。新案は `ensure_materialized(session, generation, position)` が成功しなければ状態の読出し・再利用・cache公開を禁止する。

| 状態 | 反映または中止 |
|---|---|
| CLEAN | 既存commit完了を確認し、物理位置・論理位置と世代を照合 |
| DEFERRED | その他の確定を完了させ、保留1行だけを状態単独で適用。Conv/QSA/PLEを再実行しない。完了後に位置更新と保留解除 |
| VERIFYING | speculativeな次窓の使用終了を待ち、未確定なら出力を破棄してDEFERREDへ。新しい他状態が公開済みなら部分復帰せず失効 |
| JOINED_IN_FLIGHT | 既に併合を発行済みなので再度1行を足さない。全処理の完了・位置・世代を確認してCLEANへ |
| 失敗・GPU結果不明 | in-place適用を再試行しない。live sessionと当該世代のcacheを失効。復旧は以前の完全なsnapshotまたは再prefillから |

snapshot保存・復元、prefixの格納/検索ヒット/継ぎ足し、park・fork・serve書戻し、最終export、EOS・上限到達、context reset、mode/幅変更、graph破棄、取消・エラーに適用する。prefixはtoken列だけで照合せず、[live/slot選択](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/program/generate.cpp#L18991-L19023) より前に **確定位置・セッション世代・資産ID・完了フラグが揃わない古いentryを拒否**。serve・複数slot・[snapshot経路](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/program/generate.cpp#L21462) は実際に全読者へ接続するまで最初から無効。新案で「破棄してよい」とするのは失効させて再利用できない状態だけ。

## 4. 時間で止める：同じ採択率でも2倍変わる条件

既知の連続T3区間で、Aᵢ=1かつ次の窓が存在する箇所を辺iとみなす。連続する辺は同時に採れない。最初に使える辺を採り次を一つ飛ばす規則は、**組数だけなら最適**。先頭の採用辺をそれより前の最初の辺に置換しても後続と衝突しないからである。重みが違えば最適でない。例 A=[1,1,3]、辺の利得が3,9なら最初を選ぶと3、後知恵なら9になる。

- **速度目標の必要条件**：区間総時間T、最大組数pなら、他が同じで1%短縮に必要な平均純削減は `0.01 T / p`。p=0なら見送り。1組で必要な時間がそもそも露出していない場合も中止。この段階ではカーネルを作る必要すらない。
- **校正**：同じA=1とB=1,2,3それぞれについて「本線2窓 − 候補2窓」をμsで測る。処理をまとめる前後で同じGPU依存点・CPU joinまでを比較し、強制同期を入れない。3種のBが揃っていない、グラフモード・資産・GPU設定・文脈帯が一致しない、前後への重なりが残って加算できない場合は判定しない。[通常は単一GPU非同期指定](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/program/generate.cpp#L5949) で、グラフ単体の平均時間は純削減ではない。共通の条件別にRaw/Lateの範囲[L,U]を指定する。実装前の事前評価では他処理不変・旧commitの完全消去を仮定した楽観的な上限だけを検討できる。数値不明をゼロとしない。
- **上限**：辺の重みを `wᵢ=max(0,Uraw(B),Ulate(B))`、対象外なら0。オフラインで `D[i+2]=max(D[i+1],D[i]+wᵢ)`、D[0]=D[1]=0。将来のBを知る有利な条件・起動費ゼロでもD[n]<0.01Tなら、この範囲でRaw/Lateは見送る。Early等の別方式まで棄却しない。
- **実際の選択**：Bは未来なので使えない。ルートごとの `min_B L(B)` の大きい方を使い、どちらも非正なら本線。均一な時間帯に限り、下限×組数から起動上限・非ペア窓の費用上限・想定外の最終1組の解消損失を差し引く。区間境界で保留を明示解消し、境界が複数ならそのたびに課金する。これは指定範囲と独立な2窓単位の加算が成り立つ場合の試算のみ。標本上の上下限は将来の時間保証ではない。上限を通った候補も、別プロンプトで本線と全対照に勝たなければ不採用。

[Windows IQ3_Sの公開集計](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/bench-results/step4_drafter_ab/summary.json)を先頭T1、以降T3とした全順序に対して到達可能な組数を計算した。JA（136窓・119 draft採択）は8〜68、Code（101窓・156採択）は0〜23。Codeは採択数が多いためA=1が一度もない場合もある。仮にA≤2に拡張できればJA 38〜68、Code 11〜46だが、過去2行＋現在3行の算術・費用は未検証であり、採用対象外。

### 4.1 意図的に厳しい負例

以下は**すべて合成**。実測μsではない。露出が大きい例では通常窓の共通費9,200 μs、1..4行の状態commit露出費を310/350/390/430 μs、1行のRaw再生54 μs、Late記録6 μs、確定内積再利用22 μsと置く。ペア利得はRaw 216 μs、Late 232 μs。各±12 μsを仮の不確かさ、起動240 μs、末尾最悪120 μsとする。費用の全組合せは[スクリプト](pair_policy.py)に記載。値は説明用の仮定で、当該GPUの予測には使わない。

| A列（各192窓） | 使える組 | 1%に必要/組 | 楽観上限 | 下限−予備費 | 判定 |
|---|---:|---:|---:|---:|---|
| 1,3の交互 | 96 | 191 μs | 23.424 ms | 20.760 ms | 本線比だけなら続行可能 |
| 1を96回、3を96回 | 48 | 382 μs | 11.712 ms | 10.200 ms | 本線比でも停止 |

どちらも本線1,833.6 msの仮定で1%は18.336 ms。同じ採択数でも結論が逆になる。さらに交互列の費用（起動・最悪予備費を除く）では、Late 1,811.328 msより **Early 1,808.064 ms、v2 S→根固定 1,788.843 msの方が短い**。v2に必要な容量が足りない、あるいは転送待ちが生じるなら、その分を別途実測しなければ順位は決められない。露出が小さいhidden例ではRaw/Lateの楽観上限はゼロ。検証内再生が重いslow_verify例でもゼロになる。費用に合わせて悪いケースだけを隠す運用はしない。

## 5. CPUの検証と再現

```sh
# Linux x86-64 / GCC 14.2、FMA対応。作業ディレクトリはこの資料の場所。
g++ -std=c++17 -O3 -mfma -fno-fast-math -ffp-contract=off -Wall -Wextra -pedantic shifted_pair.cpp -o /tmp/shifted_pair_ref
/tmp/shifted_pair_ref | cmp - shifted_pair.json
python3 -B pair_policy.py | cmp - pair_policy.json
# 任意：同じ条件の連続T3区間を1本。1%に必要な1組当たりの純削減を算出
python3 -B pair_policy.py --native "$spec_trace"
# 任意：独立に測定した差額表を使う
python3 -B pair_policy.py --native "$spec_trace" --envelope "$calibration"
```

[shifted_pair.cpp](shifted_pair.cpp) はモデル重みを使わない。30層×32 V head×128×128を1層ずつ試し、[標準/グループの両K head写像](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/include/strata/kernels/gdn_pairing.hpp)・B=1..3・Raw/Early/Lateで、逐次参照と4群に分けたレジスタ相当の演算を照合。3経路合計で確定FP32状態283,115,520要素、現窓の正規化前の列内積2,211,840要素、途中解消31,457,280要素が一致。先頭行紛失・二重適用・Conv重複の負例180件を検出。**Conv重複はB=2,3だと3行履歴から重複分が押し出されるため、末尾の値が同じに見える。B=1必須。** 指数・FMA縮約・FTZはホスト側のもの。実モデルの全層接続、HIP ISA、GPU同期、出力norm/Q8、最終tokenは未検証。これは演算の一致検査で、CPU速度やGPU速度の実測ではない。

[pair_policy.py](pair_policy.py) は合成7窓の全順列で、非重み付き6,561比較と重み付き2,187比較を検算。16境界×未完3段階×成功/失敗の96例は**抽象状態機械**であって、本体への組込み試験ではない。48例で反映、48例で失効、古い世代を全て拒否。未反映の読出しはどの例でも誤りだった。

任意入力は [STRATA_SPEC_TRACE](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/program/generate.cpp#L24823-L24845) の非serve・1要求・`3 採択draft数 0 ms p1 p2`。記録された窓だけを扱い、EOSで記録されない末尾や先頭を補完しない。別幅・suffixを間引いて連結しない。測定表は `pair_policy.json` の `synthetic_only.exposed.example_table` と同じ形。units=us、kind=measured、regime_idは同一資産・同一実行条件を特定できるID、paired_same_inputs=true。raw/lateはB=1..3の順に、本線−候補の**2窓全体**の上下限。setup_upper、solo_gap_upper（1窓当たり）、max_boundary_lossも実測で置換。表の真偽・有効性まではスクリプトで自動確認できない。仮の表のkindだけを書き換えて実測扱いしない。

## 6. 実機での打切り順序

1. 最初の256**確定token**は本線。短文は追加capture・予約・待ちなし。長文のみ別の同条件区間でペア上限と閾値を求める。上限不足または記録不足で停止。合成の短い例や先頭からの集計は判定器の検算で、短文に適用する意味ではない。
2. Rawだけを単独比較し、次にLate、Early、G01、v2根固定とS→根固定。2窓が前後のGPU待ちを変える場合は、同一の完了境界まで測定区間を拡張し、加法モデルを破棄。追加グラフ・allocator・spill、GDN以外の分離費・失ったexpert枠、キャッシュ命中、末尾解消まで算入する。
3. 同じtoken列、全対象B、停止・取消・再開・prefix・読み手の整合、KLD、32K Needle 3/3、16K prefillを確認。差、失効漏れ、GPU算術不一致は一つでも停止。表示ありVRAM 15,360 MiB、headless確認時のみ15,872 MiBまで、swapと意図しないSSD退避なし。
4. JA/Codeを分け、順番を交替して最低7組で探索、独立promptで30組以上確認。512、2048確定tokenと後半256を別集計。総経過/確定tokenと後半の中央値が両タスクで最良の適格対照比1%以上短縮、短文の中央値退行なし、P95退行2%以内を仮基準とする。分散で順位が決まらない場合は保留。今は実GPUの採用ゲートを一つも通過したことにはならない。
