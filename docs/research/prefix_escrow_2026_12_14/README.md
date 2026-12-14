# PrefixEscrow：採択が決まる前にGDNのどの状態を1枚だけ保存するか

設計・参照試作の作成: Dot内の6.3 Astra XHigh

**設計とCPU参照のみ。推論本体・モデル・設定は未変更。実機で速くなるかは未確認。** 対象は Linux / Ryzen 7 9700X / 32 GB RAM / RX 7800 XT、単一slotの native `strata`、`q4_lite`、Swift IQ3_XXS、PLE Q8_0 direct、`mtp-rt-q4`。まずgreedyで根1行＋draft 2行の検証窓に限る。

採択後に全行を再生する代わりに、**検証中に1枚だけ状態を仮保存し、保存位置を外したときの追加再生に上限を設ける**。最初に試すべき対照は、必ず残る根の1行目を毎回保存するだけの方式。予測が有利とは限らない。同じ採択数でも順序を変えると、後述の合成96窓で予測版の追加再生は4行にも99行にもなり、根固定の96行に負ける。

## 1. 何を動かし、何を動かさないか

[基準9fc7b6b6](https://github.com/pengin0503/strata-RX7800XT/tree/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67) の[検証記録](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/src/core/verify_record.inl#L520-L596) と[確定グラフ](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/src/core/verify_capture.inl#L232-L326) では、複数行の窓を検証した後、採択した行のGDN状態更新を再生する。CLIの [`ver.commit(a + 1)`](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/src/program/generate.cpp#L24884-L24922) の `a` は採択した**draft数**。ここでは混同を避けて、根を含む確定入力行数を **A = a + 1** と書く。[通常のcommit](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/src/core/verify_runtime.inl#L231-L249) は1未満を受けない。draft全拒否でもA=1。中断で窓自体が成立しない場合はA=0を流さず、別のabort処理にする。

変更対象は**GDN再帰行列だけ**。投機長、候補、採択条件、乱数、トークン、各位置の出力計算は変えない。畳み込み履歴、PLE、QSA、MTPの確定は現行どおり。`gdn_fused_commit_kernel` 経路では再帰行列と畳み込みの更新を分離し、後者は必ず実行する。旧commitグラフ全体の時間を削減可能額とは扱わない。

**本線の再確認。** 実験と数値は9fc7b6b6に固定。[fffbd0f7の分岐](https://github.com/pengin0503/strata-RX7800XT/blob/fffbd0f772b47440a3a49adfcd4c9c4fc72393ac/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L948-L983)でも、出力を伴う検証と状態のみの再生は別で、検証記録・確定グラフの定義、CLI、寸法、入力集計に差分はない。commitグラフのnull検査、Conv・A/Bの共通化、splitの未使用経路削除や展開指定の変更は、ここで数える論理走査・再生行数を変えない。ただし[rollingの先頭では書込前バリアを省く](https://github.com/pengin0503/strata-RX7800XT/blob/fffbd0f772b47440a3a49adfcd4c9c4fc72393ac/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L282-L293)。保留列と検証を融合し同じLDS領域を使うなら、境界では直前の読出しが終わるまで上書きしない。また[再生カーネルは範囲外のnで何もせず戻る](https://github.com/pengin0503/strata-RX7800XT/blob/fffbd0f772b47440a3a49adfcd4c9c4fc72393ac/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L651-L664)。最大6行の `h+T` を既存の再生幅に押し込まず、保留h行と出力付きT行を区別する。新しいビルドでのbit一致と速度は別途確認が必要。

## 2. 二つの行列と最大3行の保留列

1要求に永続行列 **M**、非公開の作業行列 **W**、確定済みだが未反映の入力列 **U** を用意する。`h = len(U) ≤ H = 3`。論理状態は `fold(M, U)`。各記録は、元と同精度の畳み込み・正規化後K、V、指数化前gate、beta。過去のQや出力は再計算しない。`fold` は[元の時間順の再帰](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L466-L559) で、積の並べ替え、逆更新、低ランク近似をしない。

1. **採択前**に窓内の仮保存位置 `p ∈ {1,2,3}` を一つ決める。全層・全列共通。GPUはMの担当部分を読み、Uを再生してから現在の3入力Xを通常どおり検証。p行目の更新直後だけWへ書き、残りも検証する。Wを次の入力として読み直さない。
2. **確定時**にAを見て以下の一方を選ぶ。配列は0始まり、右端を含まない。
   - `A ≥ p`：MとWの役割を交換。`U' = X[p:A]`、`h' = A−p`。予想と完全一致する必要はない。
   - `A < p`：Wは捨て、旧Mを維持。`U' = U || X[0:A]`、`h' = h+A`。誤った状態から逆算しない。
3. 次窓は新しい組から開始。単一窓の中断では旧M・Uを維持し、外部の確定状態にも仮の結果を見せない。最後や別経路への移行前は保留列を通常順に反映する。保存・park・fork・slot再利用・T≠3・QFUSE切替でも同じ。処理をまたいだ世代番号とイベント順序が必要。

**不変条件。** 入力時点で `fold(M,U)` が基準の確定状態なら、当たりではWがその状態の先頭p行更新後なので、残り `p:A` を反映すれば一致。外れでは元の列の後ろに確定済みA行だけを連結するのでやはり一致。`p ≤ H+1−h` に制限すれば外れでも `A ≤ p−1` から `h' ≤ H`。ここで必要なのは、**検証中のp行目と同じ位置までのcommitが同じビットの状態を作ること**。計算の実数上の等価性だけでは不足する。

## 3. 予測外れへの担保と比較の基準

3行検証そのものを除く、既に確定した入力の追加状態更新回数を数える。n窓を処理し、今すぐ停止して末尾も反映したとする。初期 `h₁=0` より

```text
再生行数 = h₁ + h₂ + … + hₙ + hₙ₊₁ = Σ hᵢ₊₁
根固定の再生行数 = Σ (Aᵢ−1)
各窓の根固定からの節約 g = A−1−h'
                       = p−1       (A ≥ p)
                       = −(h+1)    (A < p)
```

当たったときの報酬は保存位置、外れたときの損失は**過去の保留長**で決まる。ここが「採択数を正しく当てた割合」と違う。1窓の期待値だけなら `Pr(A≥p) > (h+1)/(h+p)` で根固定に勝つ。将来のhや実時間の最適性は意味しない。

**担保規則。** 残高 `c=3` から開始。`c < h+1` なら必ず `p=1`。それ以外は予想位置を `H+1−h` 以下に切り詰める。確定後 `c ← min(6,c+g)`。どんな予想でも残高は負にならず、上限で捨てた正の余剰を考慮すると `Σg ≥ −3`。従って**任意の時点で停止しても根固定より追加再生は高々3行**。保留列長の上限と、累積超過の上限は別の保証。同じ要求内で残高を勝手に補充しない。新規開始ごとに上限は加算される。残高が0になると根固定に戻り、好況に転じても再挑戦しない欠点がある。保証するのは再生行数であり、レイテンシやメモリ転送量ではない。

主実験の予想位置は前窓のA、最初は1。学習や将来値は不要。比較は次のとおり。

| 方式 | 再帰行列の論理読み書き/窓 | 追加再生行数（末尾込み）|
|---|---:|---:|
| 現行の複数行verify＋再生commit | 読2、書1 | ΣA |
| 前窓確定分を次回に反映するp=0の日程 | 読1、書1 | ΣA |
| 根固定 p=1 | 読1、書1 | Σ(A−1) |
| PrefixEscrow | 読1、書1 | Σ(A−1)−Σg |

後3方式は末尾に保留列があれば別途読1・書1。p=0は日程の対照で、先行研究のfactor演算量そのものを再現していない。参照の `fixed3` は保留長の制約下で可能な最大位置、`last` は前窓予想を担保なしで使う対照。両者ともHを守る。

## 4. 実行結果と反証

[prefix_escrow.py](prefix_escrow.py) と [result.json](result.json)。以下はすべて対照に対する**状態の再生行数**。短時間で終わるよう、カーネルの実測ではなくCPU上で規則を検証した。

| 合成96窓のA列 | 現行 | 根固定 | 前窓予想のみ | 前窓予想＋担保 |
|---|---:|---:|---:|---:|
| 常に3 | 288 | 192 | 3 | 3 |
| 常に1 | 96 | 0 | 0 | 0 |
| 3,1を交互に48回 | 192 | 96 | 240 | 99 |
| 3を48回、次に1を48回 | 192 | 96 | 4 | 4 |
| 3を20回、次に1を76回 | 136 | 40 | 4 | 4 |

最後の2列は同じ予想規則で、信用上限だけが違う。交互列では無担保版が現行よりも悪い。別の負例では常にA=1なのに毎回3を予想させると、無担保で144行、担保ありで3行。`external` は外部予想を与えるストレス試験で、一部は意図的に正解と一致させたもの。予測器の実力の証拠ではない。

**数値と状態の参照。** 128行×1列のGDN状態で4群×32項の内積、有限binary32の最近接偶数丸め、更新のFMAを整数で表現した。4窓の保存位置と確定行数の合法な4,503経路で論理状態5,167件、正規化前の列内積5,166件、中断1,722件を照合し不一致なし。外れ1,502件を含む。計算は同じ状態・行の組を共有し、異なる列更新は121組。入力は合成でgateは指数化後の値を与え、符号付きゼロ、非有限、FTZ、HIPの指数命令、全列norm、Q8_1は未検証。誤った仮保存の公開、保留列の紛失、積と減算の無断融合という3反例を検出した。実装で `v−g·kv` の縮約有無が異なるだけでも失敗しうる。

**実在する集計値で分かる限界。** [step4 MTPのみ](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/bench-results/step4_drafter_ab/summary.json) は [Windows / IQ3_S](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/bench-results/run_step1_baseline.py) の[別実験](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/bench-results/run_step4_drafter_ab.py)。Swift実機のログではない。 [native先頭はT=1](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/src/program/generate.cpp#L24749-L24762) でそれ以降T≤3とすると、両集計は残りの全窓がT=3となる。1行目を別処理にし、順序を一切仮定せず、入力集計に整合する全順序での節約の厳密な範囲を動的計画法で求めた。

| 条件 | 全round | 採択draft/提案 | T3の現行再生→根固定 | 担保版がさらに節約しうる行数 |
|---|---:|---:|---:|---:|
| JA | 137 | 119/272 | 255→119 | −3 ～ 118 |
| Code | 102 | 156/202 | 257→156 | −3 ～ 154 |

状態は残り採択数・T=3からの不足分・h・残高・前回A。遷移後同じ状態に達した経路はここまでの最小・最大節約だけを残せば、残りの選択肢も損益も同一なので厳密。先頭T=1を仮定せず不足2を任意の位置に置く版も併記。4窓・24集計の621通りを独立に全列挙して一致した。**Codeの高い平均採択率を見ても、根固定を超えるとは判定できない。**

## 5. 実装前に見積もる負担と停止条件

- [形状](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/include/strata/core/geometries/q4_lite.hpp) と[共通寸法](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/include/strata/core/geometry.hpp) より、再帰行列は `30 × 32 × 128 × 128 × 4 = 60 MiB`。現行180 MiB/窓に対して根固定・担保版は120 MiB/窓＋末尾反映時120 MiB/区間。これは論理的な全行列走査のみ。**2窓で毎回排出するなら行列転送の優位は消える。** キャッシュ、K/V記録、メタデータ、書込効率は別。計算を状態のみの一括commitから各層の逐次検証に移すため、非同期commitが隠れていた場合には悪化しうる。
- 追加VRAMはWの60 MiB、圧縮せず必要な列だけ詰める記録 `30 × (128 × (16+32) + 2×32) × 4 = 744,960 B/行`。H=3の旧/新2面なら合計 **67,384,320 B**＋制御・整列。既存の当窓scratchは別。小規模試作では既存GDN順の先頭4層だけを分け、追加行列8 MiBと記録595,968 Bに抑え、残る26層は通常commit。元の一括launchが分離される費用も含める。根固定のin-place書込みは取消時に旧状態が壊れるので対照に使わない。
- 仮保存はoffsetを引く専用のM/W記述子で行う。現行の[行列とconvを含むstride](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/src/core/verify_capture.inl#L206-L255)ごと交換しない。全層の書込完了・保留列の転記完了後だけ世代を一括公開。別窓の上書き、開始後のキャンセル、非有限、中断、失敗、T=1自己commit移行、snapshot復帰を確認。読者の見落としがあれば中止。既存のrollback対象外の副作用があるなら、独自に部分公開せず従来の要求破棄・復旧規則を守る。
- **棄却1：算術。** [rolling commit](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L289-L334)、[split verify](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L577-L669) と通常verifyで、同じ初期状態から採択1/2/3の全位置の状態bit、gate、内積の還元順、後段Q8_1、次窓出力を比較。ISAでcontractやFTZも確認。不一致が1件でもあればこの厳密案を停止する。
- **棄却2：予測。** JA/Code各々の未使用traceで根固定より末尾込み再生が少なくとも10%減らなければ担保版を見送り、根固定のみ評価。保留>3、根固定比の累積超過>3、強制排出の未計上は実装不良。
- **棄却3：速度と資源。** [Swift A/B](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/docs/SWIFT_Q4LITE_AB.md) の同一資産で本線・根固定・担保版を最低7組、順番を交替してJA/Code別に測定。実装採用の仮基準は確定token当たり総時間の中央値が両方で本線比1%以上改善、P95退行2%以内、担保版なら根固定にも両方で勝つこと。差がばらつきに埋もれる場合は未判定。16K prefill、32K Needle 3/3、正解・状態一致、VGPR spill、expert常駐枠、ピークRAM/VRAMを確認。表示付き15360 MiB上限、swap 0・意図しないSSD退避0を満たさなければ不採用。

## 6. 再現と既存のtrace形式

Python 3標準ライブラリのみ。`script` はこのディレクトリの `prefix_escrow.py` へのパス。集計値は同梱され、単体実行可。リポジトリ直下から次の手順で参照元のSHA-256と数値も照合できる。

```bash
python3 "$script" --summary bench-results/step4_drafter_ab/summary.json | cmp - "$(dirname "$script")/result.json"
python3 "$script" --native /path/to/single_request_spec_trace.txt
```

2行目は任意。[`STRATA_SPEC_TRACE`](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/engine/src/program/generate.cpp#L24962-L24967) の非serve・単一要求・`--spec 3`・MTPのみの連続した記録を使う。欄は `T 採択draft数 suffixフラグ ms p1 p2`。先頭の非計測窓やEOSによる早期終了が記録外になるため、記録した区間だけを評価する。中に別幅やsuffixが混ざれば拒否し、行を間引いて連結しない。`external` の例示予想は `p1·p2 ≥ 0.70` なら3、そうでなく `p1 ≥ 0.65` なら2、他は1。MTP確率を採択確率と同一視しない。任意の `--trace` には `[[A,事前予想], …]` のJSONを与える。いずれも現窓の正解や経過時間を予想生成に使わないこと。

## 7. 先行例との境界

- [SpecLA](https://arxiv.org/html/2607.16673v1) の確定factorの次回適用・検証との融合と、リポジトリの [SPECLA_BOLE案](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/docs/research/rx7800xt-round32-tier-sab-universal-core-2026-12-09.md#L26) がある。遅延適用そのものを新規としない。
- [ReplaySSM](https://arxiv.org/html/2610.13778v1) は確定分を有界バッファに蓄え、収まらないときに既確定分を反映する。出力専用計算で状態書込みをさらに減らせる。ここでは毎窓1枚書き、元の時間順を優先。[旧ReplaySSM設計](https://github.com/pengin0503/strata-RX7800XT/blob/9fc7b6b60ebbeb4a9f5815909fcdd0b3ef343f67/docs/research/qwen4-35b-a3b-rx7800xt-master-v7-2026-12-05.md#L117) や第3集K07の代数的な補正とは異なる。
- [TreeWY](https://arxiv.org/html/2608.20961v1) や第4集H01の三角解法、第1集G01のdelta再利用、[HybridSpec](https://arxiv.org/html/2611.04055v1) の検証長の選択とは独立。ここで選ぶのは検証の深さではなく、**まだ採択が未確定の窓内に置く唯一の仮保存位置**。外れたときの旧状態からの再生負担を正確に課金し、その累積を予測精度によらず制限する点が提案の中心。世界初を保証するものではない。
