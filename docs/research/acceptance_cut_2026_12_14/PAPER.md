# Acceptance-Cut State: Copy-Free Commit for Finite Histories and Grouped Sparse Indexes

**研究草稿・CPU参照実装。** 対象は現行Swift / RX 7800 XTの直線型投機検証。エンジンには未接続。査読済み・先行例なし・実機速度向上のいずれも主張しない。基準 [`99b31a5`](https://github.com/pengin0503/strata-RX7800XT/tree/99b31a594210220a163d56d7bc84258566e67b0c)。

## Abstract

In hybrid speculative decoding, a single accepted prefix may be reflected by separate state updates: sliding feature histories are copied, while a pooled sparse index restores its boundary and replays candidate rows. We propose **Acceptance-Cut State (ACS)**, a representation in which the accepted position controls both state views. A fixed-capacity feature tape stores candidate rows at their final physical addresses; complete index groups are built eagerly but are visible only when their right boundary lies inside the selected prefix. The unfinished group is represented by a virtual sentinel, not by a physical overwrite. Under a single-writer lease for a linear speculative window, committing these views requires no row copies or index replay. We prove equivalence at the data-structure interface and a tight slot bound under an opaque-row storage model, and supply a runnable reference model. In 75,076 synthetic transactions we checked 717,723 accepted and speculative views against independent materialization. This is not a GPU throughput or full-model equivalence result.

## 1. 動機と貢献

前回の「PLEの9行snapshotを追出しログへ」は、更新が終わったあとで旧状態を**復元する**方式だった。ACSでは発想を変え、**verifierが計算した行を初めからその最終置き場所に書き、最後に「どこまで見えるか」だけ公開する。**

組み合わせが論点。

1. **有限履歴**は固定アドレスのリングの窓として読む。候補の正規化行を保存する場所と採択後の置き場所を兼用。
2. **QSAの圧縮索引**は完成グループを一度だけ元順で計算。グループの可視範囲を同じcutの商、未完のセル数を余りで決める。論理末尾の sentinel と物理プールを分離。
3. **一貫した公開**はslot世代と単一cut。PLEだけ新しい状態を見てQSAだけ古い状態を読む途中状態を公開しない。GDNの再帰行列は今回の対象外で、既存commit完了を公開の依存にする。

リング、末尾からの参照、投機commitそのものに新規性を主張しない。論文化の仮説は、**既存verifierの出力を直接配置し、異なる型の補助状態を同じcutで確定させることで、コピーと再生を同時に外せる**こと。特に「QSA完了グループはcutで隠せる」「sentinelを物理poolに書く必要がない」は、現行Swiftのソース契約に依存する検証点。

## 2. 観測契約とアルゴリズム

`c` は次に書く絶対位置（確定済みtoken数）。最大提案幅 `W`、実際の提案数 `t≤W`、採択数 `a≤t`、PLE履歴幅 `H=9`、QSAグループ幅 `R=4`。各候補の値は通常verifierと同じ演算順で生成する。数値演算はACSで置換しない。

| 対象 | verify中 | 確定したcut `c'=c+a` で見えるもの |
|---|---|---|
| PLE | 候補行 `p` を正規化の出力として一度だけ `p mod (H+W)` に置く。各proposalは自分のcutより前のtapだけ読む。 | `[c'−H,c')` をリング越しに読む。不要な行は上書きまで放置し、readerからは到達不能。 |
| QSA indexer | グループ終端 `p mod R=R−1` で、既存の順番・丸めのままpool行を論理グループIDに書く。未完の行は `R−1+W` の短いリング。末端の入力はproducerでグループ計算して消費。 | 完成範囲 `g<floor(c'/R)` のみ。さらに実セルが `c' mod R` あれば、境界 `g=floor(c'/R)` は従来の `dead` を用いる。重み、tail加点、tie、最終セルの順は変えない。 |
| 公開 | 当該slotには一つだけwriter。各proposalの局所cutは別で、他の要求に見せない。 | 全producerと必要な既存commitの完了後に `(owner generation, c')` を一度公開。 |

`pos=0` の特殊なdeadは、初回が投機なら暫定保存し、採択範囲に0が入ったときだけ公開。それ以外は確定済みdeadを使用。QSA indexerの最後に完了したblock位置のメタデータもcutと元の位置規則から出すか、同じ公開の一部として持つ。単純なmodだけでmRoPEや別位置基準を上書きしない。

実装ABIの第一候補は **高々2つの連続出力span**。リング折返しの前後へnormalizationを直接出す。既存投機scratchを長期借用しない。まず単一slotの非pipeline直線チェーンだけ。writerや別streamのreaderを回収する前に次窓で領域を再利用しない。並行キャンセルやsnapshotは世代を検証し、必要なら既存materializeに戻す。ツリーへの拡張は未実装・未証明。

## 3. 証明

### 補題A：有限履歴の一致
全許容採択数 `0…t` を通した必要行の和集合は絶対位置の連続区間 `[c−H,c+t)`。長さは `H+t≤H+W`。この区間の異なる位置の差はリング容量未満なので、mod写像は区間内で単射。従って提案全体を書いたあとでも任意の採択cutで、基準の逐次シフトと同じ窓が得られる。棄却済みの行が物理的に残っても次の可視範囲には入らない。

**容量下界（限定付き）：** 全許容採択に対し、再計算・圧縮・外部コピー・既存値への別参照を許さず、不透明で独立した行を1行1スロットで保持する場合、和集合の `H+t` 行が必要。これはその記憶モデルにおける下界であり、実システムあらゆる圧縮方式の下界ではない。全拒否を許さない場合の下界は別。referenceでは `H+W−1` への縮小で確定状態を壊す陰性対照を含む。

### 補題B：完成グループの一致
グループ `g` は入力区間 `[Rg,R(g+1))` だけに依存する。`R(g+1)≤c'` ならすべての入力が採択prefix内なので、同じ規則で一度生成したpool行は再生した場合と同一。境界より先の投機出力は参照不可。次の窓がそのグループに到達した場合は、完成時に旧投機行を上書きしてから可視にする。未完境界は旧 `dead` と同じ実セル数・スコア規則を保持する。

### 定理：二つのビューの同時確定
補題A/Bのビューを**一つの公開cut**から構成し、データ書込みより先にcutを公開しない限り、観測される履歴と索引は同じ採択prefixの逐次結果に一致する。次の窓の開始時にも同じ不変条件が成立するため、帰納的に連続窓へ延長できる。2個のcutを別々に公開する実装にはこの定理を適用できない。これらは参照インターフェースの証明であり、既存全consumerのGPUパリティを保証するものではない。

## 4. Swiftへの接続点と止める条件

| 監査した入口 | 変更する候補 | 先に止める条件 |
|---|---|---|
| [`native_ple_postops.cu`](https://github.com/pengin0503/strata-RX7800XT/blob/99b31a594210220a163d56d7bc84258566e67b0c/engine/src/kernels/cuda/native_ple_postops.cu) と [`verify_record.inl`](https://github.com/pengin0503/strata-RX7800XT/blob/99b31a594210220a163d56d7bc84258566e67b0c/engine/src/core/verify_record.inl#L318-L366) | `history_batch_snap_kernel` 相当と行ごとのコピーを外し、既存のnormalized出力をリングのspanへ。tapの順、FP32、SILU、gateは保持。 | normの出力先がscratch前提のconsumer、channel-majorの読み方、折返しの追加起動、既存PLE prefill不具合と混ざる場合。 |
| [`native_qsa_indexer.cu::append_body`](https://github.com/pengin0503/strata-RX7800XT/blob/99b31a594210220a163d56d7bc84258566e67b0c/engine/src/kernels/cuda/native_qsa_indexer.cu#L108-L143) / [通常scorer](https://github.com/pengin0503/strata-RX7800XT/blob/99b31a594210220a163d56d7bc84258566e67b0c/engine/src/kernels/cuda/qsa_select_common.cuh#L185-L211) | pos=0・最終セル・poolの丸め契約はそのまま。実体化した `pooled[b+1]=dead` の代わりにcut依存のsentinel。 | 通常scorerでは既に `b==n_bid` がdeadを選ぶが、長文・INT8 selector・multi/slot・snapshot・debugなど他consumerを同一視しない。未監査は元の経路。 |
| [`verify_capture.inl`](https://github.com/pengin0503/strata-RX7800XT/blob/99b31a594210220a163d56d7bc84258566e67b0c/engine/src/core/verify_capture.inl#L254-L325) / [`verify_runtime.inl`](https://github.com/pengin0503/strata-RX7800XT/blob/99b31a594210220a163d56d7bc84258566e67b0c/engine/src/core/verify_runtime.inl#L225-L246) | 既存の採択件数と配列indexの異なる表現を正規化し、indexerのtail復元・再生とPLEの`copy_indexed`を対象経路だけ外す。 | 例の `n_keep−1` は配列indexで件数とは別。実際は通常 `n_keep≥1`。a=0は参照の取消境界。GDN commit自体は外さない。 |

## 5. 参照結果とトラフィックの会計

再現: `node frontier_slot.mjs`。依存、モデル、GPU不要。今回の試験はDot内のV8環境で同じソースを実行。[参照試作](frontier_slot.mjs) / [実行結果](results.json)。公平なパフォーマンス・ベンチマークではない。

| 参照試験 | 結果 |
|---|---:|
| 連続の投機→採択トランザクション | 75,076 |
| 確定・投機・途中prefixを独立oracleと照合 | 717,723、不一致0 |
| 合成scoreの選択ID（tie・符号0・非有限を含む） | 11,520、不一致0 |
| 1行足りないリングの陰性対照 | 289/289で破綻 |
| reset後に古いticketでcommitする対照 | 768/768拒否 |

QSA数値部は**合成の順序付きFP32平均と簡易score**。実エンジンのRMS/RoPE、全score/選択、サンプリング、GPUの競合やFMAは再現していない。Scorerの部分末尾を実際より単純化しているため、実選択IDの同等性は未判定。PLE行は不透明wordとして扱い、float payloadの計算には触れない。

代表計算は `H=9,T=W=3,2048×4 のFP32行=32 KiB`。通常のnormalized行の生成書込み、読出しや同期は全列から除く。

| 操作 | snapshot＋履歴commit | 追出しjournal＋履歴commit | ACS・コピー対応ABI | ACS・直接span書込 |
|---|---:|---:|---:|---:|
| proposal別snapshot／journal退避 | 864 KiB | 96 KiB | 0 | 0 |
| live履歴を窓末尾へ書く | 288 KiB | 288 KiB | 0 | 0 |
| 採択後の履歴再コピー | 288 KiB | 288 KiB | 0 | 0 |
| normalizedから別リングへ移す | 0 | 0 | 96 KiB | 0 |
| **想定補助書込み合計** | **1440 KiB** | **672 KiB** | **96 KiB** | **0** |

表はフルsnapshot経路がcommitコピーを行う場合の**論理書込み**。エンジンのすべての経路や選択形状に当てはめず、DRAM、P95、速度には換算しない。リング予約は384 KiB、基準のlive履歴と3 snapshotは1152 KiB（別用途によるarena最大や、旧canonical保存を同時に必要とする場合は別）。QSAの再生回避分は機種・採択・セル境界に依存するので表に加算しない。

## 6. 関連研究と査読で問うべきこと

- [ReplaySSM](https://arxiv.org/abs/2610.13778) と [vLLM ring trackers](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/mamba/ops/ssu_dispatch/) は既に、入力を保存しring cursorで採択を反映する。**cursorだけを貢献にしない。** ReplaySSMの主対象は再帰状態。ACSは有限特徴履歴と完成・未完のQSA索引の共同確定を対象とし、GDN再帰の再生は置き換えない。
- [TokenSpeed](https://lightseek.org/tokenspeed/design/tree-speculation) は祖先入力と初期窓でconv履歴を再構築する。したがって「履歴を全snapshotしない」「祖先入力から状態を読む」という主張は新規ではない。比較すべき狭い差は、Swiftの **PLE正規化の直接配置、物理sentinelを作らないQSA、同一cutでの無コピー確定**。
- [SpecLA](https://arxiv.org/abs/2607.16673)、[Bole](https://arxiv.org/abs/2608.01651)、[TreeWY](https://arxiv.org/abs/2608.20961) は再帰や木の検証を別方向から改善する。ACSはchain限定で競合を主張しない。[PagedAttention](https://arxiv.org/abs/2309.06180) の論理索引と物理格納の分離も先行概念。
- 著者としての確認事項：公開前に特許・実装・新着論文の追加調査、既存エンジンの同等経路を調べ表へ追記、独立した評価者に参照と実機を再実行してもらう。これらは未完。投稿は行っていない。

## 7. 実機実験計画と反証基準

1. まず小さい実カーネル基準と照合。単一slot、非pipeline、T=1/2/3/8、初回pos0、位置mod4・mod(H+W)全位相、全/部分採択・取消、停止直後、canonical export、グラフreplay。PLEのFP32 byte・QSAの完成pool/dead/ID・次出力を比較。**bit差または別slot/別世代の読出し1件で不採用**。multi/treeは別。
2. 同じSwift assets・display cap 15360 MiB・0-swap・意図しないSSD I/Oなしで [既存のA/B手順](../../SWIFT_Q4LITE_AB.md)。現行snapshot、追出しログ、ACS-コピーABI、ACS直接spanを分ける。PLEのみ/QSAのみ/共同も分ける。短文JA/Code、16K prefill、32K Needle、64K以上streamedは別。少なくとも3組の交互A/B、計測回はプロファイラなし。
3. 測る対象は機構が削るもの：history-write/read、QSA append replayとlaunch数、wrap/index算術、VGPR・scratch、HBM実byte、ms/確定token、TTFT、P95、peak VRAM/RSS。同じ採択列に固定したmicrobenchの後に通常生成。モデルの変更なしなのでKLD/Needleだけでbit判定を代用しない。
4. **負ける条件も成果として残す。** 一つのGPU対象でも、短文の効果がペア差のノイズ内、一貫したtail悪化、consumer変更が多すぎる、または直接配置に絶対必要な同期が削ったコピーを超えるなら、最適化としては見送る。論文の性能主張はRX7800XT実測ともう一つの比較条件に基づくまで空欄。
