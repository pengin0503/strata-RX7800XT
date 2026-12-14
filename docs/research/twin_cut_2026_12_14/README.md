# TwinCut：3 行の検証で、選択 KV 全体が載らなくても attention を 2 回の読出しに収める

設計・参照試作の作成: Dot内の6.3 Astra XHigh

**判定：容量の保証は成立。速度改善は未確認で、重い探索の常用は勧めない。** Swift の main QSA が INT8 KV をホストから取る場合だけの研究案。1 層・同じ要求の検証 3 行で、選ばれたページの和集合がプールを超えても、元の 64 セル chunk を壊さず **最大 2 回の resolve → copy → chunk** で処理し、最後に一度だけ従来順で merge する。演算の削減でも、物理 PCIe トランザクションが 2 回という意味でもない。

厳しい反証が二つある。

- 既存 parity テストの抽出法に寄せた合成 64 窓では全て 1,024 slots を超えたが、**行を丸ごと 1+2 に分けるだけでも全窓で転送量が下限に一致**した。探索の出番はない。
- 意図的に初期 hit を増やした合成 294 窓では、2 相の単純な価格順に対する改善は合計 **761 / 126,049 ページ（0.604%）**。しかも 3 相の価格順には **294/294 窓で転送量が負けた**。追加起動と転送量を実機で交換できる場合だけ候補に残す。

## どこで使えるか

調査基準：[rx7800xt-opt @ c5c124c0](https://github.com/pengin0503/strata-RX7800XT/tree/c5c124c0104c6b6fab636a180cce367660d464c2)。以下のパスはこの版。エンジンの変更・ビルド・GPU 実行はしていない。

- native `strata generate` の [generate.cpp:24848](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/program/generate.cpp#L24848)、または単発 serve の [同:22717](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/program/generate.cpp#L22717) が呼ぶ `ver.run(T,...)`。例は `--kv int8 --kv-resident 4096 --spec 3 --no-spec-split` を含む構成で実際に `T=3` になった窓。MTP の提案が短い、最終窓、別の検証幅、複数要求、レイヤ分割、特殊 attention は含めない。CLI フラグだけで到達を保証しない。
- [verify_record.inl:28–65](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/core/verify_record.inl#L28-L65) の `!batch_rec_ && G==1`、`n=te-tb=3` が条件。`--spec-split` の 2+1 は **検証器全体**を分ける別経路。[verify_record_qsa.inl:579–605](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/core/verify_record_qsa.inl#L579-L605) の通常の一括 resolve と `qsa_decode_attn_batch` の間を対象にする。同ファイル [146–175](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/core/verify_record_qsa.inl#L146-L175) の `ntok * max_pages_per_q` ガードは `batch_rec_ && batch_qsa_stream_opt_on()` の複数 slot 用。単発のガードではない。既存実行で overflow が実際に発生したという報告ではない。
- [layer_qsa_kv.inl:243–289](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/core/layer_qsa_kv.inl#L243-L289) の `kv_mode==1` のみ。`--kv-resident` は **セル数**。1 slot は 4 セルの 1 ページ。通常は要求値と 4,096 セル（環境変数で変更可）の大きい方を 4 で切り上げ、さらに 1,024 slots の床を置く。最大文脈の全ページが載れば mode 0。[kv_stream.cu:446–462](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/kernels/cuda/kv_stream.cu#L446-L462) のチェックは `RT=1024`。コメントの旧 5,120 slots は使わない。
- `--kv-resident 0` は完全常駐、32,768 **セル**なら最大 8,192 slots で 3 行の選択は収まる。通常の短文 Swift 記録、別ランタイム `engine/src/q4lite/q4_attn.cu`、drafter の mode 2 ring、cold Q4、回転・hybrid KV、デバイス間分割、変更された選択規則には効果を計上しない。native のモデル用プリセットと別実行系を混同しない。

## 2 相で必ず足りる理由

`S` は全期間使える通常 slot 数。外部が固定する slot は、両相でその正しい内容が読めるなら、固定 slot 数を容量から引き、固定ページ ID も要求集合から引く。未完了の writer や版不明の固定ページは待つか中止する。ここでは **通常 S ≥ 1,024** を要求する。物理 1,024 から固定を別途引いた場合は保証対象外。通常 slot にある初期 hit は以下の保持規則に従って入替可能とする。

[QSA 形状と選択規則](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/include/strata/kernels/qsa.hpp#L113-L139) と [block selector](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/kernels/cuda/qsa_select_common.cuh#L191-L310) に合わせる。1 行は昇順・重複なしの `min(n_kv,2048+4−1)` セル。完成ページは 4 セル同一 score、同点は小さい ID が先。不完全 tail の加点、境界同点、既存選択を変更しない。全部または一部が選ばれた不完全 tail と切断された完成ページを合わせて、部分ページは高々 2。よって行あたり高々 514 ページ。64 セル chunk だけを見ると両端の切断をさらに 2 個まで数え、保守的に `(64+4×3)/4=19` ページ以下。実際の ID からも境界を確認する。

1. 1 job は **(元の行, 元の chunk)**。両 KV 頭と対応する全 query 頭を同じ相に入れる。最大 33 jobs/行、99 jobs/窓。全通常ページの和集合を `U`、その大きさを `u≤1,542` とする。`u≤S` は従来の 1 相でよい。
2. 論理ページ番号の昇順で U の前半 `floor(u/2)` を左に置く。通常ページが全て左に属する job を第 1 相 A、それ以外を第 2 相 B とする（以下 A,B は要求ページ集合も指す）。固定ページだけの job はどちらでもよい。
3. `|A|≤floor(u/2)`。各行で左右の境界をまたぐ chunk は高々 1 個。ID 列が昇順なので、右を読んだ後に左を読む chunk は現れない。境界をまたげば 1 ページ以上は右にあるため、B に余計に残る左ページは行あたり高々 18。従って **`|B|≤ceil(u/2)+3×18≤825`**。同じページを複数 chunk が参照してもこの証明は崩れない。

これは容量の証人であり、中央値切断の転送最適性でも、825 slots への設定変更の提案でもない。RT の制約は別に残る。

## 二度目に必要になるのは、共有 miss ではなく、先に捨てた hit

初期通常 resident のうち今回使うものを `H`、`h=|H|`、`M=U∖H`、`m₁=|A∖H|` とする。2 相とも各相の全要求が同時常駐するモデル。追加プール・host 直読 attention・相の途中の eviction・別データからの再計算は許さない。このとき固定の合法な分割での最小転送ページ数は

```
Δ = max(0, m₁ − (S − h))
P = |M| + Δ
```

**下界。** 新たに必要な m₁ ページに対し、空きと今回無関係な slot は合計 S−h。この差だけ B 専用の初期 hit を読む前に追い出す必要がある。A の hit を一度追い出しても A 実行時には戻す必要があり、余地は増えない。

**達成。** A を全て確保し、B 専用初期 hit を `min(|H∖A|, S−|A|)` 枚保護。残す対象以外を CLOCK の候補にする。A 読出し完了後、`A∩B` と残した B 専用 hit を保護して B を補充。`|B|≤S` なので足りる。初期 miss で両相に共通のページは A で一度だけ読む。Δ は既に A で読んだページの再読数ではない。この式は**窓内限定**で、最後に残すページや次窓の miss は最適化していない。次が A 専用ページを再度使うなら、B での入替が損になる。

## 候補の探索と、任意の 2 相分割に対する証明書

中央値より転送を減らすため、各行の job 順序を (a) 元の時系列、(b) 次の「価格」順の 2 通りで試す。3 行とも同じ規則を使う。変えるのは job の処理時刻だけで、chunk 内も merge 順も並べ替えない。

- ページ p に触れる job の個数を `d(p)` とする。各行で 4 セルは高々 2 chunk にしか現れず `1≤d≤6`。各接続に `60/d` 票ずつ与える。job ごとに総票 `v` と、初期 miss からの票 `w` を数える。価格 `w/v` 昇順、同率なら v 降順、元の行・chunk 昇順。v=0 は価格 0。端数は整数の交差積で比較可。
- B を S に収めるには `D=u−S` 枚以上について全読出しが A で完了していなければならない。この退役分を数えると `Σ_A v≥60D`。一方、A が読む各 miss の寄与は高々 60 なので `Σ_A w≤60m₁`。job を分数でも選べると緩和し、価格の安い順で 60D 票に達するまで取る。最後の job は必要な比率だけ。**その費用を 60 で割り切り上げた L は、どんな chunk 分割にも m₁ の下界**。従って `|M|+max(0,L+h−S)` に達した 2 相案は、このモデルで全分割に対して転送最適。未達の場合は最適性を主張しない。
- 各規則で各行先頭 `k₀,k₁,k₂` jobs を A、残りを B に置く。固定 `k₀,k₁` に対し B が収まる最小 k₂ が最良。以後 `|A|` と `m₁` は非減少だからで、A が収まらなければその組は捨てる。k₁ を増やすと必要な k₂ は非増加。よって k₀ ごとに k₂ を上限から下げるだけで、全 `34³=39,304` 通りの最良解と一致。試作のカウントは境界判定と最終候補判定を分け、各規則で最大 `34×(33+34+34)=3,434` 回。同一 m₁ では規則 (a) 優先、次に切断位置の辞書順。
- (a) に中央値と全ての行単位 2 分割、(b) にグローバル価格順の全 prefix が含まれるため、合法なこれらより転送量は悪化しない。実行時間は別。安い候補が既に下界ならそこで探索不要。**最初に試すのは「1 相可否 → 全行単位の 6 分割 → 中央値」**。価格順や探索の追加は、下界との残差で最大節約量が計画費を払える場合だけ。試作は検算用に両規則を最後まで走らせる。

## エンジンに移すなら守る境界

1. 同一要求・同一層・同一世代で、3 行の KV append（host の正本と既存 resident の両方）、選択、先行の他 reader / copy が完了してから map を固定する。既存の `mjoin_`、`pjoin_`、`qbr` の依存を保つ。`page_table=-2` は予約中で hit ではない。未完了、重複 slot、stale epoch、host 正本なし、固定領域不足なら開始しない。拒否・巻戻し・復元後は live 長、step、版を再取得し、過去の最大長や前窓の plan を再生しない。境界の 4 セルは丸ごと転送するが、各行はその行で選ばれた有効 ID だけを読む。
2. [KvStreamMap](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/include/strata/kernels/kv_stream.hpp#L69-L94) と [resolve_body](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/kernels/cuda/kv_stream.cu#L143-L253) を前提に、相ごとに独立の stamp を使う。両相の保護を単に同じ epoch で合算しない。B のために残す初期 hit を A の前に保護し、B では共有ページを再 stamp。参照カウンタは必要ページと将来用保護を区別。[sink/recent](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/include/strata/kernels/kv_hot_window.hpp#L35-L53) は通常の CLOCK では最初の 2 周だけの軟保護。全行の現在の最大 live で判定し、3 周目には未使用候補にできる。一方 hard 予約と当相の必要ページは最後まで候補外。保持する hit が複数なら hot を優先できるが、通常 CLOCK と最終状態が一致する保証はない。
3. 相ごとに独自の一意なページ要求を使う。これは現行 resolver に全 ID を二度渡す案ではない。途中の chunk だけを実行する場合、既存の「直前セルと同じページなら省略」をそのまま使うと、前 chunk が別相のとき取り漏らす。map の書換えだけでは読出し禁止。copy 完了後に reader を解放し、両 KV 頭の **全 reader 完了後** に A 専用 slot を B に再利用。つねに host の正本を保持し、失敗時は drain・map リセット後の合法な行別再実行、または明示的な失敗。容量外の一括処理を fallback にしない。
4. [chunk 本体](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh#L344-L505) の `blockIdx.z=q`、`blockIdx.y=kvh`、`blockIdx.x=c` を維持。例えば同じ固定 grid を 2 回出し、担当外 CTA だけ入口で return。担当時は元の step・選択幅・FMA 順・命令選択・stride・`slot=kvh*n_chunks+c` を維持する。選択幅より後の空 chunk も一度だけ `m=-FLT_MAX,l=0` を書く。全 chunk が完成した後だけ [元の merge](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/kernels/cuda/qsa_decode_attn.cu#L111-L149) または同じ設定の v2 を一度実行し、以後の gate は移動しない。相ごとの softmax を合成せず、価格順にも加算しない。FP32 で `(2²⁴−2²⁴)+1=1` だが `(2²⁴+1)−2²⁴=0`。既存の `chunks_only` は相マスクを持たず、そのままでは使えない。

## 参照実験

Python 3.10 以降、標準ライブラリのみ。リポジトリ外の一時ディレクトリに出力して比較する。最適化オプション `-O` は使用不可。

```sh
python3 -B twin_cut.py > /tmp/twin-cut-check.json
cmp /tmp/twin-cut-check.json result.json
# 公開ヘッダーを手元で照合する場合（先頭 2,048 B だけのファイルでも可）
python3 -B twin_cut.py --header /path/to/prefix.bin > /tmp/twin-cut-header.json
cmp /tmp/twin-cut-header.json result.json
```

公開 [OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/tree/6e756eda6afacf513878395e435ba72364288f1d) の `Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`、revision `6e756eda6afacf513878395e435ba72364288f1d`、先頭 2,048 B の SHA256 `434010215b25dd7a98171ce44de15e9c4310657b960e44d0d73d42511735f6c7` を照合。41 層から nextn 1 層を除く 40 層で QSA 10 層、Q/KV 頭 16/2、head dim 256、indexer 4×128、top-k 2,048、圧縮比 4。**実データは形状のみ**。実機の選択 ID、cache hit、draft 受理率は入手していない。GGUF の重み・要求データは同梱しない。

転送量は 1 層・1 窓の **host から読み出す INT8 ページ数**。1 枚は 4 セル × 2 頭 × K/V 2 面 × (256 コード + 4 個の FP16 scale) = **4,224 B**（[kv_block_bytes](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/kernels/cuda/kv_stream.cu#L413-L420)）。PCIe の実測バイト数ではない。全方式とも各相で必要なページを全て pin、非要求ページは残り相で最も早く使うものを優先して保持。単位サイズなら、近く使うページを遠く使うページの代わりに残しても、最初の再使用時まで損をしない交換論法による。初期状態を同じにし、3 行の実行順 6 通り・行を分けない 2 相の全 6 通りはそれぞれ最良を採る。現行 CLOCK の再現ではなく、手強い比較対象としての窓内オフライン最適 victim である。

|合成窓 (S=1,024)|u / h|一括に必要な転送¹|行単位2相|中央値2相|単純価格2相|TwinCut / 全2相下界|行単位3相|単純価格3相|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|cold_interleaved|1540 / 0|1540|不可|1540|1540|1540 / 1540|1540|1540|
|mixed_full|1540 / 1024|516|不可|768|633|633 / 626|677|530|
|warm_center|1540 / 1024|516|不可|774|516|516 / 516|687|516|
|row0_warm|1540 / 1024|516|不可|781|520|520 / 517|516|516|
|skew_6_3_4|1369 / 1024|345|419|554|405|381 / 370|419|349|
|cross_shared|1347 / 1024|323|440|469|358|358 / 356|440|326|
|narrow_overflow|1099 / 1024|75|106|109|75|75 / 75|106|75|

¹ この表の全例で S=1,024 の一括は不合法。比較の一括だけは **1,542 slots に増やして初期 hit を同じにした**値で、実運用では大きいプールが次の窓でさらに有利になりうる。単純価格 2 相は全行をまとめて価格順に取り、残りが S に収まる最小 prefix 長 k で分ける。3 相はその prefix をさらに `max(1,floor(k/4))` で切る。これは固定ヒューリスティックで 3 相の最適解ではない。

- `mixed_full` は価格順で各行から 8/14/12 jobs を前半へ。A/B 必要 542/1,023 枚、共有 25 枚のうち初期 miss は 6 枚。初期 hit を 117 枚失い、117+516=633 枚、2,673,792 B。3 相の 530 枚に勝つには、余分な 103 枚（435,072 B）の転送時間と計画費差を、1 相減の実効節約で払う必要がある。`extra_capacity` は同じ ID と hit で 1,542 slots に増やし一括 516 枚。両者のオペランド列は一致。
- `skew_grid` は行 0/1 の共有間隔 6 通り × 行 0/2 の hit 間隔 7×7 通り。全 294 窓で TwinCut 125,288 枚、任意 2 相下界の和 123,230 枚、個別の下界達成 7 窓。単純価格 2 相より小 204 / 同 90、行単位 2 相より全窓で小。単純価格 3 相は 115,669 枚。表の `skew_6_3_4` は **単純価格 2 相との差が最大の例を選んだもの**で、典型値ではない。平均差は 2.59 枚（約 10.9 kB）しかない。
- `parity_shape_proxy` は [kv_stream_parity.cpp:96–115](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/kernels/kv_stream_parity.cpp#L96-L115) の全域と直近 2,048 完成ページを半々に抽出する形を再構成。乱数器は別、直前の独立 1 行だけを resident とし、8,192 / 16,384 / 39,996 / 131,072 付近の各 16 窓。**行単位 2 相、行単位 3 相、TwinCut 全て計 73,747 枚。** 局所性や人気度を実モデルから推定したものではなく、各文脈長で実機実行できるとの主張でもない。
- 別に、4 ページ・2 slots の全 14,641 組で 3 相の victim 選択を全状態 DP と照合。合法 2 相延べ 15,204 組で式と下界を確認。実寸 3 例 × 2 規則で各 39,304 切断の総当たりと探索結果が一致。物理 1,028 から tail・sink 等 4 枚を固定した例、幅 63/64/65 で空 190 個、初期 hit 全て、予約過多・alias・重複 ID・未来 ID の拒否も検査。試作が比較するのは **ページ表を経由した行・chunk・KV 頭ごとの整数オペランド順序と一意な出力先**。タグは固定世代の模擬値であり、実際の INT8 復号、数値出力、競合、HIP graph の bit 一致の証明ではない。

実トレース用：`python3 -B twin_cut.py --trace window.json`。JSON に `live`（連続 3 行の n_kv）、`rows`（各行の有効な昇順セル ID 全列）、`resident`（初期通常 **論理ページ** ID）、必要なら `physical`（物理 slot 数）、`hard`（固定論理ページ ID、resident とは排他）を入れる。ホストと slot の byte 一致・版・完了フェンスは採取側の前提。別途 `--prefill FILE --record 0 --row 0` は [STRATA_QSA_DUMP](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/engine/src/prefill/prefill_run_qsa.inl#L235-L264) の 3 行を **cold 開始の prefill 代理例**として読む。little-endian int32、cap 2,051、番号は 0 始まり、step 付き記録には `--steps` が必須。decode hit の推定には使わない。

## 実装予算と棄却条件

- 1,542 → 1,024 slots で 10 層分の pool payload 差は **21,880,320 B（20.87 MiB）**、別に map の 5 本の int32 配列差が 103,600 B。これは保守的な 3×514 との比較に限る。既に 1,024 slots の合法な行別処理からの容量削減は **0**。物理確保の丸めや peak 差は未測定。host 正本は減らず 32,768 セルなら 10 層で 346,030,080 B、131,072 セルなら 1,384,120,320 B が INT8 KV 本体だけで要る。
- 既存 `cap=2051` の attention scratch は 3 行で `3×(33×16×258+64)×4 = 1,635,456 B`。同じ領域を使い、B が A の結果を上書きしない。別に U を密な番号へ写し、49 個の uint32 で 1 集合。1 規則ずつ使い回す前後表だけで `2×3×34×49×4=39,984 B`。ページ ID 6,168 B、次数 1,542 B、miss mask 196 B、99 jobs の接続先を uint16 で最大 3,762 B、価格・順序・保護・走査用領域や整列も必要。LDS に詰めて占有率が保てるとは仮定しない。HIP 試験案では同時実行のない層間で再利用する固定アドレスの専用領域を **128 KiB 以下/同時窓** に制限。CPU 参照の Python オブジェクトサイズとは別。
- 既存一括は resolve 1 CTA×1,024 threads、HIP copy 120 CTA×128、chunk 33×2×3=198 CTA、merge 16×3=48 CTA。2 相固定 grid 案は少なくとも計画処理と resolve/copy/chunk 各 1 起動増、chunk 396 CTA 中 198 個が担当外。行別 3 相は 1 行用 grid を使えば計 198 CTA で済みうる。graph では不要ノードの空実行も費用。解決用 CAS・CLOCK 探索・global scratch traffic・同期待ち・後続 expert 転送との競合を全て含める。
- **採否の順序**：まず 32K/64K/128K のうちメモリ内で成立する長さで、JA・コード・混在の各 1,000 検証窓以上から有効な 3 行窓を採取。対象外の割合も報告。行単位 2 相が全窓で下界に達したら価格探索は棄却。候補ごとに転送差 × 4,224 B を同一機の実効帯域で時間換算し、計画と余分な起動・待機がその差に負けるなら棄却。3 相が少ない転送で実時間も勝てば 3 相を採る。必要な容量が既にある場合は一括を必ず比較に入れる。
- 実装するなら Linux / RX 7800 XT gfx1101 / Ryzen 9700X、同じクロック・同じ ID・受理列で A/B を交互に最低 10 組。合法かつ最速の同容量対照に対し、対象窓の resolve 開始前の計画から merge 完了までの中央値 **5% 以上短縮**、P95 と全体の token 当たり時間は悪化なし、P99 悪化 2% 以内が採用条件。速度を目的に本線へ入れるにはさらに全体 token 当たり中央値 **1% 以上短縮**。窓ごとの結果だけを足し合わせない。
- 全 ID・読出し byte・partial・最終出力・採択列の差、未完了 slot 再利用、overflow、未解放予約、復帰後の stale 読みのいずれか 1 件で不採用。tail 0–3、全棄却・部分採択・EOS・復元・graph 再生・全 hot を含める。Needle 3/3、既存品質ゲートも維持。VRAM peak 15,360 MiB 以下、RAM 32 GB 内、swap 0、SSD spill 0。PLE Q8_0 direct 以外の新しいディスク退避は認めない。

## 先行例との境界

- [HiSparse 原論文](https://arxiv.org/html/2608.07009v1) は host 正本、小容量 GPU cache、選択分の復元。[vLLM HiSparse の speculative decoding](https://docs.vllm.ai/en/latest/design/hisparse/) は同じ要求の全検証行の和集合を 1 回で解決し、共同利用する hot row の早期 eviction を防ぐ。そこまでを新規とはしない。ここでは **その和集合が載らないときの合法な分割と、前半で失う後半初期 hit の費用**を扱う。
- [FlashInfer](https://arxiv.org/html/2501.01005v1) の分割仕事・部分出力・graph 用 workspace、[AVSG](https://arxiv.org/abs/2609.37538) の step 間再利用、[PulseInfer](https://arxiv.org/abs/2609.34555) の I/O と層スケジューリング、[file-bundle caching](https://escholarship.org/uc/item/1tg4q2hn) の同時要求という発想も先行する。新しさの主張は、Swift の昇順選択から導く 2 相容量保証、固定分割の式、任意 2 相への分数下界と行別切断探索の組合せに限定する。世界初の保証はしない。
- リポジトリ [第1集](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/docs/research/SWIFT_ASTRA_OPTIMIZATION_DESIGN_2026_12_14.md) K02/K04/K05/K06 は prefill 選択転送・層別割当・lookup 重複・少数 miss。[第3集](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/docs/research/SWIFT_ASTRA_EXTERNAL_METHODS_WAVE3_2026_12_14.md) G07 は異なる slot の空 chunk 省略、K05/K06 は層間先読みと CPU 部分 attention。[第4集](https://github.com/pengin0503/strata-RX7800XT/blob/c5c124c0104c6b6fab636a180cce367660d464c2/docs/research/SWIFT_ASTRA_EXTERNAL_METHODS_WAVE4_2026_12_14.md) K05/K07/K08 は別 slot の共通読出し・CLOCK 寿命・prefill 引継ぎ。本案は 1 要求の 3 行、同一層で全 job を計算し、空 chunk が全くなくても成立する。既存の重複 miss 一回化や CLOCK だけを改善量に数えない。
