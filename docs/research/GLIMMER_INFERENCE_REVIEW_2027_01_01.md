# Glimmer 推論の敵対的レビューと実装設計

対象は `28bcb38d2` の Glimmer 固有 GGUF 読込と native KFD＋CUDA の実行経路。以下は修正前の記録。G1 は `352c62e2d` で修正し、KFD の修正 `73d639879` と合わせて両形式で生成と Verify16 16/16 を[実機確認済み](../RX7800XT_MEASURED_LEDGER.md)。重大度 S は 10 が推論不能またはデータ損失、8〜9 が誤出力や実行失敗、5〜7 が計測や診断の欠陥。頻度 F は対象経路での遭遇見込みで、10 は確認した通常入力で必発、5 は特定構成、2 は明示的なデバッグ操作や異常時。運用統計ではない。

G1〜G6 の最初の反例を以下に示す。追加項目を含む全14件の作業順は [設計図](ENGINE_WORKER_DESIGN_2027_01_01.md)、G10〜G14 の実装手順とメモリ削減案は [native KFD の計画](../superpowers/plans/2027-01-01-strata-native.md#memory-と-round-yield-の実装単位) にまとめた。

|ID|問題|S|F|積|根拠|
|---|---|---:|---:|---:|---|
|G1|正しい層別 SWA 配列を整数として拒否|10|10|100|実機で IQ3_S が読込失敗。Q4_K_M も同じ配列を確認|
|G2|圧縮 KV を 0 B と見積もる。別の設定では固定費で過剰拒否|8|5|40|既存ホスト反例と割当コード|
|G3|短い prefill の戻り転送量を過小表示|5|6|30|実行分岐と表示式の不一致|
|G4|LM アップロードで借用したホスト領域を二重計上|6|4|24|借用 ON の容量式|
|G5|投影結果の欠落・範囲外 ID が次の入力に残り得る|9|2|18|異常時の制御フロー。実機で誤出力は未観測|
|G6|診断オプションが拒否され、同じ文字列のプロンプトは診断扱い|5|2|10|オプション拒否を再現。逆方向はコード確認|

## G1 Glimmer 固有キーの読込回帰

[実機再確認](../RX7800XT_MEASURED_LEDGER.md#2027-01-01--glimmer-g1-reproduction-linux-rocm102-headless) では IQ3_S と Q4_K_M の双方で同じ読込失敗を確認した。RX 単体の部品試験は成功。RTX は CUDA 認識まで。旧スキーマを使う一時対照ビルドはヘッダーの二重定義でコンパイルできず、実行していない。

G1 は既存の読込範囲を広げる。整数形式、キー省略、DFlash、別アーキテクチャの挙動を維持し、全モデル共通の GGUF リーダーには変更を入れない。52層と周期4は現物のテストデータで、読込の必須条件にしない。

実機で Release の `strata-glimmer-kfd` が次のエラーで停止した。

```text
[FAIL] load_from_mapped: invalid integer type for GGUF key: muse-glimmer.attention.sliding_window_pattern
```

- [glimmer_gguf_schema.hpp](../../engine/src/glimmer/glimmer_gguf_schema.hpp#L356) が無条件に整数を要求。コミット `c7b05bd69` で整数ヘルパーの他型スキップがエラーに変わり、従来偶然既定値で動いていた有効な配列も拒否するようになった。[glimmer_weight_loader.hpp](../../engine/src/glimmer/glimmer_weight_loader.hpp#L390) はマップ設定の両側で同じ検査を通る。
- ローカルの KLDQ-v4 IQ3_S・Q4_K_M の両ヘッダーで型 9 (Array)、要素型 7 (Bool)、長さ 52、全バイトが `[1,1,1,0] × 13` と一致。1 は SWA、0 は global。層 3,7,…,51 が global で [GlimmerConfig](../../engine/src/glimmer/glimmer_config.hpp#L114) と一致。DFlash のキーは別名前空間で 5 層とも SWA。
- 修正は対象キーで分岐。既存の整数周期を維持し、配列は `read_array_header` と `read_bool` で全要素を検証。物理残量を先に確認し、`block_count` との一致はメタデータ走査後に検査する。整数の共通ヘルパーを緩めない。非周期の層構成も認識と固定カーネル実行の判定を分ける。固定経路へ渡す前に整数周期または全層マスクと実際の層配置を照合。異なる構成を周期 4 に丸めない。
- [test_loader_integrity.hpp](../../engine/src/glimmer/tests/test_loader_integrity.hpp) に整数 4、実配列、キー順の反転、最後の層だけ相違、長さ 51/53、Bool 値 2、途中切断、別要素型を追加。失敗時は既存の読込結果を保持。ファイルとメモリの両方で検査する。

### 実機での再現と合格条件

RX 7800 XT は headless、画面は iGPU。開始時 RX 既使用 174 MiB、残予算 15697 MiB。RTX 3060 は PCIe 上で確認。NVML はロード中の 595.112.07 とユーザー空間 595.112.13 が不一致だが `cuInit(0)` は成功。今回の停止は CUDA の重み転送より前。swap 使用 0 B、pswpin/out は前後とも 0。

```bash
unset STRATA_DRIVE_TEMP HSA_OVERRIDE_GFX_VERSION GPU_MAX_HW_QUEUES
export STRATA_HIP_SAFE_CAP_MIB=15872
cmake --build build-kfd-native --target strata-glimmer-kfd -j 5
grep '^pswp' /proc/vmstat
cat /proc/swaps
build-kfd-native/strata-glimmer-kfd \
  --model "$HOME/muse-glimmer-1.5/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf" \
  --gpu2 cuda --ctx 4096 --max-tokens 32 --dflash2 off --bench-verify16 \
  --prompt '日本の首都はどこですか。日本語で短く答えてください。'
grep '^pswp' /proc/vmstat
cat /proc/swaps
```

確認するのはモデル読込、物理 GPU と実行レシート、出力 ID、Verify16 の一致数と反復安定性。4096 は容量で、実入力長はトークナイズ後の値を記録。固定長の生プロンプト試験とは別に `--chat` で東京と回答するか確認。Q4_K_M も同じ順で確認。終了コードだけで一致判定しない。速度・品質の採用には AGENTS.md の別ゲートを適用。

## G2〜G6 の修正単位と反例

- **G2** [KV 見積もり](../../engine/src/kfd_native/kfd_hetero_codec_kv_estimate.hpp#L73) と [各面の配置](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L2343)・[実割当](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L2703) を同じ物理レイアウトから算出。既定 OFF では 524288 の 2bit に RotG4 の範囲外 0 B を使用。ON では過去の固定費 13942 MiB を仮定し、分割後に収まる候補も落ち得る。SWA と非圧縮 global は面ごとに 256 B 揃え、合算後にページ丸め。圧縮時は hot 込みの選択済み slab を別途一度だけページ丸め。実行時の live 検査を維持。[既存反例](../../engine/src/kfd_native/tests/test_kfd_wave_abcd_ports.cpp#L3042) の合成条件で k=21 の誤承認を防ぎ、自動選択で k=28、1M で k=34。実行可能な既定配置は維持。
- **G3** [PF 表示](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L1882) は FP16 設定を直に使うが [実行](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L5331) の非 WMMA は FP32。H=4096、52 層、PF32 の FFN 戻りは 27,262,976 B、FP16 仮定では半分。最大タイルの試算と完了分を分ける。完了カウンタを prefill 前後・decode 後で差分化し、最終層省略、末尾短縮、LM 返却を含む実バイトを方向別に照合。後続の Verify16 ベンチを decode に混ぜない。
- **G4** [ピン留め予算](../../engine/src/kfd_native/hetero_execution_cost.hpp#L180) は FFN の 8 MiB と LM の全ステージを加算する。[実装](../../engine/src/kfd_native/cuda_ffn_sm86.cu#L3969) と同じ `CudaLmStageLease` から追加分だけを算出。借用条件は FFN 所有者が存続し、容量が足りる場合。ホストとデバイスは独立。H=4096、Vnv=70720、PIPE＋BORROW でホスト追加分は常駐入出力 262400 B のみ。片側だけ借用・OFF・予算境界 ±1 B を試す。
- **G5** [M1](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L4942) は範囲外でもカウンタを増やさず ID 自体は返す。行 prefill と verify は前回の結果が残る。実行前に今回書く範囲のみ未書込値へ戻し、フェンス後、分割時は両スライス検査とマージ後に `0 <= id < V` を検査。未書込、-1、V、V−1、短い末尾、Tree32 専用スロットをテスト。失敗時は次の埋め込み・KV 確定・出力公開へ進めない。
- **G6** [CLI](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L765) に `--probe-layer0` がなく、[後段](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L2762) で argv 全体を再探索する。通常の解析でフラグを一度だけ設定し、再探索を削除。`--probe-layer0` と `--prompt '--probe-layer0'` を区別する。診断成功を生成成功として記録しない。

## 2GPU のホスト照合値

基準は `28bcb38d2`。[R23](RX7800XT_RTX3060_ENGINE_ARCH_R23_2027_01_01.md) の物理スライスと転送を使う。[既存の実測](../RX7800XT_MEASURED_LEDGER.md#L236) で選んだ語彙分割と既定カーネルは維持する。以下は同じPC上のファイルのヘッダー、既存 C++ のホスト関数と割当式から得た期待値。GPU 実測と区別する。G3・G4 の H=4096 は合成テスト用。手元の本体は両方 **H=6656、I=19968、52層、V=202048**。

### G1 の実入力と G3 の転送検算

上の生プロンプトを [CLI の処理](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L1448) と同じ `GlimmerBpeTokenizer::load_from_gguf_bytes`、llama4 分割、BOS 付加で実際に符号化した。IQ3_S・Q4_K_M とも **raw 16、chat 62**。raw の先頭は 200000,174911,141719。chat は `render_direct_answer_prompt(..., kLow)` を使用。ctx=4096 は入力長ではない。

[worker の完了カウンタ](../../engine/src/kfd_native/kfd_hetero_2gpu.hpp#L841) で、FFN 処理層数 L、CUDA に実際に送る行 M、分割 LM 行 R、返送要素幅 b とする。NV H2D は `L×M×7488 + R×13312`、NV D2H は `L×M×6656×b + R×8` バイト。FFN のスケールと LM の argmax の組を含む。R は LM 非分割時0。KV のみで最終層 FFN を省く場合は L=51、R=0。AMD の GTT 読み書き量と物理 PCIe トラフィックは別に記録する。

G1 の raw コマンドで 65/35 分割、通常の行 prefill、短い LM 圧縮 OFF、Verify16 の FP16 返送、32語生成完走を仮定。次表は各区間の合計 B。1行目と4行目は `--bench-verify16` 固有である。

|処理|完了ジョブ|L / M / R / b|NV H2D|NV D2H|
|---|---:|---|---:|---:|
|[BOS 初回＋再実行](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L4948)|4|52 / 1 / 1 / 4|1,610,752|5,537,824|
|[raw prefill](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L5331)|1|52 / 16 / 16 / 4|6,443,008|22,151,296|
|初回予測後の AR|31|52 / 1 / 1 / 4|12,483,328|42,918,136|
|[Verify 初回＋11反復](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L6285)|12|52 / 16 / 16 / 2|77,316,096|132,908,544|
|プロセス全体|48|各区間の和|97,853,184|203,515,800|

生成部分は32ジョブ、18,926,336 / 65,069,432 B。全体を32で割ると検証処理の転送も生成に入る。既存の `[HETERO 2GPU RECEIPT]` は全体として維持。比較用に BOS 前後、prefill 後、decode 後、Verify 後を完了待ちの後で差分化する。実行条件が表と違えば実際の L/M/R/b から再計算。短い LM 圧縮 ON で R=1 の場合は同じ PF16 から H2D が199,680 B、D2H が120 B減る。CUDA 側の M=1 と M=16 は演算経路が異なる。ID 一致を必ず別に見る。

### G2 と G10 の実ファイルに基づく配置

[ヘッダー索引](../../tools/requant_glimmer_embd_gguf.py#L251) を読取り専用で利用。各731 tensor、FFN 3役×52層。各層の [配置順](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L2135) で行列ごとに256 B整列し、[確保単位](../../engine/src/kfd_native/kfd_driver.hpp#L553) ごとに4096 Bに切上げ。埋め込み、出力 norm、出力重みはそれぞれ別の確保。RTX は CUDA への要求バイト。実行時選択を固定する値ではない。

|対象|全重み payload B|FFN 1ブロック B|k|RX 本体重み B|RTX 本体重み B|合計と payload の差 B|
|---|---:|---:|---:|---:|---:|---:|
|IQ3_S|12,510,777,344|113,564,672|17|10,194,104,320|2,316,730,624|57,600|
|同上|12,510,777,344|113,564,672|26|9,172,119,552|3,338,812,672|154,880|
|Q4_K_M|16,921,831,680|158,439,424|20|13,366,992,896|3,554,919,680|80,896|
|同上|16,921,831,680|158,439,424|22|13,050,093,568|3,871,798,528|60,416|
|同上|16,921,831,680|158,439,424|24|12,733,235,200|4,188,677,376|80,896|

k は RTX に置く256幅ブロック数。Q6_K head の1行は5,460 B、RTX の70,720行は386,131,200 B。上表に含む。RX の `total_weight_bytes` と比較する時は drafter、KV、scratch を足さない。RTX の `nv_vram_used_bytes()` と比較する時は FFN scratch と LM 常駐作業領域を足す。CUDA の context・graph・アロケータや他プロセスはこの値に含まれない。

[圧縮 KV 関数](../../engine/src/kfd_native/kfd_hetero_codec_kv_estimate.hpp#L22) に cold=true、2bit、上限15,697 MiB を与えた。524,288で旧予測0 B、実レイアウト1,005,628,416 B。1,048,576で旧予測0 B、実レイアウト1,987,095,552 B、現行 opt-in の固定費込み判定は拒否。これは個別の費用判定で、1Mの実機動作は未確認。短い prompt のときは [live_bound と fp16_limit](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L1469) を先に求める。ctx を増やすだけでは cold に入らない。

### G4 の借用と同時生存

[CUDA LM の物理計画](../../engine/src/kfd_native/cuda_lm_execution.hpp#L17) と [既存の借用判定](../../engine/src/kfd_native/cuda_ffn_sm86.cu#L3969) に実寸を入力。常駐は host 426,240 B、device 387,123,200 B（うち重み386,131,200 B）。FFN ステージが host 8 MiB、device 4 MiB とも存続する場合の LM 追加額は次の通り。

|PIPE|BORROW|host 追加 B（常駐含む）|device 一時追加 B|
|---|---|---:|---:|
|OFF|OFF または ON|22,790,400|22,364,160|
|ON|OFF|8,812,800|4,193,280|
|ON|ON|426,240|0|

`STRATA_CUDA_SM86_LM_STAGE_PIPE=1` と `STRATA_CUDA_SM86_LM_BORROW_STAGE=1` は独立。PIPE OFF の1枠は既存容量を超える。PIPE ON の1枠は8行単位で4,193,280 B。片側だけ借りる条件もテストする。ホストの節約は8,386,560 B。device 側は [reserve_nv](../../engine/src/kfd_native/hetero_lm_partition.hpp#L32) の32 MiBの下限内にあるので、この差がそのまま配置余力になるとは限らない。

CUDA batch=64 の FFN host 分は16,162,816 B（upload 8 MiB 込み）。[GTT](../../engine/src/kfd_native/kfd_hetero_2gpu.hpp#L407) の幅512は通常34,942,976 B、compact 21,311,488 B。出力の FP16 と FP32 は同じ場所。既に確保済みの SDMA staging と、現在の空き RAM から見た今後の追加分を分ける。FFN upload は `start_worker → finalize_uploads`、通常の RX repack 用128 MiBは cpp 2631、SDMA2枠は2327または2661まで。KV は2703から。解放済みの領域を後段へ持ち越さず、解放失敗時は所有者を残す。

### G2 の実寸反例と対照

[既存の native_lm_decision](../../engine/src/kfd_native/hetero_lm_partition.hpp#L153) をホストから直接呼んだ。容量は再現用の固定入力で、今の空き容量を示すものではない。RX 15,697 MiB、RTX free 11,000 MiB、追加 pin 枠128 MiB。CUDA batch=64、k 自動、FP16 戻り、legacy 131328、joint OFF、GEN3 cost OFF、LM split 可。2bit cold、SWA 2112行（2048+64）、非 FFN・非 LM は IQ3_S 2,549,553,152 B、Q4_K_M 3,460,376,576 B。`sum_non_ffn_bytes` は埋め込みだけページ切上げ後の容量を使う。元の577,857,280 Bと756,467,712 Bに各2,304 Bと2,048 B加算。残りはこの段階では payload を使う。残りの既存仮定は scratch 260 MiB、DFlash tree のとき既定 draft は1,951,089,056 B。比較で変更した入力は global KV の費用だけ。

|本体と実行|524288 旧→実レイアウト|1048576 旧→実レイアウト|
|---|---:|---:|
|Q4_K_M、tree|k=20 → 23|k=20 → 29|
|Q4_K_M、AR|20 → 20|20 → 20|
|IQ3_S、tree|17 → 17|17 → 17|
|IQ3_S、AR|26 → 26|26 → 26|

1M の右辺は opt-in の固定費による途中拒否を切り離し、選択済み slab 費用を直接 planner に渡した結果。Q4_K_M tree の k=20 は **最低でも17,309,338,624 B**。内訳は本体13,366,992,896、draft 重み1,870,905,344、SWA 84,344,832、global 1,987,095,552。上限16,459,497,472 Bを849,841,152 B超える。ここには作業領域すら含めていない。k=29 が実機で通る保証はない。上限や k を固定せずこの4対照を使う。前回の合成例 k=28/34 は別入力。

### G10〜G11 の DFlash 重み

[現行の見積り](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L1795) はファイルサイズ＋64または160 MiB。[実割当](../../engine/src/kfd_native/kfd_df2_speculative.hpp#L360) は81 tensor の各役割と変換で決まる。次の3ファイルは本体と別の draft。上表の本体 Q4_K_M と混同しない。

|draft ファイル末尾|現在の総概算 B|重みの元 payload B|変換・ページ整列後の重みだけ B|
|---|---:|---:|---:|
|既定 INT4-Q4_K|1,951,089,056|1,870,902,272|1,870,905,344|
|DFlash2-Q8_0|3,127,291,072|2,946,440,192|3,043,426,304|
|DFlash2-Q4_K_M|1,712,766,144|1,632,578,560|1,781,288,960（対応拡張後の試算）|

- 2個の selector 表は各 `[256,202048]`。BF16 常駐は各103,448,576 B。各Q8_0は54,957,056 B、各Q4_Kは29,094,912 Bから展開。最後の行は重みだけで概算より68,522,816 B大きい。現行では下記の4行列が未接続なので、実行時に発生した OOM ではない。
- 既定 draft、Tree16、`live_bound>=2064`、shortlist=49152、通常の64分割、scratch 再利用 OFF、tap 借用なし、タイル地図なしの対照。cpp ではなく [build_ibs](../../engine/src/kfd_native/kfd_df2_speculative.hpp#L696) の各 VRAM 確保をページ丸めすると、追加分は51,724,288 B。ring は2064×20,480 B。重み込み1,922,629,632 B。地図ありなら12,288 B追加。ACE キュー、HSACO、主モデルが所有する tap、GTT、静的 kernarg 移設は別集計。serve の借用時は `workspace.used` が ring 余裕へ再配分されるため、借用量の単純減算はしない。
- [Df2MatrixLayout::upload](../../engine/src/kfd_native/kfd_df2_wave_bc.hpp#L817) に実際の型と次元を入力。DFlash2-Q4_K_M の `blk.{2,4}.attn_v.weight` は [6656,1024]、`blk.{2,4}.ffn_down.weight` は [19968,6656]。いずれも Q6_K。現状は BF16 conversion の OFF/ON 両方でこの4行列が Invalid。Q4_K selector は同じ切替で Invalid → ExpandBf16。既定 draft ではこの問題は発生しない。

### G12 の日本語・評価入力と候補の範囲

[計測器の標準入力](../../tools/kfd_unified_bench.py#L1374) と [元データ](../bench-results/kfd-depth-20261224/results.json) を上の tokenizer で処理した。先頭 BOS を含め、chat のテンプレートは CLI と同じ。ID は便宜的に [131328,200000) のみを数えた。特殊語領域を別に数えるための観測用区分である。

|入力順|実入力長|範囲内の出現数|
|---|---|---|
|r0〜r3|51,88,33,63|2,0,0,0|
|c0〜c5|87,84,80,97,134,79|4,1,1,3,1,1|
|日本語の例 raw / chat|16,62|2,3|

両本体でこの表の数値は一致。[実装](../../engine/src/kfd_native/strata_glimmer_kfd.cpp#L2624) では `lm_v_amd` が [V_out_w_](../../engine/src/kfd_native/kfd_df2_speculative.hpp#L314) になり、[draft_tiles](../../engine/src/kfd_native/kfd_df2_wave_bc.hpp#L206) は `id < vocab` だけを選ぶ。65/35分割時に shortlist=0 としても V_draft は131328。分割なしでは202048。既存関数に [BOS,131327,131328,150000,202047] を渡すと 49152 語の地図でも、先頭の通常 ID だけが分割時に残り、非分割時は4件すべて残る。

これはニューラル提案で選べる範囲の差。target は両側の全語彙を検証し、履歴提案も別に存在する。7/10 は入力の観測で、出力の失敗率や速度損失ではない。[既存のタイル実験](../bench-results/kfd-history-vocabulary-20261225/README.md#L57) の21件も連続49152語の外という集計で、131328以上の件数には転用できない。
