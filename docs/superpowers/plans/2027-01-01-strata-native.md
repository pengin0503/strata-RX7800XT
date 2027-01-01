# Glimmer ローダーと native KFD Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 実機で読込を止める回帰を取り除き、配置・射影・CLI の成立条件を実際の実行と揃える。

**Architecture:** GGUF の認識と固定グラフの適用を分ける。配置は実際の所有者と実行された転送で計算し、完了した語だけを次の入力に渡す。

**Tech Stack:** C++、KFD、CUDA sm_86、Python CLI preflight

**Spec:** [推論エンジンの設計と作業分担](../../research/ENGINE_WORKER_DESIGN_2027_01_01.md)

## Global Constraints

- [AGENTS.md](../../../AGENTS.md) に従い RX gfx1101 と RTX sm_86 の `--gpu2` を維持。swap と意図しない SSD 退避は 0 B。
- 既定の高速経路を保つ。新たな高速化の採用条件は ΔKLD ≤ 0.005（上限 0.006）、Needle 3/3、安定性、同条件の実機改善。
- 行番号は `28bcb38d2`。関数と条件で再定位する。テスト名と追加インターフェースは設計案。既存の同等処理を優先し、単体試験用に本体の判定を複製しない。

## Review Focus

- G1　block_count が後に出る順序でも受理し、最後の1層だけ違う配列は固定配置に渡さない。
- G2　非圧縮の既存合法な配置を残し、圧縮 hot 領域は一度だけ数える。
- G3　最終層省略・末尾の短いタイルでは実行した行だけを計上。
- G4　host だけ借用可能な場合は device の追加分を落とさない。
- G9　モード省略時のモデル指定と serve の既定 tree は維持。

## 変更範囲と検証コマンド

まず [G1 の実データと実機コマンド](../../research/GLIMMER_INFERENCE_REVIEW_2027_01_01.md) を参照。GL は `engine/src/glimmer/tests/test_loader_integrity.hpp`、KF は `engine/src/kfd_native/tests/test_kfd_wave_abcd_ports.cpp`、CLI は `engine/src/kfd_native/tests/test_cli_preflight.py`。以下の cpp 行番号は `engine/src/kfd_native/strata_glimmer_kfd.cpp`。CLI は常に一時ファイルと事前検査のみで試す。

リポジトリ直下で各記号のコマンドを実行する。既存ビルドを再利用する。

```bash
# GL
cmake --build build-glimmer-ninja --target glimmer_test_suite -j 4 && build-glimmer-ninja/glimmer_test_suite
# KF
cmake --build build-kfd-native --target test_kfd_wave_abcd_ports -j 4 && build-kfd-native/test_kfd_wave_abcd_ports
# CLI
cmake --build build-kfd-native --target strata-glimmer-kfd -j 4 && python3 -B engine/src/kfd_native/tests/test_cli_preflight.py build-kfd-native/strata-glimmer-kfd
```

---

### G1　正しい層別 SWA 配列を整数として拒否　10×10=100

[修正と実機確認済み](../../RX7800XT_MEASURED_LEDGER.md)。以下は回帰時の照合用。

実機で IQ3_S の読込失敗を確認。`engine/src/glimmer/glimmer_gguf_schema.hpp:356`、`glimmer_weight_loader.hpp:390`、`glimmer_config.hpp:114`。

- [ ] `GL` の `swa_pattern_bool_array` に反例を追加。`muse-glimmer.attention.sliding_window_pattern` の型9、要素型7、長さ52、`[1,1,1,0]×13` を file/memory 両方で読む。現状 invalid integer type。実ヘッダーは IQ3_S と Q4_K_M で同じ。
- [ ] 修正前に `GL` で上記の差を確認。block_count が後に出る順序でも受理し、最後の1層だけ違う配列は固定配置に渡さない。 この対照も追加する。
- [ ] G1 で触るのは Glimmer 固有の対象キーとそのテスト。共有の gguf_reader、モデル一覧、選択条件は変更しない。キー省略時と整数周期は現状を保ち、Bool 配列の分岐を追加。`read_array_header` 後に残量を検査し `read_bool` で読む。走査後に層数を照合。保持したマスクを固定グラフ側の層配置と照合。層配置は実行計画の情報であり、ファイルの読込条件にしない。共有整数検査は維持。
- [ ] `GL` を再実行。整数4と実配列は同じ13個の global 層。52 は実例。層数を変えた整合する配列も認識し、52や周期4を読込の固定条件にしない。層数との矛盾・値2・途中切断は不正な配列の対照。キーなし・既存整数・DFlash は以前の結果を維持。CLI を再ビルドし、実機はリンク先の生成・Verify16 を別判定。
- [ ] 差分とテスト結果を確認し、G1 の関連ファイルだけをコミット単位にする。

### G2　圧縮 KV の見積りが0または固定費で過大　8×5=40

既存ホスト反例と静的追跡。`kfd_hetero_codec_kv_estimate.hpp:73`、cpp 2343、KF 3042。

- [ ] `KF` の `codec_layout_matches_owner` に反例を追加。ctx=524288・2bit の既定で範囲外 RotG4 の0 Bが有効に見える。ON の固定13942 MiB は分割後の費用を反映しない。既存 fixture の helper と実際の選択入口の両方を通す。
- [ ] 修正前に `KF` で上記の差を確認。非圧縮の既存合法な配置を残し、圧縮 hot 領域は一度だけ数える。 この対照も追加する。
- [ ] 割当と見積りに同じ物理レイアウトを渡す。SWA と非圧縮面は各256 B揃え後に所有単位でページ丸め。圧縮 slab は hot 込みで別途丸める。非対応と0 Bを分け live 検査を残す。
- [ ] `KF` を再実行。合成条件で k=21 を誤承認せず自動選択28、1Mでは34。これは当該条件の期待値で固定上限にしない。
- [ ] 差分とテスト結果を確認し、G2 の関連ファイルだけをコミット単位にする。

### G3　短い prefill の実転送を半分と表示　5×6=30

静的追跡。cpp 1882,5331。

- [ ] `KF` の `prefill_return_wire_bytes` に反例を追加。H=4096、52層全て転送する PF32。非 WMMA の FP32 戻りは `32*4096*52*4=27262976` B。設定だけ見ると半分。
- [ ] 修正前に `KF` で上記の差を確認。最終層省略・末尾の短いタイルでは実行した行だけを計上。 この対照も追加する。
- [ ] 選択済み wire と転送完了時のカウンタを使い、prefill 前後と decode 後で差分を取る。FFN と LM、両方向、最大タイル予測と実績を分ける。
- [ ] `KF` を再実行。全層の合成例で期待値に一致。WMMA FP16 は半分。後続 Verify16 を decode に含めない。
- [ ] 差分とテスト結果を確認し、G3 の関連ファイルだけをコミット単位にする。

### G4　借用した LM ステージの二重計上　6×4=24

静的追跡。`hetero_execution_cost.hpp:180`、`cuda_ffn_sm86.cu:3969`。

- [ ] `KF` の `borrowed_lm_stage_increment` に反例を追加。H=4096、Vnv=70720、PIPE＋BORROW。FFN の8 MiBと借用した LM ステージ全量が同時に加算される条件を作る。
- [ ] 修正前に `KF` で上記の差を確認。host だけ借用可能な場合は device の追加分を落とさない。 この対照も追加する。
- [ ] `CudaLmStageLease` の実条件と生存期間を使い、所有者別に新規確保分だけを返す。FFN 所有者が先に消えるなら借用不可。
- [ ] `KF` を再実行。host の追加常駐分は262400 B。片側借用・両方・OFF、容量境界±1 B で実際の確保と一致。
- [ ] 差分とテスト結果を確認し、G4 の関連ファイルだけをコミット単位にする。

### G9　明示 OFF がモデル引数の順で反転　6×4=24

CLI で再現。cpp 682–695,816,824。

- [ ] `CLI` の `dflash_mode_is_order_independent` に反例を追加。`--ctx 1 --max-tokens 2 --skip-repack` に `--dflash2 off --dflash2-model X` を付けると drafter エラー、逆順なら ctx エラー。両方とも GPU 前に終了。
- [ ] 修正前に `CLI` で上記の差を確認。モード省略時のモデル指定と serve の既定 tree は維持。 この対照も追加する。
- [ ] パス指定はパスだけ保存し、明示モード優先で parse 後に一度だけ解決。`--dflash-model` 別名と tree/linear/tree32 フラグも同時確定。
- [ ] `CLI` を再実行。2順とも同じモードと検査結果。G8 で診断文が変更されても解決した OFF を直接検査。
- [ ] 差分とテスト結果を確認し、G9 の関連ファイルだけをコミット単位にする。

### G7　出力がプロンプト原本を上書きし得る　10×2=20

CLI の事前検査漏れを確認、破壊操作は未実施。cpp 758–761,785–809,6399–6412。

- [ ] `CLI` の `protect_prompt_file_alias` に反例を追加。一時ディレクトリの `p` に hello を保存。`--prompt-file p --dump-logits p --ctx 1 --max-tokens 2` で alias 検査を抜け ctx エラー。テストでは入力 bytes の不変も検査。
- [ ] 修正前に `CLI` で上記の差を確認。同じファイルへの hardlink と symlink も保護し、別の新規出力先は許す。 この対照も追加する。
- [ ] 実際に読んだ全入力パスを収集。dump と batch-out の両方で truncate 前に同一ファイルを検査。複数指定時にそれ以前の入力も保持。
- [ ] `CLI` を再実行。一時 fixture のみで同名・別名を出力先として全て事前拒否。モデル、draft、batch 入力の既存試験も成功。
- [ ] 差分とテスト結果を確認し、G7 の関連ファイルだけをコミット単位にする。

### G5　未書込の射影結果が次入力に残る　9×2=18

静的追跡。cpp 4942 と row prefill・verify の結果受取。

- [ ] `KF` の `projection_has_fresh_ids` に反例を追加。前ラウンドの有効 ID を残したまま今回の1行だけ書込を省く。分割 LM の片側未完了、-1、V も注入。
- [ ] 修正前に `KF` で上記の差を確認。正しい V−1 と短い末尾の未使用行は拒否しない。 この対照も追加する。
- [ ] 今回の出力範囲を投入前に未書込状態とし、完了フェンス後に各スライス、マージ後に `0<=id<V` を確認。Tree32 の別スロットを含める。
- [ ] `KF` を再実行。異常時は次の embedding、KV 確定、出力公開を行わず正常完了件数も増やさない。
- [ ] 差分とテスト結果を確認し、G5 の関連ファイルだけをコミット単位にする。

### G8　再配置を省いた重みに Tile16 を適用する可能性　9×2=18

静的追跡、物理配置の照合が必要。cpp 816,877,1556,2536–2596,6468。

- [ ] `KF` の `raw_layout_requires_matching_consumer` に反例を追加。`--dflash2 off --skip-repack`、通常の raw GGUF を想定。通常と streaming の再配置がともに無効。実行計画の各消費者が要求する物理形式を記録し raw との不一致を検出する。
- [ ] 修正前に `KF` で上記の差を確認。既に互換配置の入力と実際に raw を扱える演算まで禁止しない。 この対照も追加する。
- [ ] 個々の役割に入力と実行時の物理形式を持たせる。実消費者が不一致なら既存 raw 対応経路を選ぶか投入前に明示診断。診断のみで終了するモードを生成成功にしない。
- [ ] `KF` を再実行。実行計画の全辺で一致を確認。反例が既に別の検査で遮断されるならその検査を固定して閉じる。
- [ ] 差分とテスト結果を確認し、G8 の関連ファイルだけをコミット単位にする。

### G6　診断用フラグと本文を誤認　5×2=10

CLI 拒否を確認、逆方向は静的追跡。cpp 765,2762–2765。

- [ ] `CLI` の `probe_is_an_option` に反例を追加。`--probe-layer0` が未知オプション。`--prompt '--probe-layer0'` は後段の argv 再走査に一致する。
- [ ] 修正前に `CLI` で上記の差を確認。他のオプション値に同じ文字列があっても診断に入らない。 この対照も追加する。
- [ ] 通常の引数解析でだけ診断フラグを設定。後段の再探索を削除し分岐結果を host 試験可能にする。
- [ ] `CLI` を再実行。フラグのみ診断 true、本文のみ false。診断成功と生成成功を分ける。
- [ ] 差分とテスト結果を確認し、G6 の関連ファイルだけをコミット単位にする。

## MEMORY と ROUND-YIELD の実装単位

[実機ファイルを使った照合表](../../research/GLIMMER_INFERENCE_REVIEW_2027_01_01.md#2gpu-のホスト照合値) にバイト数と適用条件をまとめた。G1 と独立にホストで検証できる。次の KN は `engine/src/kfd_native/tests/test_kfd_native_cxx23.cpp`。KF と KN の既存試験は修正前に再ビルドして成功。以下の試験名は新規案。基準の k とメモリ予算を実行時の固定値にしない。

```bash
# KN
cmake --build build-kfd-native --target test_kfd_native_cxx23 -j 4 && build-kfd-native/test_kfd_native_cxx23
```

### G2・G3・G4 の実寸対照を既存試験に足す

- [ ] **G2**　KF の `test_port46_hetero_codec_kv_estimate` と KN の `test_generic_lm_partition` に上記4対照を足す。最初は現行の他費用を固定し、Q4_K_M＋tree で k=20 の過小評価を再現。cold 1M では旧式と現行 opt-in の双方に欠点がある。修正後は実レイアウトだけ置換した場合の 23/29、変化しない 26/17/20 を照合。後続の G10 で他費用を精密化した結合試験は、全候補の物理費用を走査した独立参照と比較する。
- [ ] **G3**　`kfd_hetero_2gpu.hpp:841` の完了カウンタを利用。cpp 4948・5231・生成初回確定時・5820付近・6285以後で同一要求の開始終了を記録。静的 IB 毎の情報は構築時に確定し、層ごとの時刻読取りを増やさない。KV のみ、causal tail、分割 LM の有無、完了失敗をテスト。追加の区間情報は別行または JSONL の任意欄とし、既存の厳密な stderr パーサー `tools/kfd_unified_bench.py:589–617` を壊さない。
- [ ] **G3 の対照**　`tests/test_kfd_unified_bench.py` で G1 raw の総計48ジョブと生成32ジョブを区別。実機では同じ32出力のまま `--bench-verify16` だけ外した場合、同じ実行経路なら生成区間の論理転送量が一致する。batch では各要求の和を全体と照合。欠けた指標は unknown とし生成は継続。
- [ ] **G4**　KN の `test_cuda_lm_upload_layout` に実寸の PIPE と BORROW の4組を追加。借用を `CudaLmStageLease::make` に一本化。候補ごとに FFN の最大行列と4 MiBの小さい方を device 上限にする。host は FFN 所有者があれば8 MiB。両側のサイズが確定するまで未確定量を0としない。LM の候補探索が単調性を利用するので、境界で借用可否が変わる場合にも総当たりと同じ結果になることを確認する。

### G10　ロード時と推論時のピークを分ける　8×6=48

静的追跡と実ファイル集計。cpp 1585–1649,1720–1842,2135–2155,2315–2355,2399–2515,2536–2705,4094,4708。現状は draft のファイル容量に固定費を足し、RX の一時領域を一律260 MiBで扱う。配置が実際より厳しくなる向きと緩くなる向きがある。実機 OOM を観測したという意味ではない。

- [ ] KN に `native_phase_peak_matches_allocations` を追加。合成工程で常駐8 MiB、作業領域2 MiBの解放後に3 MiBを取る場合は11、完了前に取る場合は13。解放未確認では13。二重計上した時と、所有者の一時領域を落とした時の両方で失敗させる。
- [ ] cpp 2135 の配置順と `attention_plan::reserve_aligned` を既存の層単位の計画で共有。FFN は実際の `physical.amd` と `physical.cuda` を利用。新しい候補評価のたびにモデルを再読・転送しない。GPU順序、役割、整列前後のバイト、所有者を保持し、本体の表5行と照合。
- [ ] `kfd_df2_speculative.hpp:355–430` の `PlanEntry` が出す配置をアップロードから分離。アドレス確定前は所有者と相対位置を持ち、実際のマップの寿命中にバインド。既存の `Df2MatrixLayout::upload` と `df2_bf16_wire` に従う。既定 draft と Q8 の対照で、計画と実際の slab を一致させる。アーキテクチャ別のファイルサイズ分岐を追加しない。
- [ ] 以下の工程で同時に生きる確保の和を RX、RTX、host pinned、GTT 別に求める。確保ごとに同じ単位へ整列後の値を使う。host の同じ物理ページを複数の集計欄に含めた場合は合計しない。既存ドライバ予備費と実確保を別列にする。
  1. 準備時点の使用量と空き容量を採取。RX は `kfd_driver.hpp:426–441` で起動前使用量が既に引かれる。見積り開始時に常駐済みの埋め込みを再加算しない。
  2. 層 upload、LM upload、worker 起動を順に扱い、G4 の一時借用は所有者の終了まで追う。CUDA の `vram_used_bytes()` は全ロード期間の最大量を返さない。
  3. RX scratch は `prefill_scratch_rows`、`ffn_scratch_bytes`、`layer_scratch_layout`、`partial_plane_bytes`、`plan_live_verify_resources` の実引数を共有。通常 repack の一時128 MiBと stream 方式の実スロットを排他にする。draft 重みはこの段階で既に重なる。
  4. repack 解放後に G2 の KV を足す。head screen は分割 LM と排他、`head_screen_layout` の実寸と予備費を分ける。draft の context、ring、IB、地図は別所有者。tap 借用と prefill の layer workspace 借用は容量を重ねない。
- [ ] KN/KF を実行し同じ入力の実際の確保・解放イベントと照合。最初は診断だけ。旧候補が収まるケースを残し、値の欠落を起動拒否にしない。計画の誤差が出たら最初に異なる所有者と工程を記録する。

### G11　混在 draft の Q6_K 4行列を既存演算に接続　8×3=24

既定以外の手元の DFlash2-Q4_K_M で確認。G1、既定 draft、通常の target とは独立。DAY0 の互換拡張として扱う。共通 GGUF の検査に変更を加えない。

- [ ] KF に `df2_mixed_value_down`。実寸の層2と4に Q4_K の K と Q6_K の V、Q6_K の Down を配置する。現在は selector 変換を有効にしても4行列が Invalid。Q4_K と Q8_0 だけの既存例も残す。
- [ ] `kfd_df2_wave_bc.hpp:817` の upload から `kfd_df2_speculative.hpp:660–690,850–868,1031–1038,1113–1123` の消費側まで、同じ役割の型を渡す。cpp 1151,1313,2609 から既存 Tile16 Q6_K repacker と M=16 投影を再利用する。selector の Q4_K→BF16 は既存変換の設定を尊重する。
- [ ] Q6_K の [演算引数](../../../engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip#L15646) は W,X,Y,M,N,K。Q4_K の拡張引数をそのまま流用しない。K/V が混在する層は個別投影へ。現行の wide context は全層で `pick_kv2` が成立する時のみ。最初は既存16行経路を使い、`d_g_f16` を広い作業領域と誤認しない。
- [ ] Down の z 分割と後続の縮約を対で確認。K=19968 は78ブロックなので SplitK=4 の端数も参照計算で確認。まず z=1 と対応する後段を比較。各層の V、Down、選択された上位 ID を順に照合し、既定 draft の結果を維持する。
- [ ] KF と CLI を実行。対応時の重み確保は1,781,288,960 B。全体費用は G10 から得る。互換性の成立と速度の採用は別々に記録する。

### G12　分割 LM と投機候補の語彙差を計測　6×6=36

[実測済みの65/35](../../RX7800XT_MEASURED_LEDGER.md#L236) は維持する。提案の候補範囲はホストで確認済み、確定 tok/s の改善余地は未測定。B5 の出力区間別集計に接続。

- [ ] KF の `test_dynamic_48k_shortlist` に `[200000,131327,131328,150000,202047]` を追加。`V_out=131328/202048` と `limit=49152/0` を直交させ、入力 tile と元の ID の対応を比較。shortlist=0 の表示には対象となる実語彙数を併記。
- [ ] `kfd_df2_speculative.hpp:314,573,746,1224` から `target_vocab,amd_rows,draft_rows` を出す。cpp 5580–5785 で履歴のみ・混成・ニューラルのみを区別。各 round の最初の不一致位置で、確定した target ID が AMD 範囲外、範囲内だが候補外、候補内のどれかを集計する。特殊語、forced、上限で打切った行は分離。GPU に毎行読戻しを足さず、必要なら host が作った tile 地図を測定時だけ保持する。
- [ ] 1K 出力ごとに「範囲外が最初の不一致となった round 数 / 対象 round 数」、平均確定数、ms/round、tok/s を比較。標準入力10件と長文の両方を取る。出力 ID と終了条件を揃える。分割 OFF では検証費用も変わるため、速度差全体を語彙差の効果にしない。
- [ ] 範囲外で実際に一致を逃し、既存の履歴候補が同じ ID を持っていた回数を記録。十分な寄与がある場合のみ、既存の履歴分岐にその候補を残す案を同じ幅・同じ分割で既定 OFF 比較。語彙表の複製や CPU への移動を前提にしない。採択が伸びなければ現状維持。
- [ ] 投影の tile は [物理重みの参照先](../../../engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip#L15552) も兼ねる。`V_out` だけを全語彙に変えると RX に存在しない重みを参照する。全語彙の最終検証は常に維持する。

### G13　広い prefill の射影出力に使用済み Up 領域を再利用　6×5=30

G10 の作業領域の独立した削減案。実機での速度・ピーク差は未測定。新しい演算やコピーを増やさずに試せる。手元の Q4_K_M は Gate/Up の wire が (12,12) 49層、(18,21)・(21,21)・(12,21) 各1層。cpp 2373–2385 の `wide_gu` は第3層（0始まり）の (12,21) を持たないため、全層用の `all_wide_fused` は false。対応する他層の融合は継続。IQ3_S は (18,18) 18層・(21,21) 18層・(18,21) 16層で、必要シンボルが揃う場合の対照。

- [ ] KF 588–622付近に `wide_projection_lifetime`。現行 `kfd_pf64_prefill.hpp:164–219` の OFF の位置・容量チェックはそのまま。ON のテストは以下の同時生存範囲の端を別々に求め、実際に同時に読み書きする範囲が重ならないことと、全範囲が確保内に入ることを確認。旧式なら下表の256・512の容量で失敗する。
- [ ] Q/K/V/attention gate は従来の `2*(q+kv)`。shared row は `partial+sr.total`。FFN の Gate/Up は従来どおり確保する。M=1・短い行・Verify・probe は `proj=ffn.gate+ffn.up` のまま。これらの最大出力端を `proj+max(row_max,4*verify_m)*H*4` とする。実際に構築する row の最大値を使う。INT8 scale が Up に残る経路と cpp 3008 の Up 容量を壊さない。
- [ ] WMMA の広い経路だけ `wide_proj=ffn.gate` とし、端は `wide_proj+M*H*4`。必須容量は shared row 以外の最大端、任意部分込みは全端の最大。cpp 2483 の小さい確保への再試行を維持。新しいアドレスは cpp 3828/3837/3850/3856 の O と後処理、3944/3965/3977/3983 の Down と後処理で同じものを渡す。全体の `d_proj_out_va` は変更しない。
- [ ] O を消費する最後の post norm → barrier → Gate/Up、別々に計算する層は SiLU が Up を読み終えて `d_xf16` に書く → barrier → Down。融合時の Down 入力は Gate 内。Block32 の `out`、Split-K の部分和、将来の別経路も含め、重なりが否定できない構成は確保前に元の配置を選ぶ。縮小後の領域に旧式の広い書込みを戻さない。
- [ ] 16/32/64/128/256/384/512、Verify16/Tree32、融合あり・なし、圧縮あり・なし、RTX 有無、任意領域の確保失敗を KF で照合。境界の番兵と実行順に従った最終読出しまでの値を確認する。

ホスト対照は `prefill_scratch_rows(M,16,true,true,false)`、`ffn_scratch_bytes(M,(78-k)*256,false)`、`shared_row_scratch_bytes(true,2048,4096,false)`、Q=4096、KV=256、H=6656。既存関数で算出した左列と上記最大端で計算した右列。単位は B。

|実効 M|k=20 現行 total|k=20 提案 total|削減量（k=20/22/24/29 共通）|
|---:|---:|---:|---:|
|128|19,398,656|19,398,656|0|
|256|37,224,448|32,112,640|5,111,808|
|512|74,448,896|62,521,344|11,927,552|

- [ ] BOARD では G1 の短い入力を流用せず、同じ長文で `--prefill128`、`--prefill256`、`--prefill512` のそれぞれを変更前後で比較。cpp 1507 の実効幅、実入力長、k、`layer_buf` 容量、DFlash が再利用できる幅（`Df2PrefillProjection::limit`）、出力 ID、TTFT、確定 tok/s、工程別ピークを記録。共有先の幅低下で損をする場合は元の配置を維持。11.375 MiB は PF512 の当該確保の差だけ。

### G14　Tree16 の通常 CLI で prefill 後の tap を借りる　6×5=30

[既存のサーバー向け設計](../../KFD_RX7800XT.md#L42) を単発要求にも使う候補。cpp 4700–4713 では `keep_swa` が false なら `build_ibs` に tap 容量0を渡す。現状の単発 CLI は PF512 でも借用なし。履歴を長く保持する必要と、draft の一時領域に貸せる条件を分ける。G13 の `layer_buf` とここで使う `d_btaps_f16` は別の所有者。

- [ ] KF 1207–1241 の既存テストに実際の呼出条件も含める。`kfd_df2_speculative.hpp:709–782` の順に `take` を試み、入らない確保だけを4096 B単位で別計上。最初は通常の単発 Tree16、FP16 KV、row prefill、確認したリソースの範囲で既定 OFF 比較。サーバーで既に有効な借用はそのまま。Tree32、他モードや未確認の組合せは元の配線を維持。
- [ ] 単発では `Df2DraftWorkspace::after_verify` に実容量を渡せるようにし、ring の余裕は旧計画の値を使う。一律16固定にも変更しない。特に `STRATA_KFD_DF2_REUSE_SCRATCH=1` では旧式も `reclaimed` を使う。旧式の `slack(target_slack,reclaimed)` を借用前の used=0 で評価する。serve では従来どおり借用後の used を含める。
- [ ] 最初の16行（1,064,960 B）は ACE が読む。cpp 5351–5355、5420–5422、5455–5459 で prefill の最終読取りが終わるまで後半にも書かない。5571–5605、5667、5743、5786 で履歴のみ、混成、通常 draft、早期終了時も追跡。永続地図、context、ring は借用しない。既存の完了待ちを使い、毎 round の同期を増やさない。
- [ ] ホストで `Df2TransientPlan(16,6656,19968,true,true,true)`、shortlist 49152、64分割、live_bound=4096、target_slack=M、`plan_window_kv` を実行した。下表は各設定の現行 CLI に対する個別確保の削減 B。REUSE は既存の環境変数。右端は既存 serve の対照で、REUSE OFF、借用前2064行からの純減。

|M|CLI REUSE OFF|CLI REUSE ON|serve の ring 行数|serve 純減 B|
|---:|---:|---:|---:|---:|
|16|0|0|2064|0|
|32|1,064,960|1,064,960|2080|737,280|
|64|3,112,960|3,166,208|2112|2,129,920|
|128|4,816,896|6,815,744|2176|2,523,136|
|256・512|7,766,016|6,815,744|2304|2,850,816|

PF128 は REUSE OFF で logits 2,949,120 B だけが別確保。ON で全一時領域が収まる。ON はもともと950,272 B小さいため、共通の OFF 基準からの削減と二重に足さない。PF512 の serve は `7,766,016−240×20,480=2,850,816`。G13 の対照でも最小の確保19,398,656 B は `Df2PrefillProjection{128}.bytes()=6,946,816` を超え、容量上の幅128を維持する。実際の起動には各演算シンボルの成立も必要。

- [ ] BOARD では下記で既存の単発比較を行う。G1 復旧後、同じ入力・同じ k・同じ HSACO・同じ draft で旧設定と提案を交互に実行。新しい切替の実装時に OFF/ON を変える。初回は PF128 と PF512 を優先。行幅を満たす同じ UTF-8 長文、実トークン数と出力枠が収まる ctx を使う。64/128/256/512 の境界をまたぐ入力も KF と実機で確認。

```bash
unset STRATA_DRIVE_TEMP
export STRATA_HIP_SAFE_CAP_MIB=15872
MODEL="$HOME/muse-glimmer-1.5/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf"
: "${PROMPT_FILE:?同じ長文入力のパス}" "${K:?基準実行で選んだRTXブロック数}"
STRATA_KFD_DF2_REUSE_SCRATCH=0 build-kfd-native/strata-glimmer-kfd \
  --model "$MODEL" --gpu2 cuda --ffn-split-nv "$K" --gpu2-fp16-d2h \
  --ctx 4096 --prefill512 --dflash2 tree --df2-shortlist 49152 \
  --prompt-file "$PROMPT_FILE" --max-tokens 129
```

- [ ] `shared_tap_bytes`、`draft_rows`、単独確保量、生成 ID、終了理由、TTFT、確定 tok/s を照合。量の一致から速度差を推定しない。単発から batch に広げる際は次要求の prefill が前要求の draft と重ならないことを別途確認。既存 serve の再生成256/257境界も保持する。
