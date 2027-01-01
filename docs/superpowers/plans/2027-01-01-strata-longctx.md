# Glimmer native KFD の長文 KV と prefill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 会話編集後も正しい KV を復元し、単発の長文で不要な確保と末尾の再走査を減らす。

**Architecture:** 保存時の物理配置と現在有効な論理範囲を分ける。既存の圧縮レイアウト、WMMA、SWA 窓の式を使い、最適化ごとに旧経路を対照にする。

**Tech Stack:** C++23、native KFD、SDMA v6、CUDA sm_86、ホスト単体試験

**Spec:** [推論エンジンの設計と作業分担](../../research/ENGINE_WORKER_DESIGN_2027_01_01.md)・[R23](../../research/RX7800XT_RTX3060_ENGINE_ARCH_R23_2027_01_01.md)

## Global Constraints

- [AGENTS.md](../../../AGENTS.md) と [モデル開放方針](../../../.agents/rules/model-openness.md) を適用。既存の正常な配置、Swift、Glimmer、`--gpu2` を維持。読込・モデル選択の変更なし。
- 行番号は `28bcb38d2`。既存ヘッダーの小型ホスト試験で下記の値を確認。全件、実機の出力と速度は未確認。各テスト名・追加スイッチは設計案。
- L1 は既存の任意機能の修正。L2〜L4 は独立した既定 OFF 比較。L2 は [G2・G10](2027-01-01-strata-native.md) の所有者情報を利用。実機は G1 復旧後。各 ID を別の変更単位にする。

## Review Focus

- L1　2回目の編集で slot 1 の範囲外になっても slot 0 の全層の K/V が一致する。
- L1　有効末尾を二度切り詰めても物理幅を維持し、無効行は返さない。
- L2　最後の padding が cold ブロックをまたぐなら既存の scalar に戻す。
- L3　末尾の実行幅が残りの Global KV を超えるときは分割する。
- L4　最古の必要行が1行でも欠けたらその場での再利用を見送る。

## 変更範囲とホスト検証

以下は `engine/src/kfd_native/` 配下。cpp は `strata_glimmer_kfd.cpp`。KF は `tests/test_kfd_wave_abcd_ports.cpp`、KN は `tests/test_kfd_native_cxx23.cpp`。実装時は既存の各 main に試験を登録し、変更前後を比較する。

```bash
# KF
cmake --build build-kfd-native --target test_kfd_wave_abcd_ports -j 4 && build-kfd-native/test_kfd_wave_abcd_ports
# KN
cmake --build build-kfd-native --target test_kfd_native_cxx23 -j 4 && build-kfd-native/test_kfd_native_cxx23
```

---

### L1　SWA 保存後の編集で復元元が別の行や面にずれる　9×2=18

`kfd_swa_checkpoint.hpp:46–89,225–247,433–495,518–582`、cpp 5012–5077、6055–6062、6113–6134。保存時は各面を隙間なく配置する。再利用時に `clamp_to_prefix` が末尾を縮め、次の復元時に縮んだ行数を面の幅として使う。保存済みバイトの位置は変わらない。対象は `STRATA_KFD_SWA_CHECKPOINT=1` の複数ターン。

- [ ] KF 5853 以降の模擬 GPU と GTT の往復試験に `checkpoint_clamped_stride` を追加。窓は両方2048、target 容量2560・行512 B、draft 容量2304・行2048 B。入力 A は4096個の1、B は8192個の1で index 4095 だけ2、C は4097個の1で同位置だけ3。各要求の生成1、追加の消費済み KV は0。A の slot 0 に target [1536,4096)、draft [2048,4096) を保存。B は4095を再利用し両 slot を clamp、slot 1 に [5632,8192) と [6144,8192) を保存。各回 `record_turn_completion` と `LiveSwaReuse::record` を通す。
- [ ] KF で C の `plan_restore` が slot 0、keep=4095、target 先頭2048、draft 先頭2049となることを確認。`restore_plan` の slot 相対バイトが先頭層 V で 1,572,352（期待 1,572,864）、draft 先頭 K で 102,198,272（期待 102,238,208）。ホストで確認したのは転送元の誤りまで。
- [ ] `SwaCheckpointRange` に保存時末尾 `int32_t stored_end` を追加し、既存の2引数初期化でも保存時の anchor から初期化する。新規保存・再武装で更新、clear で破棄。clamp は有効な anchor だけを変更。`restore_plan` は両リングで `oldest_pos < anchor_pos <= stored_end` と物理幅・容量を確認し、面間隔と draft 開始位置だけを保存時幅から求める。行の可否は現在の anchor で判定。
- [ ] KF で面と絶対位置ごとに異なる値を入れ、全復元行と非対象の番兵を比較。二度の clamp、範囲外1行、再保存、draft なし、SDMA 結合 ON/OFF、system prefix も確認。既存の圧縮ブロック照合と DMA 完了待ちは残す。

### L2　単発の圧縮 KV を書込み可能な最終ブロックまでに縮小　7×4=28

cpp 1467–1510、1782–1789、2352–2354、2719–2729、4858–4863、5262–5266、5302–5304。`kfd_single_shot_fp16_budget.hpp` と `kfd_global_kv_2bit.hpp:91–108,163–181`。G2 が正しく見積もる現行確保量から、単発で到達しない末尾を取り除く別の提案。ホストの `codec_slab_bytes` と `blocks_for` による値。単位 B、hot 込み、追加のページ丸め前。

|codec|ctx|既定 FP16 上限|live_bound|最終ブロック数|現行|候補|差|
|---|---:|---:|---:|---:|---:|---:|---:|
|2bit|1048576|149271|262144|4063|1987095552|514894848|1472200704|
|RotG4|262144|38679|131072|2015|1109848064|564588544|545259520|

- [ ] KF に `single_shot_cold_extent` を追加。表は prompt が順に262016、130944、生成枠129、Tree16。既定の FP16 予算式を使用。現行の実行計画で割当が左の容量に固定されることを KF で確認。
- [ ] `kfd_single_shot_fp16_budget.hpp` に `uint32_t cold_layout_rows(uint32_t ctx, size_t live, bool single, bool enabled) noexcept` を追加。cold 確定後にだけ使用。`STRATA_KFD_FIT_COLD_KV=1` かつ単発で `0 < live <= ctx` のときだけ live を返し、その他は ctx。codec 選択と FP16 判定には元の ctx を使う。
- [ ] cpp で同じ行数を G2 の配置、G10 の実確保、両 codec の初期化、`prepare_store` のブロック上限に渡す。hot は既存のまま。padding は論理終端と同じブロックまで、退避は1回に最大1ブロック。Tree の未確定行は一時領域に残す。serve と JSONL は要求ごとの縮小を行わない。
- [ ] KF で 2112+64n の前後、非整列 tail、FP16 で足りる要求、全長、OFF を照合。最終面の末尾が実確保内に収まり、旧経路と退避元・順序・回数が一致。配置の自動変更による差は同じ分割での比較後に別記する。

### L3　SWA 一周後も 2GPU の末尾タイル結合を使う　5×6=30

cpp 1576–1582、3650–3652、5244–5271、5296–5341。`kfd_pf64_prefill.hpp` の `plan_window_kv` と `dual_prefill_tail`。窓2048、PF512、Global 容量8192、pos=4096 で `room=min(8192,2560)-4096=-1536`。SWA は循環するが、ここでは線形バッファとして残量を引いている。

- [ ] KN に `dual_tail_after_swa_wrap` を追加。既存 selector を繰り返したホスト結果は残り48、127、255、511行で各2、4、5、6回。既存の結合関数に容量512を与えると各1回、物理幅64、128、256、512。現行の cpp 条件を含む試験を KN で失敗させる。回数は速度の実測値ではない。
- [ ] `kfd_pf64_prefill.hpp` に `int32_t tail_room(int32_t pos, int32_t global_cap, WindowKvPlan swa, int32_t max_tile, bool enabled) noexcept` を追加。既存の room を保持し、ON かつ `swa.capacity - swa.window >= max_tile` なら `global_cap - pos` を用いる。最初の query が読む過去の全行をタイル書込後も保持できる。既存の `combine_tail` 条件下で 2GPU の `STRATA_KFD_WRAP_TAIL=1` にだけ配線。
- [ ] KN で Global 残り48に物理幅64を選ばず、十分な場合は結合。SWA 余裕不足、cold、prefix 境界、PF384、前要求の LM 入力ポインタ復元を確認。実行行だけを draft と LM に渡し、`prefill_store_end` は padding 込み。serve は次要求で減った再利用行も含めて評価。

### L4　SWA の最古の必要行がちょうど残る編集を再利用　6×2=12

`kfd_serve_prefix.hpp:43–64` と `kfd_swa_checkpoint.hpp:35–42`。target の最初の query は自分を含む窓を読む。`engine/src/glimmer/hip/glimmer_pf64_batch_gfx1101.hpp:173` と `glimmer_w12_wmma_prefill_gfx1101.hpp:183` は `keep+1-window` から読むが、live 判定だけがさらに1行前を要求する。

- [ ] KF 2199–2228 に `live_swa_first_visible` を追加。8320個の同一 ID、物理書込末尾8320、両窓2048、容量2560/2304。次の同長入力で末尾から512、513、514番目の1個だけ変える。ホストで `target_first=5760`、最古の必要行5761、5760、5759に対して現行の reuse は7808、0、0。KF で中央だけが新期待値7807に届かないことを確認。
- [ ] cpp の serve 初期化と `LiveSwaReuse` に既定 false の `STRATA_KFD_EXACT_SWA_START` を配線。ON は target 判定だけを `first(keep + 1, cache.swa_window)` とする。keep は非空 prompt 長未満。draft 判定、過去の padding の追跡、世代、圧縮時の `blocks_for(keep+1)` と現在値の照合はそのまま。
- [ ] KF で OFF は既存期待を保ち、ON は7808、7807、0。KF 2230–2245 の物理末尾4104・容量2176なら3975は可、3974は不可。必要な draft 行不足、異なる cold ブロック、世代不一致では再利用せず既存の復元候補に進む。

## BOARD の比較

G1 復旧後、同じモデル・draft・HSACO・分割・終了条件で各スイッチだけを変える。以下は実装後の例。L1 は修正後 ON と fresh の照合を優先。L4 は checkpoint OFF で比較する。

```bash
unset STRATA_DRIVE_TEMP
export STRATA_HIP_SAFE_CAP_MIB=15872
: "${MODEL:?GGUF}" "${K:?比較用の固定分割}" "${PROMPT_FILE:?同じ入力ファイル}"
bin=build-kfd-native/strata-glimmer-kfd
args=(--model "$MODEL" --gpu2 cuda --ffn-split-nv "$K" --gpu2-fp16-d2h --dflash2 tree --df2-shortlist 49152)
STRATA_KFD_SWA_CHECKPOINT=1 "$bin" "${args[@]}" --ctx 16384 --prefill512 --serve --host 127.0.0.1 --port 8080
STRATA_KFD_EXACT_SWA_START=1 "$bin" "${args[@]}" --ctx 16384 --prefill512 --serve --host 127.0.0.1 --port 8080
STRATA_KFD_WRAP_TAIL=1 "$bin" "${args[@]}" --ctx 8192 --prefill512 --prompt-file "$PROMPT_FILE" --max-tokens 129
STRATA_KFD_FIT_COLD_KV=1 "$bin" "${args[@]}" --ctx 262144 --kv-2bit --prefill64 --prompt-file "$PROMPT_FILE" --max-tokens 129
```

- [ ] 各行を個別に実行。serve は `/v1/completions` に生テキストで順に要求し、実トークン数・LCP・採用 slot を確認。必要なら固定 ID の実機試験で再現する。L2 は表の長さに合わせ、2bit は ctx 1048576 と対応入力に替える。L3 は入力4096＋各末尾。入力長と確保容量は別々に記録。
- [ ] 復元行、生成 ID、退避数、実 VRAM、転送、TTFT、確定 tok/s を比較。既定変更は実機で再現する改善、ΔKLD ≤ 0.005（上限0.006）、Needle 3/3、安定性、swap・意図しない SSD 退避 0 B を確認後。未取得の指標は不明とする。
