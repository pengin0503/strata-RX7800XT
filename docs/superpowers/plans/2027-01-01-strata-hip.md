# Glimmer HIP 実行境界 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** KV の形式・容量・有効位置と、呼出側に公開する生成結果を一致させる。

**Architecture:** メモリ所有者と物理スロットを決めてから HIP に投入する。完了した入力、検証した出力、利用者に届けた出力を別に管理する。

**Tech Stack:** C++、HIP、Glimmer host suite

**Spec:** [推論エンジンの設計と作業分担](../../research/ENGINE_WORKER_DESIGN_2027_01_01.md)

## Global Constraints

- [AGENTS.md](../../../AGENTS.md) に従い RX gfx1101 と RTX sm_86 の `--gpu2` を維持。swap と意図しない SSD 退避は 0 B。
- 既定の高速経路を保つ。新たな高速化の採用条件は ΔKLD ≤ 0.005（上限 0.006）、Needle 3/3、安定性、同条件の実機改善。
- 行番号は `28bcb38d2`。関数と条件で再定位する。テスト名と追加インターフェースは設計案。既存の同等処理を優先し、単体試験用に本体の判定を複製しない。

## Review Focus

- H5　空き1の時に初回語だけ返す場合は余計な KV を書かない。
- H6　callback が途中で中断しても未送信の後続を次回の一致範囲に含めない。
- H1　ctx=8192の既定と SWA は FP16 所有者を維持する。
- H3　一様 IQ3_XXS＋Q4_K の既存特殊化は変更しない。
- H4　2周目と常駐要求の再開でも論理窓外の値が見えない。

## 変更範囲と検証コマンド

`engine/src/glimmer/` の `glimmer_e2e_runner.cpp` が下記行番号の基準。`glimmer_rx7800xt_guard.hpp` に既存の純粋な選択規則を集約し `tests/test_glimmer_suite.cpp` から確認。GL では偽の割当・投入先でポインタ種別、範囲と順序を記録する。各変更後 BIN。実機は G1 後、同一入力で修正対象に対応する参照経路と比較。全件とも静的な指摘で GPU の異常を観測したものではない。

リポジトリ直下で各記号のコマンドを実行する。既存ビルドを再利用する。

```bash
# GL
cmake --build build-glimmer-ninja --target glimmer_test_suite -j 4 && build-glimmer-ninja/glimmer_test_suite
# BIN
cmake --build build-glimmer-ninja --target strata-glimmer -j 4
# SWA
cmake --build build-glimmer-ninja --target glimmer_swa_test -j 4 && build-glimmer-ninja/glimmer_swa_test
```

---

### H5　一律32語の予約と最終ブロックの脱落　7×6=42

静的追跡。3836,3923,4000,4273,4339。

- [ ] `GL` の `exact_fit_generation` に反例を追加。ctx=4096、prompt=4064、非停止列、要求32。AR と DFlash 幅16を比較。残り16で `pos+block_size<max_ctx_` が偽となり投機ループを抜ける。さらに prompt=4095、要求1が一律上限を超える。
- [ ] 修正前に `GL` で上記の差を確認。空き1の時に初回語だけ返す場合は余計な KV を書かない。 この対照も追加する。
- [ ] `next_width(pos,capacity,requested,legal_widths)` を CLI/serve で共有。必要な scratch と論理窓を分け、検証入力の末尾が容量と等しい場合も許す。合法な小幅、次いで幅1を使用。再開に必要な tap が取れなければ再利用範囲を短縮。
- [ ] `GL` を再実行。両方式で32語。4095+1を受理。末尾16/15/1と停止時の実入力行数、最大書込位置を検査。
- [ ] 差分とテスト結果を確認し、H5 の関連ファイルだけをコミット単位にする。

### H6　投機の検証数と公開数の混同　7×6=42

静的追跡。3298–3345,3529–3539,4244,4281–4333。

- [ ] `GL` の `df2_limit_before_publish` に反例を追加。初回1語、max_new=2、検証 L=4。serve の `df2_accepted` と cache 更新が上限・停止判定より先。CLI の `(gen-1)/rounds` とは違う量。
- [ ] 修正前に `GL` で上記の差を確認。callback が途中で中断しても未送信の後続を次回の一致範囲に含めない。 この対照も追加する。
- [ ] 検証候補、採択、生成終端までの件数、公開、KV 消費、pending を別フィールドで返す。不可逆な commit 前に上限・停止を適用し、先行処理済みの未確定部分は無効化。
- [ ] `GL` を再実行。検証4、追加公開1、生成合計2。次の共通接頭辞から再開した結果が fresh と一致。CLI/serve で同名の統計は同義。
- [ ] 差分とテスト結果を確認し、H6 の関連ファイルだけをコミット単位にする。

### H1　圧縮 global KV を FP16 の空ポインタで参照　10×4=40

静的追跡。540–581,650,808–815,1040,1208,1278。

- [ ] `GL` の `kv_owner_matches_precision` に反例を追加。raw、`STRATA_GLIMMER_Q8_1=0`、ctx=8193で global Q8 自動選択。別ケースで `STRATA_GLIMMER_GLOBAL_KV_Q4=1`。圧縮配列だけに実体があるのに scalar 通常・fdot2 が FP16 配列を渡す経路を捕捉。
- [ ] 修正前に `GL` で上記の差を確認。ctx=8192の既定と SWA は FP16 所有者を維持する。 この対照も追加する。
- [ ] Q8_1 有効側の既存処理を基に `select_kv(layer,storage)` で K/V と store/attention の組を解決。activation の形式に依存させない。対応しない組は投入前に既存互換経路を選ぶ。
- [ ] `GL` を再実行。global 3形式×activation 2種×fdot2 ON/OFF で未所有ポインタの投入0。未修正の危険な組を実機で直接走らせない。
- [ ] 差分とテスト結果を確認し、H1 の関連ファイルだけをコミット単位にする。

### H3　非一様な重みを固定 IQ3_XXS として処理　9×4=36

静的追跡。519–531,1256–1316,3796。H1 と同じ scalar 呼出箇所を順に変更。

- [ ] `GL` の `raw_dispatch_by_role` に反例を追加。raw を選べる構成で `STRATA_GLIMMER_Q8_1=0`。Q のみ type12、次は head のみ14に置換。固定 IQ3_XXS と Q4_K の呼出に達するか入力の実形式を照合。
- [ ] 修正前に `GL` で上記の差を確認。一様 IQ3_XXS＋Q4_K の既存特殊化は変更しない。 この対照も追加する。
- [ ] 役割別の型、物理配置、形状と演算が揃う時だけ固定 symbol を選ぶ。一括固定分岐には `is_uniform_iq3xxs_q4k_` が必要。混合なら対応済みの各演算か対応する再配置経路へ。
- [ ] `GL` を再実行。Q/K/V/gate/O/FFN/embedding/head を1つずつ変え、不一致の symbol が選ばれない。到達しない組は前段の選択テストで証明。
- [ ] 差分とテスト結果を確認し、H3 の関連ファイルだけをコミット単位にする。

### H4　SWA の batch から AR への読み替え　9×4=36

設計仮説、既知の旧出力との差を要検証。`glimmer_rx7800xt_guard.hpp:49–52`、1016,1066–1077,2214,3824,3878,4212、`hip/glimmer_kv_slot.hpp:18`。

- [ ] `GL` の `swa_batch_scalar_transition` に反例を追加。W=2048、bulk OFF で batched=2064、ar=2048。raw の batch prefill で位置2048に識別値を書き、続く scalar が過去位置2048を slot 0から読む場合を時系列バッファと比較。
- [ ] 修正前に `GL` で上記の差を確認。2周目と常駐要求の再開でも論理窓外の値が見えない。 この対照も追加する。
- [ ] まず `tests/test_swa_prefill.cpp` に同じ遷移を追加して実際の読み書きと再配置有無を検証。相違があれば物理 cap を同一要求中で統一するか遷移時の明示変換を行う。論理 W を変えず、bulk の既定は維持。
- [ ] `GL` を再実行。GL と実機 SWA で2047/2048/2049/2064/4129、batch→AR、batch→batch、ARのみを時系列参照と比較。差がなければ到達条件を記録して変更不要。
- [ ] 差分とテスト結果を確認し、H4 の関連ファイルだけをコミット単位にする。

### H7　生成失敗が正常な HTTP 応答になる　7×4=28

静的追跡。4201,4230,5130–5204。

- [ ] `GL` の `http_error_is_terminal` に反例を追加。長すぎる prompt と最初の forward 失敗を stream 両設定に注入。`generate_stream` の error が非 stream の通常 completion や正常な stop に変換される経路を検査。
- [ ] 修正前に `GL` で上記の差を確認。SSE で1件送信済みの失敗は HTTP ヘッダーを再送しない。 この対照も追加する。
- [ ] 入力検証をヘッダー前へ移動。入力不備400、送信前の実行失敗500、送信後は KFD の `generation_error_json` 相当を一度だけ送って終了。失敗した prefix は公開しない。
- [ ] `GL` を再実行。成功時の形式不変。失敗時の通常完了0、エラー1。切断では送信再試行を続けない。
- [ ] 差分とテスト結果を確認し、H7 の関連ファイルだけをコミット単位にする。

### H2　KV 拡張失敗後にも書込みへ進む　9×3=27

静的追跡。978–995,2726–2742,3824,3895。H1 の全形式が対象。

- [ ] `GL` の `failed_growth_stops_submit` に反例を追加。pos=32768、cap=32768、max=65536。`alloc_or_grow_global_kv` を失敗させ、警告の後で KV store に進むことと、scalar prefill 中間行の失敗が last だけの検査から漏れることを再現。
- [ ] 修正前に `GL` で上記の差を確認。丸めた確保だけ失敗し必要量が収まる場合は最小合法容量で再試行できる。 この対照も追加する。
- [ ] `ensure_global_kv(end)` を capture と書込みより前へ移動。成功時だけ所有者と cap を交換。再配置した場合は旧アドレスの graph を無効化。`forward_token` は成否と logits 不要の値を分離し全行で伝播。
- [ ] `GL` を再実行。全確保失敗なら旧領域保持、対象行以後の投入0、通常の生成結果なし。成功時は過去行の内容を維持。
- [ ] 差分とテスト結果を確認し、H2 の関連ファイルだけをコミット単位にする。

### H8　Tree の tap コピー失敗を無視　8×2=16

静的追跡。3232–3246 `df2_commit_tree_context`。

- [ ] `GL` の `tree_copy_enqueue_failure` に反例を追加。3行目までの D2D コピーのうち2行目だけ `hipMemcpyAsync` 失敗、後の同期は成功に設定。成功扱いと不完全 tap の公開を検出。
- [ ] 修正前に `GL` で上記の差を確認。全行投入成功後の同期失敗も同じく公開不可。 この対照も追加する。
- [ ] 各投入結果を確認し失敗後の投入を止める。既投入分を完了させてから一時領域を再利用。tap の交換・文脈長・次要求の再利用可否を成功時だけ更新。
- [ ] `GL` を再実行。失敗は呼出元まで届き旧状態を保つか無効化される。全成功時のみ1回公開。
- [ ] 差分とテスト結果を確認し、H8 の関連ファイルだけをコミット単位にする。
