# 生成 API の入力と出力 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 推論要求の意味を維持し、停止後の出力や別モデルの名前を正常結果に混ぜない。

**Architecture:** 共有パーサーで要求の意味を保持し、実行器の能力と照合する。生成停止と送信の境界を SSE と通常応答で共有する。

**Tech Stack:** C++、OpenAI 互換 JSON、SSE、loopback

**Spec:** [推論エンジンの設計と作業分担](../../research/ENGINE_WORKER_DESIGN_2027_01_01.md)

## Global Constraints

- [AGENTS.md](../../../AGENTS.md) に従い RX gfx1101 と RTX sm_86 の `--gpu2` を維持。swap と意図しない SSD 退避は 0 B。
- 既定の高速経路を保つ。新たな高速化の採用条件は ΔKLD ≤ 0.005（上限 0.006）、Needle 3/3、安定性、同条件の実機改善。
- 行番号は `28bcb38d2`。関数と条件で再定位する。テスト名と追加インターフェースは設計案。既存の同等処理を優先し、単体試験用に本体の判定を複製しない。

## Review Focus

- A3　省略と明示0は既存 greedy を維持する。
- A2　純粋なテキスト履歴と空の tools 配列は従来の prompt を維持する。
- A1　stop が前ラウンドの末尾から次の先頭へ跨っても通常応答と SSE は同じ本文。
- A4　クライアントが alias を用いても実際のロード先を追跡できる。

## 変更範囲と検証コマンド

`engine/src/glimmer/glimmer_openai_request.hpp`、`glimmer_chat_prompt.hpp` が入力処理。`engine/src/kfd_native/kfd_http_server.hpp` と `strata_glimmer_kfd.cpp` が接続先。KF は `engine/src/kfd_native/tests/test_kfd_wave_abcd_ports.cpp:2063,4052` に追加。共有部分は GL の `engine/src/glimmer/tests/test_glimmer_suite.cpp` でも検査。ネットワークを使わないパーサー試験と loopback を分ける。

リポジトリ直下で各記号のコマンドを実行する。既存ビルドを再利用する。

```bash
# KF
cmake --build build-kfd-native --target test_kfd_wave_abcd_ports -j 4 && build-kfd-native/test_kfd_wave_abcd_ports
# GL
cmake --build build-glimmer-ninja --target glimmer_test_suite -j 4 && build-glimmer-ninja/glimmer_test_suite
```

---

### A3　指定した温度が暗黙に無効になる　8×6=48

ホストで解析結果を再現、生成側は静的追跡。`glimmer_openai_request.hpp:18–35,255–310`、`kfd_http_server.hpp:811–921`。

- [ ] `KF` の `sampling_reaches_executor` に反例を追加。user 本文 x に `temperature=0.7` と0。両方 true、messages・上限512・stream=false が同一。生成 callback に温度の引数がない。
- [ ] 修正前に `KF` で上記の差を確認。省略と明示0は既存 greedy を維持する。 この対照も追加する。
- [ ] 要求に明示した値を optional で保持。既存のサンプリング実装へ値を渡し、実際の選択まで追跡する。greedy 専用の経路は実装が揃うまで従来の要求を受け付け、実効設定を診断に残す。新たな400を追加しない。
- [ ] `KF` を再実行。実効設定と要求値を区別。対応時は固定乱数で異なる選択を確認。chat/text と stream 両設定で検査。
- [ ] 差分とテスト結果を確認し、A3 の関連ファイルだけをコミット単位にする。

### A2　ツール呼び出し履歴が消える　8×5=40

ホストで解析結果を再現。`glimmer_openai_request.hpp:155–205,255–310`、`glimmer_chat_prompt.hpp:19–72`。

- [ ] `KF` の `tool_history_not_erased` に反例を追加。assistant で content 省略、`tool_calls=[{"id":"a","function":{"name":"weather"}}]` と b/clock。現状は両方 `assistant=[]`。有効な arguments・type 付き、後続 tool 応答の `tool_call_id` 違いでも検査。
- [ ] 修正前に `KF` で上記の差を確認。純粋なテキスト履歴と空の tools 配列は従来の prompt を維持する。 この対照も追加する。
- [ ] tools・tool_calls・tool_call_id を区別して解析。対応テンプレートでは引数・順序・ID を含めて直列化し、そのトークン列で再利用を決める。対応テンプレートのない場合に新しい拒否条件を入れない。既存経路を保ち、未対応の情報を診断に残す。
- [ ] `KF` を再実行。KF と GL で対応テンプレートで別履歴は異なる列。文面が同じ tool 結果でも対応関係を失わない。
- [ ] 差分とテスト結果を確認し、A2 の関連ファイルだけをコミット単位にする。

### A1　文字列 stop 後の投機候補が使用量に混入　7×5=35

静的追跡。`strata_glimmer_kfd.cpp:5687–5697,5778–5785,5826–5838,6189–6197`、`kfd_http_server.hpp:835–862,898–921`。

- [ ] `KF` の `stop_inside_accepted_block` に反例を追加。初回 P の後の accepted を1 ID ずつ `A,EN,D,B` と復号、stop は `END`。マッチ時に callback が false でも全列を先に gen_ids に追加するため B まで件数に入る。
- [ ] 修正前に `KF` で上記の差を確認。stop が前ラウンドの末尾から次の先頭へ跨っても通常応答と SSE は同じ本文。 この対照も追加する。
- [ ] 停止判定を公開する ID の走査に接続。停止成立に必要な最終 ID までを生成使用量とし、それより後を除外。切断と stop を区別し、送信済みテキスト・KV 消費済み ID・再利用可能範囲を分ける。巻戻せない部分は無効化。
- [ ] `KF` を再実行。本文 PA、終了 stop、上記定義なら4 ID、B は使用量と再利用から除外。次回 fresh と一致。forced・UTF-8 分割も確認。
- [ ] 差分とテスト結果を確認し、A1 の関連ファイルだけをコミット単位にする。

### A4　応答のモデル名が実際のロード対象と違う　5×7=35

ホストで既定値と指定値を確認、応答は静的追跡。`glimmer_openai_request.hpp:19,28`、`kfd_http_server.hpp:789,811–921`、`strata_glimmer_kfd.cpp:5854`。

- [ ] `KF` の `response_names_loaded_model` に反例を追加。状態 `model_id=fixture-X`、model 省略と明示 other。`/v1/models` と生成メタデータを比較。リクエストの既定文字列または指定名がそのまま返る。
- [ ] 修正前に `KF` で上記の差を確認。クライアントが alias を用いても実際のロード先を追跡できる。 この対照も追加する。
- [ ] 実行時の model_id を取得し SSE 全イベントと本文に使用。要求名は必要なら別記。名前を理由に対応モデルを排除せず、ルーティング済み実体に結びつける。
- [ ] `KF` を再実行。chat/text、通常/SSE の全組で一覧と同じ実体を返す。別要求の名前を流用しない。
- [ ] 差分とテスト結果を確認し、A4 の関連ファイルだけをコミット単位にする。
