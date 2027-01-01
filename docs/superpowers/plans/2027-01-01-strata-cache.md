# KV と会話キャッシュ Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 容量不足や接頭辞の分岐で既存データと利用統計が壊れないようにする。

**Architecture:** 探索中の経路を退避対象から外し、回収後も成立する配置だけを公開する。直接の保有権と集約参照数、論理使用量と実測ピークを区別する。

**Tech Stack:** C++20、Glimmer host suite、Core 単体試験

**Spec:** [推論エンジンの設計と作業分担](../../research/ENGINE_WORKER_DESIGN_2027_01_01.md)

## Global Constraints

- [AGENTS.md](../../../AGENTS.md) に従い RX gfx1101 と RTX sm_86 の `--gpu2` を維持。swap と意図しない SSD 退避は 0 B。
- 既定の高速経路を保つ。新たな高速化の採用条件は ΔKLD ≤ 0.005（上限 0.006）、Needle 3/3、安定性、同条件の実機改善。
- 行番号は `28bcb38d2`。関数と条件で再定位する。テスト名と追加インターフェースは設計案。既存の同等処理を優先し、単体試験用に本体の判定を複製しない。

## Review Focus

- K4　同時に2要求が生存すれば最大同時数2を記録する。
- K5　ちょうど64チャンクならシフト64を避け、既存ビット表現を保つ。
- K3　suffix 分も足りない拒否時に仮 pin が残らない。
- K6　同じ checkpoint を候補が保持済みなら正当な置換を許す。
- K1　3ページに拡張すれば不要な枝だけを追放して完全一致できる。

## 変更範囲と検証コマンド

GL は `engine/src/glimmer/` 配下の radix と batch manager を `tests/test_glimmer_suite.cpp` で検査。RX と CC は `engine/include/strata/core/` の各ヘッダーと下記テストを組にする。全件、小型ホスト入力で現象を確認済み。

リポジトリ直下で各記号のコマンドを実行する。既存ビルドを再利用する。

```bash
# GL
cmake --build build-glimmer-ninja --target glimmer_test_suite -j 4 && build-glimmer-ninja/glimmer_test_suite
# RX
g++ -std=c++20 -Iengine/include engine/tests/radix_prefix_cache_test.cpp -o /tmp/radix-review && /tmp/radix-review
# CC
g++ -std=c++20 -Iengine/include engine/src/core/conversation_cache_test.cpp -o /tmp/conversation-review && /tmp/conversation-review
```

---

### K4　終了直前のピーク消失　7×7=49

ホスト再現。`glimmer_continuous_batch_manager.hpp:329–362,505–518,675–680`。

- [ ] `GL` の `peak_before_retire` に反例を追加。`max_slots=2,max_kv_pages=4,watermark_free_pages=0`、保持なし。`submit_request(1,V(192,1),0)` → `run_until_idle()`。完了1で peak slots/pages が 0/0。
- [ ] 修正前に `GL` で上記の差を確認。同時に2要求が生存すれば最大同時数2を記録する。 この対照も追加する。
- [ ] 確保成功直後に `observe_usage(active_slots, used_pages)` を通す。入場・prefill・decode の増加箇所を含め、解放後の値で上書きしない。
- [ ] `GL` を再実行。単発はピーク1/3、終了時の実使用0/0。二重計上なし。
- [ ] 差分とテスト結果を確認し、K4 の関連ファイルだけをコミット単位にする。

### K5　4096以降の完全チャンクが要約から消える　6×8=48

ホスト再現。`radix_prefix_cache.hpp:371–394`。誤った KV 再利用は未確認。

- [ ] `RX` の `hash_after_bitmap` に反例を追加。`RadixPrefixCache(10000,0)` に4161個の1と index 4096 のみ2の列を別々に挿入。対応値は各4161個の uint64_t の1と2。両方 `match_prefix(...).chunk_prefix.full_chunks==64`、rolling と tail が双方同値。
- [ ] 修正前に `RX` で上記の差を確認。ちょうど64チャンクならシフト64を避け、既存ビット表現を保つ。 この対照も追加する。
- [ ] `chunk_prefix` の全チャンク走査と先頭64ビットへの記録を分離。rolling に完全チャンク全てを順序通り供給。tail は余りだけ。利用側の長さ型も検査。
- [ ] `RX` を再実行。64トークン単位で65チャンクと余り1。指定ペアで rolling が異なり tail は一致。要約だけで一致確定しない。
- [ ] 差分とテスト結果を確認し、K5 の関連ファイルだけをコミット単位にする。

### K3　入場時に再利用予定のページを先に追放　6×7=42

ホスト再現。`glimmer_continuous_batch_manager.hpp:723–765`。K1・K2 の参照規則を共有。

- [ ] `GL` の `admit_reuse_before_reclaim` に反例を追加。K4 の設定で `retain_prefix_cache=true`。128個の1、次に192個の1を別IDで生成数0、各回 idle まで実行。hit=0、idle eviction=2。
- [ ] 修正前に `GL` で上記の差を確認。suffix 分も足りない拒否時に仮 pin が残らない。 この対照も追加する。
- [ ] `match → 有効ページ検査 → 仮 pin → 未保有ページ数算定 → 回収 → 要求へ移譲`。部分ページのコピー分と watermark を加味し、失敗時は仮保有だけを解除。
- [ ] `GL` を再実行。128トークンを再利用、追放0、必要な追加は1ページ。非一致入力は通常の回収で進む。
- [ ] 差分とテスト結果を確認し、K3 の関連ファイルだけをコミット単位にする。

### K6　延長時に価値のある checkpoint を破棄　6×6=36

ホスト再現。`conversation_cache.hpp:1133–1136,1154–1161`、`engine/src/program/generate.cpp:16156,19397`。

- [ ] `CC` の `extension_preserves_root` に反例を追加。live `[1,2,3,4]`、checkpoint `[1,2]`、候補 ext `[1,2,3,4,5]`。`supersedes_richer(ext,{},{},true)` は false なのに同引数の `drop_superseded` は1。
- [ ] 修正前に `CC` で上記の差を確認。同じ checkpoint を候補が保持済みなら正当な置換を許す。 この対照も追加する。
- [ ] 両処理に同一の置換判定を通し、live の厳密な延長も対象とする。全 checkpoint の被覆と pin を照合。保存側は必要な checkpoint を移せないなら旧項目を残す。
- [ ] `CC` を再実行。欠けるケースで richer=true、呼出側を通して旧 root が取得可能。完全被覆時は重複なし。
- [ ] 差分とテスト結果を確認し、K6 の関連ファイルだけをコミット単位にする。

### K1　挿入中の親を追放して自己参照　9×3=27

ホスト再現。`glimmer_prefix_radix_cache.hpp:217–246,406–409,566–590`。壊れたグラフを pin して辿らない。

- [ ] `GL` の `insert_protects_parent` に反例を追加。`page_tokens=1,max_pages=2,max_nodes=8`。ID とページを同値で `[1,2] → [1] → [1,3,4]` と挿入。末尾が ok、親子 ID 同一、match=0、used=2、evict=false。
- [ ] 修正前に `GL` で上記の差を確認。3ページに拡張すれば不要な枝だけを追放して完全一致できる。 この対照も追加する。
- [ ] 既存経路と新規 suffix の最小容量を事前判定。ページ・ノード双方の回収中に再び葉となる親も保護し、分割中の ID を再利用させない。
- [ ] `GL` を再実行。2ページでは最後を拒否し旧一致を維持。生存ノード数以内で全親鎖が根に到達し、解放できる。
- [ ] 差分とテスト結果を確認し、K1 の関連ファイルだけをコミット単位にする。

### K7　置換失敗時に旧会話だけ消える　7×3=21

ホスト再現。`conversation_cache.hpp:1017–1034,1189–1196,1268–1286`。K6 と同じ置換対象を使う。

- [ ] `CC` の `failed_put_keeps_old` に反例を追加。live `[10,11]` と pinned checkpoint `[10]` を持つ pin、旧 `[1,2,3]`、`budget=pin.bytes()+100`、4枠。保存後に `idle_bytes()=85,shrink(...)=0` の pool を接続。`put([1,2,3,4])` は false でも size=1、superseded=1。
- [ ] 修正前に `CC` で上記の差を確認。pool が1 Bだけ返せれば境界ちょうどで成功する。 この対照も追加する。
- [ ] 回収要求後に idle 実残量を再読。保護分＋残量＋新規分と枠数を確認し、置換と統計更新を成功時にまとめる。
- [ ] `CC` を再実行。失敗時 size=2、superseded=0、旧会話と pin を取得可能。成功時だけ置換1件。
- [ ] 差分とテスト結果を確認し、K7 の関連ファイルだけをコミット単位にする。

### K2　祖先を指定して子の pin を解除できる　8×2=16

ホスト再現。`glimmer_prefix_radix_cache.hpp:292,347–375`。

- [ ] `GL` の `unpin_requires_direct_owner` に反例を追加。K1 の最初の2挿入後、子 pin=true、親 unpin=true、子 unpin=false、子 ref=0 と部分更新。
- [ ] 修正前に `GL` で上記の差を確認。同じ葉を2回 pin して1回だけ解除しても退避不可。 この対照も追加する。
- [ ] 直接 pin 数と部分木の集約数を分離。split した中間点は集約数だけを継承。全経路の減算可否を先に確認。
- [ ] `GL` を再実行。親 unpin=false で全カウンタ不変、子 unpin=true。最終解除後だけ LRU に復帰。
- [ ] 差分とテスト結果を確認し、K2 の関連ファイルだけをコミット単位にする。
