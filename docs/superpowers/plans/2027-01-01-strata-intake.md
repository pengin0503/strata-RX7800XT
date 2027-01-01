# DAY0 の互換性拡張 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 従来の成功例を維持したまま、F16/F32 埋め込み、末尾1、総数0の分割ファイルを扱える範囲を広げる。

**Architecture:** 型・寸法・物理範囲を解決した後に役割ごとの演算を選ぶ。判定根拠は共有し、特定経路の不成立は診断付きで互換経路の探索へ返す。

**Tech Stack:** C++20、GGUF v3 小型バイナリ、CUDA

**Spec:** [推論エンジンの設計と作業分担](../../research/ENGINE_WORKER_DESIGN_2027_01_01.md)

## Global Constraints

- [AGENTS.md](../../../AGENTS.md) に従い RX gfx1101 と RTX sm_86 の `--gpu2` を維持。swap と意図しない SSD 退避は 0 B。
- 既定の高速経路を保つ。新たな高速化の採用条件は ΔKLD ≤ 0.005（上限 0.006）、Needle 3/3、安定性、同条件の実機改善。
- 行番号は `28bcb38d2`。関数と条件で再定位する。テスト名と追加インターフェースは設計案。既存の同等処理を優先し、単体試験用に本体の判定を複製しない。

## Review Focus

[モデル開放方針](../../../.agents/rules/model-openness.md) と [R20 の対応記録](../../research/RX7800XT_RTX3060_COMMON_R20_ARCHITECTURE_2027_01_01.md) に従う。DAY0 の参考資料。G1 に混ぜない。既存の正常 fixture で認識・利用経路・成功件数が後退する変更は採らない。テスト結果をモデル起動の条件にしない。

- I1　同一モデルで head と embedding の型が違っても各々独立に解決する。
- I2　expert の期待形状 `[K,N,1]` は rank 3 を保つ。
- I4　既存の正常な単一・分割ファイルは従来の経路を維持する。

## 変更範囲と検証コマンド

`engine/include/strata/` が共有ヘッダー、`engine/src/` が消費側。MF は `engine/tests/core/model_family_test.cpp` の `fixture::write` を再利用。SP は下記のテストに追加。既存の MF と SP は成功。

リポジトリ直下で各記号のコマンドを実行する。既存ビルドを再利用する。

```bash
# MF
g++ -std=c++20 -Iengine/include -Iengine/src engine/tests/core/model_family_test.cpp -o /tmp/strata-family-review && /tmp/strata-family-review
# SP
g++ -std=c++20 -Iengine/include -Iengine/src engine/tests/core/gguf_split_test.cpp -o /tmp/strata-split-review && /tmp/strata-split-review
```

---

### I1　埋め込みの読込と CUDA gather の型が不一致　9×4=36

ホストで型判定を再現、GPU 側は静的追跡。`qwen35/q36_engine_model.cuh:303–312`、`q36_engine_forward.cuh:341,398`、`q36_engine_batch.cuh:289`、`kernels/iq_format_contract.hpp:65`、`kernels/cuda/iq_kernels.cu:188–190`。

- [ ] `MF` の `embedding_plan_matches_kernel` に反例を追加。`block_geometry(t,be,bb)` で pitch=`2048/be*bb`。`embed_rows_grid(t,pitch,1,2048)` は型0/1で false、8/12/14/30で true。F32/F16 を転送後に非対応 gather へ渡せる。
- [ ] 修正前に `MF` で上記の差を確認。同一モデルで head と embedding の型が違っても各々独立に解決する。 この対照も追加する。
- [ ] `resolve_embedding(type,pitch,width)` で転送前に選択。`core/native_head.cpp:963–969` を照合し既存の型付き読出しを優先。F16/F32 の行を直接読める処理を接続する。既存の互換実装は残す。単発・バッチ・MTP が同じ選択を使い、通常入力で exit しない。
- [ ] `MF` を再実行。0/1が非対応 IQ 演算に入らず従来4形式も維持。実機は `engine/src/kernels/native_expert_parity.cpp:711` で先頭・末尾・重複 ID の行を参照値と照合。
- [ ] 差分とテスト結果を確認し、I1 の関連ファイルだけをコミット単位にする。

### I2　末尾の単位次元で互換な重みを拒否　8×4=32

ホスト再現。`core/family_layout.hpp:230`、`qwen35/q36ref.cu:425,520`。

- [ ] `MF` の `role_aware_singleton_tail` に反例を追加。`layout_error` の kTiny36、3 experts で token_embd の `[64,3]` に末尾1を付けると不一致。
- [ ] 修正前に `MF` で上記の差を確認。expert の期待形状 `[K,N,1]` は rank 3 を保つ。 この対照も追加する。
- [ ] `matches_role_shape(actual,expected)` で期待 rank まで完全一致、それ以降のみ全て1を許す。連続性・row pitch・payload が同じことも検査。後段の rank 比較まで統一。
- [ ] `MF` を再実行。`[64,3,1]` は同じ計画へ。`[64,1,3]`、`[64,3,2]`、必要次元欠落は今回の末尾1の同一視を適用せず従来の判定へ。
- [ ] 差分とテスト結果を確認し、I2 の関連ファイルだけをコミット単位にする。

### I4　分割総数の未指定値を別々に解釈　7×3=21

ホスト再現。`artifact/gguf_reader.hpp:893`、`artifact/gguf_split_tensors.hpp:23–28`、`core/native_dense.cpp:997`。

- [ ] `SP` の `full_set_zero_count` に反例を追加。2 shard、各 `split_keys(i,2,0)`、先頭0 tensor、後半に `output.weight [4]`。総数0で `GgufModel` は例外、共通 helper は true。
- [ ] 修正前に `SP` で上記の差を確認。既存の正常な単一・分割ファイルは従来の経路を維持する。 この対照も追加する。
- [ ] 全 shard の連続性・所有者を検証後に `split_full_set_tensors_ok` へ集約。非0の場合は既存の判定を維持。部分読込の検査とは分離。
- [ ] `SP` を再実行。SP と MF で0/欠落/1は実数1で成功、宣言2・矛盾は失敗。
- [ ] 差分とテスト結果を確認し、I4 の関連ファイルだけをコミット単位にする。
