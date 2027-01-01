# 形状と層別の量子化に対応する 2GPU 配置費用 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新しい役割別符号化と形状で、既存の射影・転送契約から候補の成立条件と区間費用を再現する。

**Architecture:** 読込時に物理スライスを取得し、FFN は合流点ごと、リレーは転送方向ごとに費用を積算する。候補選択と確保は同じ幾何を参照し、PM4 と CUDA Graph の実行ループは維持する。層を丸ごと渡す別方式の比較は P5 に分離する。

**Tech Stack:** Linux C++23、既存 CUDA 共用ヘッダ、KFD、CUDA、CMake、ホスト fixture

**Spec:** [R22](../../research/RX7800XT_RTX3060_EXECUTION_PLAN_R22_2027_01_01.md)・[R23](../../research/RX7800XT_RTX3060_ENGINE_ARCH_R23_2027_01_01.md)・[共通化](../../MODEL_DEDUP_ARCHITECTURE.md)・[評価尺度](../../research/ENGINE_WORKER_DESIGN_2027_01_01.md)

## Global Constraints

- 基準 `c7a475265`。[AGENTS.md](../../../AGENTS.md) と [モデル開放方針](../../../.agents/rules/model-openness.md) に従う。Swift、Glimmer、実測済み 65/35、明示 GPU、全語彙検証を維持。新しい順位や実行範囲は既定 OFF。形式名だけで実行許可や拒否を決めない。
- 以下の数値は小型ホスト試算。実機での成立、正答、速度は未確認。推定不能は unknown。推定値の欠損で従来の合法な配置を消さない。GPU の資源不足を CPU、swap、意図しない SSD 退避で埋めない。
- [G2〜G4、G10](2027-01-01-strata-native.md) は実際の所有者・ピーク・完了量を担当。[T1〜T4](2027-01-01-strata-relay.md) は実行範囲と確保を担当。本計画はそれらを入力として使う。費用を二度足さない。
- 以下は `engine/src/kfd_native/` 相対。cpp は `strata_glimmer_kfd.cpp`、RT は `kfd_hetero_2gpu.hpp`、LM は `hetero_lm_partition.hpp`、費用は `hetero_execution_cost.hpp`。KN は `tests/test_kfd_native_cxx23.cpp`、HC はルート相対 `engine/tests/hetero_gen3_resident_cost_test.cpp`。関数・試験名の追加は提案。各 ID の差分を別々に確認する。

## Review Focus

- P1　同じ総バイトでも層によって待つ GPU が入れ替わる。
- P2　末尾省略が RTX 側だけに効く。分割 LM の 1 ジョブと複数ジョブを区別する。
- P3　明示した合法な語彙境界を既定値が上書きしない。
- P4　狭い中間幅でも物理スライスの成立とカーネルの実行可否を区別する。
- P5　同一構成で比較側にも戻り転送と端数行を含める。

## 共通試験

各項目の反例追加直後と修正後にルートで次を実行。変更前は該当する検査の失敗、変更後は全件終了コード 0 を確認。既存ビルドを再利用する。

```bash
cmake --build build-kfd-native --target test_kfd_native_cxx23 test_hetero_gen3_resident_cost test_ffn_execution_plan -j 4 &&
  build-kfd-native/test_kfd_native_cxx23 &&
  build-kfd-native/test_hetero_gen3_resident_cost &&
  build-kfd-native/test_ffn_execution_plan
```

### P1　混在する FFN の待ち時間を層ごとに見積もる　6×6=36

LM の `GenericLmPartition::ffn_seconds` は全 RX の和と全 RTX＋転送の和の大きい方を取る。RT の `emit_pm4_wait_ffn_out_ready` は各層の postnorm 前に合流する。ある層の余り時間を次の層の並列処理に回せない。

- [ ] HC に `mixed_layer_join_cost`。H=4096、I=19968、52層、先頭39層は Gate/Up/Down 全て wire 18、残り13層は全て14。`HeteroTransferProfile::gen3x4()` の `relay_fence_us=5`、M=1、FP32 戻り。合計 6,279,856,128 B。k=1..74 を走査し、独立参照を下式で比較する。時間は µs、p はその層の 256 要素当たりの重み B。

  ```cpp
  const double wire = 4096.0 * 5.125 / 3190.0 + 5.0;
  auto join = [&](double p) {
      return std::max((78-k)*p/624000.0, k*p/360000.0 + wire);
  };
  const double ref = 39*join(4096*3*98) + 13*join(4096*3*210);
  ```

- [ ] 共通試験で旧式の最小 k=27、6640.512542 µs を再現。参照では k=27 が 6715.757206、最小 k=26 が 6709.248。差は推定式によるもの。
- [ ] cpp の `account_ffn` で Down も wire を取得。LM に `FfnLayerSpec{uint32_t gate,up,down; int32_t hidden,intermediate;}` と `layer_join_seconds(std::span<const FfnLayerSpec>, uint32_t k, HeteroExecutionShape) -> std::optional<double>` を置く。各層で `ffn_plan::split_ffn` に AMD 幅 `intermediate-k*256` を渡し、双方の `DeviceSlice::bytes` と layers=1 の `relay_ms(1,false)` で各 max を加算。Down の source_span や整列用の穴を読出し量に含めない。層数不一致、範囲外、非有限は未確定とする。
- [ ] LM の `compute` に k 別費用を渡し、同じ k を一度だけ算出。FFN 単独候補と分割 LM 候補で同じ表を使い、LM は最後に一度加える。表が不完全なら全候補で旧式を使う。まず既存 JOINT の診断に出し、既定順位・明示 k・実測済み分割は維持。AR の値を Verify や prefill に流用しない。
- [ ] 共通試験で全 k の差が 0.000001 µs 未満、均一層では旧式と一致を確認。KN の `test_generic_lm_partition` に役割別 12/13/14 も加え、容量制約を含む全 k・全 prefix の独立走査と同順位を確認する。

### P2　末尾を省略したときの RX と RTX の転送量を分離　6×5=30

RT の `arm_step` と worker は RTX 側の行数だけを短くし、未転送の出力末尾を host で埋める。費用の `wire_cost(rows,fp16)` は両側に同じ行数を適用する。G3 の完了済み NV バイトから RX の論理アクセスは復元できない。

- [ ] HC に `asymmetric_tail_wire`。H=4096、L=52、batch=64、`trimmed_prefill_relay_rows(512,280,64,false)==320`、FP16 戻り。RX D2H/H2D は 122,683,392 / 218,103,808 B。NV H2D/D2H は 76,677,120 / 136,314,880 B、各260回、合流52回。共通試験で 512 と 320 のどちらを一律に渡しても片側が合わないことを確認。
- [ ] 費用に `ffn_wire_cost(uint32_t mirror_rows, uint32_t copy_rows, uint32_t read_rows, bool fp16) const -> HeteroWireCost` を追加。入力ミラー、CUDA 往復、RX 読出しの行数を独立に取る。既存 `wire_cost` は等行数を渡す。転送回数は `CudaRelayChunkPlan`、費用は `engine/include/strata/core/hetero_link_cost.hpp` の `HeteroWireCost::ms` を使う。加算・乗算の飽和を無効として伝える。
- [ ] cpp の prefill IB 構築と RT のジョブ準備で実際の範囲を共有。通常は (512,320,512)。T1/T2 成立時だけ最後の層は (512,64,1)、先行51層は従来通り。LM の RX ミラーは通常512行、T1 なら1行。NV 入力と argmax 戻りは両方 8192 / 8 B。転送予測を最大タイル・実要求・完了実績に分ける。RX の論理アクセスを実測 PCIe 量と表示しない。
- [ ] KN に `lm_job_wire_matches_slice`。現行 `lm_wire_cost(33).valid` は真、`CudaLmSlice::run(33).valid()` は偽。複数回分の試算は残し、単一ジョブには `valid_hetero_step` と `CudaLmSlice::run` の結果だけを渡す。32行は有効、33行を暗黙に分割しない。LM 無効時は転送なし。
- [ ] 共通試験で省略なしの旧値、FP32 戻りの2倍、T1 単独、方向別帯域未測定、短い層列、失敗時に完了量を増やさないことを確認。

### P3　明示した LM の境界を既定の語彙分割から守る　7×3=21

cpp 1830–1845 の `requested_amd>=65536` と LM の `native_lm_decision` の先行 return が重なり、明示設定と実際の所有者が異なる。

- [ ] KN の `test_generic_lm_partition` で既存の `shape,ff,base,amd,nv,row` と初期状態の `b` を使う。共通試験で次の不一致を再現する。

  ```cpp
  auto d = native_lm_decision(19968,26,false,true,shape,b,202048,131328,
                              true,10*MiB,true,32768,true);
  KFD_CHECK(d.amd_rows==32768 && d.nv_rows==169280);
  ```

- [ ] 旧値は 131328/70720。既定候補を渡さない対照では 32768/169280、pin 14,024,960 B、CUDA 予約 602,335,232 B。予約値は G4/G10 前の条件。LM の `native_lm_decision` で明示値を先に解決し、cpp は未指定時の既定候補と明示値を別引数で渡す。65536 の定数で明示値を置き換えない。
- [ ] 既存の AMD 128 行・CUDA 32 行の分割単位、`attention_plan::lm_slice`、`CudaLmSlice::make`、予算、分割演算の準備を照合。明示値が不成立なら設定名・要求値・理由を報告。別の境界を成功として返さず、自動選択の非分割対照、明示 OFF、全語彙出力の条件を維持。
- [ ] 共通試験で未指定の 131328/70720、別語彙 131072 の合法境界、32769、pin 不足を確認。境界の前後でグローバル ID が連続し同点時に小さい ID を採ることを確認。

### P4　小さい FFN の候補を実際の射影条件で判定　6×3=18

RT の `HeteroSplitPlan::compute` と LM の `compute` が合計8ブロック未満を一律に除外する。AMD に4ブロック残すという現在の探索範囲を守っても候補がある。以下は物理配置の反例で、固定グラフで新形状を実行した証拠ではない。

- [ ] KN に `narrow_ffn_candidate`。H=4096、L=52、batch=64、wire 12/13/14、I=1536、k=1。`split_ffn(12,13,14,4096,1536,1280)` の AMD/CUDA は 10,854,400 / 2,170,880 B。合計に52を掛け、他費用0、RX/RTX 15872/11300 MiB の合成予算で共通試験。現行は I=1536、1792 が無効、2048 は有効。
- [ ] RT に `split_block_range(uint32_t total, uint32_t amd_min, uint32_t cuda_max) -> std::optional<std::pair<uint32_t,uint32_t>>` を置く。両側が正、`total>amd_min` を確認してから上端を求める。LM と `bench/bench_cuda_ffn_sm86.cpp` でも同じ範囲を使う。既存4ブロックの探索方針を新モデル全体の成立条件にしない。
- [ ] 新候補は `ffn_plan::split_ffn`、`cuda_ffn::valid_cuda_ffn_geometry`、使用する各幅の KFD 射影・一時領域・repack の検証を通した範囲だけ提示。cpp 2381 の広幅融合が使えなくても別射影の成立を検査。実行未確認の候補は診断に限る。既存の形状・ルート判定を迂回しない。
- [ ] 共通試験で候補範囲 6→1..2、7→1..3、8→1..4、空範囲、端数列、CUDA grid 超過、78ブロック既存対照を確認。新しい形状を有効化する前に各役割の数値一致を確認する。

### P5　層分割の対照にも同じ方向別転送費を適用　5×2=10

`engine/include/strata/core/pcie_dual_gpu_kv_pipeline_planner.hpp` の `DualGpuKvPipePlanner::plan` は独立したホスト試算。native FFN の実行経路には接続しない。

- [ ] HC に `same_cut_same_cost`。`rx7800xt_plus_rtx3060_oculink_gen3x4()`、2層、各100 MiB、KV 1024 B/層/token、H=4096、context=4096、batch と max_micro_batches は1、`plan(topo,w,false)`。1+1 の同一配置で `near(p.effective_speedup,p.naive_50_50_speedup)` を検査。共通試験で戻り0は両方0.727795、1 MiB では0.432068対0.727795を再現。
- [ ] 同関数内の方向別スケジュールを `evaluate_pipe(double stage0_ms, double stage1_ms, uint32_t m) -> std::optional<double>` に抽出。候補と比較側で同じ整数分割、`HeteroWireCost::ms`、直列の戻り費用を使う。従来プロファイル無効時は既存式を維持。
- [ ] 共通試験で1 MiB の両者が 0.432068 近傍、総費用約0.808960 ms を確認。batch=65、2分割では33行と32行の独立計算に合わせる。比較側が容量外なら実行可能と表示しない。

## 統合確認

- [ ] `python3 tools/ci_hardware_free_all.py --quick --changed-only`、`python3 tools/check_kernel_dedup.py`、`python3 tools/check_kernel_dedup.py --check-env-hygiene` と `git diff --check` を実行。失敗・未実施・対象外を分ける。
- [ ] BOARD は [既存の準備済み探索と A/B](../../KFD_2GPU_RELAY.md#配置候補が多数ある場合の短時間探索) を使う。P1 は同一 GGUF で AR、P2 は同一実入力と物理幅、P3 は同一語彙で分割境界を対照にする。候補ごとに変える条件は一つ。実行レシート、方向別バイト、実ピーク、TTFT、確定 tok/s、品質と安定性を照合し、[採用条件](../../../AGENTS.md#hard-invariants) を満たすまで既定を変えない。
