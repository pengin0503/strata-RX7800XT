# Swift (`strata` / `q4_lite` GGUF) 未適用・未移植最適化の網羅調査と設計書

- **作成日**: 2026-12-13
- **対象ブランチ / 基準コミット**: `rx7800xt-opt` @ `ee5cd1799`
- **対象モデル・構成**: `Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS`（`14.47 GiB`）+ `PLE-Q8_0.gguf`（`--ple-io direct`）+ `mtp-rt-q4` + `draft_vocab_ja_code_95k.bin`
- **対象ハードウェア**: Ubuntu 24.04.5 LTS + apt ROCm 10.2 / RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GiB VRAM) / Ryzen 7 9700X / 32 GB DDR5-5600 / `0-SSD PASS`
- **現在地（定格 `auto`, `15360 MiB` display cap）**:
  - **16K Prefill**: `4,278.3 tok/s`（単体チャンク、Win11 記録 `4,152` 超え）
  - **32K Needle**: Prefill `4,211.6 tok/s` / Decode `150.97 tok/s`（Needle 3/3 PASS、Win11 32K JA `126.42` 超え）
  - **短文 Decode (`29+256`, `--spec 3`)**: JA `113.13 tok/s` / Code `154.77–156.20 tok/s`（`wait for rings 12.48 ms` + `mtp 1.52–1.72 ms` = `14.24 ms/round`）

---

## 0. 最新の `rocprofv3` ボトルネック内訳（`ee5cd1799`, Decode 29 rounds）

最適化設計の根拠となる `strata`（`q4_lite`）の最新 GPU カーネル時間内訳：

| 順位 | カーネル群 | GPU 時間 / round | 割合（Decode内） | 主な性質 |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `rdna_gr_up<3,false>` + `rdna_gr_down<3,2>` | `2.129 ms` | ~17.1% | HC BF16 帯域律速（`680 MB/rnd`） |
| 2 | `native_mmvq_multi_kernel` (`Q5K` `1.07` + `Q80` `0.55` + `Q4K` `0.40`) | `2.016 ms` | ~16.2% | **206 回/round** の個別起動（QKV/共有Exp等） |
| 3 | `native_down_lds_kernel` + `native_gu_lds_kernel` (`<21>/<22>`) | `1.756 ms` | ~14.1% | MoE ルーテッドエキスパート (`K=8`, 40層) |
| 4 | `native_q6_k_packed_kernel<3,true>`（ターゲット `lm_head`） | `0.914 ms` | ~7.3% | 248K 語彙 Q6_K (`415 MB` 読み出し) |
| 5 | `gdn_state_replay` + `gdn_step_split` + `gdn_conv_ab` | `0.770 ms` | ~6.2% | GDN 再帰・畳み込み（30層） |
| 6 | `native_q6_k_packed_kernel<1,true>`（MTP ドラフト `lm_head`, 95K語彙） | `0.664 ms` | ~5.3% | MTP `1.72 ms/rnd` の約 39% |
| 7 | `bf16_f32_mmvf_rows_kernel` + `rdna_kq_kernel` | `1.146 ms` | ~9.2% | Router/QSA 射影 |
| 8 | `copy_rows_from_mapped` + `wait_copy_i32` + `doorbell_publish_res` | `0.551 ms` | ~4.4% | ホスト/CPU 同期・コミット周辺 |
| 9 | `route_multi_k<256,8>`（既定 ON 化済み） | `0.246 ms` | ~2.0% | `1.22 → 0.25 ms` で 5.0× 改善済み |

---

## Tier 1: `strata` 本体へ実装済みだが `gfx1101` で未有効化・未実測の最適化（コード変更ゼロ〜最小で即 A/B 可能）

Round 4・PR #30・上流マージで `engine/src/` に入っているものの、**既定 OFF（opt-in）のまま Swift（Heretic `IQ3_XXS + PLE-Q8_0`）で未検証**の項目群。

### T1-1. Round-4 GDN Rolling Commit & 畳み込み履歴統合
- **既存実装**: コミット `2d885c1d4`, `a6e96ae6f`（[verify_kernels_gdn.cuh](file:///home/pengin0503/Strata/engine/src/kernels/cuda/verify_kernels_gdn.cuh), [gdn_conv_fusion.hpp](file:///home/pengin0503/Strata/engine/include/strata/kernels/gdn_conv_fusion.hpp)）
- **対象スイッチ**: `STRATA_GDN_COMMIT_SPLIT=1`（および `gdn_rolling` / `gdn_conv_fusion` の有効化フラグ）
- **狙いと設計**:
  - 現状 `gdn_state_replay`（`0.33 ms`）+ `gdn_step_split`（`0.26 ms`）+ `gdn_conv_ab`（`0.18 ms`）= `0.77 ms/rnd`。
  - Wave32 レーン間ロールと不連続畳み込み履歴の統合により、GDN 30 層の起動回数と HBM 往復を削減する。
- **期待効果**: `-0.15 〜 -0.25 ms/round`（100% ビット完全一致、KLD=0）。

### T1-2. Round-4 Verify Argmax + Non-Finite ガード融合 & Split Top-K
- **既存実装**: コミット `e7ee6b2be`, `99d978e66`（[verify_kernels_head.cuh](file:///home/pengin0503/Strata/engine/src/kernels/cuda/verify_kernels_head.cuh), [sampler.cu](file:///home/pengin0503/Strata/engine/src/kernels/cuda/sampler.cu)）
- **対象スイッチ**: `STRATA_VERIFY_FUSED_GUARD=1`, `STRATA_SAMPLER_PLAIN=1`, `STRATA_ARGMAX_MULTI=1`
- **狙いと設計**:
  - Verify 末尾の `argmax` と `non-finite` チェックを単一リプレイカウンタ配下で融合し、HIP Graph 内のノード数と同期回数を削減する。
- **期待効果**: `-0.08 〜 -0.15 ms/round`（100% ビット完全一致、KLD=0）。

### T1-3. Batched Mapped Commit / Wait-Hit 融合 / Early PLE Flag
- **既存実装**: コミット `34a91933d`（[verify_mapped.hpp](file:///home/pengin0503/Strata/engine/include/strata/core/verify_mapped.hpp), [verify_helpers.inl](file:///home/pengin0503/Strata/engine/src/core/verify_helpers.inl)）
- **対象スイッチ**: `STRATA_COMMIT_BATCH=1`, `STRATA_MTP_MULTI_COPY=1`, `STRATA_FUSE_WAIT=1`, `STRATA_FUSE_HITS=1`, `STRATA_ONE_TOKEN_COMMIT=1`, `STRATA_VERIFY_EARLY_PLE_FLAG=1/2`
- **狙いと設計**:
  - `copy_rows_from_mapped` / `wait_copy_i32` / `doorbell_publish_res`（計 `0.55 ms/rnd`）の起動・コピー・待機をバッチ融合する。
- **期待効果**: `-0.15 〜 -0.30 ms/round`（100% ビット完全一致、KLD=0）。

### T1-4. Shared Expert 並列ストリーム & Mixer 分岐オーバーラップ
- **既存実装**: [verify_helpers.inl](file:///home/pengin0503/Strata/engine/src/core/verify_helpers.inl)（`STRATA_SH_STREAM`, `STRATA_SIDE_MIXER`, `STRATA_QFUSE_HC`）
- **狙いと設計**:
  - 共有エキスパート（`native_mmvq_multi_kernel<Q80>`、`0.55 ms/rnd` の一部）とルーテッド MoE を独立ストリームで並列化し、60 CU の空きスロットを埋める（HIP Graph 内で fork/join イベント記録）。
- **期待効果**: `-0.15 〜 -0.35 ms/round`（100% ビット完全一致、KLD=0）。※ ストリーム分岐オーバーヘッドが勝つ場合は不採用。

### T1-5. Residency-Biased Routing（VRAM 常駐優先ルーティング）
- **既存実装**: [verify_helpers.inl](file:///home/pengin0503/Strata/engine/src/core/verify_helpers.inl)（`STRATA_ROUTE_RESIDENT=<margin>`, `STRATA_ROUTE_RESIDENT_RANKS=7-8`, `STRATA_ROUTE_PRIOR=<lambda>`）
- **狙いと設計**:
  - 表示付き `15360 MiB` 環境では `9,600〜9,838 / 10,240` エキスパート（94〜96%）が VRAM 常駐で、残り 4〜6% のミスが `pool 0.30〜0.76 ms/rnd` の CPU 待ちを生む。
  - 下位ランク（7〜8位）の僅差ミスのみ VRAM 常駐エキスパートへ寄せることで CPU 待ちをほぼゼロにする。
- **期待効果**: 短文 `-0.25 ms/rnd`、32K 長文 `-0.60 ms/rnd`（**要 KLD 計測：`<= 0.01` ゲート厳守**）。

### T1-6. `STRATA_EXPERT_NIBBLE=1`（事前展開 4-bit コード常駐）
- **既存実装**: [expert_nibble.hpp](file:///home/pengin0503/Strata/engine/include/strata/core/expert_nibble.hpp), [generate.cpp](file:///home/pengin0503/Strata/engine/src/program/generate.cpp)
- **狙いと設計**:
  - `IQ3_XXS` の gate/up エキスパートを VRAM 内で 4-bit コード展開済み形式で保持し、`native_gu_lds_kernel<21/22>`（`0.95 ms/rnd`）のアンパック ALU 負荷を削減する。
  - VRAM 増分が `+~1.2 GiB` あるため、表示付き `15360 MiB` では常駐スロット減とのトレードオフになるが、**ヘッドレス `15872 MiB`（T3-1）と組み合わせると最も効く**。

---

## Tier 2: `strata-mix`（`engine/src/mix/`）で実証・実装済みだが `strata`（Swift）に未移植の最適化

これまで `mix-s` 向けに開発・検証したものの、`strata` 本体（GGUF `IQ3_XXS` 経路）には未移植の設計群。

### T2-1. Packed Wave32 Q4_0 ドラフト `lm_head` カーネル移植（`mix_lmhead_q4` → `MtpDrafter`）
- **背景**:
  - `strata` 既存の `--mtp-q4 head` は ROCm 10.2 で逆に悪化（`132 → 109 tok/s`）した。これは `native_q6_k_packed_kernel` のような gfx1101 最適化パックドカーネルが Q4 側に無いため。
  - 一方 `strata-mix` では専用 Wave32 Q4 `lm_head`（`STRATA_MTP_LMHEAD_Q4=1`）が大幅に効き、しかも **MTP ドラフト専用のためターゲット出力は 100% ビット完全一致（KLD=0）**。
- **設計仕様**:
  - `MtpDrafter` の `dhead_`（`95,324 × 2048`）をロード時に `Q4_0`（または `Q4_K`）へパックし、Wave32 1-row/warp + `uint4` ロード + `dp4a` 相当の専用カーネル `native_q4_0_packed_mtp_kernel` で実行する。
  - `dhead_` VRAM 使用量が `152.7 MiB → ~92 MiB` に縮小し、`+60 MiB`（約 +50 エキスパートスロット）を VRAM キャッシュへ返却できる。
- **期待効果**: MTP ドラフト時間 `1.72 → ~1.25 ms/round`（**-0.47 ms/round、Decode +3.5%、KLD=0**）。

### T2-2. 同一入力 Dense 射影のマルチ行列 MMVQ 融合（`STRATA_MIX_FUSE_DENSE_PROJ` 相当）
- **背景**:
  - 最新 `rocprofv3` で第2位ボトルネックの `native_mmvq_multi_kernel`（`Q5K` `1.07 ms` + `Q80` `0.55 ms` + `Q4K` `0.40 ms` = **`2.02 ms/rnd`**）は、**1ラウンドあたり 206 回**も個別起動されている。
  - `strata-mix` では同一正規化入力 `x_q8_1` を共有する `Q/K/V/gate` や `shared_gate/shared_up`、`ssm_qkv/z` を 1 カーネル起動へ融合して大幅削減した。
- **設計仕様**:
  - `engine/src/kernels/cuda/native_mmvq_packed.cuh`（および `verify_record_*.inl`）に、同一量子化入力 `x_q8_1` を共有する最大 3〜4 行列（同一量子化型、例: `Q5_K` 同士・`Q8_0` 同士）を単一グリッドで処理する `native_mmvq_multi_fused_kernel` を追加。
  - ブロック ID 範囲 `[0, n_out_0)`, `[n_out_0, n_out_0+n_out_1)`, ... で出力先ポインタと重みポインタを切り替えるだけなので、**演算順序・数値は 100% ビット完全一致（KLD=0）**。
  - 起動回数を `206 → ~110 回/round`（`-96 launches/round`）に削減し、`x_q8_1` の L0/L1/MALL 再利用も向上。
- **期待効果**: `-0.35 〜 -0.60 ms/round`（**Decode +3〜5%、100% ビット完全一致、KLD=0**）。

### T2-3. O(1) Suffix Automaton ドラフト補強（`STRATA_MTP_AUTOSAM` 移植）
- **既存実装（`mix` 側）**: [mix_auto_sam.hpp](file:///home/pengin0503/Strata/engine/src/mix/mix_auto_sam.hpp)（`800 KB` 固定 RAM、O(1) 逐次更新）
- **設計仕様**:
  - `strata` の既存 `suffix drafts` は単純スライディング窓照合であり、長文・コード補完・JSON・エージェント反復ターンでのヒット率が限定的。
  - `mix_auto_sam.hpp` を `strata` の `speculation` ループへ接続し、`min_match >= 4` の確信度が高い継続のみ MTP ドラフト末尾へ補強（または MTP と併用）する。
  - ターゲット側の Verify で 100% 検証されるため **出力は完全にビット一致（KLD=0）**。
- **期待効果**: Code / JSON / 長文反復プロンプトで平均受理トークン数 `+0.2〜0.5 tok/round`（**+8〜18%**）。短文一般日本語ではオーバーヘッドゼロ。

### T2-4. MoDES / ProSE 中間層 Adaptive Top-K エキスパート剪定（`STRATA_MIX_TOPK_MID` / `STRATA_MIX_TOPK_MASS` 移植）
- **既存実装（`mix` 側）**: [mix_main.cpp](file:///home/pengin0503/Strata/engine/src/mix/mix_main.cpp)（L175–217）
- **設計仕様**:
  - 現状の `strata` は全 40 層で固定 `K=8` を計算し、`native_down_lds_kernel` + `native_gu_lds_kernel` に **`1.76 ms/rnd`** を費やしている。
  - `route_multi_k<256, 8>` の出力後に、境界保護（層 `0..5` と `34..39` は `K=8` 固定）を維持しつつ中間層（`6..33`）のみ **累積確率質量 `>= 0.92`（`min_k=5`）または `K=6`** で下位 1〜2 エキスパートをスキップする。
  - `IQ3_XXS` の `Heretic` で固定ベースライン KLD（`<= 0.006〜0.01`）と 32K Needle 3/3 を必ず検証する（opt-in 設計）。
- **期待効果**: MoE 読み出し量 `-18〜25%` → **`-0.35 〜 -0.45 ms/round`（Decode +3%）**、かつ CPU エキスパートミス率も同時低減。

### T2-5. Hybrid Hot-INT8 / Cold-Q4_0 長文 KV ページング（`STRATA_MIX_KV_HYBRID` 移植）
- **既存設計**: [MIX_S_1M_HYBRID_KV_DESIGN.md](file:///home/pengin0503/Strata/docs/agy/MIX_S_1M_HYBRID_KV_DESIGN.md)
- **設計仕様**:
  - `strata` は既に `--kv k8v4`（`816 B/cell`）と `--kv-resident N` を持つが、256K〜1M コンテキストでは RAM/PCIe ストリーミング帯域がボトルネックになる。
  - 直近ウィンドウ（例: Sink + 最新 8K〜16K）を VRAM `INT8`、それ以前の Cold KV を RAM `Q4_0`（約 `560 B/cell`）で保持するハイブリッド化により、**32 GB RAM + 16 GB VRAM・0-SSD のまま 256K〜512K+ を高スループット維持**できる。

---

## Tier 3: システム・ハードウェア・ROCm 10.2 基盤最適化（設計済み・Swift 未適用）

### T3-1. ヘッドレス RX 7800 XT 運用（9700X iGPU ディスプレイ移行、`STRATA_HIP_SAFE_CAP_MIB=15872`）
- **既存ガイド**: `/linux-igpu-headless` スキル、[AGENTS.md](file:///home/pengin0503/Strata/AGENTS.md)
- **狙いと設計**:
  - 現在の `15360 MiB`（display 接続）から **`15872 MiB`（`+512 MiB`）** へ拡張すると、`--expert-cache` を `8400 → ~9000+` へ引き上げられる。
  - `Heretic IQ3_XXS` の 10,240 エキスパートが **ほぼ 100% VRAM 常駐** となり、Decode 中の CPU エキスパート実行（`pool 0.30–0.76 ms/rnd`）が消滅。さらに 16K/32K Prefill で PCIe ストリームするエキスパート数も減る。
- **期待効果**: 短文 Decode **`+3〜5%`**、32K 長文 Decode **`+5〜8%`**、16K/32K Prefill **`4,278 → 4,450+ tok/s`**。

### T3-2. GPU 電力プロファイル `COMPUTE`（`pp_power_profile_mode=5`）常時化 + PR #30 `hipBLASLt` アルゴリズムキャッシュ最適化
- **既存ガイド**: [ROCM102_PER_PROCESS_OVERLAY_GUIDE.md](file:///home/pengin0503/Strata/docs/agy/ROCM102_PER_PROCESS_OVERLAY_GUIDE.md), [hipblaslt_algo_cache.hpp](file:///home/pengin0503/Strata/engine/include/strata/core/hipblaslt_algo_cache.hpp)
- **現状確認**: `/sys/class/drm/card*/device/pp_power_profile_mode` は現在 `0 BOOTUP_DEFAULT*` のまま。
- **狙いと設計**:
  - ユーザー承認済みの `5 COMPUTE` プロファイル適用により、細粒度の Decode カーネル間での GFXCLK/FCLK ドループを抑制。
  - さらに PR #30 の `hipblaslt_algo_cache` を Heretic `IQ3_XXS` の Prefill 形状（`N=2048, 8192, 512`）向けにウォームアップキャッシュ化することで、16K/32K Prefill の GEMM 時間を短縮。
- **期待効果**: Decode / Prefill 全体に **`+3〜6%`**（100% ビット完全一致、KLD=0）。

---

## 推奨実装・検証ロードマップ（ROI × 安全性順）

| フェーズ | 施策 | 実装コスト | 品質リスク (KLD) | 期待上積み（Decode / Prefill） |
| :---: | :--- | :---: | :---: | :--- |
| **Phase 1（即実測・コード変更ゼロ）** | **T1-1〜T1-4**（Round-4 GDN/Fused Guard/Commit Batch/SH Stream の A/B 一括検証） | 極小（環境変数のみ） | **0（ビット一致）** | `-0.4 〜 -0.8 ms/rnd`（Decode **+3〜6%**） |
| **Phase 2（システム設定）** | **T3-2**（`COMPUTE` モード適用）+ **T3-1**（ヘッドレス `15872 MiB` 移行時） | 極小〜小 | **0（ビット一致）** | Decode **+6〜10%** / 16K PF **4,500+ tok/s** |
| **Phase 3（高ROIカーネル移植）** | **T2-2**（マルチ行列 MMVQ 融合）+ **T2-1**（Packed Q4_0 MTP `lm_head`） | 中 | **0（ビット一致）** | `-0.8 〜 -1.1 ms/rnd`（Decode **+6〜8%**） |
| **Phase 4（投機・品質許容枠）** | **T2-3**（Auto-SAM 移植）+ **T1-5**（Resident-Rank Routing）+ **T2-4**（MoDES 中間層 Top-K） | 中 | T2-3: **0** / T1-5・T2-4: **要 KLD `<=0.01` 検証** | Code/長文 **+10〜20%**、JA **+5〜8%** |

**全フェーズ合算の到達見込み（Heretic `IQ3_XXS + PLE-Q8_0`, 0-SSD PASS）**:
- **1ラウンド時間**: `14.24 ms` → **`~11.8–12.4 ms/round`**
- **短文 JA Decode**: `113.13` → **`~130–140 tok/s`**
- **短文 Code Decode**: `156.20` → **`~180–195 tok/s`**
- **32K Needle 後 Decode**: `150.97` → **`~175–185 tok/s`**
- **16K / 32K Prefill**: `4,278` → **`~4,500–4,700 tok/s`**

---

## 追加調査で新たに発見した未適用最適化（Tier 4: 8 項目）

`engine/src/kernels/cuda/`・`engine/src/prefill/`・`docs/research/WAVE14_16_*` の全スイッチおよび設計書を網羅照合した結果、上記 13 項目とは別に以下の **8 項目** が Swift（`strata` / `Heretic IQ3_XXS`）で未適用・未実測のまま残っていることを確認した。

### T4-1. RDNA3 専用 `Q6_K` / `K-Quant` デコードカーネル群（実装済み・既定 OFF）
- **場所**: [rdna_mmvq.cu](file:///home/pengin0503/Strata/engine/src/kernels/cuda/rdna_mmvq.cu)（L9, L680, L701, L752）
- **対象スイッチ**: `STRATA_RDNA_Q6K=1`, `STRATA_RDNA_Q6K_V2=1`, `STRATA_RDNA_KQ_ALL=1`
- **狙い**: 最新プロファイルで `Q6_K`（`1.58 ms/rnd`）+ `Q5_K/Q4_K`（`1.47 ms/rnd`）= **`3.05 ms/rnd`** を占めるデコード射影を、`gfx1101` 向け専用 RDNA3 MMVQ 経路へ切り替える。コード変更ゼロで即 A/B 可能（KLD=0）。

### T4-2. 共有エキスパート SwiGLU + Q8_1 量子化融合（実装済み・既定 OFF）
- **場所**: [shared_expert.cu](file:///home/pengin0503/Strata/engine/src/kernels/cuda/shared_expert.cu)（L315）
- **対象スイッチ**: `STRATA_FUSED_SWIGLU_Q81=1`
- **狙い**: 共有エキスパートの `SiLU(gate) * up` と後段 `down` 用の `Q8_1` 量子化を 1 カーネルへ融合し、40 層分の起動オーバーヘッドと中間バッファ往復を削減する（KLD=0）。

### T4-3. RDNA3 Wave32 DPP デコード Attention（実装済み・既定 OFF）
- **場所**: [qsa_decode_attn.cu](file:///home/pengin0503/Strata/engine/src/kernels/cuda/qsa_decode_attn.cu)（L351）
- **対象スイッチ**: `STRATA_ATTN_RDNA3_DPP=1`
- **狙い**: QSA 層のデコード Attention（`NC=4`）を RDNA3 Wave32 DPP リダクションでビット完全一致のまま高速化。特に 32K〜192K 長文デコード時の `attn_chunk_kernel` に効く（KLD=0）。

### T4-4. Prefill 専用 PLE 非同期コピーストリーム（NVIDIA のみ既定 ON / HIP は既定 OFF）
- **場所**: [prefill.cpp](file:///home/pengin0503/Strata/engine/src/prefill/prefill.cpp)（L303–311）, [nv_defaults.cpp](file:///home/pengin0503/Strata/engine/src/core/nv_defaults.cpp)（L65, L97, L125）
- **対象スイッチ**: `STRATA_PLE_COPY_STREAM=1`（+ `STRATA_PLE_COMPACT=1` または `STRATA_PLE_COPY_STREAM_GENERIC=1`）
- **狙い**: NVIDIA 環境では既定 ON になっている PLE 行アップロードの専用ストリーム重畳が、HIP（`gfx1101`）では既定 OFF のまま残っている。16K / 32K / 96K Prefill での PLE 転送待ちを計算ストリームと完全オーバーラップできる（KLD=0）。

### T4-5. RDNA3 バンクコンフリクト回避 WMMA Swizzle カーネル（実装済み・既定 OFF）
- **場所**: [wmma_gemm.cu](file:///home/pengin0503/Strata/engine/src/prefill/wmma_gemm.cu)（L397, L506）, [kernels_gdn_hip_wmma.cuh](file:///home/pengin0503/Strata/engine/src/prefill/kernels_gdn_hip_wmma.cuh)（L52）
- **対象スイッチ**: `STRATA_RDNA3_WMMA_SWIZZLE=1`
- **狙い**: `64×128×64`・8-wave（256 スレッド）の LDS スウィズル付き RDNA3 WMMA カーネルで、16K / 32K Prefill の GEMM / GDN スループットをさらに引き上げる（KLD=0）。

### T4-6. 128B コアレスド 64 MiB MALL プリフェッチ（`STRATA_L2_PF=2`, 実装済み・既定 OFF）
- **場所**: [verify_kernels.cu](file:///home/pengin0503/Strata/engine/src/kernels/cuda/verify_kernels.cu)（L908–944）
- **対象スイッチ**: `STRATA_L2_PF=2`（`STRATA_L2_PF_BLOCKS=8` 等）
- **狙い**: 旧 `=1` は PCIe ストリーミング主体の部分常駐カードで悪化したが、`=2`（128B キャッシュライン整合 MALL プリフェッチ）は **96〜100% VRAM 常駐の Heretic `IQ3_XXS`（64 MiB Infinity Cache 搭載）** で未計測。

### T4-7. Heretic 専用 `expert-profile` の再採取（モデルアセット最適化）
- **現状**: 現在使用している `expert-profile-q4lite-freq.bin` は **2026-12-04 のベースモデル（`UD-IQ3_S`）で採取した古い頻度表**。
- **設計**: Heretic `IQ3_XXS` 自身で JA + Code のルーティング頻度を採取し直し、`--expert-profile` を更新する。表示付き `15360 MiB` 環境で VRAM から漏れる上位 4〜6%（約 400〜600 エキスパート）の配置精度が上がり、CPU ミス率と `pool` 待ちを無劣化（KLD=0）で削減できる。

### T4-8. Heretic 自己蒸留 MTP Head（FastMTP 型 1-layer `Q4_0` 再学習）
- **現状と根拠**: Heretic 短文 JA の MTP 受理率が `38–40%` に留まっている（32K Needle は `78%`）最大要因は、ベース Qwen4 由来の `mtp-rt-q4` と Heretic ファインチューン後重みとの出力分布ズレにある。
- **設計**: `WAVE14_16_TEN_OPTIMIZATION_BLUEPRINT` #6 に基づき、Heretic `IQ3_XXS` のロジットに対して 1 層 MTP Head のみを自己蒸留（KL 最小化）し、`Q4_0/Q4_0` サイドカーとして書き出す。
- **期待効果**: ターゲット Verify は 100% そのままのため **出力は完全一致（KLD=0）** のまま、短文 JA の受理率が `40% → 65–70%` へ改善し、**JA Decode が単独で `+35〜45%`（`113 → 155–165 tok/s`）** 跳ね上がる最大の一手。

---

### 網羅確認の結論
上記 **計 21 項目（Tier 1〜4）** で、`strata` 本体・`strata-mix`・PR #24/#27/#30・Round 4・`docs/agy/`・`docs/research/` に存在する Swift (`q4_lite` / `gfx1101`) 向けの有効候補はほぼ完全に網羅された（これ以外の既知候補は `STRATA_GR_FUSED` / `STRATA_HC_Q8` / `--mtp-q4` / `rdna_gr 3bcu` 等として実測済み・棄却済み）。

## Swift 本線の実装・検証対応表

上の設計時点での見込み値は実測値ではない。以下は Swift GGUF の
strata / q4_lite 経路を対象とする。ソースにスイッチがあっても、形状や
デバイス条件で実行されなければ Swift で実装済みとは扱わない。
比較コマンドと必要なファイルは [Swift 専用 A/B](../SWIFT_Q4LITE_AB.md) を参照。

| 項目 | 本線上の扱い | Swift で残る確認 |
|---|---|---|
| T1-1 GDN rolling / history | 既存 HIP 経路。分割、rolling、履歴融合を個別の比較にした。 | グループ化・履歴融合が発火したこと、採択後の状態と速度。 |
| T1-2 guard / sampler | HIP fused guard は row argmax と guard をそろえて比較。CUDA 専用だった通常 greedy の multi-CTA に、gfx1101 の別経路を追加。 | 通常 verify は既に multi-CTA。新経路は capture 外・ペナルティなしの sampler。確率サンプリングとも分けて測る。 |
| T1-3 commit / wait | 既存 mapped commit、multi copy、wait/hit、one-token、early PLE を各々比較。 | 対応する窓での発火・ビット一致。既定 ON 項目は切り分け試験。 |
| T1-4 shared / mixer | 既存 shared stream、side mixer、HC 量子化融合を比較。 | 単一 GPU の対象 verify 窓でイベント依存と実時間を測定。 |
| T1-5 resident router | 従来の 512×10 とは別に、Swift 256×8 の常駐優先を実装。7・8位だけを近接 logit の未選択常駐 expert と交換。 | 出力が変わるため KLD・Needle・CPU miss 数。 |
| T1-6 nibble | Swift 2048×512 向けに [1層の GU ミラー](STRATA_SWIFT_GFX1101_NIBBLE_MIRROR.md) を実装。既存スロットを残すため CPU/PCIe と prefill はそのまま。 | 生スロット、CPU/PCIe、prefill と予算の両立。 |
| T2-1 draft head | [Q4_0 packed Wave32](SWIFT_MTP_Q4_PACKED.md) を Swift のドラフトに配線。 | generic Q4 対 packed Q4、それとは別に元の Q6 との比較。 |
| T2-2 dense MMVQ | [同一入力の GDN/QSA/共有射影を融合](SWIFT_DENSE_MMVQ_T2_2.md)。 | Swift の型・形状での発火と出力一致。 |
| T2-3 Auto-SAM | Swift の suffix lookup を有界 4-token インデックスに置換できる。 | 索引メモリ、提案率・受理率と最終 tok/s を別々に計測。 |
| T2-4 中間層 Top-K | [Swift 256×8 部分常駐で実計算行を削減](SWIFT_MID_TOPK.md)。 | GPU/CPU 行数、採択結果、KLD と Needle。全常駐は対象外。 |
| T2-5 長文 KV | [INT8 hot-window CLOCK と古い完全ページの Q4_64 ホスト圧縮](SWIFT_KV_HOT_WINDOW.md) を単発生成で実装。GGML Q4_0・実行中の降格とは別。 | 長文で spill・ページミス・品質。serve / snapshot は個別検証。 |
| T3-1 headless | Swift A/B に安全な自動判定。確認できなければ display cap のまま。 | 物理的な iGPU 配線と BIOS は、このコード変更では行わない。 |
| T3-2 COMPUTE / Lt | GPU 専用で元設定に戻る比較モードと、[Swift の測定済み形状向け Lt 事前解決](SWIFT_HIPBLASLT_WARM.md) を実装。 | profile と tuning を別々に実機計測し、採用前に品質比較。 |
| T4-1 RDNA3 K-quant | 既存 Q6_K、V2、KQ_ALL の各比較。目的の量子化型を GGUF から確認する。 | 値 0 では無効にならない presence-only フラグと実 dispatch。 |
| T4-2 SwiGLU | 既存の共有 SwiGLU/Q8_1 融合を A/B。対応経路では既定 ON。 | B が A より速くても、既定設定からの新記録とは数えない。 |
| T4-3 DPP Attention | 既存 NC=4 Wave32 DPP を Swift で選択。 | B の発火と 32K〜192K の長文測定。 |
| T4-4 PLE 転送 | Swift Q8_0 direct は generic copy stream。IQ4_NL compact には切り替えない。 | pinned バッファ、複数 prefill chunk、転送重畳と出力。 |
| T4-5 WMMA Swizzle | 既存の RDNA3 Swizzle を Swift で比較。 | decode と prefill を混ぜず、対象 GEMM/GDN が発火したか確認。 |
| T4-6 MALL | 従来の無条件モードの再試行ではなく、CPU miss があり完了待ちの時だけ 128-byte prefetch を行う新経路を追加。既定 OFF。 | 同じ失敗経路を再採用しない。変更機構・固定参照と対象の CPU 待ちが条件。 |
| T4-7 expert profile | Swift 専用の採取ツールで、入力・保存先・保持プロンプトを分ける。 | GPU 上で計測して初めて候補ファイルができる。 |
| T4-8 draft head 蒸留 | [Swift 教師データ採取・Q4_0 出力スケール自己蒸留・検証付き読み込み](SWIFT_MTP_DISTILL.md) を実装。全 MTP ブロック再学習ではない。 | 実モデルから学習し、品質・受理率・速度を別々に確認。 |
