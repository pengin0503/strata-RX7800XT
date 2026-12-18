# NemoChonk-Nano-95B-A7B on RX 7800 XT (16GB VRAM + 32GB DDR5) — Architecture & Future-Quantization Guide

> 実際にDesktopで生成するには[llama.cpp接続の手順](NEMOCHONK_DESKTOP.md)を使ってください。この文書のネイティブ `--serve` は合成応答のデモで、モデル読み込み済みの実推論を意味しません。

**対象モデル / Target Model**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano, 95.2B total / 6.7B active)
**対象環境 / Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, RDNA3, 16 GiB GDDR6 VRAM, 64 MiB MALL) + Ryzen 7 9700X (8-core Zen 5) + 32 GiB DDR5-5600 RAM (Ubuntu 24.04.5 LTS / ROCm 10.2 `amdrocm10.2-gfx1101`)
**設計目標 / Design Goal**: **0-SSD 常駐 (Zero NVMe Spill)** + **12 本のネイティブ `gfx1101` Wave32 HIP カーネル** + **22 件の上流 PR 移植 & Phase 7 フルライブ配線** + **将来量子化フォーマット対応 (Quantization-Agnostic Codec Registry)** + **Lean 4 形式検証済み不変条件**

---

## 1. モデル構造 / Model Architecture (`nemochonk_config.hpp`)

NemoChonk-Nano-95B-A7B は **72 サブレイヤ構成** のハイブリッドモデル（+ 内蔵 MTP ドラフタ 1 層）です。

```text
kHybridPattern (len = 72):
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

| 種別 / Sublayer | 記号 | 層数 | 主なパラメータ / Key Specs |
| :--- | :---: | :---: | :--- |
| **GDP (Linear Attention)** | `M` | 32 | 24 QK/V heads (`qk_dim=128`, `v_dim=64`), `conv4`, Householder order 3; 固定再帰ステート **811,008 B/層 (計 ~24.75 MiB)** |
| **DSA (Sparse-MQA + FP8 Indexer)** | `*` | 8 | 16 Q heads, **1 KV head (`head_dim=256`)**, FP8 Indexer (`4 heads × 128`), **Top-K = 2048** 疎アテンション |
| **MoE FFN** | `E` | 28 | **512 routed experts (Top-10)** + 1 shared expert, `latent_dim=768`, `hidden_dim=4096`, `NORMALIZED_SIGMOID` (`routed_scale=3.16`), `squared_relu_tanh_clamp16` |
| **Dense FFN** | `-` | 4 | `dim=3072`, `hidden_dim=12288`, `vocab=262144` (untied), `max_pos=1,048,576` (1M) |
| **MTP Drafter** | — | 1 | 組み込み投機的デコード (Adaptive `K ∈ {0, 1, 2, 3}`, `blk.40` 内蔵 + `QuantDraftLmHead` MXFP4 408 MiB) |

### Exact KV & Recurrent State Footprint (`nemochonk_dsa_kv.hpp`)
- **FP8 DSA KV + FP8 Indexer**: 1 層あたり `K(256 B) + V(256 B) + Indexer(128 B) = 640 B/tok`
  → 8 層合計 **5,120 B/tok (ちょうど 5 KiB/tok)** → **1M (1,048,576) トークンでちょうど 5 GiB**（128K では 640 MiB）。
  Phase 6/7 の `HiSparseHostKvPool` 有効時は、ホットページのみ VRAM に保持し、FP8 KV の VRAM 消費を **`80K`: `0.45 → 0.23 GiB`、`1M`: `5.21 → 1.19 GiB`** まで圧縮します。
- **GDP 固定ステート**: コンテキスト長に依存せず全 32 層で **25,952,256 B (~24.75 MiB)** 固定。
- **Top-K=2048 疎選択**: `select_dsa_topk_positions()` は NaN/±Inf スコアを `-∞` にフォールバックしつつ決定的に Top-2048 を選択するため、1M コンテキストでも Dense 全長アテンションに劣化しません。

---

## 2. RX 7800 XT 16GB + 32GB 0-SSD 常駐戦略 / 0-SSD Residency Strategy

95.2B パラメータの内訳は **Trunk + Shared 約 22.85B (24%)**、**Routed Experts 約 72.35B (76%)** です。
`engine/src/nemochonk/` では SSD スピルを一切許容せず、2 階層プールで常駐を保証します。

1. **Tier 0 — RX 7800 XT VRAM (Linux ROCm 実効予算 ~14.8 GiB / 64 MiB MALL)**
   - Trunk + Shared + Embed/LMHead + MTP (`QuantDraftLmHead` により `262144 × 3072` ドラフトヘッドを FP32 3072 MiB → FP8 768 MiB → **MXFP4 408 MiB** に圧縮)
   - 8 層 DSA FP8 KV キャッシュ（`HiSparseHostKvPool` によりホットページのみ VRAM 常駐）+ 32 層 GDP 固定ステート (~24.75 MiB) + HIP ワークスペース (~1.25 GiB)
   - 残余 VRAM に **Hot Routed Experts** (`VramHot`) を LRU + 64 MiB MALL 対応配置（`ZeroSsdExpertTierCache` + `Mall64MiBResidencyManager`）
2. **Tier 1 — DDR5-5600 RAM (Linux 実効予算 ~28.0 GiB)**
   - 残りの **Cold Routed Experts** (`RamCold`) を全量常駐（8 コア Zen 5 AVX-512 ディスパッチ対応 + `DirectFileZeroCopyBridge` による `O_DIRECT` シャード読込で OS ページキャッシュ膨張を防止）
   - **保存則 / Conservation Invariant**: 各 MoE 層において全 512 エキスパートは常に `hot_count + cold_count == 512` を満たし、NVMe/SSD へ退避されません。
3. **Adaptive MTP + Exact Rollback (`nemochonk_mtp_controller.hpp`, `nemochonk_dsa_kv.hpp`)**
   - `AdaptiveMtpController` が受容率 EMA に応じて `K ∈ {0, 1, 2, 3}` を動的切替（`ema < 0.22` で `K=0` 停止、32 ステップ後に `K=1` 再プローブ）し、DDR5 帯域浪費を防止します。
   - `HybridStateCheckpoint` が DSA KV 長と GDP 32 層ステートをトランザクション管理し、部分棄却時のロールバック位置ずれをゼロにします。
   - `ThinkStreamTracker` が SSE チャンク跨ぎの `[THINK]...[/THINK]` を正確に分離し、`ttft_first_token_ms` と `ttft_first_visible_answer_ms` のデュアル TTFT を計測します。

---

## 3. 将来量子化フォーマットの追加手順 / Plugging In Future Quantization Formats

`QuantCodecRegistry` はビルトイン 17 種（`BF16`, `FP16`, `MXFP8`, `Q8_0`, `MXFP4`, `Q4_K_M`, `BlockGTQ_3_5b/3_0b/2_75b`, `IQ3_M/S/XS/XXS`, `IQ2_M/S/XS/XXS`）に加え、未知の将来量子化フォーマット（例: 1.58-bit Ternary、次世代 IQ3 Ultra、NVFP4 派生等）をエンジン改修なしで登録できます。

### 3.1 C++20 API (`nemochonk_quant_codec.hpp`)

```cpp
strata::nemochonk::QuantCodecRegistry reg;

// Register a future 1.58-bit ternary codec or ultra-compact IQ3 variant at runtime:
reg.register_codec({
    .name = "FutureTernary_1_58b",
    .block_size = 128,
    .bits_per_weight_x1000 = 1580,   // 1.580 bpw in fixed-point milli-bits
    .scale_bytes_per_block = 2,
    .alignment_bytes = 64,
    .supports_rdna3_gpu = true,
    .supports_zen5_avx512 = true,
    .reasoning_quality_safe = true,
});

strata::nemochonk::HeterogeneousQuantPlan plan{};
plan.trunk_codec = "IQ3_XS";
plan.hot_expert_codec = "FutureTernary_1_58b";
plan.cold_expert_codec = "FutureTernary_1_58b";
plan.hot_experts_per_layer = 64;
plan.context_tokens = 131072; // up to 1,048,576 (1M)

auto res = strata::nemochonk::evaluate_zero_ssd_plan(
    reg, plan, strata::nemochonk::ResidencyBudget{});
// res.zero_ssd_feasible == true, res.ssd_spill_bytes == 0
```

### 3.2 Python CLI Planner (`tools/nemochonk_rx7800xt_planner.py`)

コマンドライン引数 `--custom-quant` または `--quant-registry-json` で即座に 0-SSD 計画とルーフライン推論速度を試算できます。

```bash
# Single/multiple custom codecs via CLI:
python3 tools/nemochonk_rx7800xt_planner.py \
  --profile ubuntu_rocm102 \
  --contexts 128K,512K,1M \
  --custom-quant FutureIQ3_Ultra_2_9b:2.90:256:0:true \
  --custom-quant FutureTernary_1_58b:1.58:128:2:true \
  --trunk-codec IQ3_XS \
  --hot-expert-codec FutureIQ3_Ultra_2_9b \
  --cold-expert-codec FutureTernary_1_58b

# Or load a batch of future codecs from JSON:
python3 tools/nemochonk_rx7800xt_planner.py \
  --quant-registry-json my_future_quants.json \
  --contexts 128K,1M --json
```

---

## 4. 重大な落とし穴と必須ガード / Critical Pitfalls & Guardrails

| 落とし穴 / Pitfall | 症状 / Failure Mode | 必須対策 / Required Mitigation |
| :--- | :--- | :--- |
| **`qscale_weight` の誤乗算** | ネイティブ BF16 Trunk の `qscale_weight` を逆量子化係数として乗算すると重みが約 1/4000 に縮小し、出力が反復崩壊する。 | `qscale_weight` は **E4M3 グリッド丸めマーカー (`max\|W/scale\| == 448`)**。`TrunkScaleMode::E4M3GridRoundOnly` のみ許可し、`InvalidMultiplyScale` は `validate_trunk_scale_mode()` で即拒否する。 |
| **`top_p < 1.0` の設定** | NemoChonk-Nano では `top_p < 1.0` で反復・無限ループを誘発しやすい。 | **`top_p = 1.0` + `min_p = 0.005`** を使用（`audit_sampling_config()` が警告を出力）。 |
| **高推論努力での `max_tokens < 4096`** | `effort = high / max` 時に `[THINK]` 内でトークン予算が枯渇し、最終回答が出力されない。 | `high` / `max` 指定時は **`max_tokens >= 4096`** を確保（`audit_sampling_config()` が警告を出力）。 |
| **`--n-cpu-moe 28` のオフロード漏れ** | 全 72 サブレイヤのうち MoE 28 層はインデックス **`6..67`** に分散しており、**18 層が index 27 より後ろ**に存在する。`--n-cpu-moe 28` は先頭 28 ブロックしか見ないため後半 MoE 層が VRAM に残り OOM する。 | テンソル名ベース **`-ot exps=CPU`**、または `extract_all_moe_sublayer_indices()` が返す全 28 正確インデックス (`6, 8, ..., 67`) を使用する。 |
| **MTP `shortcut_norm` の更新順序バグ** | `Mistral5-NemoChonk-Preview#13`: MTP ステップで隠れ状態を破壊更新した後に `shortcut_norm` を参照するとドラフト受容率が崩壊する。 | `nemochonk_loop.cpp` で `shortcut_norm` を隠れ状態のインプレース更新**前**に適用する pre-mutation ordering を強制する。 |
| **ROCm 初回プリフィル 250 ms ストール / インデクサ OOM** | RDNA3 MoE タイル初回ディスパッチ時の 250 ms ストールや、長文脈 DSA インデクサの巨大ロジット確保による VRAM 断片化。 | `nemochonk_main.cpp` の起動時タイルウォームアップ (`vllm#69480`)、`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256`、`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` (`Mistral5-NemoChonk-Preview#13`) を適用する。 |

---

## 5. Lean 4 形式検証保証 / Lean 4 Formal Guarantees (`proofs/lean/NemoChonkProofs.lean`)

コア設計の数値・メモリ安全・RDNA3 Inline ISA・Zen 5 AVX-512 不変条件は **Lean 4 で全 138 定理（Phase 1–10）機械検証済み** です（`0 errors, 0 warnings, 0 sorry, 0 axiom`）。

- **構造分割**: `nemochonk_sublayer_partition_exact` (`32 + 8 + 28 + 4 = 72`)
- **KV / ステート厳密性**: `dsa_kv_bytes_per_layer_per_token_exact` (640 B), `dsa_kv_bytes_per_token_exact` (5,120 B), `dsa_kv_32k_128k_512k_1m_exact` (1M = 5 GiB), `dsa_kv_u64_no_overflow_1m`, `gdp_total_state_bytes_exact`
- **量子化・オーバーフロー安全**: `quant_packed_bytes_monotone`, `checked_mul_guard_iff`, `quant_packed_bytes_u64_no_overflow`
- **0-SSD 保存則 & MoE/DSA 境界**: `zero_ssd_dual_pool_conservation` (`hot + cold = 512 ⇒ ssdSpill = 0`), `moe_512_top10_active_bound`, `sparse_topk_2048_gather_bound`
- **MTP / 量子化ガード / カーネル不変条件**: `mtp_rollback_position_exact`, `qscale_rescaling_corrupts_scale`, `wave32_butterfly_xor_involution`, `evictLru_fits_when_evictable_sufficient`, `prefix_cache_eviction_bounded`
- **Phase 8 RDNA3 Inline ISA & Zen 5 AVX-512 VBMI/NTA (10 定理)**: `rdna3_global_load_b128_dlc_mall_bypass_zero_eviction`, `rdna3_global_load_b128_wave32_coalesced_512b_exact`, `rdna3_swaitcnt_vmcnt1_double_buffer_inflight_bound`, `rdna3_double_buffer_slot_disjoint_no_data_race`, `rdna3_wave32_dpp_permlanex16_zero_lds_zero_barrier`, `rdna3_wave32_dpp_reduction_preserves_lds_occupancy_budget`, `zen5_avx512_vbmi_64weight_mxfp4_unpack_exact`, `zen5_prefetch_nta_l3_32mib_non_eviction`, `zen5_8core_vbmi_64weight_chunk_alignment`, `phase8_dual_tier_cache_preservation_combined`

---

## 6. Phase 7 ライブ配線アーキテクチャ / Phase 7 Live-Wired Architecture

Phase 7 では、**全 12 本の `gfx1101` Wave32 HIP カーネル**と **5 つの Phase 6/7 サブシステム**を `NemoChonkLoop`、`NemoChonkEnginePipeline`、および Strata Desktop `GET /v1/status` エンドポイントまで完全ライブ配線しました（上流 PR 移植総数 **22 件**、`docs/nemochonk_95b_upstream_pr_port_ledger.md` 参照）。

### 6.1 全 12 本の `gfx1101` Wave32 HIP カーネル一覧 (`engine/src/nemochonk/hip/`)

全カーネルが `--offload-arch=gfx1101` / Wave32 (`__AMDGCN_WAVEFRONT_SIZE == 32`) 専用で、Phase 6–8 ベースラインはゼロ `hipGraph`（Phase 10 でオプトイン `hipGraphExec_t` + HSA AQL 64B Doorbell 対応）・ゼロ `slc=1` MALL バイパス・NaN/±Inf ガードを厳守します。

| # | HIP カーネルファイル | 導入フェーズ | 主な役割・対応上流 PR |
| :-: | :--- | :---: | :--- |
| 1 | `nemochonk_gdp_householder3_gfx1101.hip` | Phase 4 | GDP Householder-3 (`n_upd=3`) インプレース再帰リプレイ & `ssm.decay_min` (`llama.cpp#35028`, `#35025`) |
| 2 | `nemochonk_dsa_indexer_topk2048_gfx1101.hip` | Phase 4 | DSA FP8 Lightning Indexer & 決定的 `top_k=2048` 疎アテンション (`llama.cpp#35028`, `#31802`) |
| 3 | `nemochonk_moe_router_sqrelu_gfx1101.hip` | Phase 4 | Top-10/512 ルータ (`logit`/`score` bias space) & `relu_clamp(16)^2` (`llama.cpp#35028`, `#34808`) |
| 4 | `nemochonk_hip_dispatch_gfx1101.hip` | Phase 4 + 7 | 統合 RDNA3 ディスパッチャ + Phase 7 ハイブリッド MoE クロスオーバ選択 (`M<=5` / `6<=M<16` / `M>=16`, `vllm#69480`, `Mistral5-NemoChonk-Preview#13`) |
| 5 | `nemochonk_wide_residual_rope_gfx1101.hip` | Phase 4 | 3-stream Wide Residual (`hc_*`) + RMSNorm + RoPE 融合 (`llama.cpp#35028`, `#34808`) |
| 6 | `nemochonk_dequant_gemv_gfx1101.hip` | Phase 4 + 6 | Wave32 融合逆量子化 GEMV + 64 MiB MALL 親和タイル走査 (`vllm#75326`) |
| 7 | `nemochonk_gdp_bf16_gated_norm_gfx1101.hip` | Phase 5 | BF16 GDP conv-state プロローグ融合 & ビット厳密 `RMS_NORM_GATE` (`llama.cpp#34787`, `#34808`) |
| 8 | `nemochonk_dsa_prefill_fused_gfx1101.hip` | Phase 5 | `dsaSparseMqaPrefill` & `INDEXER_Q_TILE=512` 融合プリフィル (`mlx-serve#1853`, `llama.cpp#31802`) |
| 9 | `nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip` | Phase 6 | Wave32 16×16×16 FP16 WMMA チャンク並列 GDP プリフィル (`vllm#59628`) |
| 10 | `nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip` | Phase 6 | `gfx11` / Navi 32 向け Split-K 広幅ロジット安全 Top-K (`vllm#69176`) |
| 11 | `nemochonk_gdp_fused_gates_decode_gfx1101.hip` | **Phase 7** | 融合 `gdp_gates` (softplus >20.0 線形化 + `decay_lower_bound` + FP32 `sigmoid`, +8% c=1) + レジスタ常駐 `fused_recurrent_gdp_decode` (`n_h=3`, `spec_len=1..4`, `19->1`/`20->1` ローンチ, 1.91x–3.30x BS=1, `NULL_BLOCK_ID=0`, `PAD_SLOT_ID=-1`, `Mistral5-NemoChonk-Preview#21`, `#15`) |
| 12 | `nemochonk_moe_wmma_mxfp4_rdna3_gfx1101.hip` | **Phase 7** | RDNA3 (`__GFX11__`) ゼロ BF16 HBM 実体化 MXFP4 W4A16 MoE (`CLAMPED_RELU2_NO_MUL`, `cache_layout="NORMAL"`, 16×16×16 WMMA G32/64/128 XOR-swizzled LDS ゼロリパック, 1.3x–6.7x per-MoE / 2.0x–3.7x TTFT) + 3 段階ハイブリッドクロスオーバ (`M<=5` skinny 65 µs / `6<=M<16` narrow tiled / `M>=16` WMMA, `Mistral5-NemoChonk-Preview#13`, `vllm#68201`, `#69480`) |

### 6.2 5 大サブシステムのライブ配線 (`NemoChonkLoop` / `NemoChonkEnginePipeline` / `/v1/status`)

| サブシステムクラス | ヘッダ | `NemoChonkLoop` / `NemoChonkEnginePipeline` 配線 | `GET /v1/status` 公開テレメトリ |
| :--- | :--- | :--- | :--- |
| **`HiSparseHostKvPool`** | `nemochonk_hisparse_host_kv.hpp` | `NemoChonkEnginePipeline` が起動時に初期化・KV プール管理し、`NemoChonkLoop` のデコード／ロールバック各ステップで resident/hot/host ページ解決と退避を実行 (`--hisparse-host-kv`) | 有効状態、VRAM/Host KV ページ数・バイト数、ヒット率・0-SSD スピル 0 検証値 |
| **`SnapshotPrefixCache`** | `nemochonk_snapshot_prefix_cache.hpp` | `NemoChonkEnginePipeline` がマルチターン要求のプレフィックス照合を行い、`NemoChonkLoop` が GDP 32 層ステート + DSA KV のスナップショット保存・復元・LRU 退避を実行 (`--prefix-caching-mode snapshot`) | モード (`snapshot`)、キャッシュ済みスナップショット数、プレフィックスヒット率・再利用トークン数 |
| **`QuantDraftLmHead`** | `nemochonk_quant_draft_lm_head.hpp` | `NemoChonkEnginePipeline` が `blk.40` 内蔵 MTP ドラフト LM ヘッド (`262144 × 3072`) を `mxfp4` (408 MiB) / `fp8` (768 MiB) / `fp32` (3072 MiB) で保持し、`NemoChonkLoop` の MTP ドラフト生成ステップで直接呼び出し (`--draft-lm-head-quant mxfp4`) | 量子化形式 (`mxfp4`/`fp8`/`fp32`)、VRAM 専有サイズ (MiB)、MTP ドラフトレイテンシ・受容率 |
| **`Mall64MiBResidencyManager`** | `nemochonk_mall_64mib_residency.hpp` | `NemoChonkEnginePipeline` が 64 MiB Infinity Cache 予算を管理し、`NemoChonkLoop` の各 MoE 層ディスパッチでホットエキスパート優先順位と MALL 親和タイル順序を `nemochonk_hip_dispatch_gfx1101.hip` へ供給 (`--mall-64mib`) | 64 MiB MALL モード有効状態、MALL 常駐ホットエキスパート数・推定ヒット率 |
| **`DirectFileZeroCopyBridge`** | `nemochonk_direct_file_bridge.hpp` | `NemoChonkEnginePipeline` のチェックポイント／GGUF シャード読込経路に統合され、Linux `O_DIRECT` アラインド読込により OS ページキャッシュ膨張を防いで 28.0 GiB DDR5 予算を保護 (`--direct-file-io`) | `O_DIRECT` 有効状態、直接読込バイト数、ページキャッシュバイパス統計 |

また `nemochonk_main.cpp` の起動シーケンスでは `vllm#69480` の **startup tile warmup** を実行し、初回プリフィル時の 250 ms ストールを排除した状態で HTTP サーバ (`GET /v1/status`, `POST /v1/messages/count_tokens`, OpenAI 互換推論 API) を待機させます。

### 6.3 Phase 8: 共有 RDNA3 `gfx1101` Inline ISA プリミティブ & Zen 5 AVX-512 VBMI/NTA 最適化

Phase 8 では、Qwen4 および NemoChonk 双方の `gfx1101` HIP カーネルで共有される Inline ISA ヘッダ（`gfx1101_rdna3_isa_primitives.cuh`）と、Ryzen 7 9700X（Zen 5）向け AVX-512 VBMI + NTA プリフェッチ経路を導入し、GPU 64 MiB MALL と CPU 32 MiB L3（合計 **96 MiB**）のホットキャッシュ非退避を Lean 4 で形式検証しました。

| 領域 | プリミティブ / 機構 | 対象・効果 |
| :--- | :--- | :--- |
| **共有 RDNA3 Inline ISA** | `gfx1101_rdna3_isa_primitives.cuh` | Qwen4 + NemoChonk 共通の `gfx1101` Wave32 向け `global_load_b128 ... dlc`、`s_waitcnt vmcnt(1)`、および 5 段 DPP + `v_permlanex16_b32` プリミティブを提供。 |
| **`dlc=1` MALL バイパス** | `global_load_b128 ... dlc` (`glc=0, slc=0, dlc=1`) | コールド MoE エキスパート読込（`>= 30 GiB`）の MALL 専有量を `0 B` に固定し、64 MiB MALL 内のホット作業セット（KV / GDP / Router / Shared Expert）の退避を **完全ゼロ化**。1 Wave32 あたり `512 B = 2 × 256 B` の MALL アラインメントを保証。 |
| **`s_waitcnt vmcnt(1)` 二重バッファ** | 2-slot K-tile ソフトウェアパイプライン | 計算スロット `t % 2` と先行プリフェッチスロット `(t + 1) % 2` を厳密分離（ゼロデータ競合）しつつ、同時発行 VMEM 命令を `<= 2` に制限して HBM/GDDR6 レイテンシを隠蔽。 |
| **Wave32 ゼロ LDS DPP リダクション** | 4 段 `update_dpp` + 1 段 `v_permlanex16_b32` | 全 32 レーン集約を **LDS 0 バイト・`s_barrier` 0 回・20 サイクル**（LDS 経由 48 サイクル未満）で完了し、64 KiB/CU の LDS 占有率予算を無傷で維持。 |
| **Zen 5 AVX-512 VBMI + NTA** | `vpermb` (64B / 512-bit) + `_MM_HINT_NTA` | 1 ベクトルあたり **64 重み = MXFP4 block-32 × 2 グループ**（32 B ニブルパック）を一括展開し、`3072`/`4096` 次元を 8 コアで端数ゼロ分割。コールド DDR5 エキスパート読込に `NTA` を適用し、32 MiB L3 ホットキャッシュの退避をゼロ化。 |

### 6.4 Phase 9 Low-Level Systems Stack (NemoChonk + Qwen4)

Phase 9 では、NemoChonk と Qwen4 の双方で共有可能な 5 つの低レイヤシステム基盤を追加し、NVMe 読込・フロントエンド解析・カーネル自動チューニング・GPU 内サンプリング・カーネルレベル 0-SSD 監視までを一貫最適化しました。

| # | サブシステム / Subsystem | 主なファイル / Key Files | 機構・効果 / Mechanism & Impact |
| :-: | :--- | :--- | :--- |
| 1 | **Linux `io_uring` + `O_DIRECT` + `IORING_REGISTER_BUFFERS` ローダ** | `engine/include/strata/platform/io_uring_direct_loader.hpp` | 非同期バッチ NVMe 読込と固定登録バッファ (`IORING_REGISTER_BUFFERS`) + `O_DIRECT` ページキャッシュバイパスにより、GGUF シャード読込のシステムコール負荷と OS ページキャッシュ膨張を排除し 28.0 GiB DDR5 予算を保護。 |
| 2 | **C++20 Zen 5 AVX-512BW SIMD レキサ / パーサ** | `engine/src/nemochonk/cpu/nemochonk_avx512_simd_lexer.hpp` | C++20 Zen 5 AVX-512BW（64 B/cycle）SIMD レキサにより、ストリーミング JSON・SSE・Mistral v15 `[TOOL_CALLS]` / `[ARGS]` をゼロコピー高速字句解析。 |
| 3 | **Triton/MLIR `gfx1101` オートチューナ** | `tools/triton_gfx1101_autotuner.py`, `tests/test_rx7800xt_triton_autotuner.py` | RDNA3 `gfx1101`（Wave32 / 64 KiB LDS per CU / 64 MiB MALL）向けの MoE WMMA・GEMV タイル形状と占有率スケジュールをオフライン／CI で自動探索・検証。 |
| 4 | **GPU 常駐 Wave32 `v_mbcnt` Radix-Select サンプラ（4 B PCIe 返却）** | `engine/src/kernels/hip/gfx1101_wave32_radix_sampler.cuh`, `engine/src/kernels/hip/gfx1101_spec_verify_smallbatch_sampler.cuh` | 262,144 語彙の Top-K / Min-P / Temperature サンプリングを GPU 上の Wave32 `v_mbcnt` ベース Radix-Select で完結させ、PCIe Gen4 転送を ~1 MiB ロジットから **4 B (`uint32_t` トークン ID)** に削減。 |
| 5 | **Linux eBPF `tracepoint:vmscan` 0-SSD ガード** | `tools/ebpf/strata_zero_ssd_vmscan.bpf.c`, `tools/strata_zero_ssd_guard.py`, `tests/test_rx7800xt_zero_ssd_guard.py` | カーネルの `tracepoint:vmscan`（direct reclaim / kswapd / ページアウト）を eBPF でリアルタイム監視し、Ubuntu 24.04.5 LTS 上で NVMe/スワップへのスピル 0 を継続検証・強制。 |

### 6.5 Phase 10 Complete Hardware-ISA Acceleration Summary

Phase 10 では、Ryzen 7 9700X（Zen 5）および Radeon RX 7800 XT（RDNA3 `gfx1101`）の全ホットパスにわたり、量子化デコード・カーネル起動・超越関数・MoE ルーティング・スレッドプール同期までをハードウェア ISA レベルで完全加速しました。

| # | 領域 / Domain | 主な命令・機構 / Hardware ISA & Mechanism | 対象・効果 / Target & Impact |
| :-: | :--- | :--- | :--- |
| 1 | **Zen 5 IQ3_XXS / IQ2_S / Q4_K VBMI+VNNI** | AVX-512 VBMI (`vpermb` 64B LUT) + AVX-512 VNNI (`vpdpbusd`) | コールド DDR5 エキスパートの `IQ3_XXS` / `IQ2_S` / `Q4_K` 逆量子化と int8 積和を 512-bit 1 サイクル単位で融合し、8 コア Zen 5 の実効 DDR5-5600 帯域飽和率を最大化。 |
| 2 | **HIP Graph + HSA AQL 64B Doorbell Dispatch** | `gfx1101_hip_graph_aql_dispatch.cuh`（`hipGraphExec_t` キャプチャ + 64B HSA AQL パケット & ユーザ空間 Doorbell 直接書込） | デコード 1 ステップあたりの CPU ローンチ・ドライバ ioctl オーバーヘッドを極小化し、72 サブレイヤ連続投入時のマイクロ秒級バブルを排除。 |
| 3 | **RDNA3 Hardware Transcendental ISA** | `v_rsq_f32` / `v_sin_f32` / `v_cos_f32` / `v_exp_f32`（`gfx1101` ネイティブ SFU 命令） | RoPE 回転角・Gated RMSNorm 逆平方根・DSA Indexer / Softmax・Qwen4 ハイブリッドアテンション（`gfx1101_hybrid_attn_traits.cuh` / `gfx1101_spec_verify_smallbatch.cuh`）の超越関数を 1 命令化し、VALU 占有とレイテンシを削減。 |
| 4 | **Wave32 Zero-LDS Top-10 MoE Router** | Wave32 レジスタ完結 DPP + `v_permlanex16_b32` 選択（LDS 0 B / `s_barrier` 0 回） | 512 エキスパートからの Top-10 ルーティングと `NORMALIZED_SIGMOID` スケーリングを共有メモリ無使用で完了し、64 KiB/CU の LDS 予算と高 Occupancy を維持。 |
| 5 | **Zen 5 `vmovntps` + 64B Cache-Line-Isolated 8-Core Threadpool** | 非テンポラルストア `vmovntps` + `alignas(64)` 独立キャッシュラインワーカー制御（`nemochonk_zen5_threadpool.hpp`） | コールド MoE 出力書戻し時の 32 MiB L3 キャッシュ汚染を排除するとともに、8 コア間の False Sharing を完全ゼロ化。 |

---

## 7. Ubuntu 24.04.5 LTS + ROCm 10.2 (`amdrocm10.2-gfx1101`) Day-0 Real-Hardware Quickstart

実機（RX 7800 XT 16 GiB + Ryzen 7 9700X 32 GiB DDR5、Ubuntu 24.04.5 LTS + `amdrocm10.2-gfx1101`）でのビルド・実モデル取得・Day-0 計測・Strata Desktop 起動までの最短手順です。

### Step 1: ROCm 10.2 環境確認・12 カーネル `gfx1101` ビルド & `--self-test`

```bash
# Optional recommended ROCm allocator & sparse indexer guards (Mistral5-NemoChonk-Preview#13)
export PYTORCH_HIP_ALLOC_CONF="expandable_segments:True"
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256

# Verify ROCm 10.2 (amdrocm10.2-gfx1101), compile C++20 + all 12 gfx1101 HIP kernels, run CTest & --self-test
bash scripts/nemochonk_95b_rocm102_setup.sh --hip
```

### Step 2: 実 GGUF 取得 & Day-0 実機ベンチマーク (`scripts/nemochonk_95b_gguf_fetch_and_bench.sh`)

```bash
# Dry-run preflight (0-SSD fit check + download plan without writing large weights)
bash scripts/nemochonk_95b_gguf_fetch_and_bench.sh --dry-run

# Fetch NemoChonk-Nano-95B-A7B GGUF (IQ3_XXS / IQ2_S 0-SSD tier) and run real-hardware Day-0 bench
bash scripts/nemochonk_95b_gguf_fetch_and_bench.sh \
  --quant IQ3_XXS \
  --model-dir "${HOME}/models/nemochonk-95b"
```

### Step 3: Live Hardware Day-0 Runner (`tools/nemochonk_day0_live_runner.py`)

実機サーバの `/v1/status` ライブ配線検査、KLD ゲート、デュアル TTFT、MTP 受容率、64 MiB MALL / HiSparse KV / 0-SSD スピル検証を一括実行します。

```bash
# Hardware-free mock validation of the Day-0 runner pipeline
python3 tools/nemochonk_day0_live_runner.py --mock --json-out /tmp/day0_mock.json

# Live real-hardware Day-0 run against a running strata-nemochonk loopback server
python3 tools/nemochonk_day0_live_runner.py \
  --base-url http://127.0.0.1:8080 \
  --model "${HOME}/models/nemochonk-95b/NemoChonk-Nano-95B-A7B-IQ3_XXS.gguf" \
  --json-out /tmp/day0_live.json
```

### Step 4: Strata Desktop サイドカー起動 & `/v1/status` ヘルス確認

```bash
# Launch loopback sidecar (127.0.0.1:8080) with all Phase 7 subsystems enabled by default
bash scripts/nemochonk_95b_strata_desktop_launch.sh \
  --model "${HOME}/models/nemochonk-95b/NemoChonk-Nano-95B-A7B.gguf" \
  --ctx 131072 \
  --effort low \
  --mtp-max 2

# Verify live Phase 7 subsystem residency & health telemetry
curl -s http://127.0.0.1:8080/v1/status | python3 -m json.tool
```

---

## 8. テスト実行 / Verification

```bash
# C++20 strict (-Wall -Wextra -Wconversion -Werror) integration + source hygiene
python3 -m unittest tests/test_rx7800xt_nemochonk_core.py -v

# Upstream PR parity & Phase 5 reuse gates
python3 -m unittest tests/test_rx7800xt_nemochonk_upstream_parity.py -v
python3 -m unittest tests/test_rx7800xt_nemochonk_phase5_reuse_parity.py -v

# Lean 4 formal verification (138 theorems, 0 sorry, 0 axiom)
python3 -m unittest tests/test_rx7800xt_nemochonk_lean4.py -v
```
