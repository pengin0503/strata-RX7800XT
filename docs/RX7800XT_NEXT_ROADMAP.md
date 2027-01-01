# RX 7800 XT (`gfx1101`) + Ryzen 7 9700X 次期最適化 網羅調査レポート

<!-- docs-status: historical -->
> **履歴 / Historical reference.** Windows 11・Inkling・旧コミットの案。現行の優先順位ではない。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

調査日: 2026-12-02（ベース: `2f3de354d`・実装変更なし／調査のみ）
対象構成: Windows 11 / Ryzen 7 9700X (Zen 5, AVX-512) / 32 GB DDR5 / RX 7800 XT 16 GB (`gfx1101`, 60 CU, 64 MB Infinity Cache, 624 GB/s) / `Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf` + DFlash 2 + KV `fp8` + 128K

---

## 0. 最大の発見（一次データ裏取り）

現在の GGUF モデル（`Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf`）のテンソル型を直接ダンプしたところ、**名前は `IQ3_S` でも実体は 8 種類の混在量子化（GSQ-RCO）**であることが判明しました：

| テンソル | GGUF 型 ID | 量子化名 | 層数（全24層） | 現状の HIP デコード経路 |
|---|---:|---|---:|---|
| `ffn_gate_up_exps` (`w13`) | `16` | **IQ2_XXS** | **6 層 (25.0%)** | ❌ 汎用 `hip_gguf_decode_8_f16`（LDS LUT なし・NT なし） |
| `ffn_gate_up_exps` (`w13`) | `17` | **IQ2_XS** | **2 層 (8.3%)** | ❌ 汎用 `hip_gguf_decode_8_f16`（LDS LUT なし・NT なし） |
| `ffn_gate_up_exps` (`w13`) | `18` | **IQ3_XXS** | **6 層 (25.0%)** | ❌ 汎用 `hip_gguf_decode_8_f16`（LDS LUT なし・NT なし） |
| `ffn_gate_up_exps` (`w13`) | `19` | **IQ1_S** | **3 層 (12.5%)** | ❌ 汎用 `hip_gguf_decode_8_f16`（LDS LUT なし・NT なし） |
| `ffn_gate_up_exps` (`w13`) | `21` | **IQ3_S** | **4 層 (16.7%)** | ✅ 専用 LDS LUT + XOR `fdot2` + 64MB NT バイパス済み |
| `ffn_gate_up_exps` (`w13`) | `22` | **IQ2_S** | **3 層 (12.5%)** | ❌ 汎用 `hip_gguf_decode_8_f16`（LDS LUT なし・NT なし） |
| `ffn_down_exps` (`w2`) | `20` | **IQ4_NL** | **21 層 (87.5%)** | ❌ 汎用 `hip_gguf_decode_8_f16`（高速パスなし・NT なし） |
| `ffn_down_exps` (`w2`) | `42` | **GSQ-RCO 64elem (18B)** | **3 層 (12.5%)** | ❌ 汎用 `hip_gguf_decode_8_f16`（高速パスなし・NT なし） |

> [!IMPORTANT]
> 直前の `IQ3_S` 高速化＆Infinity Cache NT バイパスは、**`w13` のわずか 4/24 層（16.7%）と `w2` の 0/24 層（0%）にしか効いていなかった**にもかかわらず `--bench 4096` で +1.5 tok/s 伸びました。残りの **`w13` 83.3%（20 層）＋ `w2` 100%（24 層）が丸ごと手つかずの最大の鉱脈**です。

### 現行 `2f3de354d` の `STRATA_HIP_PROF=2` 内訳（32K コンテキスト, `B=1`）
`tot = 23.7 ms`（`unemb = 1.10 ms`）：
- **`attn = 6.37 ms` (26.9%)** — 32K 以上の長文脈で最大ボトルネック
- **`moe_w13 = 5.23 ms` (22.1%)** — 83.3% が汎用パス
- **`qkvrg = 3.11 ms` (13.1%)** — Q8_G32 Dense Trunk
- **`moe_w2_post = 3.10 ms` (13.1%)** — **100% が汎用パス（87.5% が `IQ4_NL`）**
- **`res_ctrl = 2.12 ms` (8.9%)** — 4 カーネル分割起動
- **`wo_post = 1.96 ms` (8.3%)** — Q8_G32 O-proj + ShortConv4
- **`unemb = 1.10 ms` (4.6%)** — 最適化済み（`1.85 → 1.10 ms`）

---

## 1. 最優先クラス（Tier S: 新規 AMD RDNA3 専用カーネル — 最大の伸びしろ）

### S1. `IQ4_NL`（`type 20`, `w2` の 21/24 層 = 87.5%）専用 RDNA3 高速デコード＋`v_perm_b32`＋NT バイパス
- **新規アプローチ（AMD 超特化）**:
  - `IQ4_NL` は 32 要素＝18 バイト（FP16 スケール 2B ＋ 4bit ニブル 16B）で、16 値の非線形テーブル（`kvalues_iq4nl[16]`）を引くだけ。
  - RDNA3 固有の **2 サイクル命令 `v_perm_b32`（`__builtin_amdgcn_perm`）** を使えば、16 エントリの LUT 参照を **4 要素同時に 1 命令**で実行可能（LDS 不要・バンクコンフリクトゼロ）。
  - さらに `__builtin_nontemporal_load` で 64 MB Infinity Cache をバイパスしつつ `fdot2_f32` で積和。
- **対象ファイル**: [ink_hip_codecs.hip.h](../engine/src/inkling2/hip/ink_hip_codecs.hip.h)（`k_moe_direct_w2_par`）
- **期待効果**: `moe_w2_post`（`3.10 ms`）の大幅短縮 → **Plain +3〜6 tok/s / DFlash 2 +5〜9 tok/s**（演算完全等価・VRAM 増 0）

### S2. 残り 5 種の GSQ-RCO `w13` 型（`IQ2_XXS`, `IQ3_XXS`, `IQ2_S`, `IQ1_S`, `IQ2_XS` = 20/24 層）の専用高速ループ＋半精度 LDS LUT＋NT バイパス
- **根拠**: 上流オープン PR **`#7357`（Metal: per-type GGUF expert kernels）** が同一モデル系統で **GSQ-RCO デコード 1.8 倍**を達成。
- **新規アプローチ**:
  - `IQ3_XXS`（6 層・25%）と `IQ2_XXS`（6 層・25%）の 2 型だけで `w13` の **50%** を占める。まずはこの 2 型＋`IQ2_S`（3 層）に事前 `half2` 化 LDS LUT＋分岐ゼロ XOR `fdot2`＋64 MB Infinity Cache NT バイパスを横展開。
  - さらにブロック（66B / 98B / 82B / 110B）を 1 バイトずつの 6 回ロードではなく、Wave32 の `uint32_t` コアレスド NT ロード＋`__shfl` 配布に統一。
- **期待効果**: `moe_w13`（`5.23 ms`）を大幅短縮 → **Plain +4〜8 tok/s / DFlash 2 +6〜12 tok/s**

### S3. GSQ-RCO Prefill 向け「8 トークングループ共有デコード」（上流 CUDA `93e5e3932` / PR `#7337` の RDNA3 WMMA 移植）
- **根拠**: 上流 CUDA コミット `93e5e3932` およびオープン PR **`#7337`**（`+24-30% GSQ-RCO IQ/IQ4_NL prefill`）。
- **内容**: Prefill MoE（`k_moe_grouped_w13_situ_wmma_128` / `w2`）で、`IQ2_XXS`/`IQ3_XXS`/`IQ4_NL` 等の重みブロックを 1 回だけデコードして複数トークングループ（WMMA タイル）で使い回す。
- **期待効果**: 4K / 32K Prefill **+20〜30%**（`2,146 → 2,600+ ppts` / `1,835 → 2,300+ ppts`）

---

## 2. 高優先クラス（Tier A: 長文脈・密層・DFlash 2 の構造改善）

### A1. 32K〜128K 長文脈 FP8 Attention の高速化（現在 `attn = 6.37 ms` @ 32K）
- **現状の課題**: [ink_hip_ops.hip.h](../engine/src/inkling2/hip/ink_hip_ops.hip.h#L1955-L2025) の `k3_flash_splitkv_part` は、32K でも `KSPLITS = 8`（192 ブロック）固定かつ `s_e4m3[256]`（FP32 LDS LUT を 1 反復 8 回引き）＋スカラー FP32 FMA。
- **改善案**:
  1. **長文脈アダプティブ `KSPLITS = 16`**（`seq_len >= 16384` で 384 ブロック化し 60 CU の GDDR6 レイテンシ隠蔽を強化）。
  2. **FP8→FP16 分岐ゼロビット変換＋`fdot2_f32`**（または `half2` LUT）：LDS バンク競合ゼロ＋RDNA3 の 2 倍レート `v_dot2_f32_f16` を活用。
  3. **SWA リング剰余のループ外巻き上げ**（上流 Metal コミット `727394894` の HIP 移植）。
- **期待効果**: 32K Decode `43.6 → 48〜52 tok/s`、128K Decode の大幅改善。

### A2. `res_ctrl`（現在 `2.12 ms/tok` = 約 9%）のカーネル融合（60-CU 対応）
- **現状の課題**: `B = 1` の dGPU では `k1_loop_ctrl_fused_norm_halo`（3 ブロックしか立たず 60 CU を遊ばせる）を回避しているため、各 visit で `rms3` → `down_hiocc3` → `up3` → `rms_norm_rows3` の **4 カーネル**を起動して 9 KB ベクトルを VRAM に往復させている。
- **新規アプローチ**:
  - `k1_loop_ctrl_up3` と `k_rms_norm_rows3` の 2 段融合（または `k1_loop_ctrl_down` の 64 チャネルを LDS 内で完結させ、60 CU 全体を使うマルチブロック融合版）。
  - さらに `loop_ffn_ctrl_down/gain/forget`（現在 BF16）を Q8_G32 化して帯域を約 48% 削減。
- **期待効果（訂正 2026-12-02、調査ラン4）**: 正直な見積もりは **0.15〜0.4 ms/tok**（永続 60 ブロック融合設計）。`2.12 ms` のプロファイル値は `STRATA_HIP_PROF=2` の visit 毎ドレインで膨らんだもので、重み読み（約 3.5 MB/visit）は融合では消えないため。なお MLP 側コントローラは `wo_post` 側に計上されるため、A2 は両方を対象にする必要がある

### A3. DFlash 2 チャット速度の引き上げ（現在 Chat `59.14` vs Plain `61.19`）
- **現状の課題**: `inkling_probe` で Code は `86.54 tok/s`（`1.415x`）と非常に速いが、Chat は受理率が低く `59.14 tok/s`（`0.966x`）と Plain をわずかに下回る。
- **改善案**:
  - 上流 CUDA コミット `6cbe48e05` / `d6d0e90f1`（固定コストモデル＆実測 tokens-per-ms ドラフト制御）の知見を取り入れ、低確信度ドラフト時の早期フォールバック（ドラフト長 0 への切替閾値調整）を 61 tok/s Plain / 86 tok/s Draft の実測比に合わせてチューニング。
- **期待効果**: Code `86+ tok/s` を維持したまま Chat を `59 → 61〜64 tok/s` へ引き上げ。

### A4. Dense Trunk の SF4 + Outlier-16 量子化（`STRATA_HALO_SF4_TRUNK`・オプトイン実験枠）
- **根拠**: [ink_hip_strixhalo_cfg.hpp](../engine/src/inkling2/hip/ink_hip_strixhalo_cfg.hpp#L51) にすでに設計枠 `bool sf4_trunk` が存在。
- **内容**: `qkvrg`（`3.11 ms`）＋`wo_post`（`1.96 ms`）＝計 `5.07 ms` の Q8_G32 トランク（652 MiB）を SF4+Outlier16 化すれば、帯域と VRAM をさらに約半減（~330 MiB 削減＋`~2 ms/tok` 短縮の可能性）。ただし精度（KLD / パリティ）検証が必須のためオプトイン候補。

---

## 3. 上流（`Niko1221/Strata`）から取り込むと有用な PR・Issue・コミット一覧

### エンジン機能・品質・バグ修正（v0.2.24 / `0.1.72` および Open PR）
| 番号 / コミット | 種別 | 内容 | RX 7800 XT への有用性 |
|---|---|---|---|
| **PR `#7112`** (`b2fb693b4`) | Merged (HIP) | **Tiled ViT Full Attention**（画像処理 **8.7 倍高速化**、層あたり 19 倍） | ★★★ 純粋 HIP で `gfx1101` にそのまま移植可能。マルチモーダル利用時に絶大 |
| **PR `#7368`** (`04028bfef`) | Merged (CUDA) | Global Prefill Attention の出力累算を FP32 化 | ★★☆ 長い反復プロンプトでの NaN / 出力崩壊を防止（HIP 側も同様確認・適用可） |
| **Commit `cb6470cbd`** | Merged (HIP) | 起動時に層ごとのエキスパート codec クラス件数を表示 | ★★☆ 今回の GSQ-RCO 混在型調査のような診断が一目で可能に |
| **Commit `ff17a139f` / `4ce01c3f0`** | Merged (Core) | `ink_kv_rule.hpp`（Inkling `--kv auto` = FP8 共通ルール） | ★★☆ `terminal` テストで唯一エラーになっていた `test_inkling_kv_auto.py` も完走化 |
| **Issue `#7497`** | Open Bug | **seed 未指定リクエストが固定シードに張り付く**（`temperature > 0` でも毎回同じ返答） | ★★★ 実利用上の明確なバグ。自フォークで先行修正可能 |
| **PR `#7534`** | Open Fix | `serve`: トークン上限到達時にスロットの `BDONE` を確実にドレイン | ★★☆ 連続リクエスト時のハング予防 |
| **PR `#7648` 群** (`#7650`–`#7661`) | Open Feature | **永続セッションチェックポイント・部分復元・分岐マウント・差分追記・ハッシュチェーン** | ★★★ **128K 長文会話の UX が劇的に向上**（再起動やブランチ分岐で 32K〜128K の再プリフィルが不要に） |
| **PR `#7180`** | Open Perf | バッチスロット用 VRAM をエキスパートキャッシュからオンデマンド借用（ソロ 0% 劣化・多並列 ~2 倍） | ★★☆ 複数エージェント同時利用時に有用 |
| **Commit `afb43ae35`** | Merged (Engine) | `--deterministic` / `STRATA_DETERMINISTIC=1` オプトイン再現モード | ★☆☆ パリティ検証やデバッグに便利 |
| **Commit `15955de8c`** | Merged (HIP R9700) | `ink_hip_r9700_v2.hip.h`（14,481 行: GQA4 FlashAttn・K-coalesced MoE 等） | ★★☆ RDNA4 専用命令を外せば `gfx1101` に流用できる構造が複数あり |

---

## 4. 推奨する着手順（ロードマップ案）

1. **フェーズ 1（最速・最大リターン）**: **S1（`IQ4_NL` `w2` 21層専用 `v_perm_b32` + NT バイパス）** ＋ **S2（`IQ2_XXS` / `IQ3_XXS` `w13` 12層専用 LDS LUT + NT バイパス）** → 演算完全等価のまま Plain **65〜70+ tok/s** / DFlash 2 **95〜100+ tok/s** 圏内を狙う。
2. **フェーズ 2（長文脈＆プリフィル強化）**: **A1（SWA リング剰余の巻き上げ＝採用済み `216382c8`；KSPLITS=16/32 と GQA-3 は悪化で不採用）** ＋ **S3（PR `#7337` 系 GSQ-RCO Prefill 8-TG 共有デコード）** ＋ **A2（`res_ctrl` 融合、効果は訂正後の 0.15〜0.4 ms/tok）**。
3. **フェーズ 3（機能・UX・品質の底上げ）**: **PR `#7112`（ViT 8.7×）** ＋ **Issue `#7497`（RNG シード修正）** ＋ **`ink_kv_rule.hpp` / `cb6470cbd`** ＋ **A3（DFlash 2 Chat 制御）** ＋（必要なら）**PR `#7648` 群（永続チェックポイント）**。


---

## 5. 追加候補（2026-12-02、Muse 追記 — pen の依頼による再点検）

### 5.1 残りの型の完全制覇（Phase 1 の続き、VM ラン3 `SUMMARY.md` §8 由来）

- **`IQ2_S`（type 22、`w13` 3 層）**: 格子が 1024 エントリで half2 LUT が 16 KB になるため、S2 のコピーは不可。2 レベル参照、または 8 KB の生 LDS＋都度変換といった新規設計が必要
- **`IQ1_S`（19、3 層）/ `IQ2_XS`（17、2 層）**: S2 と同型（7 ビット符号フィールド＋`ksigns`）の横展開
- **type 42（GSQ-RCO 64elem、`w2` 3 層）**: IQ4_NL と同じ 18 B ブロックの 2 ビットコード版（`(q-1)*d`）。これで `w2` が完成する
- `k_moe_direct_w2_reduce`（ハイブリッド CPU エキスパート経路）の IQ3_S 形は未着手

### 5.2 通常デコードの HIP グラフ化（訂正: 実装済み — 2026-12-02、調査ラン4で判明）

> **訂正**。この項の前提は誤り。plain B=1 デコードはこの HEAD で**既に完全に HIP グラフキャプチャ済み**で、新規実装するものはない。根拠（調査 `~/workspace/strata-fork-work4/INVESTIGATION.md` §0–§1）:
>
> - `forward_batch_chunk`（`ink_hip_backend.hip.cpp:6073-6077`）が `use_graph` を立て、plain B=1（単一スロット・画像なし・タップなし・logits 要求）は全条件を満たす。ヒット時は1回の `hipGraphLaunch`（約1,060 カーネル起動分を1ノードずつ含む）＋ logits D2H＋同期1回。未ヒット時は全ステップをキャプチャしてから起動する
> - 導入は上流コミット `a6adfb9d9` で、ロードマップのベース `2f3de354d` の祖先。見落としの原因は、ロードマップ §0 のプロファイルが `STRATA_HIP_PROF=2` で取得されていたことで、このモードは `prof_mode < 2` の条件により**キャプチャを無効化する**（さらに visit 毎にドレインを追加するため、プロファイル上の起動回数と実運用の起動回数は別物）
> - 残っている作業は、新規キャプチャではなく**PC 側での到達確認**（同じベンチを `STRATA_HIP_PROF` 未設定 vs `=2` で比較。未設定が速ければグラフは効いている）と、以下の縫い目だけ:
>   - グローバル KV プールを `alloc_slot` で事前確保し、128K までの約8回の再キャプチャをなくす
>   - 4つの記述子アップロードをキャプチャ済みのコピーに吸収、サンプリングが許す場合は argmax D2H（4 バイト）を使う（推定 0.05〜0.1 ms/tok）

- A2（`res_ctrl` 融合）とは相補的のまま: 融合はカーネル数自体を減らし、グラフは残った起動を1回にまとめる

### 5.3 gfx1101 向けメガカーネル（Phase 3 級の大物）

- ツリーには Strix Halo（`gfx1151`）用の `ink_hip_strixhalo_megakernel.hip.h` が既にあるが、gfx1101 では大半がコンパイル対象外
- Persistent 化は起動回数そのものを桁で減らす本命だが、工数とリスクは最大。着手判断は Phase 1〜2 の実測が締まってから

### 5.4 プリフィルの MMQ 方式（S3 の代替設計として記録）

- 本体 HIP（Qwen 側）には opt-in の ggml MMQ プリフィルがあるが、Inkling 経路には無い（コード確認済み）
- S3（既存 WMMA カーネル内での共有デコード）とどちらが速いかは設計比較が必要。同時にはやらない

### 5.5 調査したが見送り・対象外（2026-12-02 走査）

- 上流の直近 Issue/PR 200 件をタイトル走査: gfx1101 固有の新規 PR はなし（`#4789` は PCIe バイト計測の診断用、`#7248` は他モデル UD-IQ4_XS のバグ報告、`#7460` は採用済み）
- `nicejunjie/Strata-rdna3` の直近の主線は 7900 XTX 2 枚のテンソル並列と Qwen で、単一 7800 XT＋Inkling への転用点はなし
- Linux の DPM クロック固定（llama.cpp ROCm 界隈の定番調整）は Windows / WDDM では対象外
- INT8 WMMA（`iu8`）は S_K / SF4 経路で既に使用済み。GSQ-RCO の格子は int8 一様ではないため、IQ 系への直接転用は不可

---

## 6. MayaInk-AMD からの転用候補（2026-12-03、Muse 読解調査 — 実装は PC agy brief 参照）

対象: [FeliksMaks/MayaInk-AMD](https://github.com/FeliksMaks/MayaInk-AMD) v1.5.2（`alesha-pro/maya-inkling-mini` の `maya-ik2` エンジン `c520fd1` の HIP 移植、MIT）。コードは読解のみ・未実行。数値は全て作者自己申告（第三者検証なし）だが、交互実行 A/B・llama.cpp リファレンスゲート・試行して捨てた案の一覧まで公開されている。

**相手の実測（参考値、パック違いに注意）**: ISTA-DASLab GSQ-RCO IQ3_S（11.4 GB）/ FP16 KV / ctx 8,192 で、RX 7800 XT: decode 82.9（短）/ 77.8（4K 後）、prefill 2,508 @4K。RX 7900 XT: decode 103〜113、prefill 3,800。うちの現行（Abiray Unbound v3.1 / FP8 KV）: bench decode 64.6 @4K、prefill 2,237.1、probe plain 73.97。

**採用する診断**: GSQ 系の decode は帯域律速ではない（GSQ で約 1.1 GB/token = 帯域の約 1/8）。48 回の layer visit に連なる小カーネルのメモリレイテンシ連鎖が本体。よって転用候補は全て「レイテンシを潰す」系に絞る。

### 6.1 候補（優先順）

| # | 候補 | Maya 実測 | うちの現状 | 期待 / リスク |
|---|---|---|---|---|
| M-A | 小さい内積カーネルの**ロード先行バッチ化**（逐次「1 ロード→1 FMA」を「N 本先行ロード→同じ順序で FMA」に変更）: router / loop gates / attention sinks / MoE combine / attn merge | router 単体 93.5→100.4、周辺込み 99.7→108.6（7900 XT, UD） | router は hiocc 化済みだが loop gate の BF16 GEMV 等は逐次ロード型が残存。`res_ctrl` 2.12 ms/tok が主対象 | **加算順不変 = bit-identical**、低リスク。HIP graph 済みでもカーネル内のレイテンシ連鎖は残る |
| M-B | 出力ヘッドの**複数ブロック先行ロード**（v1.5.2: Q6_K 3 ブロック分を in-flight） | plain +0.5〜1%、DFlash 時 code 129→138（7900 XT） | unemb は LDS 化済みで 1.10 ms/tok 残存 | 小さいが確実。bit-identical |
| M-C | **FP8 KV decode attention の WMMA 化** + FP8→FP16 ビット操作変換（値 = exact/256、256 を logit/value スケールに畳み込む） | 94.0→103.2 @4K、89.5→95.5 @32K（7900 XT, UD） | A1 は scalar split-KV のまま。FP8 WMMA は gfx1201 専用コードのみ | A1 の実装方針の本命。工数 中〜大、長文脈ほど効く |
| M-D | Prefill: **型混在エキスパートを同一 WMMA タイル内で処理** + **chunk 4096 の A/B** | 型混在タイル化で prefill 2,510→3,102。chunk 4096 は 2048 比 +4〜8%（VRAM +1.3 GB、満杯時は逆転） | S3 未実施、SWA prefill chunk は 2048 | S3 と同方向。同時にはやらない（§5.4 と同じ規律）。chunk は設定 A/B のみ先行可 |
| M-E | Loop gate の **down 2 本 + mix の 1 パス融合**（入力と message を 1 回だけ読む） | prefill +3.3〜6.9%（v1.3.0） | A2（res_ctrl 融合）と同方向だが対象は prefill 側 | 加算順が変わる（token が変わり得る）ためリファレンスゲート必須 |

### 6.2 実施済み・対象外（Maya の勝ち筋でも、うちではやらない）

- **REQ8（dense をロード時に Q8_0 化、65→82）**: 発想はうちの Q8_G32 単一経路化と同じで実施済み。二重投資禁止
- **型別コンパイル済み expert カーネル（IQ3_XXS / IQ4_NL 等）**: Phase 1 で w13 全型 + w2（IQ4_NL / type 42）完了、48/48 テンソル。実施済み
- **rel-pos bias の in-kernel 計算**: 7900 XT で -6%（Maya 実測）。gfx1101 でも見込み薄
- **UD-IQ4_XS 対応**: 7800 XT では experts 13.1 GiB が収まらず約 7 tok/s（Maya 実測）。対象外
- **IK2_PIPE（gate/up+down の 1 dispatch 化、順序仮定あり）**: うちは HIP graph capture 済みで起動統合は不要。仮定が崩れると NaN の設計も採用しない
- **ロード時 warm-up**: 初回プロンプトのみ（511 で 1,557→2,248）。サーバ常用では優先度 低。やるなら最後

### 6.3 負の知識（Maya の「試して捨てた」一覧から、うちでも試さない）

- decode experts: down ブロックの先行フェッチ、両行の重み in-flight 化 → いずれも悪化
- Q8 projection の 6/9/18 ステップ先行ロード → 効果なし（M-A は対象カーネルを小さい内積に限定する根拠）
- トークン途中での queue flush → 悪化
- prefill expert タイル: 重み 2 ステップ先行、256 行タイル、ダブルバッファ（1 バリア/ステップ）、8 waves/SIMD 指定 → いずれも悪化または効果なし

### 6.4 進め方

PC agy 用 brief: `docs/AGY_BRIEF_MAYAINK.md`（M-A → M-B → M-D(chunk のみ) → M-C の順、M-E は M-A の結果を見て判断）。全ステップ bit-identical ゲート（M-E のみリファレンス合意率ゲート）+ 交互 A/B 計測 + 2 回失敗で停止。

---

## 7. 前段 7e2744623 のベースラインと第 3 段階設計（旧 Stage 3 Plan から統合）

本レポート（ベース `2f3de354d`）は同日・同一モデル（`Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf` + DFlash 2 + KV `fp8`）の [`RX7800XT_STAGE3_PLAN.md`](RX7800XT_STAGE3_PLAN.md)（ベース `7e2744623`）を新コミット側から網羅し直したものです。旧ページの固有値と設計案は以下に保存し、旧ページは履歴ポインタへ置換しました。

### 7.1 第 2 段階完了時点の実測（`7e2744623`）

- Prefill (4096 tok): `1,391.9` → **`2,143.8 tok/s` (+54.0%)**
- Plain Decode (4096 tok 後 `--bench`): `42.5` → **`50.8 tok/s` (+19.5%)**
- Plain Decode (`inkling_probe` code / chat): `49.8 / 49.7` → **`57.8 / 58.4 tok/s` (+16.0% / +17.5%)**
- DFlash 2 Decode (`inkling_probe` code / chat): `72.8 / 45.7` → **`75.9 / 51.7 tok/s`**
- `--selfcheck --kv fp8`: `PASS`

`STRATA_HIP_PROF=2`（`prompt=4096`, `kv=fp8`）:

| 経路 | 内訳 |
| --- | --- |
| Prefill (`B=2048`, 後半チャンク `tot=920.1ms`) | `moe_w13` 361.3ms (39.3%), `moe_w2_post` 176.7ms (19.2%) → MoE 合計 538.0ms (58.5%); `attn` 137.0ms (14.9%), `qkvrg` 102.9ms (11.2%), `wo_post` 60.4ms (6.6%), `res_ctrl` 58.0ms (6.3%) |
| Decode (`B=1`, pos 4096, `tot=21.8ms`) | `moe_w13` 5.35ms (24.5%), `moe_w2_post` 3.05ms (14.0%) → MoE 合計 8.40ms (38.5%); `qkvrg` 3.35ms (15.4%), `attn` 2.85ms (13.1%), `wo_post` 2.40ms (11.0%), `res_ctrl` 2.10ms (9.6%), `unemb` 1.90ms (8.7%) |

### 7.2 旧設計ターゲット A–D と現在の判定（新しいコミット／コードで解決）

- **A. Prefill MoE（IQ3_S）LDS LUT ＆ 16 要素一括デコード**: Prefill 時間の **58.5%（538ms / 920ms）** を占める Grouped WMMA MoE が `CODE_GGUF_RAW`（IQ3_S）重み展開で汎用 `hip_gguf_decode_8_f16()` を 1 スレッドあたり 2 回呼び、`kInkIq3SGrid`（512 × 4B = 2 KB）を 16 要素展開（`col` と `col + 8`）ごとに 4 回ランダムロード。両列は同一 32 要素サブブロック（`ib = (col & 255) >> 5`）に属するのに `d` / `sc` / `qh` を重複ロードしていた。該当箇所: `engine/src/inkling2/hip/ink_hip_codecs.hip.h` の `k_moe_grouped_w13_wmma` (L4683-4684), `k_moe_grouped_w2_wmma` (L4939-4940), `k_moe_grouped_w13_wmma_128` (L6736-6737), `k_moe_grouped_w2_wmma_128`。既存 LDS（`s_e4m3` / `s_sf4`）と `union` で `uint32_t iq3s[512]`（2,048 B）を共有（追加 LDS ゼロ）し、`desc.gu_code == CODE_GGUF_RAW && hdr->gu_type == 21u`（`w2` は `dn_type == 21u`）でブロック先頭 256 スレッド並列 2 命令ロード＋`hip_iq3s_decode_16_f16_lds(wr, col, ext_sc, s_iq3s, out0, out1)` を適用する案（計算式は元関数と等価、`--selfcheck` 検証、期待 2,144 → 2,500〜2,800 tok/s）。**判定: 本レポート §0・§6.2 のとおり type 21 専用 LDS LUT は既に実施済み（48/48 テンソル型別カーネル完了）**。
- **B. Decode Split-KV の 8 分割化**: `7e2744623` では `sc_splitkv_part_` は `KSPLITS = 4` 固定（`engine/src/inkling2/hip/ink_hip_backend.hip.cpp` L5260, L6430/6443、`k3_flash_splitkv_part<FP8, 4>` / `reduce<4>` を `dim3(c_.n_head, B, 4)` で起動）。`B=1, n_head=16` では 64 ブロックのみで 60 CU に 1 ウェーブ＋4 ブロックの tail effect があり、16K〜64K で Global Attention 8 層の `attn` が支配的になるため、`std::max(B, 4) * c_.n_head * 8 * 130 * 4`（増分 ~133 KiB）確保＋`B == 1 && !is_swa` で 8 分割（`16 × 8 = 128 blocks` = 60 CU × 2.13 wave、短い SWA window 1024 や `B > 1` は `KSPLITS = 4` 維持、数値誤差はオンライン softmax 結合誤差のみで KLD 実質ゼロ）を提案。**判定: 新しい `2f3de354d` では `KSPLITS = 8` 固定（§A1）に進展し、現行コードも `KSPLITS=8`（任意で 16、[`ink_hip_backend.hip.cpp:9515-9519`](../engine/src/inkling2/hip/ink_hip_backend.hip.cpp)）**。`4 → 8` の矛盾はコミットの新旧＋現行コードで解決済み。
- **C. `trunk_q8` 後の BF16 重み解放**: `ink_hip_backend.hip.cpp` L2198 で `q8_qkvrg` / `q8_wo`（約 435 MiB）生成後も BF16 `trunk_qkvrg_` / `trunk_bf16_[wo]`（約 820 MiB）が残存（参照 L6074, L6146, L7963, L8035, L9301, L9325 は Prefill `B > 16` と `exact_rows_` のみ）。Prefill 側 Q8 WMMA カーネルを追加できれば VRAM 約 -820 MiB 純減し、IQ3_S のまま 128K（KV `fp8` 2.0 GiB + DFlash 2 0.55 GiB）完全 VRAM 常駐が可能。A・B の後で検討、未実施。
- **D. `unemb`（1.90ms / 8.7%, 優先度低）**: `engine/src/inkling2/hip/ink_hip_ops.hip.h` L3288 `k_unembed_softcap` は語彙 200,058 × 2304 を読み、624 GB/s に対し既に約 70〜80% の実効帯域。単体改善余地は小さい。
- **旧推奨実施順**: A（4096 / 16384 tok prefill A/B + `--selfcheck`）→ B（16K / 32K / 64K Decode A/B + `--selfcheck`）→（128K 必要時）C。
