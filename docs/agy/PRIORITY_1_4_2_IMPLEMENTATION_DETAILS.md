# Priority `1 → 4 → 2` 外部実装ディテール集（Avalon / vLLM #40977・#66491 / `nasone32`）

- **最終更新**: `2026-12-10`
- **用途**: `agy`（Neon）が Phase C の候補アーム（`1 → 4 → 2 → 9`）を設計・実装する際の**純粋な技術的事実・参照パッチ内訳**。手順は縛らず、実機 A/B の判断材料のみを整理。
- **共通前提**: 下記数値は `gfx1100`（96 CU / 96 MB IC）や `gfx1201` 等の外部参考値。RX 7800 XT（`gfx1101`, **60 CU / 64 MiB MALL**）では必ず再スイープし、`MIX1`（FWHT128+L=12）復号後 FP16/BF16 GEMM（`M > 5`）・`0-SSD`（`pswpin/pswpout/pgmajfault == 0`）・`ΔKLD <= 0.005` で判定する。

---

## 1. `freriadoc/Avalon`（優先度 1）
- **参照**: https://github.com/freriadoc/Avalon
- **移植価値の高い 3 部品**:
  1. **動的 ubatch（フェーズ間空き VRAM 貸し出し）**: Prefill フェーズで未使用の空き VRAM を一時的に ubatch / ワークスペースへ割り当て、Decode 遷移時に解放する設計（Avalon では `-ub 9536 → 32768` 相当で prefill `+11〜20%`）。RX 7800 XT では Display `14,848 MiB` / Headless `15,360 MiB` の安全天井を絶対超えないクランプ式を適用。
  2. **Qwen4 形状向け FP16 prompt カーネル**: `MIX1` 復号後の FP16/BF16 prefill GEMM（`M > 5`）の形状（Qwen4-35B-A3B の `hidden` / `ffn` / `qkv` 次元）に特化したタイル設計。
  3. **GDN linear-attention カーネル融合（起動回数 `53 → 39`）**: 入力正規化・conv1d+SiLU+decay・状態更新+出力正規化の境界を融合し、カーネル起動オーバーヘッドと中間 VRAM R/W を削減。
- **対象外**: expert prefetch / Hosted MoE / RAM arena（`mix-s` は全エキスパート 12.44 GiB VRAM 常駐のため不要）。MTP 適応は `--spec auto` 実装済みなのでコストモデル部分のみ参照。

---

## 2. `vllm-project/vllm` PR #40977 & Issue #66491 & `JartX/vllm`（優先度 2）
- **参照**: https://github.com/vllm-project/vllm/pull/40977 / https://github.com/vllm-project/vllm/issues/66491
- **アーキテクチャ要点**:
  1. **M 境界による Hybrid 振り分け（PR #40977 `RDNAHybridW4A16LinearKernel`）**:
     - `M <= 5`（Decode / 小投機窓）: `wvSplitK` 系の HIP skinny GEMM
     - `M > 5`（Prefill / 大検証窓）: Fused dequant + WMMA / Triton GEMM
  2. **WMMA フラグメント順のロード時リパック + 大 M での BF16 展開（Issue #66491 の知見）**:
     - スケール・ゼロ点を同一ストリームにインターリーブして `1–448` トークンを単一 HIP カーネル群でカバーし、それ以上の大バッチでは packed BF16 prefill GEMM へ切り替える 2 段構成が RDNA 系で高効率（`mix-s` では `MIX1` 復号後の `M > 5` FP16/BF16 GEMM へ応用）。
  3. **RDNA3 実測トリック 2 点（`JartX/vllm`）**:
     - **WMMA v4 `64×32` タイル**: Wave32 あたり `2 wmma / K-iter`
     - **LLVM `InstCombine` 対策**: ROCm が `v_dot2_f32_bf16` を畳んでスカラ化する現象を **`union` + ポインタキャスト** で回避（`llvm-objdump -d --mcpu=gfx1101` で命令残存を確認）。

---

## 3. `nasone32/llama.cpp-RDNA3-7900xtx-opt`（優先度 3）
- **参照**: https://github.com/nasone32/llama.cpp-RDNA3-7900xtx-opt
- **7900 XTX (`gfx1100`) でのパッチ別実測内訳（`gfx1101` 60 CU / 64 MiB MALL で再スイープ前提）**:

| 手法 / パッチ | 7900 XTX 参考値（Prefill / Decode） | `mix-s` RX 7800 XT への適用ポイント |
| --- | --- | --- |
| **MoE MMQ sizing RDNA3** | `+14.32%` / `+5.38%` | Track 4 最有力候補。`64 MiB` MALL と `60 CU` に合わせてタイル再探索 |
| **AMD #52 + `qwen4exp` channels-major GDN（`GDN_CHUNKED_BF16`）** | `+5.93%` / `+7.21%` | Track 3 最有力候補。Prefill / Decode 両方に効く |
| **AMD #63 compacted MoE tiling RDNA3** | `+4.39%` / `+0.86%` | Track 4 の補助（MoE パッキング効率化） |
| **#28313 `TOP_K` ROCm wave32/hybrid** | **`-6.45%`** / **`+11.82%`** | **重要**: Prefill では `-6.45%` 低下するため、**Decode（`M <= 5`）限定で有効化**し Prefill では従来経路を使う条件分岐が必須 |
| **#28213 QSA sparse-attention decode** | `+1.42%` / `+1.17%`（d8192） | 長文脈（192K/256K）向け補助 |
| **MoE expert cache** | Prefill 低下のため作者無効化 | `mix-s` は全エキスパート VRAM 常駐なので **不採用** |
