# Session 11 Part 23 (Wave 9) RX 7800 XT 実機確認・A/B 計測ランブック

この手順書は、プログラミング経験がない方でも **Ubuntu 24.04.5 LTS + ROCm 10.2 + AMD Radeon RX 7800 XT 16 GB (`gfx1101`)** の実機で、コピー＆ペーストだけで **Wave 9（Session 11 Part 23：`citri` & `RDNA-FAST` Deep Architecture Edition）** の確認・ROCm 10.2 コンパイル検証・A/B 計測を実行できるようにまとめています。

> **重要なご注意（現時点での計測状況）:**
> この環境では **実機 GPU ベンチマークはまだ実行されていません**。
> `dry-run` / `self-test` / `--json-plan` で出力される `tok/s` や `ms` はすべて `null` / `UNMEASURED` です。
> 実機で以下の手順を実行して初めて、実際の速度向上や差分（`Δ`）が確定します。

> **対象エンジン（2種類のみ・`strata-mix` は完全除外）:**
> 1. **Native `strata` Qwen4-35B-A3B Swift** (`strata`)
> 2. **Muse Glimmer 1.5-30B** (`strata-glimmer`)

## 1. 移植した 8 つの技術（デフォルト ON / `"0"` で即無効化）

Wave 9 では、`citri` と `RDNA-FAST` の深層アーキテクチャ最適化を RX 7800 XT（RDNA3, Wave32, 60 CU）向けに移植しています。すべて **デフォルト ON (`=1`)** で、もし不都合があれば環境変数を `"0"` にするだけで即座に元の安全な経路へ戻せます。

| Arm ID | エンジン | 移植元とコミット | 環境変数トグル (`0=OFF / 1=ON`) | わかりやすい説明 |
| :-- | :-- | :-- | :-- | :-- |
| `glimmer_w9_dual_head_attn8` | `glimmer` | `citri` `30470c0fa` | `STRATA_GLIMMER_W9_DUAL_HEAD_ATTN8=0/1` | 2 つのアテンションヘッドと 8 行分の処理を 1 つのカーネルにまとめ、GPU の呼び出し回数とメモリの読み込み回数を減らします |
| `glimmer_w9_gpu_direct_taps` | `glimmer` | `citri` `af745eeab` | `STRATA_GLIMMER_W9_GPU_DIRECT_TAPS=0/1` | 中間データ（タップ）を CPU 側へ一度戻さず、GPU メモリ内で直接次の処理へ受け渡して待ち時間を省きます |
| `glimmer_w9_verify_rows8_head` | `glimmer` | `citri` `f9c56c682` | `STRATA_GLIMMER_W9_VERIFY_ROWS8_HEAD=0/1` | 推測デコードの検証フェーズで、8 行まとめて出力層（LM-Head）の計算を実行し、処理の効率を上げます |
| `w9_mmq_j32_nospill` | `swift` (共有) | `RDNA-FAST` `f079734d` + `b02e9341` | `STRATA_W9_MMQ_J32_NOSPILL=0/1` | 行列計算（MMQ）のタイル幅を 32（J32）に合わせ、レジスタ溢れ（スピル = `SCR>0`）をゼロに保ったまま高速に計算します |
| `swift_w9_split_gate_up_mmvq` | `swift` | `RDNA-FAST` `1b6a3e10` | `STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ=0/1` | FFN 層の gate と up の行列計算を適切に分割し、RDNA3 の Wave32 実行ユニット（60 CU）を無駄なく稼働させます |
| `glimmer_w9_scale_probe_bf16` | `glimmer` | `citri` `5c676108` + `3811e7b5` | `STRATA_GLIMMER_W9_SCALE_PROBE_BF16=0/1` | 量子化スケールの事前計測（プローブ）と補正を BF16 精度でまとめて行い、計算精度と速度を両立します |
| `glimmer_w9_sse_pcache_4g` | `glimmer` | `citri` `ac5aaf9a` + `303a4ea6` | `STRATA_GLIMMER_W9_SSE_PCACHE_4G=0/1` | 長文（256K）向けに、よく使う先頭トークンの KV キャッシュを最大 4 GB の専用保護領域（SSE ガード付き）に保持して再計算を防ぎます |
| `w9_gelu_erfc_fastmod` | `swift` (共有) | `RDNA-FAST` `269ce53d` + `4f941e77` | `STRATA_W9_GELU_ERFC_FASTMOD=0/1` | 活性化関数（GELU の誤差補関数 `erfc`）の高速近似と、割り算の剰余（mod）を掛け算に置き換える `fastmod` で細かな演算を軽くします |

**累積比較モード:** Wave 5 (8 Arm) + Wave 6 (8 Arm) + Wave 7 (7 Arm) + Wave 8 (8 Arm) + Wave 9 (8 Arm) の **合計 39 Arm** を一括で比較する `ALL-ON` 対 `ALL-OFF` モード、および 1 Arm ずつ抜いて効き目を測る **Single-arm Leave-One-Out Ablation マトリクス（39 行・他 38 Arm ON）** に対応しています。

## 2. 守られる安全ルール（不変条件）

どの計測でも以下を自動でチェックします。違反するとエラーで止まり、壊れた結果を採用しない仕組みです。

1. `STRATA_KV_FP8=0`（固定）
2. `STRATA_HC_Q8=0`（固定）
3. `GPU_MAX_HW_QUEUES` は**未設定**（設定されている場合はエラー終了）
4. `SWAP_DELTA=(0, 0)`（計測中のスワップ増減ゼロ）
5. `SCR=0 B`（`llvm-readelf --notes` で全カーネルのスピル／スクラッチが 0 バイト）
6. Greedy Token ID の SHA-256 完全一致（OFF と ON で出力トークンが変わらないこと）
7. `strata-mix` コマンドを一切含まないこと

## 3. ステップ 1：リポジトリの確認（コピペ用）

ターミナルを開いて、次のコマンドをそのまま順番に実行してください。

```bash
cd ~/strata
git status -s
git branch --show-current
```

## 4. ステップ 2：GPU なしで動く事前チェック（今すぐ実行可）

```bash
# Wave 9 セルフテスト
python3 tools/rx7800xt_s11p23_ab_orchestrator.py --self-test

# Wave 9 ユニットテスト
python3 -m unittest tests/test_s11p23_ab_orchestrator.py -v

# JSON 計測計画の確認（Wave 9 の 8 Arm + 累積 39 Arm + Ablation 39 行）
python3 tools/rx7800xt_s11p23_ab_orchestrator.py --json-plan --engine all --json-out /tmp/s11p23_plan.json
```

`--dry-run` でも計画と不変条件だけを安全に確認できます。

```bash
python3 tools/rx7800xt_s11p23_ab_orchestrator.py --dry-run --engine all --markdown-out /tmp/s11p23_plan.md
```

## 5. ステップ 3：ROCm 10.2 `hipcc` / `llvm-objdump` 検証（Ubuntu 24.04.5 LTS 実機）

まず安全環境変数を整えてから、ROCm 10.2 ツールの存在とコンパイル検証を実行します。

```bash
# 安全な環境変数の設定
unset GPU_MAX_HW_QUEUES
export STRATA_KV_FP8=0
export STRATA_HC_Q8=0

# hipcc と llvm-objdump のバージョン確認
hipcc --version
llvm-objdump --version

# ROCm 10.2 コンパイル＆ASM 検証ツールの実行
if [ -f tools/rx7800xt_rocm102_asm_verify.py ]; then
  python3 tools/rx7800xt_rocm102_asm_verify.py --rocm-compile
else
  echo "INFO: tools/rx7800xt_rocm102_asm_verify.py はまだ未配置です"
fi
```

## 6. ステップ 4：ビルド・`SCR=0 B` 監査・逆アセンブル確認

```bash
# Swift と Glimmer のみをビルド（strata-mix はビルドしない）
bash tools/FAST-BUILD-RX7800XT-LINUX.sh --target strata
bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer

# RDNA3 (gfx1101) 逆アセンブルを書き出し
llvm-objdump -d --mcpu=gfx1101 build-rx7800xt-fast/strata > /tmp/s11p23_swift.s
llvm-objdump -d --mcpu=gfx1101 build-rx7800xt-fast/strata-glimmer > /tmp/s11p23_glimmer.s

# SCR=0 B 監査 + RDNA3 ISA 監査付き dry-run
python3 tools/rx7800xt_s11p23_ab_orchestrator.py \
  --dry-run --engine swift \
  --audit-elf build-rx7800xt-fast/strata \
  --audit-disasm /tmp/s11p23_swift.s \
  --json-out /tmp/s11p23_swift_audit.json

python3 tools/rx7800xt_s11p23_ab_orchestrator.py \
  --dry-run --engine glimmer \
  --audit-elf build-rx7800xt-fast/strata-glimmer \
  --audit-disasm /tmp/s11p23_glimmer.s \
  --json-out /tmp/s11p23_glimmer_audit.json
```

## 7. ステップ 5：実測結果の差分計算（実測 JSON 作成後）

実機で A/B ベンチマークを回して `/tmp/s11p23_measured.json` に実測値を保存したら、次のコマンドで自動差分計算と安全ゲート検証を実行します。

```bash
python3 tools/rx7800xt_s11p23_ab_orchestrator.py \
  --engine all \
  --measurements-json /tmp/s11p23_measured.json \
  --json-out /tmp/s11p23_compare.json \
  --markdown-out /tmp/s11p23_compare.md
```

## 8. よくあるエラーとすぐ直る対処法

1. **`FORBIDDEN_ENV_GPU_MAX_HW_QUEUES`:** ターミナルで `unset GPU_MAX_HW_QUEUES` を実行してやり直してください。
2. **`INVARIANT_STRATA_KV_FP8` / `INVARIANT_STRATA_HC_Q8`:** `export STRATA_KV_FP8=0 STRATA_HC_Q8=0` を実行してください。
3. **`SWAP_DELTA_NONZERO`:** ブラウザなどメモリを使うアプリを閉じるか、`sudo swapoff -a` の状態で再計測してください。
4. **`SCR_AUDIT_FAILED`:** `llvm-readelf --notes <バイナリ>` を確認し、`private_segment_fixed_size` が 0 より大きいカーネルを特定してください。
5. **`FORBIDDEN_ISA_V_DOT4_I32_I8`:** RX 7800 XT (RDNA3) では使えない命令が混ざっています。該当 Arm の環境変数を `"0"` にして一時回避してください。
6. **`TOKEN_HASH_MISMATCH`:** OFF と ON で生成されたトークンが違うため、その Arm は採用しないでください。
7. **1 つの技術だけ一時的に止めたい場合:** たとえば `export STRATA_W9_MMQ_J32_NOSPILL=0` のように `"0"` を指定して実行すると、他の 38 個は ON のまま安全に切り分けできます。
