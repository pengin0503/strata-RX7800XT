# Session 11 Part 24 (Wave 10) RX 7800 XT 実機確認・A/B 計測ランブック

この手順書は、プログラミング経験がない方でも **Ubuntu 24.04.5 LTS + ROCm 10.2 + AMD Radeon RX 7800 XT 16 GB (`gfx1101`)** の実機で、コピー＆ペーストだけで **Wave 10（Session 11 Part 24：`SageAttention-rocm` + `feather-attn` + `tela-rocm` Cross-Repo SOTA Edition）** の確認・ROCm 10.2 コンパイル検証・A/B 計測を実行できるようにまとめています。

> **重要なご注意（現時点での計測状況）:**
> この環境では **実機 GPU ベンチマークはまだ実行されていません**。
> `dry-run` / `self-test` / `--json-plan` で出力される `tok/s` や `ms` はすべて `null` / `UNMEASURED` です。
> 実機で以下の手順を実行して初めて、実際の速度向上や差分（`Δ`）が確定します。

> **対象エンジン（2種類のみ・`strata-mix` は完全除外）:**
> 1. **Native `strata` Qwen4-35B-A3B Swift** (`strata`)
> 2. **Muse Glimmer 1.5-30B** (`strata-glimmer`)

## 1. 移植した 8 つの技術（デフォルト ON / `"0"` で即無効化）

Wave 10 では、`SageAttention-rocm`、`feather-attn`、`tela-rocm` の 3 つのリポジトリから最新（SOTA）の最適化手法を RX 7800 XT（RDNA3, Wave32, 60 CU）向けに移植しています。すべて **デフォルト ON (`=1`)** で、もし不都合があれば環境変数を `"0"` にするだけで即座に元の安全な経路へ戻せます。

| Arm ID | エンジン | 移植元とコミット | 環境変数トグル (`0=OFF / 1=ON`) | わかりやすい説明 |
| :-- | :-- | :-- | :-- | :-- |
| `glimmer_w10_sage_st_ot` | `glimmer` | `SageAttention-rocm` `cce103fc` | `STRATA_GLIMMER_W10_SAGE_ST_OT=0/1` | 量子化アテンションのタイル分割（ST/OT）を使い、長文や検証フェーズでのメモリ読み書き量を減らして計算を速くします |
| `w10_lazy_exp_base_attn` | `swift` (共有) | `feather-attn` `1b6f016b` | `STRATA_W10_LAZY_EXP_BASE_ATTN=0/1` | アテンションの指数計算（`exp`）を必要なタイミングまで後回しにして基準値をまとめてずらすことで、重い演算回数を減らします |
| `w10_zero_repack_wmma_d128_256` | `swift` (共有) | `tela-rocm` `396aec5c` + `a6ab7764` | `STRATA_W10_ZERO_REPACK_WMMA_D128_256=0/1` | ヘッド次元 128/256 の行列データ（WMMA）を並べ替えずにそのまま読み込み、余計なメモリコピーを省きます |
| `swift_w10_fused_swiglu_q8` | `swift` | `tela-rocm` `a6ab7764` | `STRATA_SWIFT_W10_FUSED_SWIGLU_Q8=0/1` | 活性化関数（SwiGLU）と Q8 量子化の処理を 1 つのカーネルにまとめ、GPU の呼び出し回数と中間データの書き戻しを減らします |
| `glimmer_w10_dual_wmma_x2` | `glimmer` | `tela-rocm` `d84d8616` | `STRATA_GLIMMER_W10_DUAL_WMMA_X2=0/1` | 2 つの WMMA 行列命令を Wave32 レベルでペアにして同時に進め、RDNA3 の 60 CU を無駄なく稼働させます |
| `w10_gpu_flag_sync_sdma_q8` | `swift` (共有) | `tela-rocm` `953d5189` | `STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8=0/1` | GPU 内のフラグ同期と SDMA（専用転送エンジン）による Q8 データ転送を重ね合わせ、計算と転送の待ち時間を減らします |
| `glimmer_w10_vram_curve_pinload` | `glimmer` | `tela-rocm` `da108990` + `953d5189` | `STRATA_GLIMMER_W10_VRAM_CURVE_PINLOAD=0/1` | 16 GB の VRAM 使用カーブに合わせてピン留めメモリから効率よく読み込み、256K 長文＋LoRA 時も安定して動作させます |
| `w10_deterministic_smoothk` | `swift` (共有) | `SageAttention-rocm` `cce103fc` + `200b7171` | `STRATA_W10_DETERMINISTIC_SMOOTHK=0/1` | Key の平均値を決まった順序で引く（Smooth-K）ことで、高速化しつつ OFF/ON 間で出力トークンが完全に一致する決定性を保ちます |

**累積比較モード:** Wave 5 (8 Arm) + Wave 6 (8 Arm) + Wave 7 (7 Arm) + Wave 8 (8 Arm) + Wave 9 (8 Arm) + Wave 10 (8 Arm) の **合計 47 Arm** を一括で比較する `ALL-ON` 対 `ALL-OFF` モード、および 1 Arm ずつ抜いて効き目を測る **Single-arm Leave-One-Out Ablation マトリクス（47 行・他 46 Arm ON）** に対応しています。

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
# Wave 10 セルフテスト
python3 tools/rx7800xt_s11p24_ab_orchestrator.py --self-test

# Wave 10 ユニットテスト
python3 -m unittest tests/test_s11p24_ab_orchestrator.py -v

# JSON 計測計画の確認（Wave 10 の 8 Arm + 累積 47 Arm + Ablation 47 行）
python3 tools/rx7800xt_s11p24_ab_orchestrator.py --json-plan --engine all --json-out /tmp/s11p24_plan.json
```

`--dry-run` でも計画と不変条件だけを安全に確認できます。

```bash
python3 tools/rx7800xt_s11p24_ab_orchestrator.py --dry-run --engine all --markdown-out /tmp/s11p24_plan.md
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
llvm-objdump -d --mcpu=gfx1101 build-rx7800xt-fast/strata > /tmp/s11p24_swift.s
llvm-objdump -d --mcpu=gfx1101 build-rx7800xt-fast/strata-glimmer > /tmp/s11p24_glimmer.s

# SCR=0 B 監査 + RDNA3 ISA 監査付き dry-run
python3 tools/rx7800xt_s11p24_ab_orchestrator.py \
  --dry-run --engine swift \
  --audit-elf build-rx7800xt-fast/strata \
  --audit-disasm /tmp/s11p24_swift.s \
  --json-out /tmp/s11p24_swift_audit.json

python3 tools/rx7800xt_s11p24_ab_orchestrator.py \
  --dry-run --engine glimmer \
  --audit-elf build-rx7800xt-fast/strata-glimmer \
  --audit-disasm /tmp/s11p24_glimmer.s \
  --json-out /tmp/s11p24_glimmer_audit.json
```

## 7. ステップ 5：実測結果の差分計算（実測 JSON 作成後）

実機で A/B ベンチマークを回して `/tmp/s11p24_measured.json` に実測値を保存したら、次のコマンドで自動差分計算と安全ゲート検証を実行します。

```bash
python3 tools/rx7800xt_s11p24_ab_orchestrator.py \
  --engine all \
  --measurements-json /tmp/s11p24_measured.json \
  --json-out /tmp/s11p24_compare.json \
  --markdown-out /tmp/s11p24_compare.md
```

## 8. よくあるエラーとすぐ直る対処法

1. **`FORBIDDEN_ENV_GPU_MAX_HW_QUEUES`:** ターミナルで `unset GPU_MAX_HW_QUEUES` を実行してやり直してください。
2. **`INVARIANT_STRATA_KV_FP8` / `INVARIANT_STRATA_HC_Q8`:** `export STRATA_KV_FP8=0 STRATA_HC_Q8=0` を実行してください。
3. **`SWAP_DELTA_NONZERO`:** ブラウザなどメモリを使うアプリを閉じるか、`sudo swapoff -a` の状態で再計測してください。
4. **`SCR_AUDIT_FAILED`:** `llvm-readelf --notes <バイナリ>` を確認し、`private_segment_fixed_size` が 0 より大きいカーネルを特定してください。
5. **`FORBIDDEN_ISA_V_DOT4_I32_I8`:** RX 7800 XT (RDNA3) では使えない命令が混ざっています。該当 Arm の環境変数を `"0"` にして一時回避してください。
6. **`TOKEN_HASH_MISMATCH`:** OFF と ON で生成されたトークンが違うため、その Arm は採用しないでください。
7. **1 つの技術だけ一時的に止めたい場合:** たとえば `export STRATA_W10_DETERMINISTIC_SMOOTHK=0` のように `"0"` を指定して実行すると、他の 46 個は ON のまま安全に切り分けできます。
