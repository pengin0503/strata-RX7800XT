# Session 11 Part 21 (Wave 7) RX 7800 XT 実機確認・A/B 計測ランブック

この手順書は、プログラミング経験がない方でも **Ubuntu 24.04.5 LTS + ROCm 10.2 + AMD Radeon RX 7800 XT 16 GB (`gfx1101`)** の実機で、コピー＆ペーストだけで **Wave 7（Session 11 Part 21）** の確認・ROCm 10.2 コンパイル検証・A/B 計測を実行できるようにまとめています。

> **重要なご注意（現時点での計測状況）:**
> この環境では **実機 GPU ベンチマークはまだ実行されていません**。
> `dry-run` / `self-test` / `--json-plan` で出力される `tok/s` や `ms` はすべて `null` / `UNMEASURED` です。
> 実機で以下の手順を実行して初めて、実際の速度向上や差分（`Δ`）が確定します。

> **対象エンジン（2種類のみ・`strata-mix` は完全除外）:**
> 1. **Native `strata` Qwen4-35B-A3B Swift** (`strata`)
> 2. **Muse Glimmer 1.5-30B** (`strata-glimmer`)

## 1. 変更点と全 23 Arm の構成（デフォルト ON / `"0"` で即無効化）

Wave 7 の最適化はすべて **デフォルト ON (`=1`)** です。問題があれば環境変数に `"0"` を指定してキルスイッチで即座に元の経路へ戻せます。

| Arm ID | エンジン | 区分 | 環境変数トグル (`0=OFF / 1=ON`) |
| :-- | :-- | :-- | :-- |
| `swift_w7_kq_gr_wire` | `swift` | Decode | `STRATA_SWIFT_W7_KQ_GR_WIRE=0/1` |
| `swift_w7_moe_router_wire` | `swift` | Decode | `STRATA_SWIFT_W7_MOE_ROUTER_WIRE=0/1` |
| `swift_asm_df2_head_w7` | `swift` | Decode | `STRATA_SWIFT_ASM_DF2_HEAD_W7=0/1` |
| `swift_w7_q4lite_wire` | `swift` | Decode | `STRATA_SWIFT_W7_Q4LITE_WIRE=0/1` |
| `swift_w7_prefill_wire` | `swift` | 8K Prefill | `STRATA_SWIFT_W7_PREFILL_WIRE=0/1` |
| `glimmer_w7_hotpath_wire` | `glimmer` | Hotpath | `STRATA_GLIMMER_W7_HOTPATH_WIRE=0/1` |
| `glimmer_asm_megagraph_w7` | `glimmer` | 256K Megagraph | `STRATA_GLIMMER_ASM_MEGAGRAPH_W7=0/1` |

**累積比較モード:** Wave 5 (8 Arm) + Wave 6 (8 Arm) + Wave 7 (7 Arm) の **合計 23 Arm** を一括で比較する `ALL-ON` 対 `ALL-OFF` モード、および 1 Arm ずつ抜いて効き目を測る **Single-arm Ablation マトリクス（23 行）** に対応しています。

## 2. 守られる安全ルール（不変条件）

どの計測でも以下を自動でチェックします。違反するとエラーで止まり、壊れた結果を採用しない仕組みです。

1. `STRATA_KV_FP8=0`（固定）
2. `STRATA_HC_Q8=0`（固定）
3. `GPU_MAX_HW_QUEUES` は**未設定**（設定されている場合はエラー終了）
4. `SWAP_DELTA=(0, 0)`（計測中のスワップ増減ゼロ）
5. `SCR=0 B`（`llvm-readelf --notes` で全カーネルのスピル／スクラッチが 0 バイト）
6. Greedy Token ID の SHA-256 完全一致（OFF と ON で出力トークンが変わらないこと）
7. `strata-mix` コマンドを一切含まないこと

## 3. ステップ 1：リポジトリの移動とパッチ確認（コピペ用）

ターミナルを開いて、次のコマンドをそのまま順番に実行してください。

```bash
cd ~/strata
git status -s
git branch --show-current
```

別の場所からパッチファイルを適用する場合は、次のようにします（`<PATCH_FILE>` を実際のファイル名に置き換えてください）。

```bash
git apply --check <PATCH_FILE>
git apply <PATCH_FILE>
```

## 4. ステップ 2：GPU なしで動く事前チェック（今すぐ実行可）

```bash
# セルフテスト
python3 tools/rx7800xt_s11p21_ab_orchestrator.py --self-test

# ユニットテスト
python3 -m unittest tests/test_s11p21_ab_orchestrator.py -v

# JSON 計測計画の確認（Wave 7 の 7 Arm + 累積 23 Arm + Ablation 23 行）
python3 tools/rx7800xt_s11p21_ab_orchestrator.py --json-plan --engine all --json-out /tmp/s11p21_plan.json
```

`--dry-run` でも計画と不変条件だけを安全に確認できます。

```bash
python3 tools/rx7800xt_s11p21_ab_orchestrator.py --dry-run --engine all --markdown-out /tmp/s11p21_plan.md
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

# Wave 7 ROCm 10.2 コンパイル＆ASM 検証ツールが配置されている場合に実行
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
llvm-objdump -d --mcpu=gfx1101 build-rx7800xt-fast/strata > /tmp/s11p21_swift.s
llvm-objdump -d --mcpu=gfx1101 build-rx7800xt-fast/strata-glimmer > /tmp/s11p21_glimmer.s

# SCR=0 B 監査 + RDNA3 ISA 監査付き dry-run
python3 tools/rx7800xt_s11p21_ab_orchestrator.py \
  --dry-run --engine swift \
  --audit-elf build-rx7800xt-fast/strata \
  --audit-disasm /tmp/s11p21_swift.s \
  --json-out /tmp/s11p21_swift_audit.json

python3 tools/rx7800xt_s11p21_ab_orchestrator.py \
  --dry-run --engine glimmer \
  --audit-elf build-rx7800xt-fast/strata-glimmer \
  --audit-disasm /tmp/s11p21_glimmer.s \
  --json-out /tmp/s11p21_glimmer_audit.json
```

## 7. ステップ 5：実測結果の差分計算（実測 JSON 作成後）

実機で A/B ベンチマークを回して `/tmp/s11p21_measured.json` に実測値を保存したら、次のコマンドで自動差分計算と安全ゲート検証を実行します。

```bash
python3 tools/rx7800xt_s11p21_ab_orchestrator.py \
  --engine all \
  --measurements-json /tmp/s11p21_measured.json \
  --json-out /tmp/s11p21_compare.json \
  --markdown-out /tmp/s11p21_compare.md
```

## 8. よくあるエラーとすぐ直る対処法

1. **`FORBIDDEN_ENV_GPU_MAX_HW_QUEUES`:** ターミナルで `unset GPU_MAX_HW_QUEUES` を実行してやり直してください。
2. **`INVARIANT_STRATA_KV_FP8` / `INVARIANT_STRATA_HC_Q8`:** `export STRATA_KV_FP8=0 STRATA_HC_Q8=0` を実行してください。
3. **`SWAP_DELTA_NONZERO`:** ブラウザなどメモリを使うアプリを閉じるか、`sudo swapoff -a` の状態で再計測してください。
4. **`SCR_AUDIT_FAILED`:** `llvm-readelf --notes <バイナリ>` を確認し、`private_segment_fixed_size` が 0 より大きいカーネルを特定してください。
5. **`FORBIDDEN_ISA_V_DOT4_I32_I8`:** RX 7800 XT (RDNA3) では使えない命令が混ざっています。該当 Arm の環境変数を `"0"` にして一時回避してください。
6. **`TOKEN_HASH_MISMATCH`:** OFF と ON で生成されたトークンが違うため、その Arm は採用しないでください。
