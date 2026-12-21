# Session 11 Part 22 (Wave 8) RX 7800 XT 実機確認・A/B 計測ランブック

この手順書は、プログラミング経験がない方でも **Ubuntu 24.04.5 LTS + ROCm 10.2 + AMD Radeon RX 7800 XT 16 GB (`gfx1101`)** の実機で、コピー＆ペーストだけで **Wave 8（Session 11 Part 22：`citri-museglimmer15-rx7900xtx` & `RDNA-FAST` 移植版）** の確認・ROCm 10.2 コンパイル検証・A/B 計測を実行できるようにまとめています。

> **重要なご注意（現時点での計測状況）:**
> この環境では **実機 GPU ベンチマークはまだ実行されていません**。
> `dry-run` / `self-test` / `--json-plan` で出力される `tok/s` や `ms` はすべて `null` / `UNMEASURED` です。
> 実機で以下の手順を実行して初めて、実際の速度向上や差分（`Δ`）が確定します。

> **対象エンジン（2種類のみ・`strata-mix` は完全除外）:**
> 1. **Native `strata` Qwen4-35B-A3B Swift** (`strata`)
> 2. **Muse Glimmer 1.5-30B** (`strata-glimmer`)

## 1. 移植した 8 つの技術（デフォルト ON / `"0"` で即無効化）

Wave 8 では、`kazuho/citri-museglimmer15-rx7900xtx`（以下 `citri`）と `serrynaimo/RDNA-FAST` の高速化手法を RX 7800 XT（RDNA3, Wave32, 60 CU）向けに移植しています。すべて **デフォルト ON (`=1`)** で、もし不都合があれば環境変数を `"0"` にするだけで即座に元の安全な経路へ戻せます。

| Arm ID | エンジン | 移植元とコミット | 環境変数トグル (`0=OFF / 1=ON`) | わかりやすい説明 |
| :-- | :-- | :-- | :-- | :-- |
| `w8_mul24_kquant_wmma` | `swift` (共有) | `RDNA-FAST` `55f0f28d` | `STRATA_W8_MUL24_KQUANT_WMMA=0/1` | 量子化行列のインデックス計算を RDNA3 の高速 24 ビット乗算（`mul24`）に置き換え、2 列同時計算でプリフィルを軽くします |
| `glimmer_w8_wmma_mins_32row` | `glimmer` | `RDNA-FAST` `4c2dacb8` | `STRATA_GLIMMER_W8_WMMA_MINS_32ROW=0/1` | 32 行まとめて WMMA（行列演算器）へ流し込み、最小値オフセット補正をまとめて処理して計算のムダを減らします |
| `w8_branchless_overfetch` | `swift` (共有) | `citri` `e6814e3c` | `STRATA_W8_BRANCHLESS_OVERFETCH=0/1` | 配列の端での「もし範囲外なら…」という分岐（`if` 文）をなくし、GPU 内のスレッドが待ち時間なく揃って走れるようにします |
| `glimmer_w8_oneshot_expand_f16` | `glimmer` | `citri` `6d7497f7` | `STRATA_GLIMMER_W8_ONESHOT_EXPAND_F16=0/1` | 圧縮された重み／データを 1 回で FP16 形式に展開し、何度も読み直すメモリ往復を減らします |
| `glimmer_w8_dflash_win_inject` | `glimmer` | `RDNA-FAST` `55f0f28d` | `STRATA_GLIMMER_W8_DFLASH_WIN_INJECT=0/1` | DFlash の推測検証ウィンドウをその場（in-place）で差し込み、余計なバッファコピーを省きます |
| `glimmer_w8_exclusive_arena` | `glimmer` | `citri` `497ea478` / `994dac73` | `STRATA_GLIMMER_W8_EXCLUSIVE_ARENA=0/1` | 16 GB の VRAM 内でスクラッチ領域と KV キャッシュ領域を専用に区画分けし、長文（256K）時の断片化や競合を防ぎます |
| `swift_w8_strided_gate_conv512` | `swift` | `RDNA-FAST` `8c59bad1` / `79b7e882` / `f36019e2` | `STRATA_SWIFT_W8_STRIDED_GATE_CONV512=0/1` | ストライド付きゲート処理と幅 512 の畳み込み（Conv512）を 1 つの RDNA3 カーネルにまとめ、起動回数を減らします |
| `w8_mmq_q8_repack` | `swift` (共有) | `RDNA-FAST` `0ab7d439` / `215a2470` / `ce78109f` | `STRATA_W8_MMQ_Q8_REPACK=0/1` | Q8 量子化データの並び順を RDNA3 が一気に読みやすい形へ並べ替え（リパック）、メモリ帯域のムダを減らします |

**累積比較モード:** Wave 5 (8 Arm) + Wave 6 (8 Arm) + Wave 7 (7 Arm) + Wave 8 (8 Arm) の **合計 31 Arm** を一括で比較する `ALL-ON` 対 `ALL-OFF` モード、および 1 Arm ずつ抜いて効き目を測る **Single-arm Leave-One-Out Ablation マトリクス（31 行・他 30 Arm ON）** に対応しています。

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

別の場所からパッチファイルを適用する場合は、次のようにします（`<PATCH_FILE>` を実際のファイル名に置き換えてください）。

```bash
git apply --check <PATCH_FILE>
git apply <PATCH_FILE>
```

## 4. ステップ 2：GPU なしで動く事前チェック（今すぐ実行可）

```bash
# Wave 8 セルフテスト
python3 tools/rx7800xt_s11p22_ab_orchestrator.py --self-test

# Wave 8 ユニットテスト
python3 -m unittest tests/test_s11p22_ab_orchestrator.py -v

# JSON 計測計画の確認（Wave 8 の 8 Arm + 累積 31 Arm + Ablation 31 行）
python3 tools/rx7800xt_s11p22_ab_orchestrator.py --json-plan --engine all --json-out /tmp/s11p22_plan.json
```

`--dry-run` でも計画と不変条件だけを安全に確認できます。

```bash
python3 tools/rx7800xt_s11p22_ab_orchestrator.py --dry-run --engine all --markdown-out /tmp/s11p22_plan.md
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
llvm-objdump -d --mcpu=gfx1101 build-rx7800xt-fast/strata > /tmp/s11p22_swift.s
llvm-objdump -d --mcpu=gfx1101 build-rx7800xt-fast/strata-glimmer > /tmp/s11p22_glimmer.s

# SCR=0 B 監査 + RDNA3 ISA 監査付き dry-run
python3 tools/rx7800xt_s11p22_ab_orchestrator.py \
  --dry-run --engine swift \
  --audit-elf build-rx7800xt-fast/strata \
  --audit-disasm /tmp/s11p22_swift.s \
  --json-out /tmp/s11p22_swift_audit.json

python3 tools/rx7800xt_s11p22_ab_orchestrator.py \
  --dry-run --engine glimmer \
  --audit-elf build-rx7800xt-fast/strata-glimmer \
  --audit-disasm /tmp/s11p22_glimmer.s \
  --json-out /tmp/s11p22_glimmer_audit.json
```

## 7. ステップ 5：実測結果の差分計算（実測 JSON 作成後）

実機で A/B ベンチマークを回して `/tmp/s11p22_measured.json` に実測値を保存したら、次のコマンドで自動差分計算と安全ゲート検証を実行します。

```bash
python3 tools/rx7800xt_s11p22_ab_orchestrator.py \
  --engine all \
  --measurements-json /tmp/s11p22_measured.json \
  --json-out /tmp/s11p22_compare.json \
  --markdown-out /tmp/s11p22_compare.md
```

## 8. よくあるエラーとすぐ直る対処法

1. **`FORBIDDEN_ENV_GPU_MAX_HW_QUEUES`:** ターミナルで `unset GPU_MAX_HW_QUEUES` を実行してやり直してください。
2. **`INVARIANT_STRATA_KV_FP8` / `INVARIANT_STRATA_HC_Q8`:** `export STRATA_KV_FP8=0 STRATA_HC_Q8=0` を実行してください。
3. **`SWAP_DELTA_NONZERO`:** ブラウザなどメモリを使うアプリを閉じるか、`sudo swapoff -a` の状態で再計測してください。
4. **`SCR_AUDIT_FAILED`:** `llvm-readelf --notes <バイナリ>` を確認し、`private_segment_fixed_size` が 0 より大きいカーネルを特定してください。
5. **`FORBIDDEN_ISA_V_DOT4_I32_I8`:** RX 7800 XT (RDNA3) では使えない命令が混ざっています。該当 Arm の環境変数を `"0"` にして一時回避してください。
6. **`TOKEN_HASH_MISMATCH`:** OFF と ON で生成されたトークンが違うため、その Arm は採用しないでください。
7. **1 つの技術だけ一時的に止めたい場合:** たとえば `export STRATA_W8_BRANCHLESS_OVERFETCH=0` のように `"0"` を指定して実行すると、他の 30 個は ON のまま安全に切り分けできます。
