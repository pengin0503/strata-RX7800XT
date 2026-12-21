# Session 11 Part 25 (Wave 11) RX 7800 XT 実機確認・A/B 計測ランブック

この手順書は、**Ubuntu 24.04.5 LTS + ROCm 10.2 + AMD Radeon RX 7800 XT 16 GB (`gfx1101`)** の実機で、コピー＆ペーストだけで **Wave 11（Session 11 Part 25：`yassinsolim/caldera` + `jaedync/crucible-strix-halo` + `freriadoc/Avalon` Cross-Repo SOTA Edition）** の確認・ROCm 10.2 コンパイル検証・A/B 計測を実行するための簡潔なランブックです。

> **重要なご注意（現時点での計測状況）:**
> この環境では **実機 GPU ベンチマークはまだ実行されていません**。
> `dry-run` / `self-test` / `--json-plan` で出力される `tok/s` や `ms` はすべて `null` / `UNMEASURED` です。
> 実機で以下の手順を実行して初めて、実際の速度向上や差分（`Δ`）が確定します。

> **対象エンジン（2種類のみ・`strata-mix` は完全除外）:**
> 1. **Native `strata` Qwen4-35B-A3B Swift** (`strata`)
> 2. **Muse Glimmer 1.5-30B** (`strata-glimmer`)

## 1. 移植した 8 つの技術（デフォルト ON / `"0"` で即無効化）

Wave 11 では、`yassinsolim/caldera`、`jaedync/crucible-strix-halo`、`freriadoc/Avalon` の 3 つのリポジトリに由来する最適化手法を RX 7800 XT（RDNA3, Wave32, 60 CU）向けに整理しています。すべて **デフォルト ON (`=1`)** で、不都合があれば環境変数を `"0"` にするだけで即座に元の経路へ戻せます。

| Arm ID | エンジン | 移植元リポジトリ | 環境変数トグル (`0=OFF / 1=ON`) | 概要 |
| :-- | :-- | :-- | :-- | :-- |
| `swift_w11_vec4_moe_combine` | `swift` | `yassinsolim/caldera` | `STRATA_SWIFT_W11_VEC4_MOE_COMBINE=0/1` | MoE のエキスパート結合を `vec4` ベクトル化してメモリ効率を改善します |
| `swift_w11_no_sh_fork_fused_router` | `swift` | `yassinsolim/caldera` | `STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER=0/1` | 共有メモリ分岐バリアを省いた融合 MoE ルーターで起動遅延を減らします |
| `swift_w11_fused_gdn_dec_inplace` | `swift` | `yassinsolim/caldera` | `STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE=0/1` | GDN デコード更新を融合し、状態をインプレースで書き戻して転送量を削減します |
| `swift_w11_gdn_chunk_wmma_nospill` | `swift` | `jaedync/crucible-strix-halo` | `STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL=0/1` | チャンク化 GDN の WMMA 計算で VGPR スピルゼロ（`SCR=0 B`）を維持します |
| `swift_w11_deferred_moe_hc_qsa` | `swift` | `yassinsolim/caldera` | `STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA=0/1` | MoE の Hyper-Connection / QSA 融合処理を遅延実行して中間同期を減らします |
| `w11_lds_only_barrier_shuf_t` | `swift` (共有) | `jaedync/crucible-strix-halo` | `STRATA_W11_LDS_ONLY_BARRIER_SHUF_T=0/1` | LDS 限定バリアと転置シャッフル配置でプリフィル時の同期コストを下げます |
| `glimmer_w11_dflash2_flat_qsa` | `glimmer` | `freriadoc/Avalon` | `STRATA_GLIMMER_W11_DFLASH2_FLAT_QSA=0/1` | DFlash2 検証時の QSA レイアウトをフラット化し、アクセス局所性を高めます |
| `glimmer_w11_qsa_gen_skip_fadvise` | `glimmer` | `freriadoc/Avalon` | `STRATA_GLIMMER_W11_QSA_GEN_SKIP_FADVISE=0/1` | QSA 生成経路で冗長な `posix_fadvise` 呼び出しをスキップし、CPU オーバーヘッドを減らします |

**累積比較モード:** Wave 5 (8) + Wave 6 (8) + Wave 7 (7) + Wave 8 (8) + Wave 9 (8) + Wave 10 (8) + Wave 11 (8) の **合計 55 Arm** を一括比較する `ALL-ON` 対 `ALL-OFF` モード、および **Single-arm Leave-One-Out Ablation マトリクス（55 行・他 54 Arm ON）** に対応しています。

**形式検証:** 本 Wave の不変条件・最適化契約は **211 Lean 4 定理** の検証対象スコープに統合されています（実機計測の代替ではありません）。

## 2. 守られる安全ルール（不変条件）

1. `STRATA_KV_FP8=0`（固定）
2. `STRATA_HC_Q8=0`（固定）
3. `GPU_MAX_HW_QUEUES` は**未設定**（設定されている場合はエラー終了）
4. `SWAP_DELTA=(0, 0)`（計測中のスワップ増減ゼロ）
5. `SCR=0 B`（`llvm-readelf --notes` で全カーネルのスピル／スクラッチが 0 バイト）
6. Greedy Token ID の SHA-256 完全一致（OFF と ON で出力トークンが変わらないこと）
7. `strata-mix` コマンドを一切含まないこと

## 3. ステップ 1：リポジトリ確認

```bash
cd ~/strata
git status -s
git branch --show-current
```

## 4. ステップ 2：GPU なしで動く事前チェック

```bash
# Wave 11 セルフテスト (18/18 PASS)
python3 tools/rx7800xt_s11p25_ab_orchestrator.py --self-test

# Wave 11 ユニットテスト (9/9 OK)
python3 -m unittest tests/test_s11p25_ab_orchestrator.py -v

# JSON 計測計画の確認（Wave 11 の 8 Arm + 累積 55 Arm + Ablation 55 行）
python3 tools/rx7800xt_s11p25_ab_orchestrator.py --json-plan --engine all --json-out /tmp/s11p25_plan.json

# dry-run で Markdown 計画を出力
python3 tools/rx7800xt_s11p25_ab_orchestrator.py --dry-run --engine all --markdown-out /tmp/s11p25_plan.md
```

## 5. ステップ 3：ROCm 10.2 `hipcc` / `llvm-objdump` 検証（Ubuntu 24.04.5 LTS 実機）

```bash
unset GPU_MAX_HW_QUEUES
export STRATA_KV_FP8=0
export STRATA_HC_Q8=0

hipcc --version
llvm-objdump --version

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

# RDNA3 (gfx1101) 逆アセンブル書き出し
llvm-objdump -d --mcpu=gfx1101 build-rx7800xt-fast/strata > /tmp/s11p25_swift.s
llvm-objdump -d --mcpu=gfx1101 build-glimmer-ninja/strata-glimmer > /tmp/s11p25_glimmer.s

# SCR=0 B 監査 + RDNA3 ISA 監査付き dry-run
python3 tools/rx7800xt_s11p25_ab_orchestrator.py \
  --dry-run --engine swift \
  --audit-elf build-rx7800xt-fast/strata \
  --audit-disasm /tmp/s11p25_swift.s \
  --json-out /tmp/s11p25_swift_audit.json

python3 tools/rx7800xt_s11p25_ab_orchestrator.py \
  --dry-run --engine glimmer \
  --audit-elf build-glimmer-ninja/strata-glimmer \
  --audit-disasm /tmp/s11p25_glimmer.s \
  --json-out /tmp/s11p25_glimmer_audit.json
```

## 7. ステップ 5：既存の重みで短い一組を確認してから実測結果を取り込む

まず Glimmer の `glimmer_w11_dflash2_flat_qsa` だけを、4K コンテキスト・出力 16 トークンで比較します。モデル、ドラフター、入力本文は OFF/ON で共通にし、変更するのは対象の環境変数だけです。下記は**プラン生成のみ**で、未計測の結果は PLANNED のままです。入力本文は Glimmer の `--prompt` に渡すためローカルの計画 JSON に含まれます。公開しないファイルや機微な入力は使わないでください。

```bash
python3 tools/rx7800xt_s11p25_ab_orchestrator.py \
  --engine glimmer --dry-run \
  --glimmer-model "$GLIMMER_GGUF" --glimmer-drafter "$DFLASH2_GGUF" \
  --prompt-file "$PROMPT_TXT" --json-out /tmp/s11p25_glimmer_plan.json
```

この Arm の `control_cmd` / `candidate_cmd` と対応する `*_env` を使用してください。先に `GPU_MAX_HW_QUEUES` を外し、プロファイラを併用せず、両側の終了コード・全出力 ID・同じ区間の tok/s を記録します。短く終了して 16 ID に届かない場合や、Glimmer の `Prompt IDs` が BOS と既定トークンだけなら、その回は比較に使わないでください。これで正式な品質・長文検証を置き換えることはできません。

`--measurements-json` は arm ID をキーとするオブジェクトを受け取ります。各受領記録には次が必要です。

- `control_*` と `candidate_*` の両方: `tok_s`、`exit_code` (0)、`token_ids` (16 個)、`argv_sha256` (実行した argv を Python の `json.dumps(argv, separators=(",", ":"))` で表して SHA-256)、`binary_sha256`、`prompt_sha256` (入力ファイルの元バイト列)。
- `swap_before` / `swap_after`: ペア前後の `[pswpin, pswpout]`。加えて `swap_used_kib_before` / `swap_used_kib_after` は観測した 0。
- `scr_max_bytes` (0)、`scr_kernels_checked` (正の件数)、`scr_binary_sha256` (監査対象のビルド済み実行ファイル)。カーネルメタデータがない出力を SCR=0 の証拠にしないでください。

取り込み時にも同じ `--engine`・モデル・ドラフター・`--prompt-file`・バイナリを指定し、`--measurements-json /tmp/s11p25_measured.json` を追加します。Swift の入力ファイルは本文ではなく事前トークン化 ID です。`--engine all` はプレースホルダーを使った計画表示に限ります。過去の台帳値は参考で、改善量は同条件の OFF/ON ペアから判断してください。

## 8. よくあるエラーと対処法

1. **`FORBIDDEN_ENV_GPU_MAX_HW_QUEUES`:** `unset GPU_MAX_HW_QUEUES` を実行してやり直してください。
2. **`INVARIANT_STRATA_KV_FP8` / `INVARIANT_STRATA_HC_Q8`:** `export STRATA_KV_FP8=0 STRATA_HC_Q8=0` を実行してください。
3. **`SWAP_DELTA_NONZERO`:** メモリ使用アプリを閉じるか、`sudo swapoff -a` の状態で再計測してください。
4. **`SCR_AUDIT_FAILED`:** `llvm-readelf --notes <バイナリ>` で `private_segment_fixed_size > 0` のカーネルを特定してください。
5. **`FORBIDDEN_ISA_V_DOT4_I32_I8`:** RDNA3 非対応命令が混入しています。該当 Arm の環境変数を `"0"` にして回避してください。
6. **`TOKEN_HASH_MISMATCH`:** OFF/ON 間でトークン列が一致していないため、その Arm は採用しないでください。
7. **個別切り分け:** 例として `export STRATA_SWIFT_W11_VEC4_MOE_COMBINE=0` とすれば、他の 54 Arm を ON のまま 1 Arm だけ無効化できます。
