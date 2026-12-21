# Session 11 Part 16 — RX 7800 XT (`gfx1101`) 実測駆動最適化ウェーブ ランブック

> **対象エンジン（2種類のみ・`mix` / `strata-mix` は完全除外）:**
> 1. **Native `strata` Qwen4-35B-A3B Swift** (`strata`) — 5 Arm
> 2. **Muse Glimmer 1.5-30B** (`strata-glimmer`) — 3 Arm
>
> **非接触スコープ:** `engine/src/mix/`、`engine/include/strata/`、CUDA/`sm_86` パスは一切変更・実行しない。
> **数値方針:** 本ランブックおよびオーケストレーターは未計測の GPU `tok/s` や `ms` を一切捏造しない。ベースライン参照値のみ `docs/RX7800XT_MEASURED_LEDGER.md` から引用し、実測値は Ubuntu 24.04.5 LTS + ROCm 10.2 実機での A/B 計測後に記録する。

## 1. 動作環境 & ロック済み不変条件

- **OS / ROCm / GPU:** Ubuntu 24.04.5 LTS + ROCm 10.2 + AMD Radeon RX 7800 XT (`gfx1101`, 16 GB)
- **全 Arm 共通の強制不変条件（違反時は即 FAIL）:**
  - `STRATA_KV_FP8=0`
  - `STRATA_HC_Q8=0`
  - `SWAP_DELTA=(0, 0)`（`/proc/vmstat` の `pswpin` / `pswpout` 差分）
  - **Greedy Token ID SHA-256 ビット完全一致**（Control と Candidate で不一致なら即リジェクト）
  - **`llvm-readelf --notes` による `SCR=0 B` 監査**（いずれかのカーネルで `private_segment_fixed_size > 0` なら即リジェクト）
  - **`mix` / `strata-mix` の完全拒否**（`--engine mix` / `strata-mix` 指定時は `FORBIDDEN_ENGINE_MIX` で即終了）

## 2. Session 11 Part 16 — 8 つの A/B Arm 一覧

| Arm ID | エンジン | 区分 | 環境変数トグル (`0/1`) | `RX7800XT_MEASURED_LEDGER.md` ベースライン |
| --- | --- | --- | --- | --- |
| `swift_qsa_pair_w2` | `swift` | 8K Prefill | `STRATA_PF_QSA_PAIR_W2=0/1` | `4,866.41 tok/s` (`1,683.0 ms`, 8K fresh prefill) |
| `swift_pf_tail_vec4` | `swift` | 8K Prefill | `STRATA_PF_TAIL_VEC4=0/1` | `4,866.41 tok/s` (`1,683.0 ms`, 8K fresh prefill) |
| `swift_dec_kq_w2` | `swift` | Plain Decode | `STRATA_RDNA_KQ_W2=0/1` | `118.51 tok/s` (`8.44 ms/r`, Plain T=1 Code) |
| `swift_dec_gr_t26_lowvgpr` | `swift` | DF2 Decode | `STRATA_GR_T26_LOWVGPR=0/1` | `224.76 tok/s` (`14.42 ms/r`, DF2 Code) |
| `swift_dec_gdn_qsa_w2` | `swift` | DF2 Decode | `STRATA_SWIFT_DEC_GDN_QSA_W2=0/1` | `224.76 tok/s` (`14.42 ms/r`, DF2 Code) |
| `glimmer_verify_w2` | `glimmer` | DFlash-2 | `STRATA_GLIMMER_VERIFY_W2=0/1` | `84.16 tok/s` (`verify 54.53 ms`, DF2 Code) |
| `glimmer_runner_w2_lora_draft` | `glimmer` | LoRA / Draft | `STRATA_GLIMMER_LORA_PACKED=0/1`, `STRATA_GLIMMER_DF2_DRAFT_FUSE=0/1` | `77.60 tok/s` (`verify 69.89 ms`, Fable LoRA) / `84.16 tok/s` (`draft 7.67 ms`) |
| `glimmer_pf64_kv_fuse` | `glimmer` | PF64 Prefill | `STRATA_GLIMMER_PF64_KV_FUSE=0/1` | `532.16 tok/s` (`674 tok`) / `437.81 tok/s` (`2,690 tok`) |

※ **Track 10**（本ランブック＋オーケストレーター）が上記 8 Arm の計画生成・不変条件チェック・`SCR=0` 監査・ベースライン自動差分・JSON/Markdown レジャー出力を一元管理する。`mix` ターゲットは **0 件**。

## 3. 1コマンド Dry-Run & ハードウェア不要事前検証

```bash
# 1. セルフテスト（8 Arm + 不変条件リジェクト + 自動差分計算 + ZERO mix）
python3 tools/rx7800xt_s11p16_ab_orchestrator.py --self-test

# 2. unittest スイート
python3 -m unittest tests/test_s11p16_ab_orchestrator.py -v

# 3. 1コマンド dry-run（JSON レジャー出力含む）
python3 tools/rx7800xt_s11p16_ab_orchestrator.py --dry-run --engine all --json-out /tmp/s11p16_plan.json
```

## 4. Ubuntu 24.04.5 LTS + ROCm 10.2 実機 A/B スイープ（Swift + Glimmer のみ）

```bash
# 0. 高速インクリメンタルビルド（Swift / Glimmer のみ）
bash tools/FAST-BUILD-RX7800XT-LINUX.sh --target strata
bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer

# 1. SCR=0 B 監査付き dry-run（Swift 5 Arm / Glimmer 3 Arm）
python3 tools/rx7800xt_s11p16_ab_orchestrator.py \
  --dry-run --engine swift \
  --audit-elf build-rx7800xt-fast/strata \
  --json-out /tmp/s11p16_swift_plan.json \
  --markdown-out /tmp/s11p16_swift_ledger.md

python3 tools/rx7800xt_s11p16_ab_orchestrator.py \
  --dry-run --engine glimmer \
  --audit-elf build-rx7800xt-fast/strata-glimmer \
  --json-out /tmp/s11p16_glimmer_plan.json \
  --markdown-out /tmp/s11p16_glimmer_ledger.md

# 2. 実測 JSON を渡してベースライン自動差分を出力（SWAP_DELTA=(0,0) / SCR=0 / Token SHA-256 を検証）
python3 tools/rx7800xt_s11p16_ab_orchestrator.py \
  --engine all \
  --measurements-json /tmp/s11p16_measured.json \
  --json-out /tmp/s11p16_compare.json \
  --markdown-out /tmp/s11p16_compare.md
```

## 5. トラブルシューティング

- **`INVARIANT_STRATA_KV_FP8` / `INVARIANT_STRATA_HC_Q8`:** 環境変数から `STRATA_KV_FP8=1` や `STRATA_HC_Q8=1` を除外して再実行する。
- **`SWAP_DELTA_NONZERO`:** スワップ発生。不要プロセスを停止し、0-swap 運用（`sudo swapoff -a`）で再計測する。
- **`SCR_AUDIT_FAILED`:** `llvm-readelf --notes <ELF>` で `private_segment_fixed_size > 0` のカーネルを特定し、VGPR スピルを解消する。
- **`TOKEN_HASH_MISMATCH`:** Control と Candidate で Greedy Token ID 列が不一致。該当 Arm は昇格不可。
- **`FORBIDDEN_ENGINE_MIX`:** 本ウェーブは Swift と Glimmer のみ対象。`--engine swift|glimmer|all` を指定する。
