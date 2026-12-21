# Session 11 Part 15 — RX 7800 XT (`gfx1101`) 実測駆動最適化ウェーブ ランブック

> **対象エンジン（2種類のみ・`mix` は完全除外）:**
> 1. **Muse Glimmer 1.5-30B** (`strata-glimmer`)
> 2. **Native `strata` Qwen4-35B-A3B Swift** (`strata`)
>
> **非接触スコープ:** `engine/src/mix/`、`engine/include/strata/`、CUDA/`sm_86` パスは一切変更・実行しない。
> **数値方針:** 本ランブックおよびオーケストレーターは未計測の GPU `tok/s` や `ms` を一切捏造しない。すべての数値は Ubuntu 24.04.5 LTS + ROCm 10.2 実機上の A/B 計測後に記録する。

## 1. 動作環境 & ロック済み不変条件

- **OS / ROCm / GPU:** Ubuntu 24.04.5 LTS + ROCm 10.2 + AMD Radeon RX 7800 XT (`gfx1101`, 16 GB)
- **全 Arm 共通の強制不変条件（違反時は即 FAIL）:**
  - `STRATA_KV_FP8=0`
  - `STRATA_HC_Q8=0`
  - `SWAP_DELTA=(0, 0)`（`/proc/vmstat` の `pswpin` / `pswpout` 差分）
  - **Greedy Token ID SHA-256 ビット完全一致**（Control と Candidate で不一致なら即リジェクト）
  - **`llvm-readelf --notes` による `SCR=0 B` 監査**（いずれかのカーネルで `private_segment_fixed_size > 0` なら即リジェクト）

## 2. 10-Track 最適化ウェーブと 8 つの A/B Arm 一覧

| Arm ID | エンジン | 区分 | 環境変数トグル (`0/1`) | モード / 備考 |
| --- | --- | --- | --- | --- |
| `swift_pf_h11p_w2` | `swift` | 8K Prefill | `STRATA_PF_H11P_W2=0/1` | `native_h11p` W2 カーネル経路 |
| `swift_pf_gdn_wmma_dv_split` | `swift` | 8K Prefill | `STRATA_PF_GDN_WMMA_DV_SPLIT=0/1` | GDN WMMA DV-split CU 利用率改善 |
| `swift_pf_gr_upmix_4s` | `swift` | 8K Prefill | `STRATA_PF_GR_UPMIX_4S=0/1` | HC `gr_upmix` 4-stream LDS 削減 |
| `swift_pf_fuse_qkvz` | `swift` | 8K Prefill | `STRATA_PF_FUSE_QKVZ=0/1` | QKVZ 射影融合 |
| `swift_1m_plan` | `swift` | 1M / Decode | `STRATA_SWIFT_1M_PLAN=0/1` | `M1_K256` / `M2_248K` |
| `glimmer_pf64_w2` | `glimmer` | Glimmer | `STRATA_GLIMMER_PF64_W2=0/1` | PF64 W2 Prefill 経路 |
| `glimmer_df2_draft_fuse` | `glimmer` | Glimmer | `STRATA_GLIMMER_DF2_DRAFT_FUSE=0/1` | DFlash-2 Draft 融合 |
| `glimmer_lora_packed` | `glimmer` | Glimmer | `STRATA_GLIMMER_LORA_PACKED=0/1` | Packed LoRA 高速経路 |

※ **Track 10**（本ランブック＋オーケストレーター）が上記 8 Arm の計画生成・不変条件チェック・`SCR=0` 監査・JSON/Markdown レジャー出力を一元管理する。`mix` ターゲットは **0 件**。

## 3. ハードウェア不要の事前検証（CI / ローカル）

実機 GPU 時間を消費する前に、必ず以下を通す:

```bash
# 1. オーケストレーター単体セルフテスト（8 Arm + 不変条件リジェクト + ZERO mix）
python3 tools/rx7800xt_s11p15_ab_orchestrator.py --self-test

# 2. unittest スイート
python3 -m unittest tests/test_s11p15_ab_orchestrator.py -v

# 3. 実行計画の dry-run（JSON / Markdown レジャー出力確認）
python3 tools/rx7800xt_s11p15_ab_orchestrator.py --dry-run --engine all
python3 tools/rx7800xt_s11p15_ab_orchestrator.py --dry-run --engine all --json
```

## 4. Ubuntu 24.04.5 LTS + ROCm 10.2 実機での A/B スイープ手順

```bash
# 0. 高速インクリメンタルビルド（変更対象のみ）
bash tools/FAST-BUILD-RX7800XT-LINUX.sh --target strata
bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer

# 1. SCR=0 B 監査付き dry-run（Swift / Glimmer 個別確認）
python3 tools/rx7800xt_s11p15_ab_orchestrator.py \
  --dry-run --engine swift \
  --audit-elf build-rx7800xt-fast/strata \
  --json-out /tmp/s11p15_swift_plan.json \
  --markdown-out /tmp/s11p15_swift_ledger.md

python3 tools/rx7800xt_s11p15_ab_orchestrator.py \
  --dry-run --engine glimmer \
  --audit-elf build-rx7800xt-fast/strata-glimmer \
  --json-out /tmp/s11p15_glimmer_plan.json \
  --markdown-out /tmp/s11p15_glimmer_ledger.md

# 2. 実測 A/B 実行時は各 Arm の Control/Candidate とも同一モデル・プロンプト・ctx を固定し、
#    以下をすべて記録してレジャーへ追記する:
#    - STRATA_KV_FP8=0 / STRATA_HC_Q8=0 の維持
#    - SWAP_DELTA=(0, 0)（/proc/vmstat 前後差分）
#    - Greedy Token ID SHA-256 の完全一致
#    - 実測 prefill/decode tok/s および ms（未計測時は null / UNMEASURED のまま）
```

## 5. トラブルシューティング

- **`INVARIANT_STRATA_KV_FP8` / `INVARIANT_STRATA_HC_Q8`:** シェル環境から `STRATA_KV_FP8=1` や `STRATA_HC_Q8=1` を外して再実行する。
- **`SWAP_DELTA_NONZERO`:** スワップが発生している。不要プロセスを停止し、`sudo swapoff -a`（0-swap 運用）で再計測する。
- **`SCR_AUDIT_FAILED`:** `llvm-readelf --notes <ELF>` で `private_segment_fixed_size > 0` のカーネルを確認し、VGPR/スピルを解消してから再計測する。
- **`TOKEN_HASH_MISMATCH`:** 数値誤差または非決定性が入っている。該当 Arm は昇格不可として原因を切り分ける。
- **`FORBIDDEN_ENGINE_MIX`:** 本ウェーブは Glimmer と Swift のみ対象。`--engine glimmer|swift|all` を指定する。
