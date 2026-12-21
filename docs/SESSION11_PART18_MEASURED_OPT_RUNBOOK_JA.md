# Session 11 Part 18 (Wave 4) — RX 7800 XT (`gfx1101`) 実測 A/B ランブック

> **対象エンジン（2種類のみ）:**
> 1. **Native `strata` Qwen4-35B-A3B Swift** (`strata`) — 5 Arm
> 2. **Muse Glimmer 1.5-30B** (`strata-glimmer`) — 3 Arm
>
> **数値方針:** 未計測の GPU `tok/s` や `ms` は一切出力しない（`dry-run` / `self-test` は `null` / `UNMEASURED`）。ベースライン参照値は `docs/RX7800XT_MEASURED_LEDGER.md` から引用し、実測値は Ubuntu 24.04.5 LTS + ROCm 10.2 実機で計測後に自動差分計算する。

## 1. 動作環境と強制安全ゲート

- **OS / ROCm / GPU:** Ubuntu 24.04.5 LTS + ROCm 10.2 + AMD Radeon RX 7800 XT (`gfx1101`, 16 GB)
- **全 Arm 共通の不変条件（違反時は即終了・昇格不可）:**
  - `STRATA_KV_FP8=0`
  - `STRATA_HC_Q8=0`
  - `GPU_MAX_HW_QUEUES` は**未設定**（設定されている場合は `FORBIDDEN_ENV_GPU_MAX_HW_QUEUES` で即エラー）
  - `SWAP_DELTA=(0, 0)`（`/proc/vmstat` の `pswpin` / `pswpout` 差分）
  - **Greedy Token ID SHA-256 完全一致**（Control と Candidate で不一致なら即エラー）
  - **`llvm-readelf --notes` による `SCR=0 B` 監査**（いずれかのカーネルで `private_segment_fixed_size > 0` なら即エラー）

## 2. Session 11 Part 18 (Wave 4) — 8 つのオプトイン A/B Arm 一覧

| Arm ID | エンジン | 区分 | 環境変数トグル (`0/1`) | `RX7800XT_MEASURED_LEDGER.md` ベースライン |
| --- | --- | --- | --- | --- |
| `swift_kq_t26_head2bit_w4` | `swift` | Decode | `STRATA_SWIFT_KQ_T26_HEAD2BIT_W4=0/1` | `224.76 tok/s` (`14.42 ms`, DF2 Code) / `118.51 tok/s` (`8.44 ms`, Plain T=1) |
| `swift_moe_q81_parity_w4` | `swift` | Decode | `STRATA_SWIFT_MOE_Q81_PARITY_W4=0/1` | `224.76 tok/s` (`14.42 ms`, DF2 Code) / `118.51 tok/s` (`8.44 ms`, Plain T=1) |
| `swift_pf_gdn_kvq_w4` | `swift` | 8K Prefill | `STRATA_PF_GDN_KVQ_W4=0/1` | `4,866.41 tok/s` (`1,683.0 ms`, 8K fresh prefill) |
| `swift_longctx_sdma_trim_w4` | `swift` | 96K Long-Ctx | `STRATA_SWIFT_LONGCTX_W4=0/1` | `4,866.41 tok/s` (`1,683.0 ms`, 8K fresh) / `129.34 tok/s` (96K streamed) |
| `swift_hipgraph_contract_w4` | `swift` | DF2 Decode | `STRATA_SWIFT_GRAPH_GUARD_W4=0/1` | `224.76 tok/s` (`14.42 ms`, DF2 Code) |
| `glimmer_global_sk16_w4` | `glimmer` | 256K Q8_0 KV | `STRATA_GLIMMER_GLOBAL_Q8_W4=0/1` | `58.22 tok/s` (`69.72 ms`, 256K + 2 LoRAs) / `verify 52.74 ms` (256K 0-LoRA) |
| `glimmer_multilora_w4` | `glimmer` | 256K Multi-LoRA | `STRATA_GLIMMER_MULTILORA_W4=0/1` | `58.22 tok/s` (`69.72 ms`, 256K + 2 LoRAs) |
| `glimmer_draft_w4` | `glimmer` | DFlash-2 Draft | `STRATA_GLIMMER_DRAFT_W4=0/1` | `84.16 tok/s` (`verify 54.53 ms`, DF2 Code) |

## 3. コピペで動く 1 コマンド `--dry-run`（GPU 不要）

```bash
# セルフテスト
python3 tools/rx7800xt_s11p18_ab_orchestrator.py --self-test

# ユニットテスト
python3 -m unittest tests/test_s11p18_ab_orchestrator.py -v

# 1コマンド dry-run（全 8 Arm の計画と不変条件を確認）
python3 tools/rx7800xt_s11p18_ab_orchestrator.py --dry-run --engine all --json-out /tmp/s11p18_plan.json
```

## 4. 実機 A/B 実行と `SCR=0 B` 監査（Ubuntu 24.04.5 LTS + ROCm 10.2）

```bash
# 0. 高速ビルド（Swift / Glimmer のみ）
bash tools/FAST-BUILD-RX7800XT-LINUX.sh --target strata
bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer

# 1. SCR=0 B 監査付き dry-run（Swift 5 Arm / Glimmer 3 Arm）
python3 tools/rx7800xt_s11p18_ab_orchestrator.py \
  --dry-run --engine swift \
  --audit-elf build-rx7800xt-fast/strata \
  --json-out /tmp/s11p18_swift_plan.json \
  --markdown-out /tmp/s11p18_swift_ledger.md

python3 tools/rx7800xt_s11p18_ab_orchestrator.py \
  --dry-run --engine glimmer \
  --audit-elf build-rx7800xt-fast/strata-glimmer \
  --json-out /tmp/s11p18_glimmer_plan.json \
  --markdown-out /tmp/s11p18_glimmer_ledger.md

# 2. 実測 JSON を渡してベースライン差分と安全ゲート（SWAP / SCR / Token SHA-256）を検証
python3 tools/rx7800xt_s11p18_ab_orchestrator.py \
  --engine all \
  --measurements-json /tmp/s11p18_measured.json \
  --json-out /tmp/s11p18_compare.json \
  --markdown-out /tmp/s11p18_compare.md
```

## 5. エラーが出たときの対処

- **`FORBIDDEN_ENV_GPU_MAX_HW_QUEUES`:** ターミナルで `unset GPU_MAX_HW_QUEUES` を実行してから再実行する。
- **`INVARIANT_STRATA_KV_FP8` / `INVARIANT_STRATA_HC_Q8`:** `unset STRATA_KV_FP8 STRATA_HC_Q8`（または `=0`）にして再実行する。
- **`SWAP_DELTA_NONZERO`:** 他のアプリを閉じるか `sudo swapoff -a` でスワップ 0 を確保して再計測する。
- **`SCR_AUDIT_FAILED`:** `llvm-readelf --notes <ELF>` で `private_segment_fixed_size > 0` のカーネルを確認する。
- **`TOKEN_HASH_MISMATCH`:** Control と Candidate の出力トークンが一致していないため、その Arm は採用しない。
