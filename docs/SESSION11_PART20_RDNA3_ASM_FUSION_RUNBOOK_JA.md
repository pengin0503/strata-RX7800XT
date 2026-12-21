# Session 11 Part 20 (Wave 6 — Aggressive RDNA3-ASM Fusion) — RX 7800 XT (`gfx1101`) 実測 A/B ランブック

> **対象エンジン（2種類のみ・`mix` / `strata-mix` 完全除外）:**
> 1. **Native `strata` Qwen4-35B-A3B Swift** (`strata`) — 5 Arm
> 2. **Muse Glimmer 1.5-30B** (`strata-glimmer`) — 3 Arm
>
> **トグル方針（Aggressive Default-ON）:** Wave 6 の RDNA3 インライン ASM Fusion 最適化は**デフォルト ON (`=1`)**。A/B 計測では **Control = キルスイッチ (`=0`)** と **Candidate = アクティブ ASM Fusion (`=1`)** を比較する。
>
> **数値方針:** 未計測の GPU `tok/s` や `ms` は一切出力しない（`dry-run` / `self-test` は `null` / `UNMEASURED`）。ベースライン参照値は `docs/RX7800XT_MEASURED_LEDGER.md` から引用し、実測値は Ubuntu 24.04.5 LTS + ROCm 10.2 実機で計測後に自動差分計算する。

## 1. 動作環境と強制安全ゲート

- **OS / ROCm / GPU:** Ubuntu 24.04.5 LTS + ROCm 10.2 + AMD Radeon RX 7800 XT (`gfx1101`, 16 GB)
- **全 Arm 共通の不変条件（違反時は即終了・昇格不可）:**
  - `STRATA_KV_FP8=0`
  - `STRATA_HC_Q8=0`
  - `GPU_MAX_HW_QUEUES` は**未設定**（設定されている場合は `FORBIDDEN_ENV_GPU_MAX_HW_QUEUES` で即エラー）
  - `SWAP_DELTA=(0, 0)`（`/proc/vmstat` の `pswpin` / `pswpout` 差分）
  - **Greedy Token ID SHA-256 完全一致**（Control `=0` と Candidate `=1` で不一致なら即エラー）
  - **`llvm-readelf --notes` による `SCR=0 B` 監査**（いずれかのカーネルで `private_segment_fixed_size > 0` なら即エラー）
  - **Wave 6 RDNA3 ISA 逆アセンブル監査（`audit_rdna3_asm_disasm`）:**
    - 必須命令トークン（9種）: `v_dual_`, `v_dot4_i32_iu8`, `v_wmma_`, `v_pk_fma_f16`, `ds_swizzle_b32`, `v_bfe_u32`, `v_perm_b32`, `v_exp_f32`, `v_rsq_f32`
    - 禁止命令トークン: `v_dot4_i32_i8`（1 件でも検出した場合は `FORBIDDEN_ISA_V_DOT4_I32_I8` で即エラー）

## 2. Session 11 Part 20 (Wave 6) — 8 つの Aggressive RDNA3-ASM Fusion A/B Arm 一覧

| Arm ID | エンジン | 区分 | 環境変数トグル (`0=kill / 1=ASM`) | `RX7800XT_MEASURED_LEDGER.md` ベースライン |
| --- | --- | --- | --- | --- |
| `swift_asm_gdn_state_w6` | `swift` | Decode | `STRATA_SWIFT_ASM_GDN_STATE_W6=0/1` | `224.76 tok/s` (`14.42 ms`, DF2 Code) / `118.51 tok/s` (`8.44 ms`, Plain T=1) |
| `swift_asm_qsa_k5v4_w6` | `swift` | Decode | `STRATA_SWIFT_ASM_QSA_K5V4_W6=0/1` | `224.76 tok/s` (`14.42 ms`, DF2 Code) / `118.51 tok/s` (`8.44 ms`, Plain T=1) |
| `swift_asm_head2bit_w6` | `swift` | Decode | `STRATA_SWIFT_ASM_HEAD2BIT_W6=0/1` | `224.76 tok/s` (`14.42 ms`, DF2 Code) / `118.51 tok/s` (`8.44 ms`, Plain T=1) |
| `swift_asm_persistent_w6` | `swift` | Decode | `STRATA_SWIFT_ASM_PERSISTENT_W6=0/1` | `224.76 tok/s` (`14.42 ms`, DF2 Code) / `118.51 tok/s` (`8.44 ms`, Plain T=1) |
| `swift_asm_pf_gdn_kvq_w6` | `swift` | 8K Prefill | `STRATA_SWIFT_ASM_PF_GDN_KVQ_W6=0/1` | `4,866.41 tok/s` (`1,683.0 ms`, 8K fresh prefill) |
| `glimmer_asm_df2_draft_w6` | `glimmer` | DF2 Draft | `STRATA_GLIMMER_ASM_DF2_DRAFT_W6=0/1` | `84.16 tok/s` (`verify 54.53 ms`, DF2 Code) |
| `glimmer_asm_verify_qkv_w6` | `glimmer` | Verify QKV | `STRATA_GLIMMER_ASM_VERIFY_QKV_W6=0/1` | `84.16 tok/s` (`verify 54.53 ms`, DF2 Code) |
| `glimmer_asm_local_attn_w6` | `glimmer` | 256K Local Attn | `STRATA_GLIMMER_ASM_LOCAL_ATTN_W6=0/1` | `58.22 tok/s` (`69.72 ms`, 256K + 2 LoRAs) / `verify 52.74 ms` (256K 0-LoRA) |

## 3. コピペで動く 1 コマンド `--dry-run`（GPU 不要）

```bash
# セルフテスト
python3 tools/rx7800xt_s11p20_ab_orchestrator.py --self-test

# ユニットテスト
python3 -m unittest tests/test_s11p20_ab_orchestrator.py -v

# 1コマンド dry-run（全 8 Arm の計画と不変条件を確認）
python3 tools/rx7800xt_s11p20_ab_orchestrator.py --dry-run --engine all --json-out /tmp/s11p20_plan.json
```

## 4. 実機 A/B 実行・`SCR=0 B` 監査・Wave 6 RDNA3 ISA 逆アセンブル監査（Ubuntu 24.04.5 LTS + ROCm 10.2）

```bash
# 0. 高速ビルド（Swift / Glimmer のみ）
bash tools/FAST-BUILD-RX7800XT-LINUX.sh --target strata
bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer

# 1. RDNA3 逆アセンブル抽出
llvm-objdump -d --mcpu=gfx1101 build-rx7800xt-fast/strata > /tmp/s11p20_swift.s
llvm-objdump -d --mcpu=gfx1101 build-rx7800xt-fast/strata-glimmer > /tmp/s11p20_glimmer.s

# 2. SCR=0 B + Wave 6 RDNA3 ISA 監査付き dry-run
python3 tools/rx7800xt_s11p20_ab_orchestrator.py \
  --dry-run --engine swift \
  --audit-elf build-rx7800xt-fast/strata \
  --audit-disasm /tmp/s11p20_swift.s \
  --json-out /tmp/s11p20_swift_plan.json \
  --markdown-out /tmp/s11p20_swift_ledger.md

python3 tools/rx7800xt_s11p20_ab_orchestrator.py \
  --dry-run --engine glimmer \
  --audit-elf build-rx7800xt-fast/strata-glimmer \
  --audit-disasm /tmp/s11p20_glimmer.s \
  --json-out /tmp/s11p20_glimmer_plan.json \
  --markdown-out /tmp/s11p20_glimmer_ledger.md

# 3. 実測 JSON を渡してベースライン差分と安全ゲート（SWAP / SCR / Token SHA-256）を検証
python3 tools/rx7800xt_s11p20_ab_orchestrator.py \
  --engine all \
  --measurements-json /tmp/s11p20_measured.json \
  --json-out /tmp/s11p20_compare.json \
  --markdown-out /tmp/s11p20_compare.md
```

## 5. エラーが出たときの対処

- **`FORBIDDEN_ENV_GPU_MAX_HW_QUEUES`:** ターミナルで `unset GPU_MAX_HW_QUEUES` を実行してから再実行する。
- **`INVARIANT_STRATA_KV_FP8` / `INVARIANT_STRATA_HC_Q8`:** `unset STRATA_KV_FP8 STRATA_HC_Q8`（または `=0`）にして再実行する。
- **`SWAP_DELTA_NONZERO`:** 他のアプリを閉じるか `sudo swapoff -a` でスワップ 0 を確保して再計測する。
- **`SCR_AUDIT_FAILED`:** `llvm-readelf --notes <ELF>` で `private_segment_fixed_size > 0` のカーネルを確認する。
- **`FORBIDDEN_ISA_V_DOT4_I32_I8`:** RDNA3 非対応の `v_dot4_i32_i8` が混入しているため、`v_dot4_i32_iu8`（または該当キルスイッチ `=0`）に切り替える。
- **`RDNA3_DISASM_AUDIT_FAILED`:** 必須 Wave 6 RDNA3 ISA 命令（9種）のいずれかが未発行。`llvm-objdump` 出力と該当 ASM Fusion パスを確認する。
- **`TOKEN_HASH_MISMATCH`:** Control (`=0`) と Candidate (`=1`) の出力トークンが一致していないため、その Arm は採用しない。
