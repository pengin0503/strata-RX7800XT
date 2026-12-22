# Session 11 マスター ランブック — RX 7800 XT (`gfx1101`) / Ubuntu 24.04.5 LTS + ROCm 10.2

> `s11p30` Track 9 (2026-12-21) で統合作成。未参照の `docs/SESSION11_PART{15..25}_*_RUNBOOK_JA.md` 全 11 本（計 **1,223 行**）を本ファイルに集約し、全 Wave 1–11 の環境変数トグル（88 変数）・ロック済み RX 7800 XT 不変条件・ROCm 10.2 検証コマンドを保存した。
>
> **参照保持のため未削除の関連 Runbook:**
> - `docs/WIN11_ROCM_RX7800XT_RUNBOOK.md`（`tools/ANTIGRAVITY-ONECLICK-PROMPT.md:6` から参照。本ユーザー環境は **Linux 専用 Ubuntu 24.04.5 LTS + ROCm 10.2** のため、本マスターでは Linux 運用手順のみを採用）
> - `docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md`（`tools/ANTIGRAVITY-ONECLICK-PROMPT.md:179` から参照。初期環境構築・BIOS チェック・`render`/`video` グループ/`memlock unlimited` 設定は同書を参照）
>
> **数値方針:** 未計測の GPU `tok/s` や `ms` は一切捏造しない（`dry-run` / `self-test` は `null` / `UNMEASURED`）。ベースライン参照値は `docs/RX7800XT_MEASURED_LEDGER.md` から引用し、実測値は Ubuntu 24.04.5 LTS + ROCm 10.2 実機での A/B 計測後に記録する。

---

## 1. ターゲット環境 & ロック済み RX 7800 XT 不変条件

| 項目 | 設定 / 制約 |
| --- | --- |
| **OS / Kernel** | **Ubuntu 24.04.5 LTS**（GA 6.8 kernel、Linux 専用運用） |
| **ROCm / Driver** | **ROCm 10.2**（`amdgpu` + `amdrocm-core-dev10.2-gfx1101`） |
| **GPU** | AMD Radeon RX 7800 XT 16 GiB (`gfx1101`, 60 CU / 30 WGP, Wave32, 64 KB LDS, 64 MiB MALL) |
| **CPU / RAM** | AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512) / 32 GB DDR5-5600（安全上限 `25.50 GiB` = `26,112 MiB`、厳格 0-SSD） |
| **対象エンジン** | `swift`（`build-rx7800xt-fast/strata`）および `glimmer`（`build-rx7800xt-fast/strata-glimmer` または `build-glimmer-ninja/strata-glimmer`）。**`mix` / `strata-mix` は完全拒否**（`FORBIDDEN_ENGINE_MIX`）。 |

### 全 Wave 共通の強制安全ゲート（違反時は即 FAIL / 昇格不可）

1. **`STRATA_KV_FP8=0`**（ロック済み OFF）
2. **`STRATA_HC_Q8=0`**（ロック済み OFF）
3. **`GPU_MAX_HW_QUEUES` は未設定**（Wave 4 / Part 18 以降で必須。設定されている場合は `FORBIDDEN_ENV_GPU_MAX_HW_QUEUES` で即エラー）
4. **`SWAP_DELTA=(0, 0)`**（`/proc/vmstat` の `pswpin` / `pswpout` 差分、`swap_used_kib_before/after == 0`）
5. **Greedy Token ID SHA-256 ビット完全一致**（Control と Candidate の出力トークンが不一致なら即リジェクト）
6. **`SCR=0 B` 監査**（`llvm-readelf --notes <ELF>` で全カーネルの `private_segment_fixed_size == 0` を確認。メタデータ欠落は証拠不可）
7. **RDNA3 ISA 逆アセンブル監査（Wave 5 / Part 19 以降）**
   - 禁止命令（1 件でも検出したら即エラー）: **`v_dot4_i32_i8`**（`FORBIDDEN_ISA_V_DOT4_I32_I8`）
   - Wave 5 必須トークン: `v_dual_`, `v_dot4_i32_iu8`, `v_dot2_f32_bf16`, `v_wmma_`, `v_pk_fma_f16`, `v_add_f32_dpp`
   - Wave 6 必須トークン（9 種）: `v_dual_`, `v_dot4_i32_iu8`, `v_wmma_`, `v_pk_fma_f16`, `ds_swizzle_b32`, `v_bfe_u32`, `v_perm_b32`, `v_exp_f32`, `v_rsq_f32`

### `RX7800XT_MEASURED_LEDGER.md` 参照ベースライン

- `swift` 8K fresh prefill: `4,866.41 tok/s` (`1,683.0 ms`) / 96K streamed: `129.34 tok/s`
- `swift` Plain T=1 Code decode: `118.51 tok/s` (`8.44 ms/r`)
- `swift` DF2 Code decode: `224.76 tok/s` (`14.42 ms/r`)
- `glimmer` DF2 Code: `84.16 tok/s` (`verify 54.53 ms`, `draft 7.67 ms`)
- `glimmer` 256K Q8_0 KV + 2 LoRAs: `58.22 tok/s` (`verify 69.72 ms`) / 0-LoRA: `verify 52.74 ms`
- `glimmer` PF64 Prefill: `532.16 tok/s` (`674 tok`) / `437.81 tok/s` (`2,690 tok`)

*(参考: 旧 Windows 11 WDDM 向け制約 `STRATA_HIP_SAFE_CAP_MIB=14848`, `STRATA_RAM_SAFE_CAP_MIB=26112`, `STRATA_HIP_GRAPH=0`, `STRATA_PLE_AUTO_RAM=0`, `STRATA_STRICT_ZERO_SSD=1`, `STRATA_ARENA_RAM_FALLBACK=0`, `STRATA_SSD_KEEPALIVE=0` は `docs/WIN11_ROCM_RX7800XT_RUNBOOK.md` に記録済み。Linux では `STRATA_LINUX_PLE_MLOCK` 等を必要に応じて使用し、Windows 固有の WDDM 回避策は不要。)*

---

## 2. Wave 1–11（Part 15–25）全 Arm / 環境変数トグル一覧

### Wave 1 — Part 15（`tools/rx7800xt_s11p15_ab_orchestrator.py`）
| Arm ID | エンジン | 区分 | 環境変数トグル (`0/1`) | 備考 |
| --- | --- | --- | --- | --- |
| `swift_pf_h11p_w2` | `swift` | 8K Prefill | `STRATA_PF_H11P_W2=0/1` | `native_h11p` W2 カーネル経路 |
| `swift_pf_gdn_wmma_dv_split` | `swift` | 8K Prefill | `STRATA_PF_GDN_WMMA_DV_SPLIT=0/1` | GDN WMMA DV-split CU 利用率改善 |
| `swift_pf_gr_upmix_4s` | `swift` | 8K Prefill | `STRATA_PF_GR_UPMIX_4S=0/1` | HC `gr_upmix` 4-stream LDS 削減 |
| `swift_pf_fuse_qkvz` | `swift` | 8K Prefill | `STRATA_PF_FUSE_QKVZ=0/1` | QKVZ 射影融合 |
| `swift_1m_plan` | `swift` | 1M / Decode | `STRATA_SWIFT_1M_PLAN=0/1` | `M1_K256` / `M2_248K` |
| `glimmer_pf64_w2` | `glimmer` | Glimmer | `STRATA_GLIMMER_PF64_W2=0/1` | PF64 W2 Prefill 経路 |
| `glimmer_df2_draft_fuse` | `glimmer` | Glimmer | `STRATA_GLIMMER_DF2_DRAFT_FUSE=0/1` | DFlash-2 Draft 融合 |
| `glimmer_lora_packed` | `glimmer` | Glimmer | `STRATA_GLIMMER_LORA_PACKED=0/1` | Packed LoRA 高速経路 |

### Wave 2 — Part 16（`tools/rx7800xt_s11p16_ab_orchestrator.py`）
| Arm ID | エンジン | 区分 | 環境変数トグル (`0/1`) | 備考 |
| --- | --- | --- | --- | --- |
| `swift_qsa_pair_w2` | `swift` | 8K Prefill | `STRATA_PF_QSA_PAIR_W2=0/1` | QSA pair W2 |
| `swift_pf_tail_vec4` | `swift` | 8K Prefill | `STRATA_PF_TAIL_VEC4=0/1` | Prefill tail vec4 |
| `swift_dec_kq_w2` | `swift` | Plain Decode | `STRATA_RDNA_KQ_W2=0/1` | RDNA KQ W2 |
| `swift_dec_gr_t26_lowvgpr` | `swift` | DF2 Decode | `STRATA_GR_T26_LOWVGPR=0/1` | GR T26 low-VGPR |
| `swift_dec_gdn_qsa_w2` | `swift` | DF2 Decode | `STRATA_SWIFT_DEC_GDN_QSA_W2=0/1` | GDN/QSA W2 |
| `glimmer_verify_w2` | `glimmer` | DFlash-2 | `STRATA_GLIMMER_VERIFY_W2=0/1` | Verify W2 |
| `glimmer_runner_w2_lora_draft` | `glimmer` | LoRA / Draft | `STRATA_GLIMMER_LORA_PACKED=0/1`, `STRATA_GLIMMER_DF2_DRAFT_FUSE=0/1` | Part 15 と共有トグル |
| `glimmer_pf64_kv_fuse` | `glimmer` | PF64 Prefill | `STRATA_GLIMMER_PF64_KV_FUSE=0/1` | PF64 KV 融合 |

### Wave 3 — Part 17（`tools/rx7800xt_s11p17_ab_orchestrator.py`）
| Arm ID | エンジン | 区分 | 環境変数トグル (`0/1`) | 備考 |
| --- | --- | --- | --- | --- |
| `swift_moe_dec_w3` | `swift` | Decode | `STRATA_SWIFT_MOE_DEC_W3=0/1` | MoE decode W3 |
| `swift_bf16_router_w3` | `swift` | DF2 Decode | `STRATA_SWIFT_BF16_ROUTER_W3=0/1` | BF16 router W3 |
| `swift_df2_overlap_w3` | `swift` | DF2 Decode | `STRATA_SWIFT_DF2_OVERLAP_W3=0/1` | DF2 overlap W3 |
| `swift_pf_pfg_w3` | `swift` | 8K Prefill | `STRATA_PF_PFG_W3=0/1` | Prefill PFG W3 |
| `swift_pf_h11p_boverlap_w3` | `swift` | 8K/96K Prefill | `STRATA_PF_H11P_BOVERLAP_W3=0/1` | `h11p` b-overlap W3 |
| `glimmer_verify_w3_iq3` | `glimmer` | DFlash-2 | `STRATA_GLIMMER_VERIFY_W3_IQ3=0/1` | Verify IQ3 W3 |
| `glimmer_global_q8_w3` | `glimmer` | 256K Q8_0 KV | `STRATA_GLIMMER_GLOBAL_Q8_W3=0/1` | Global Q8 W3 |
| `glimmer_lmhead_w3` | `glimmer` | DFlash-2 | `STRATA_GLIMMER_LMHEAD_W3=0/1` | LM-Head W3 |

### Wave 4 — Part 18（`tools/rx7800xt_s11p18_ab_orchestrator.py`）
| Arm ID | エンジン | 区分 | 環境変数トグル (`0/1`) | 備考 |
| --- | --- | --- | --- | --- |
| `swift_kq_t26_head2bit_w4` | `swift` | Decode | `STRATA_SWIFT_KQ_T26_HEAD2BIT_W4=0/1` | KQ T26 head 2-bit |
| `swift_moe_q81_parity_w4` | `swift` | Decode | `STRATA_SWIFT_MOE_Q81_PARITY_W4=0/1` | MoE Q8_1 parity |
| `swift_pf_gdn_kvq_w4` | `swift` | 8K Prefill | `STRATA_PF_GDN_KVQ_W4=0/1` | GDN KVQ prefill |
| `swift_longctx_sdma_trim_w4` | `swift` | 96K Long-Ctx | `STRATA_SWIFT_LONGCTX_W4=0/1` | SDMA trim |
| `swift_hipgraph_contract_w4` | `swift` | DF2 Decode | `STRATA_SWIFT_GRAPH_GUARD_W4=0/1` | HIP Graph guard |
| `glimmer_global_sk16_w4` | `glimmer` | 256K Q8_0 KV | `STRATA_GLIMMER_GLOBAL_Q8_W4=0/1` | Global SK16 |
| `glimmer_multilora_w4` | `glimmer` | 256K Multi-LoRA | `STRATA_GLIMMER_MULTILORA_W4=0/1` | Multi-LoRA W4 |
| `glimmer_draft_w4` | `glimmer` | DFlash-2 Draft | `STRATA_GLIMMER_DRAFT_W4=0/1` | Draft W4 |

### Wave 5 — Part 19: Aggressive RDNA3-ASM（`tools/rx7800xt_s11p19_ab_orchestrator.py`）
| Arm ID | エンジン | 区分 | 環境変数トグル (`0=kill / 1=ASM`) |
| --- | --- | --- | --- |
| `swift_asm_kq_vopd_w5` | `swift` | Decode | `STRATA_SWIFT_ASM_KQ_VOPD_W5=0/1` |
| `swift_asm_gr_hc_vopd_w5` | `swift` | Decode | `STRATA_SWIFT_ASM_GR_HC_VOPD_W5=0/1` |
| `swift_asm_moe_iq3s_w5` | `swift` | Decode | `STRATA_SWIFT_ASM_MOE_IQ3S_W5=0/1` |
| `swift_asm_bf16_router_w5` | `swift` | Decode | `STRATA_SWIFT_ASM_BF16_ROUTER_W5=0/1` |
| `swift_asm_wmma_pf_w5` | `swift` | 8K Prefill | `STRATA_SWIFT_ASM_WMMA_PF_W5=0/1` |
| `glimmer_asm_iq3xxs_w5` | `glimmer` | DF2 Verify | `STRATA_GLIMMER_ASM_IQ3XXS_W5=0/1` |
| `glimmer_asm_global_q8_w5` | `glimmer` | 256K Q8_0 KV | `STRATA_GLIMMER_ASM_GLOBAL_Q8_W5=0/1` |
| `glimmer_asm_lmhead_lora_w5` | `glimmer` | 256K LM-Head + LoRA | `STRATA_GLIMMER_ASM_LMHEAD_LORA_W5=0/1` |

### Wave 6 — Part 20: RDNA3-ASM Fusion（`tools/rx7800xt_s11p20_ab_orchestrator.py`）
| Arm ID | エンジン | 区分 | 環境変数トグル (`0=kill / 1=ASM`) |
| --- | --- | --- | --- |
| `swift_asm_gdn_state_w6` | `swift` | Decode | `STRATA_SWIFT_ASM_GDN_STATE_W6=0/1` |
| `swift_asm_qsa_k5v4_w6` | `swift` | Decode | `STRATA_SWIFT_ASM_QSA_K5V4_W6=0/1` |
| `swift_asm_head2bit_w6` | `swift` | Decode | `STRATA_SWIFT_ASM_HEAD2BIT_W6=0/1` |
| `swift_asm_persistent_w6` | `swift` | Decode | `STRATA_SWIFT_ASM_PERSISTENT_W6=0/1` |
| `swift_asm_pf_gdn_kvq_w6` | `swift` | 8K Prefill | `STRATA_SWIFT_ASM_PF_GDN_KVQ_W6=0/1` |
| `glimmer_asm_df2_draft_w6` | `glimmer` | DF2 Draft | `STRATA_GLIMMER_ASM_DF2_DRAFT_W6=0/1` |
| `glimmer_asm_verify_qkv_w6` | `glimmer` | Verify QKV | `STRATA_GLIMMER_ASM_VERIFY_QKV_W6=0/1` |
| `glimmer_asm_local_attn_w6` | `glimmer` | 256K Local Attn | `STRATA_GLIMMER_ASM_LOCAL_ATTN_W6=0/1` |

### Wave 7 — Part 21: RDNA3-ASM Wiring（`tools/rx7800xt_s11p21_ab_orchestrator.py`、デフォルト ON / `"0"` で無効化）
| Arm ID | エンジン | 区分 | 環境変数トグル (`0=OFF / 1=ON`) |
| --- | --- | --- | --- |
| `swift_w7_kq_gr_wire` | `swift` | Decode | `STRATA_SWIFT_W7_KQ_GR_WIRE=0/1` |
| `swift_w7_moe_router_wire` | `swift` | Decode | `STRATA_SWIFT_W7_MOE_ROUTER_WIRE=0/1` |
| `swift_asm_df2_head_w7` | `swift` | Decode | `STRATA_SWIFT_ASM_DF2_HEAD_W7=0/1` |
| `swift_w7_q4lite_wire` | `swift` | Decode | `STRATA_SWIFT_W7_Q4LITE_WIRE=0/1` |
| `swift_w7_prefill_wire` | `swift` | 8K Prefill | `STRATA_SWIFT_W7_PREFILL_WIRE=0/1` |
| `glimmer_w7_hotpath_wire` | `glimmer` | Hotpath | `STRATA_GLIMMER_W7_HOTPATH_WIRE=0/1` |
| `glimmer_asm_megagraph_w7` | `glimmer` | 256K Megagraph | `STRATA_GLIMMER_ASM_MEGAGRAPH_W7=0/1` |

### Wave 8 — Part 22: `citri` / `RDNA-FAST` Port（`tools/rx7800xt_s11p22_ab_orchestrator.py`、デフォルト ON / `"0"` で無効化）
| Arm ID | エンジン | 移植元コミット | 環境変数トグル (`0=OFF / 1=ON`) |
| --- | --- | --- | --- |
| `w8_mul24_kquant_wmma` | `swift` (共有) | `RDNA-FAST` `55f0f28d` | `STRATA_W8_MUL24_KQUANT_WMMA=0/1` |
| `glimmer_w8_wmma_mins_32row` | `glimmer` | `RDNA-FAST` `4c2dacb8` | `STRATA_GLIMMER_W8_WMMA_MINS_32ROW=0/1` |
| `w8_branchless_overfetch` | `swift` (共有) | `citri` `e6814e3c` | `STRATA_W8_BRANCHLESS_OVERFETCH=0/1` |
| `glimmer_w8_oneshot_expand_f16` | `glimmer` | `citri` `6d7497f7` | `STRATA_GLIMMER_W8_ONESHOT_EXPAND_F16=0/1` |
| `glimmer_w8_dflash_win_inject` | `glimmer` | `RDNA-FAST` `55f0f28d` | `STRATA_GLIMMER_W8_DFLASH_WIN_INJECT=0/1` |
| `glimmer_w8_exclusive_arena` | `glimmer` | `citri` `497ea478`/`994dac73` | `STRATA_GLIMMER_W8_EXCLUSIVE_ARENA=0/1` |
| `swift_w8_strided_gate_conv512` | `swift` | `RDNA-FAST` `8c59bad1`/`79b7e882`/`f36019e2` | `STRATA_SWIFT_W8_STRIDED_GATE_CONV512=0/1` |
| `w8_mmq_q8_repack` | `swift` (共有) | `RDNA-FAST` `0ab7d439`/`215a2470`/`ce78109f` | `STRATA_W8_MMQ_Q8_REPACK=0/1` |

### Wave 9 — Part 23: Deep Port（`tools/rx7800xt_s11p23_ab_orchestrator.py`、デフォルト ON / `"0"` で無効化）
| Arm ID | エンジン | 移植元コミット | 環境変数トグル (`0=OFF / 1=ON`) |
| --- | --- | --- | --- |
| `glimmer_w9_dual_head_attn8` | `glimmer` | `citri` `30470c0fa` | `STRATA_GLIMMER_W9_DUAL_HEAD_ATTN8=0/1` |
| `glimmer_w9_gpu_direct_taps` | `glimmer` | `citri` `af745eeab` | `STRATA_GLIMMER_W9_GPU_DIRECT_TAPS=0/1` |
| `glimmer_w9_verify_rows8_head` | `glimmer` | `citri` `f9c56c682` | `STRATA_GLIMMER_W9_VERIFY_ROWS8_HEAD=0/1` |
| `w9_mmq_j32_nospill` | `swift` (共有) | `RDNA-FAST` `f079734d`+`b02e9341` | `STRATA_W9_MMQ_J32_NOSPILL=0/1` |
| `swift_w9_split_gate_up_mmvq` | `swift` | `RDNA-FAST` `1b6a3e10` | `STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ=0/1` |
| `glimmer_w9_scale_probe_bf16` | `glimmer` | `citri` `5c676108`+`3811e7b5` | `STRATA_GLIMMER_W9_SCALE_PROBE_BF16=0/1` |
| `glimmer_w9_sse_pcache_4g` | `glimmer` | `citri` `ac5aaf9a`+`303a4ea6` | `STRATA_GLIMMER_W9_SSE_PCACHE_4G=0/1` |
| `w9_gelu_erfc_fastmod` | `swift` (共有) | `RDNA-FAST` `269ce53d`+`4f941e77` | `STRATA_W9_GELU_ERFC_FASTMOD=0/1` |

### Wave 10 — Part 24: Cross-Repo SOTA（`tools/rx7800xt_s11p24_ab_orchestrator.py`、デフォルト ON / `"0"` で無効化）
| Arm ID | エンジン | 移植元コミット | 環境変数トグル (`0=OFF / 1=ON`) |
| --- | --- | --- | --- |
| `glimmer_w10_sage_st_ot` | `glimmer` | `SageAttention-rocm` `cce103fc` | `STRATA_GLIMMER_W10_SAGE_ST_OT=0/1` |
| `w10_lazy_exp_base_attn` | `swift` (共有) | `feather-attn` `1b6f016b` | `STRATA_W10_LAZY_EXP_BASE_ATTN=0/1` |
| `w10_zero_repack_wmma_d128_256` | `swift` (共有) | `tela-rocm` `396aec5c`+`a6ab7764` | `STRATA_W10_ZERO_REPACK_WMMA_D128_256=0/1` |
| `swift_w10_fused_swiglu_q8` | `swift` | `tela-rocm` `a6ab7764` | `STRATA_SWIFT_W10_FUSED_SWIGLU_Q8=0/1` |
| `glimmer_w10_dual_wmma_x2` | `glimmer` | `tela-rocm` `d84d8616` | `STRATA_GLIMMER_W10_DUAL_WMMA_X2=0/1` |
| `w10_gpu_flag_sync_sdma_q8` | `swift` (共有) | `tela-rocm` `953d5189` | `STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8=0/1` |
| `glimmer_w10_vram_curve_pinload` | `glimmer` | `tela-rocm` `da108990`+`953d5189` | `STRATA_GLIMMER_W10_VRAM_CURVE_PINLOAD=0/1` |
| `w10_deterministic_smoothk` | `swift` (共有) | `SageAttention-rocm` `cce103fc`+`200b7171` | `STRATA_W10_DETERMINISTIC_SMOOTHK=0/1` |

### Wave 11 — Part 25: Caldera / Crucible / Avalon SOTA（`tools/rx7800xt_s11p25_ab_orchestrator.py`、デフォルト ON / `"0"` で無効化）
| Arm ID | エンジン | 移植元リポジトリ | 環境変数トグル (`0=OFF / 1=ON`) |
| --- | --- | --- | --- |
| `swift_w11_vec4_moe_combine` | `swift` | `yassinsolim/caldera` | `STRATA_SWIFT_W11_VEC4_MOE_COMBINE=0/1` |
| `swift_w11_no_sh_fork_fused_router` | `swift` | `yassinsolim/caldera` | `STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER=0/1` |
| `swift_w11_fused_gdn_dec_inplace` | `swift` | `yassinsolim/caldera` | `STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE=0/1` |
| `swift_w11_gdn_chunk_wmma_nospill` | `swift` | `jaedync/crucible-strix-halo` | `STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL=0/1` |
| `swift_w11_deferred_moe_hc_qsa` | `swift` | `yassinsolim/caldera` | `STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA=0/1` |
| `w11_lds_only_barrier_shuf_t` | `swift` (共有) | `jaedync/crucible-strix-halo` | `STRATA_W11_LDS_ONLY_BARRIER_SHUF_T=0/1` |
| `glimmer_w11_dflash2_flat_qsa` | `glimmer` | `freriadoc/Avalon` | `STRATA_GLIMMER_W11_DFLASH2_FLAT_QSA=0/1` |
| `glimmer_w11_qsa_gen_skip_fadvise` | `glimmer` | `freriadoc/Avalon` | `STRATA_GLIMMER_W11_QSA_GEN_SKIP_FADVISE=0/1` |

---

## 3. Ubuntu 24.04.5 LTS + ROCm 10.2 検証コマンド（コピペ用）

### 3.1 安全環境変数の初期化 & ツールチェーン確認
```bash
unset GPU_MAX_HW_QUEUES
export STRATA_KV_FP8=0
export STRATA_HC_Q8=0

# 0-swap 確保（必要時）
sudo swapoff -a

# ROCm 10.2 ツール確認
hipcc --version
llvm-objdump --version
[ -f tools/rx7800xt_rocm102_asm_verify.py ] && python3 tools/rx7800xt_rocm102_asm_verify.py --rocm-compile
```

### 3.2 GPU 不要の事前検証（Part `N` = `15..25`）
```bash
N=25   # 任意の Part 番号 (15..25) に置き換え
python3 tools/rx7800xt_s11p${N}_ab_orchestrator.py --self-test
python3 -m unittest tests/test_s11p${N}_ab_orchestrator.py -v
python3 tools/rx7800xt_s11p${N}_ab_orchestrator.py --dry-run --engine all --json-out /tmp/s11p${N}_plan.json
```

### 3.3 `SCR=0 B` 監査 & RDNA3 ISA 逆アセンブル監査
```bash
N=25
SWIFT_ELF=build-rx7800xt-fast/strata
GLIMMER_ELF=build-glimmer-ninja/strata-glimmer   # または build-rx7800xt-fast/strata-glimmer

llvm-objdump -d --mcpu=gfx1101 "$SWIFT_ELF"   > /tmp/s11p${N}_swift.s
llvm-objdump -d --mcpu=gfx1101 "$GLIMMER_ELF" > /tmp/s11p${N}_glimmer.s

python3 tools/rx7800xt_s11p${N}_ab_orchestrator.py \
  --dry-run --engine swift \
  --audit-elf "$SWIFT_ELF" --audit-disasm /tmp/s11p${N}_swift.s \
  --json-out /tmp/s11p${N}_swift_audit.json

python3 tools/rx7800xt_s11p${N}_ab_orchestrator.py \
  --dry-run --engine glimmer \
  --audit-elf "$GLIMMER_ELF" --audit-disasm /tmp/s11p${N}_glimmer.s \
  --json-out /tmp/s11p${N}_glimmer_audit.json
```

### 3.4 実測 JSON の取り込みとベースライン差分計算
```bash
N=25
python3 tools/rx7800xt_s11p${N}_ab_orchestrator.py \
  --engine all \
  --measurements-json /tmp/s11p${N}_measured.json \
  --json-out /tmp/s11p${N}_compare.json \
  --markdown-out /tmp/s11p${N}_compare.md
```
実測 JSON 必須フィールド（Part 25 以降）:
- `control_*` / `candidate_*`: `tok_s`, `exit_code` (0), `token_ids` (16 個), `argv_sha256` (`json.dumps(argv, separators=(",", ":"))` の SHA-256), `binary_sha256`, `prompt_sha256`
- `swap_before` / `swap_after`: `[pswpin, pswpout]` および `swap_used_kib_before` / `swap_used_kib_after` (0)
- `scr_max_bytes` (0), `scr_kernels_checked` (>0), `scr_binary_sha256`

---

## 4. よくあるエラーと対処法

| エラーコード | 原因 / 対処 |
| --- | --- |
| `FORBIDDEN_ENV_GPU_MAX_HW_QUEUES` | `unset GPU_MAX_HW_QUEUES` を実行してから再試行 |
| `INVARIANT_STRATA_KV_FP8` / `INVARIANT_STRATA_HC_Q8` | `unset STRATA_KV_FP8 STRATA_HC_Q8` または `=0` に固定 |
| `SWAP_DELTA_NONZERO` | 不要プロセス停止 + `sudo swapoff -a` で 0-swap を確保 |
| `SCR_AUDIT_FAILED` | `llvm-readelf --notes <ELF>` で `private_segment_fixed_size > 0` のカーネルを特定してスピル解消 |
| `FORBIDDEN_ISA_V_DOT4_I32_I8` | RDNA3 非対応の `v_dot4_i32_i8` 混入 → `v_dot4_i32_iu8` または該当キルスイッチ `=0` |
| `RDNA3_DISASM_AUDIT_FAILED` | 必須 RDNA3 ISA 命令（Wave 5: 6 種 / Wave 6: 9 種）の未発行。`llvm-objdump` 出力を確認 |
| `TOKEN_HASH_MISMATCH` | Control/Candidate 間で Greedy Token ID 列不一致 → 昇格不可 |
| `FORBIDDEN_ENGINE_MIX` | 本系統は Swift / Glimmer 専用。`--engine swift\|glimmer\|all` を指定 |

## 5. Wave `s11p31` 追補: NVMe SSD KV キャッシュ（`--kv-disk DIR`）

- 詳細ガイド: `docs/KV_DISK_RX7800XT_GUIDE_JA.md`（移植元: `jesdga95/basalt` PR #2705、2026-12-19 マージ）
- 仕組み: Linux `O_DIRECT` + `io_uring`（512 SQ/CQ、`pread` フォールバック）、`unlink-on-open` スパースファイル、循環ピン留めホストリング（512 blocks/layer = 2,048 tok/layer）+ FP16 スケール、zero-miss GPU fast path、64 ブロック（256 tok）バッチフラッシュ、`wait_abort` fail-closed
- 必須制約（既存不変条件に追加）: **`INT8` KV のみ**、**`--kv-resident >= 20480`**、**単一アクティブ会話専用**（conversation parking / split mode 非対応）
- 検証開示: サンドボックス検証は **CPU のみ**（`g++ -std=c++20` / Lean 4 / 静的監査）。RX 7800 XT 実機での `hipcc` ビルド・`llvm-readelf`/`llvm-objdump`・ライブ `tok/s` 計測は未実施（`UNMEASURED`）。
- 上流参考 RAM 削減（RTX 5070 Ti 16 GB / 32 GB RAM / Qwen4-35B-A3B）: 128k `-1.20 GiB`（`1.29 GiB -> 94.3 MiB`）、256k `-2.45 GiB`、512k `-4.95 GiB`、1M `-9.95 GiB`（`10.31 GiB -> 374.3 MiB`、MoE 用に `13.96 GiB` 維持）。

## 6. Wave `s11p42`–`s11p59` 追補: Glimmer 1.5-30B 最適化 & GSQ-RCO 14種混合精度 E2E 実行（2026-12-22）

- **統合サマリ & 実機検証ランブック正本**: `docs/SESSION11_WAVE_S11P42_S11P59_SUMMARY_JA.md`
- **実機 RAM 更新**: 64 GiB DDR5（厳格 0-SSD / swap 0 維持）。
- **主要マイルストーン（`s11p57`–`s11p59`）**:
  - CPU常駐 `token_embd` ゼロアロケーション逆量子化（`engine/src/glimmer/glimmer_cpu_embd_lookup.hpp`、6形式対応: `F32`/`F16`/`BF16`/`Q4_K`/`Q6_K`/`IQ4_XS`）。
  - M-Batched Wave32 GSQ-RCO GEMM 8種（`engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp`）+ C++/HIP ABIブリッジ（`glimmer_dflash2_gfx1101.{hpp,hip}`）。
  - `glimmer_e2e_runner.cpp` E2E 配線（非 `Q8_0` K/V & 非融合 Q/Gate フォールバック、量子化 LM-Head W3 argmax、HIP Graph 安全ガード `use_hip_graph_ = graph_env_on && !embd_cpu_resident_ && is_uniform_iq3xxs_q4k_`）。
  - プリフライト推奨環境変数 `recommend_gsq_rco_runtime_env`（`terminal/strata_control/gguf_preflight.py` / `terminal/serve/server.py`、完全オプトイン既定 OFF）。
- **形式検証 & CI ステータス（CPU/静的検証）**: Lean 4 全 **48/48 PASS**（`sorry=0`）、C++20 `-Werror` ASan+UBSan **11/11 PASS**、Python ユニットテスト **40 OK**、Quality Gate `--dry-run --profile s11p59` PASS、`ci_hardware_free_all.py --quick` **12 PASS / 0 FAIL**。RX 7800 XT 実機でのライブ `tok/s` / `llvm-readelf` / `llvm-objdump` 計測は未実施（`UNMEASURED`）。
