# Next Action — RX 7800 XT (`gfx1101`) + RTX 3060 (`sm_86`) Linux Runbook

[Single-GPU KFD guide (日本語)](KFD_RX7800XT.md) · [2-GPU Relay](KFD_2GPU_RELAY.md) · [Swift build](#pre-flight-verification-commands-linux-strata) · [Hardware measurements](RX7800XT_MEASURED_LEDGER.md) · [Rejected experiments](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md) · [History](#history) · [量子化選定と分布の品質ゲート](QUANT_TAIL.md)

## 最優先（2026-12-31）：新しいモデル・量子化・技術を早く、高速に動かす

**2027-01-01 R20:** [全体レビュー・統合配置・Day-0・実測Roofline再分析](research/RX7800XT_RTX3060_COMMON_R20_ARCHITECTURE_2027_01_01.md)。4Fの短縮したround時間と、実際の確定トークン速度は別。長文出力の受理率・終端条件を揃え、混載配置は実容量と方向別Gen3転送コストで評価する。

モデル固有の追加調整より、既存の高速な演算を形状・物理レイアウト・演算の意味が同じ別モデルでも使えるようにする。検証済みの Swift / Glimmer は残す。未対応のグラフは既存ローカルエンジンの候補であり、GGUF を読めたことと推論・性能が確認できたことは別。

1. 各テンソルの役割・量子化・寸法、グラフと副ファイル、実際のデバイスを検査。既存の KFD・CUDA 演算が適合するかを判定し、足りない演算だけを追加する。[設計](superpowers/specs/2026-12-31-generic-local-intake.md)
2. RX 単体と RX+RTX の両方で使える場合は、VRAM の実空きと Gen3 x4 の転送を含めて比較。重みを暗黙に CPU / SSD に逃がさない。
3. `tools/rx7800xt_fast_board_loop.py` の短い smoke → 対比較 → 資格検証、KFD は `tools/kfd_unified_bench.py` を再利用。公開から初回正答生成、比較可能な初回測定、ネイティブ高速経路への統合までの時間を別々に記録。以下の既存記録は各アーティファクト限定。

**デスクトップの応答待ち（2026-12-31）**　[配布ホストと直接送信の比較・改善設計](superpowers/specs/2026-12-31-desktop-response-latency.md)を記録済み。次は `rx7800xt-opt` で Swift の思考指定がチャットとエージェントの両経路で反映されるかをテストする。

> **Active Machine & Status Snapshot (as of 2026-12-31, branch `rx7800xt-opt`):**
> - **Host:** Ubuntu 24.04.5 LTS ONLY, Ryzen 7 9700X (Zen 5 AVX-512, iGPU `gfx1036` display — headless dGPU active; `0 B` swap `SWAP=(0,0)`).
> - **Active 2-GPU (28 GB):** **RX 7800 XT 16 GB** (`gfx1101`, `15,872 MiB` headless cap; `15,697 MiB` verified budget on 2026-12-29) + **RTX 3060 12 GB** (`sm_86`, OCuLink Gen3 x4, `--gpu2`, `Rollovers=0`).
> - **Completed through 2026-12-31 (do not re-queue):** Display cable moved to iGPU (headless active), DRM Writeback `+512 MiB` fix, CUDA Graph replay parity (`3d3d4f16b`), Design 1 (`RotG4:k5v4` coop Split-K), Design 2 (`65/35` vocab-parallel `Q6_K` LM-Head), Qwen4-35B-A3B Stage 1 (CUDA PLE `sm_86`), Stage 2 (CUDA DFlash2 `sm_86` + decoupled `n64`), **Stage 3A–3D (zero-flag 1K HIP `200.29–200.55 tok/s`, Desktop 28 GB 2-GPU wiring, pipelined sequential fill)**, and **Stage 4 Wave 4A–4F (256K universal & 2-GPU `sm_86` sprint: Wave 4A–4E foundations + Wave 4F dense `pfg::kernel_bk64` auto `NT_Y` [`69.6 TF`, `+32%` vs `hipBLASLt`], 2-WG/CU `pfg::kernel_bk64_grouped_64x128` [`1.08×–1.31×`, `KL=0`], bit-exact `kernel_hcdown_silu_fold_64x256` [`1.223×`], bit-exact `WQT=32` 8-wave MALL-swizzled `block_scores_wmma_fast_wqt32_kernel` [`1.281×`], generalized `1 <= Group <= 16` `prompt_attn_wmma_pair_q4_kernel`, bit-exact `256t` multi-stream preload `gr_write_norm_rs_4s_kernel`, and RTX 3060 `sm_86` DFlash2 13 default-ON promotions + `LDS.128` 2-bit head [`n_new=6 1.477 ms/r`, `0 B` spills] → zero-flag 256K E2E Prefill `2,331 → 4,067.26 tok/s` [`+74.5%`, Compute `60.51 s / 4,098.7 tok/s`], RTX 3060 DFlash2 `1.972 → 1.549 ms/r [-21.5%]`, 256K Decode `17.30 ms/r` [Wave 4E `181.72 tok/s` @ `3.27 tok/r`], 256K Needle `3/3 PASS`, `256K KL = 0.003824 SILVER`, all 29 audited kernels `SCR = 0 B`, `Rollovers = 0`, `SWAP = (0, 0)`)**.
> - **Fast Dev-Loop Gate (use before full E2E GPU runs):** Run `python3 tools/agy_fast_dev_gate.py elf --target <target> --obj <file.cu.o>` (<2s, `0s` GPU, enforces `SCR == 0 B` & RDNA3 occupancy), `micro --src <test.hip>` (<3s, `0` PLE reload), and `serve` (0s model reload) before scheduling long 256K benchmarks.
> - **Read order:** Check `## Current records` below for active verified state; the two `移植順/移植設計` sections immediately following are **design-only / unmeasured on HW** unless marked otherwise.

## 本家 Strata v0.2.45・v0.2.46 の移植順（設計のみ）

全56件の内訳は **[統合設計26件](superpowers/specs/2026-12-30-strata-v0.2.45-46-port-design.md)**、**[X01〜20・比較試験](superpowers/specs/2026-12-30-strata-v0.2.45-46-extended-ports.md)**、**[X21〜30・キャッシュと検証幅など](superpowers/specs/2026-12-30-strata-v0.2.45-46-runtime-ports.md)**。番号はこの2リリース内で管理し、下記の Glimmer 01〜47 とは分ける。

**X01・X02 と D1 のホスト実装は配線済み**。チャットと4段ベンチは、途中 EOF・壊れた SSE を正常終了として扱わず、終了理由の後だけ最大1秒待って使用量・計測値を受け取る。4段ベンチでは失敗した段の速度を保存しない。冷起動と長文追記の実機比較は未実施。

1. **GPU なしで進める**　S1 のツール切替と X21 の連続する system 指示を分けて再利用位置を検査する。X22 は専用 prefill 領域の概算で起動できない場合だけ精算を試す。M1 の分割 GGUF（本家18検査中2件に差）、R1 の更新候補の起動検査も進める。
2. **実機比較の前に**　D1 の接続済み KFD 計測を使い、冷起動・全ヒット・一部再利用を分け、D2 で Swift の32K固定と保存設定を揃える。
3. **実機で判断する**　G1 の RTX 3060 側 KV 記録待ちを短文・64K・128K で分けて測る。X24 は G1 と別に、現行と本家で DFlash2 の検証幅が変わるかを先に記録し、違いが出た入力で確定 tok/s を比較する。G2 の Q8 レイアウトは gfx1101 で実際に通る読取経路を確認する。
4. **長文の転送量と常駐率**　X03 の短い別要求による退避、X04 の入力終端までの KV 作業領域、X05 の KV・expert 固定 RAM 合算を個別に比較する。X11 で計測対象の物理 GPU を確認する。

## Glimmer 移植設計（2026-12-28 の候補。36・46 は既定 OFF、44 はホスト側ガードまで）

**[36〜47 の追加設計](research/RX7800XT_GLIMMER_PORTS_36_47.md)** · [01〜35 の適用条件と実験順](research/RX7800XT_GLIMMER_PORTS_REVIEW_01_35.md) · [全47件の移植元](research/RX7800XT_GLIMMER_EXTERNAL_PORTS.md)

[既存設計 A〜D](superpowers/specs/2026-12-28-glimmer-engine-ports-design.md) · [追加設計 28〜35](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md) · [同時に変えない項目と判定基準](research/RX7800XT_GLIMMER_PORTS_REVIEW_01_35.md#gates)

1. **38,401 入力の経路を確認**。[判定根拠](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#route) と [再現手順](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#measure) を参照。現行 KFD は圧縮時に `--profile-v16` を拒否する。68.91 ms の RotG4 への帰属は保留。
2. **単体で配置を比較**。[36 入力38,401・生成上限512で FP16 と RotG4 を比較](research/RX7800XT_GLIMMER_PORTS_36_47.md#measure) は現行バイナリで試せる。その後、FP16 は [28 同じ行の2ヘッド](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#fp16)、RotG4 は設計 A の4行共有を評価。
3. **圧縮サーバー**では [44 境界をまたぐ編集](research/RX7800XT_GLIMMER_PORTS_36_47.md#p44) と、新規入力の [47 先頭の広いタイル](research/RX7800XT_GLIMMER_PORTS_36_47.md#p47)・[29 圧縮開始後の行列積128行](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#pf128) を別々に調べる。通常のチャットは [34 入力中の切断](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#cancel) と [35 同じ指示の再利用](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#system)。
4. **混成2枚**で旧2ビットを使う場合は [46 分割前の容量見積もりと実確保の差](research/RX7800XT_GLIMMER_PORTS_36_47.md#p46) を先に確認。会話退避は設計 B、LM-Head 分割前に Draft の上位語彙タイルを保護するのは設計 C。

- **実装状況（2026-12-29 `b854a65`）:** 36 は `STRATA_KFD_ROTG4_FP16_BUDGET=1` の既定 OFF 実験オプションとして実装済み（`engine/src/kfd_native/strata_glimmer_kfd.cpp:626-627,1047-1050`、`engine/src/kfd_native/kfd_single_shot_fp16_budget.hpp`）。実機測定は未実施。37〜47 は設計のみ。

## Current records

- **2026-12-29 (`rx7800xt-opt` real-HW verified, RX 7800 XT headless `15,697 MiB` budget + RTX 3060 Gen3 x4 `Rollovers=0`, `SWAP=(0,0)`, Lean 4 Sections 9–10 PASS, `test_kfd_wave_abcd_ports` 36/36 PASS, CI `--kfd-fast` 11/11 PASS):** See [2026-12-29 measured ledger](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261229).
  - **Design 1 — `RotG4:k5v4` Cooperative Multi-Q + Split-K Decode (COMPLETE & ADOPTED):** `VGPR=114, LDS=8192 B, 0 B scratch, Wave32, lds_barrier()` (0 `buffer_gl0_inv`). Microbench (`bench_kfd_rotg4_gfx1101`, `max_diff ≤ 4.75e-6`): **`6.72×–20.23×`** (`38.4K M=1 15.64×`, `38.4K M=16 6.72×`, `128K M=16 8.59×`, `256K M=16 20.23×`, `256K M=64 11.72×`). Real E2E (`1-GPU IQ3_S`, `compressed=1`, 11.1K Needle 3/3): Verify16 **`132.30 → 67.90 ms/r` (`1.95×`)**, Decode **`54.46 → 102.22 tok/s` (`+87.7%`)**, Prefill **`332.37 → 426.33 tok/s` (`+28.3%`)**, 16/16 exact Token IDs.
  - **Design 2 (Pillar 2C) — `65/35` Vocab-Parallel 202K `Q6_K` LM-Head (COMPLETE & ADOPTED):** `V_amd=131,328 / V_nv=70,720`, `128 B` D2H merge (`KL=0`, `0 B` ptxas spills, `sign_mul` scale-matched, `Df2KfdEngine` `V_out_w_` clamp). Real `2-GPU Q4_K_M` 1-Var A/B: `lm_head_q6k+red` **`2.081 → 1.383 ms` (`-33.5%`)**, Verify16 **`34.001 → 33.508 ms/r` (`min 33.406`)**, **`-368.5 MiB` AMD VRAM reclaimed**, 100% exact Token IDs across V16 + 11K Needle; combined `2-GPU Q4_K_M` `256K` `compressed=1` Needle 3/3 hit **`104.59 tok/s` decode / `488.93 tok/s` prefill** (`amd_vram 15,204.6 MiB`, 16/16 exact Token IDs).
  - **Qwen4-35B-A3B Swift GGUF 28 GB 2-GPU — Stage 1 COMPLETE & REAL-HW VERIFIED (`libstrata_cuda_ple_sm86.so`, `STRATA_PLE_CUDA_VRAM=1`, Lean 4 Section 11 PASS, `0 B` ptxas spills):**
    1. **Same-process HIP (ROCr 10.2) + CUDA (ClosedRM `595.112.07`) coexistence PASS (`EXIT_RC=0`, `Replays 902→902 [+0]`, `Rollovers=0`, `SWAP=(0,0)`)** on `build-linux-gfx1101-q4lite/strata` (`Heretic IQ3_XXS + PLE-Q8_0 + dflash2-q8.df2p`, `STRATA_PLE_CUDA_RESERVE_MIB=2048`, `STRATA_STRICT_ZERO_SSD=1`, `CUDA_VISIBLE_DEVICES` UNSET).
    2. **Real 8-arm 1-Var A/B (100% bit-exact Token IDs across all arms):** 8K Prefill PLE stall **`151.4 ms (direct) / 223.4 ms (mmap) → 3.5 ms (-97.7% / -98.4%)`**, 8K Prefill **`2,661 / 2,574 → 2,766 tok/s (+3.94% / +7.45%)`**, TTFT **`-266.9 ms`**, Decode `verify host` **`0.275 → 0.032–0.037 ms/r (-86.5% to -88.4%)`**, `148.95 → 150.51 tok/s`, **`0 SSD reads`**, **`-9.70 GiB` DDR5 RAM saved** vs full RAM while keeping `2,048 MiB` RTX 3060 reserve.
    3. **Stage 2 COMPLETE & REAL-HW VERIFIED (`libstrata_cuda_dflash2_sm86.so` + `sm_86` 2-bit screened draft head + decoupled `native_gu_fused_n64_kernel<16/17/18/21/22>` + `SIDE_MIXER=2` + `DF_BRANCH=1`, Lean 4 Sections 12–13 PASS, `0 B` ptxas spills, `rocprofv3 SCR=0B`, `KL = 0.000000 GOLD`, `Rollovers=0`, `SWAP=(0,0)`):**
       - Decoupled `native_gu_fused_n64_kernel` from `qwen4_subwarp` & extended to all 5 Swift IQ formats `{16,17,18,21,22}` → **`VGPR 200–208 → 64`** (4 waves/SIMD), unlocking CU overlap with `STRATA_SIDE_MIXER=2 + STRATA_DF_BRANCH=1` (inter-kernel bubbles **`3.61 → 0.87 ms/r [-76%]`**).
       - 1,024-tok C++23 code: **`204.20 → 232.14 tok/s`** (`18.24 → 15.26 ms/r`, **`-16.3%`**, `1,440 MiB` free AMD VRAM with HIP DFlash2; **`219.76 tok/s`** with **`2,088 MiB`** [+1,412 MiB] free AMD VRAM with 2-GPU RTX 3060 CUDA DFlash2 `1.92 ms/r Q8 / 1.61 ms/r Q4`).
       - **64K FP16 KV (`117.46 vs 112.73 tok/s`, PF `1,599.9 vs 1,572.7 tok/s`) & 128K INT8 KV (`112.26 vs 109.50 tok/s`, PF `1,781.3 vs 1,755.0 tok/s`) Bilingual Needle `3/3` PASS:** 2-GPU RTX 3060 CUDA DFlash2 keeps **`10,240/10,240` zero-doorbell all-resident experts** & **`0.0 MB` decode file reads** where 1-GPU HIP DFlash2 falls off the expert cliff (`9,798` / `9,682` slots, `50.7–88.7 MB` file reads).
    4. **Stage 3A + 3B + 3C + 3D COMPLETE & REAL-HW VERIFIED (2026-12-30, [3D](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261230-s3d), [3C](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261230-s3c), [3B](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261230-s3b), [3A](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261230)):** Model/quant-agnostic `gfx1101` sprints + zero-flag auto-defaults + Desktop 2-GPU auto-wiring (`app/host/server/swift-desktop.mjs`, `9/9` PASS) + pipelined sequential startup fill (`21.1→14.7 s`, `+43.3%`). Cumulative zero-flag E2E per-round decode **`15.26 → 13.56 → 13.27 → 13.20 → 12.93 ms/r (-15.2% vs Stage 2)` HIP** (`200.29–200.55 tok/s` bit-exact) & **`16.07 → 14.34 → 14.27 → 13.91–13.93 ms/r (-13.3% vs Stage 2)` 2-GPU CUDA** (`194.95 tok/s`), **`KL = 0.000000` (`Exact = YES`, `GOLD`)**, `rocprofv3` `1,345.26 ms` / **`0` kernels with `SCR > 0`**, `Rollovers = 0`, `SWAP = (0, 0)`.
    5. **Stage 4 Wave 4A–4D COMPLETE & REAL-HW VERIFIED (2026-12-30, [Wave 4D](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261230-s4d), [Wave 4A–4C](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261230-s4)):** 100% model/quant-agnostic 256K Prefill & Decode wins (`Q4_0`/`K8V4`/`K8+TQ4` WMMA prompt attn `3.8–4.0×`, pipelined `BlobPart` refill + 384 MiB 2-GPU auto-reserve, 1-pass RNE BF16 WMMA QSA block scorer `3.5×` + auto `ctx >= 64K` `scores_dx`/`topk_multi` `3.0×`, 128-block `gdn_rec_quad_pp`, grouped MoE FP16 WMMA `pfg::kernel_bk64_grouped` `DQ=8` [`1.82×–2.84×`, `46.5–54.5 TF`, 16/16 `0.000e+00` parity] + `sb_64x128x64`, and Linux `gfx11` page-cache fit auto chunk step-down `32K→16K` cutting refill `15.42 s → 226.0 ms` [`68.2×`!] & host stall `38.5 → 7.6 s`). Full 256K (`247,999` prompt + `256` dec, zero manual flags, `--kv q4_0 --prefill auto`): E2E Prefill **`106.4 → 69.53 s` (`2,331 → 3,566.69 tok/s`, `+53.0%`, Compute `3,578.4 tok/s`)** [`+STRATA_PF_HC_FUSE/GDN_AB/GDN_FP32_BUNDLE` opt-in: **`67.26 s / 3,687.03 tok/s` (`+58.2%`, Compute `3,699.4 tok/s`, `KL=0.001061 SILVER`)**], Decode **`108.50 → 141.76 tok/s` (`+30.7%`)**, `10,240/10,240` Zero-Doorbell, **Needle `3/3 PASS`**, **`KL = 0.000000 GOLD`**, `SCR = 0 B`, `Rollovers = 0`, `SWAP = (0, 0)`.
    6. **Stage 4 Wave 4E COMPLETE & REAL-HW VERIFIED (2026-12-31, [Wave 4E](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261231-s4e)):** Universal future-model `gfx1101` assets & 256K zero-flag breakthrough: ROCm 10.2 Clang 24 Wave32 DPP fix across 40+ HIP kernels (`hip_wave32_primitives.cuh`), shape-generic `gr_write_norm_rs_4s_kernel<Width, Streams>` (`1024..8192`, `1..8` streams), MALL-preserving `pfg::kernel_bk64_grouped` `NT_Y=true` (`-3.2%` / `-91.7 ms` on 64K), fused `inv_fwht256+sigmoid+FP16` Q4 prompt attn epilogue (`0` extra LDS, `1,138,688/1,138,688` exact), Linux HIP `scores_dx`/`topk_multi` fix (`SELECT_LONG`), `block_topk_sample_hip<false>` threshold `19,456`, Wave 4D-3 defaults promoted (`PF_GDN_FP32_BUNDLE/MOE_COMBINE_REUSE/HC_FUSE/GDN_AB`), and `tools/agy_fast_dev_gate.py` zero-idle dev-loop gate. Zero-flag 256K (`247,999` prompt + `256` dec, `--kv q4_0 --prefill auto`): E2E Prefill **`64.51 s` (`3,844.47 tok/s`, `+64.9%` vs baseline, Compute `3,858.0 tok/s`, Refill `225.1 ms`)**, Decode **`181.72 tok/s`** (`dflash2-agent-q4`, **`+67.5%`**, `160+ tok/s` target EXCEEDED) / **`133.71 tok/s`** (`dflash2-q8`), **Needle `3/3 PASS`**, **`KL = 0.00000000 EXACT GOLD`** (32K & 256K), all 17 audited kernels **`SCR = 0 B`**, `Rollovers = 0`, `SWAP = (0, 0)`.
    7. **Stage 4 Wave 4F COMPLETE & REAL-HW VERIFIED (2026-12-31, [Wave 4F](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261231-s4f)):** Smashed `4,000+ tok/s` zero-flag 256K Prefill & promoted `sm_86` DFlash2 to `1.48 ms/r` zero-flag: universal dense `pfg::kernel_bk64` auto `NT_Y` (`66.4 → 69.6 TF`, `+32%` vs `hipBLASLt`), 2-WG/CU `pfg::kernel_bk64_grouped_64x128` (`1.08×–1.31×`, `KL=0.0`), bit-exact folded `pfg::kernel_hcdown_silu_fold_64x256` (`1.223×`, `0.0e+00` diff), bit-exact `WQT=32` 8-wave MALL-swizzled `block_scores_wmma_fast_wqt32_kernel` (`1.281×`, `max_diff=0.0`), generalized `1 <= Group <= 16` `prompt_attn_wmma_pair_q4_kernel`, bit-exact `256t` multi-stream preload `gr_write_norm_rs_4s_kernel`, and RTX 3060 `sm_86` DFlash2 13 default-ON promotions + `LDS.128` 2-bit head (`n_new=6 1.844 → 1.477 ms/r`, `head 0.467 → 0.335 ms`, `0 B` ptxas spills). Zero-flag 256K (`247,999` prompt + `256` dec, `--kv q4_0 --prefill auto`): E2E Prefill **`60.97 s` (`4,067.26 tok/s`, `+74.5%` vs baseline, Compute `60.51 s / 4,098.7 tok/s`)**, RTX 3060 DFlash2 **`1.972 → 1.549 ms/r (-21.5%)`**, 256K Decode **`17.30 ms/r`** (`-0.53 ms/r` vs Wave 4E), **Needle `3/3 PASS`** (34/34 bit-exact answer to `<|im_end|>`), **`256K KL = 0.003824 SILVER`**, all 29 audited `gfx1101` kernels **`SCR = 0 B`**, `Rollovers = 0`, `SWAP = (0, 0)`.
    8. **Next (Stage 4 Wave 4G — Pushing 256K Prefill Toward `4,300+ tok/s` & 256K Decode Past `200+ tok/s` via Universal Assets):**
       - **4G-1 (256K Decode `200+ tok/s` Universal Sprint):** Profile post-Wave-4F 256K Decode (`17.30 ms/r` = `1.55 ms/r` RTX 3060 DFlash2 + `~15.7 ms/r` RX 7800 XT Verify) and target `rdna_gr_bf16_fused` (~17%), `rdna_kq_kernel` (~18%), and async tap D2H overlap (starting tap D2H immediately after the last tap layer before final norm/LM-head finishes).
       - **4G-2 (0-Spill Precision-Safe GDN Recurrence / `gr_upmix_v2` Epilogue Pipelining):** Evaluate 0-spill BF16 Ozaki-AB (`#pragma unroll 1`, simulated `out_rel_l2 = 6.0e-6`, 553× better than BF16-1) for `gdn_rec_quad_pp_kernel` (`5.97 s` on 256K) and 2-row software-pipelined `R` loads in `gr_upmix_v2_kernel` (`2.34 s`, keeping `#pragma unroll 1` on `ks`).
       - **4G-3 (Standard Dense GQA / MoE Prefill & Decode Universal Asset Sprint):** Apply `agy_fast_dev_gate.py` (`elf`/`micro`/`serve`) to optimize generic GQA prompt/decode attention (`Group 1..16`, `HD 64/128/256`) and universal `Q4_K`/`Q6_K`/`Q8_0` WMMA/MMVQ paths shared across non-Swift architectures.
       - **4G-4 (Desktop App `256K` Exposure — Deferred per Owner):** Wire `--max-context 262144 --kv q4_0` into `app/host/server/swift-desktop.mjs` / `GlimmerLocalCard.tsx` when the owner switches focus back to Desktop UI.

- **2026-12-28 (`rx7800xt-opt` real-HW verified + next-phase design, RX 7800 XT + RTX 3060 Gen3 x4 `Replays=0`, `SWAP=(0,0)`, ROCm 10.2 `--strict-gfx1101` PASS, Lean 4 ALL PASS, CI `--kfd-fast` 11/11 PASS):** See [2026-12-28 measured ledger](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261228), [Rejected SSOT](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md), and the new next-phase design doc [`docs/research/RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md`](research/RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md).
  - **Implemented & Real-HW Verified (2026-12-28):**
    1. Merged `desktop-model-picker` onto `origin/rx7800xt-opt` (`23654c685` Citri v3), combining unified model picker with `GlimmerReadings` dual-GPU dashboard (`22/22` + `206/206` host tests, `typecheck`, `vite build` PASS); fixed `kfd_http_server.hpp` `-Werror=conversion` (`uint64_t ka_ms`) and `StrataCitriPortsProofs.lean` `Nat.mod_le` proof.
    2. **DRM Virtual `Writeback` Fix (`kfd_driver.hpp` + `test_kfd_native_cxx23`):** Excluded virtual `card*-Writeback-*` (`status="unknown"`) from physical display detection → **reclaimed `+512 MiB` headless VRAM budget (`15,360 → 15,872 MiB`)**; `2-GPU Q4_K_M` auto-k Verify16 **`38.49 → 36.20 ms/r` (`-2.29 ms/r`, `+6.33%`)**, PF512 8K **`571.3 → 521.3 ms/tile` (`896.2 → 982.2 tok/s`, `+9.59%`)**, 10K Prefill **`785.2 → 848.9 tok/s` (`+8.11%`)**.
    3. **Infinity Cache (64 MiB MALL) X-Group Swizzle (`glimmer_dflash2_gfx1101.hip` + Lean 4 general bijection proofs for all `X,R,G > 0`):** Strict 1-variable sweep (`G=0a/32/16/8/0b`, exact `Token IDs` match, `ΔKLD=0`) proved **`ffn_gu128_*` `G=16`** (`1-GPU IQ3_S` PF512 **`521.2 → 509.9 ms/tile` [`1,004.1 tok/s`, `-11.3 ms`]**, 10K Prefill **`844.4 → 859.1 tok/s` [`-204 ms`]**, `2-GPU Q4_K_M` `ffn_gu128_q44` **`150.0 → 146.3 ms`**) and **`q4k/q5k/q6k pf128` `G=8`** (`>64 MiB` weights), while keeping `iq3s/iq3xxs` down (`48–55 MiB < 64 MiB MALL`) unswizzled.
    4. **`Q6_K` LM-Head (`gemm_wmma_q6k_lmhead_argmax_kernel<4>`):** Added `NT_STAGGER` + `8 KiB` XOR-swizzled `s_X` LDS + `sched_barrier` (`VGPR 158 → 115`, `0 B` scratch): `lm_head_q6k+red` **`2.227 → 2.123 ms` (`-104 µs/r`)** on 1-GPU `IQ3_S` and **`2.067 → 2.025 ms`** on 2-GPU `Q4_K_M` (`Argmax 16/16` exact; `M=1` `BN_WAVES=2` kept at `0` regression).
    5. **Spill-Aware Optional `head_screen` Planner (`kfd_hetero_2gpu.hpp` + `strata_glimmer_kfd.cpp` + Lean 4 Section 8 theorems + `test_kfd_wave_abcd_ports` 32/32 PASS):** Admits 502 MiB 3-bit screen iff it adds zero extra NV FFN blocks; on `2-GPU Q4_K_M` (`~736 MiB` desktop EGL resident), drops `k=26/27 → k=22/24`, cutting Verify16 **`36.20 → 35.31 ms/r`** and PF512 8K **`521.3 → 480.2 ms/tile` (`1,066.3 tok/s`)**, 10K Prefill **`848.9 → 905.4 tok/s` (`-742 ms / +6.7%`)**.
    6. **Verified Remote 40-Commit Optimizations on Silicon:** Static kernargs in VRAM (`07a75b498`) cut `1-GPU IQ3_S` Draft **`4.83 → 4.58 ms/r` (`-5.2%`)** & Verify16 `39.39 → 39.20 ms/r` (later `38.94 ms/r`); RTX 3060 CUDA Graph (`3d3d4f16b`) passed byte-exact parity on `M=1/16/32` with `M=64 blk.36` compute `0.931 → 0.697 ms (-25%)` and E2E V16 `38.61 → 38.49 ms/r (min 38.20)`.
    7. **38.4K profile (`--kv-2bit --ctx 262144`)** — `qknorm+attn` across 52 layers took `68.91 ms` of `104.80 ms/r` (65.76%). [Confirm the active KV path](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#route) before attributing time to RotG4.
  - **Next-Session Priority Queue (2026-12-28 snapshot; Design 1 & 2 SUPERSEDED — COMPLETE & ADOPTED 2026-12-29; see [`RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md`](research/RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md)):**
    1. **[DONE 2026-12-29 — see `Current records` above] Design 1** — Establish separate FP16 and RotG4 baselines. Test four-row reuse on confirmed RotG4, then evaluate Split-K separately because it changes the reduction order.
    2. **[DONE 2026-12-29 as `65/35` — see `Current records` above] Design 2 (Pillar 2C — 70/30 Vocab-Parallel 202K `Q6_K` LM-Head, `ΔKLD=0`):** `V_amd=141,440 / V_nv=60,608`, `128 B` D2H merge, frees `-316 MiB` AMD VRAM (`k=22→20`), target `2-GPU Q4_K_M` Verify16 `~32.2 ms/r` & PF512 `~1,150 tok/s`.
    3. **Design 4 (User-Approved `sudo` Mutter iGPU Primary Rule):** Reclaim `720–1,170 MiB` Wayland desktop EGL VRAM currently resident on `0000:03:00.0` despite iGPU DP connection.
    4. **Design 3 (Citri v3 Wiring):** Calibrate & wire `select_verify_width` (PR #25) post-Design-1; probe `Q4_K_M` uniform scale ratio before deciding on `track9_q4k_strips16`.

- **RX 7800 XT Infinity Cache — PF512 verified (`G=16` adopted), KV reuse promoted to Design 1** · [Measure the current runner first](research/RX7800XT_INFINITY_CACHE_AND_GPU_CONTROL.md#measure). **DONE (2026-12-28, [ledger](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261228) §3):** `ffn_gu128_*` on a fresh 8K `--gpu2 off` PF512 prompt was swept (`G=16` adopted: `521.2 → 509.9 ms/tile`). The first candidate [groups output columns during PF512](research/RX7800XT_INFINITY_CACHE_AND_GPU_CONTROL.md#prefill). Evaluate [long-context KV reuse](research/RX7800XT_INFINITY_CACHE_AND_GPU_CONTROL.md#kv) separately. [Shelf GPU-MCU](research/RX7800XT_INFINITY_CACHE_AND_GPU_CONTROL.md#control) is a reference for completion and cancellation. No resident worker is planned.

- **GPU residency — DONE (2026-12-28, [ledger](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261228) §1, `07a75b498`)** — [Static argument placement](KFD_RX7800XT.md#gpu-residency) was A/B-tested with the same runner and HSACOs, with and without `--gtt-kernargs` (`1-GPU IQ3_S` Draft `4.83 → 4.58 ms/r` for VRAM default). Start with `--gpu2 off`. In dual-GPU tests, keep the FFN split fixed and account for PCIe traffic separately.

- **Single RX, KV writes and compression** — [Check dispatch counts](KFD_RX7800XT.md#kv-dispatch) against `1f3603cdc`. Rebuild both the runner and Attention HSACO. Test Tree16 and Tree32 in FP16, then compressed Tree16 across 2,112 rows and in an 8K chat with edits. Hardware timing and output parity are pending.

- **Single RX, hardware verification pending** — [DFlash-2 prompt projection and compressed chat edits](KFD_RX7800XT.md#chat-reuse). Compare with `7e41bba33` at 8K and the 2,048-row draft boundary. Test 2- and 65-token edits separately in compressed serving.

- **2-GPU CUDA Graph and draft Top-16 — CUDA Graph DONE (2026-12-28, [ledger](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261228) §1, `3d3d4f16b`); Top-16 three-way A/B pending** — [Run the three-way comparison](KFD_2GPU_RELAY.md) against `53f7e5939`, then the new runner with and without `--gpu2-no-graph`. ROCm 10.2 strict HSACO checks passed on 2026-12-28 (the 59 Clang 19 failures are an older offline note). RTX graph byte parity (`M=1/16/32`) and GPU speedups were measured (`M=64 blk.36` `0.931 → 0.697 ms`, E2E V16 `38.61 → 38.49 ms/r`); still check `topk_part+merge`, launch latency, startup, peak VRAM, output hashes, KLD, Needle and swap.

- **2-GPU performance A/B pending** — [Compare against `3a84f60e9`](KFD_2GPU_RELAY.md). Measure Tree16 candidate selection, layer workspace reuse and RTX Q5_K with identical splits and output hashes. Use `CTX=32768 PF=prefill512` and `CTX=262144 PF=prefill128`. Rebuild the runner and HSACOs together.

- **2026-12-27 [Linux-ROCm10.2-headless]** — [Glimmer desktop and dual-GPU verification](bench-results/kfd-desktop-prefill-20261227/README.md). The merged Q4_K_M path passed Needle 3/3 at 256K and 32K with llama4 splitting and the new prefill tail plan. Chat decode measured 83.395 and 111.815 tok/s respectively. The 32K fixed-length run fell from 144.908 to 128.031 tok/s. Next on `rx7800xt-opt`, profile draft rejection positions on held-out code edits with the splitter enabled, comparing full and shortlisted draft heads at the same FFN split. Preserve the transfer, KLD and memory checks. Long-context testing at the full 256K length remains open.


- **2026-12-27 (`rx7800xt-opt` real-HW verified, RX 7800 XT + RTX 3060 Gen3 x4 `+0` replays, `SWAP=(0,0)`, Lean 4 53/53 PASS, CI `--kfd-fast` 11/11 PASS):** See [2026-12-27 measured ledger](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261227) and [Rejected SSOT](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md).
  - **2-GPU `Q4_K_M` Verify16 (`k=19`):** **`36.51 → 33.60 ms/r`** (`-2.91 ms/r`, `min=33.29 ms/r`, `Argmax 16/16` exact, full-vocab KLD **`0.000400` GOLD**); **2K Prefill (`k=20`):** **`806.3 → 870.4 tok/s`** (`PF512 1,133.3 tok/s`, `Q6_K PF128` KLD **`0.000014` GOLD**); **14-prompt Fixed Decode:** **`125.80 → 143.00 tok/s` (`+13.68%`)** (even under ~1.2 GiB display load; `vram_ok=true` via live external VRAM cap guard).
  - **1-GPU `IQ3_S`:** Verify16 **`39.61 → 39.30 ms/r`**, DFlash-2 Draft **`4.867 → 4.709 ms/r` (`-3.3%`)**, Fixed Decode **`136.62 → 139.38 tok/s` (`+2.02%`)**, Needle `3/3`.
  - **Full 49-tensor `DFlash-2 Q8_0`** + `[WARN] [DF2 BASE-MODEL MISMATCH]` guard wired and verified (on-disk `Muse-Glimmer-30B-DFlash2-Q8_0.gguf` confirmed v1.0 `context_length=131072`; use v1.5 `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`).
- **Historical next actions (2026-12-27 snapshot — partially superseded by 2026-12-28/29 `Current records` above):**
  1. **[DONE — headless active on 2026-12-29]** Replug display cable to Ryzen 7 9700X iGPU (`gfx1036`) to reclaim `~1.0–1.2 GiB` VRAM on RX 7800 XT so `2-GPU Q4_K_M + DFlash-2` auto-plans `k=22` instead of `k=30` (headless `15,872 MiB` full cap).
  2. With explicit user approval (`sudo`), A/B benchmark RTX 3060 power limits (`150 W → 100 / 110 / 120 W` via `sudo nvidia-smi -pl`) for optimal `tok/s` vs `tok/J` and JPY/1M tokens.
  3. Execute the 5-pillar 28 GB 2-GPU architecture roadmap saved in [`docs/research/RX7800XT_HETERO_2GPU_28GB_ARCHITECTURE_DESIGN_2026_12_27.md`](research/RX7800XT_HETERO_2GPU_28GB_ARCHITECTURE_DESIGN_2026_12_27.md): (Stage 1) validate `cudaGraphExec_t` replay, then implement per-layer `k[l]` & `Q6_K`-only symmetric INT8 MMA on `sm_86`, (Stage 2) Vocab-Parallel 202K LM-Head (`70/30` AMD/NV, `128 B` D2H, frees `+833 MiB` AMD VRAM), (Stage 3) Full DFlash-2 Drafter on RTX 3060 + Async Tap/Pipelined Speculation (hides `4.71 ms/r` Draft + frees `1.8–2.9 GiB` AMD VRAM), (Stage 4) Parallel `attn_gate` / Row-Split `O-proj` + DMA-only zero-`memcpy` stress probe, (Stage 5) Context-Parallel Split-KV Attention (`256K–1M` exact Online-Softmax), Prefill Micro-Batch Pipeline, and 28 GB high-precision models (`Q5_K_M/Q6_K`, `Qwen4-35B-A3B` 100% NV PLE).
  4. Execute the CLI / Desktop inference unification roadmap saved in [`docs/research/STRATA_UNIFIED_CLI_DESKTOP_INFERENCE_DESIGN_2026_12_28.md`](research/STRATA_UNIFIED_CLI_DESKTOP_INFERENCE_DESIGN_2026_12_28.md): (Phase 1) consolidate model registry & RX 7800 XT runtime env SSOT (`configs/model_registry.json`, `configs/rx7800xt_runtime_env.json`) across Python and Node.js, (Phase 2) unify CLI and Desktop launch/lifecycle & VRAM guard entry points, (Phase 3) converge onto a 1-hop C++ native OpenAI-compatible HTTP/SSE server and retire redundant Python/Node inference wrappers.
- Earlier baseline reference (`a4a1957c9`): See [host checks and outstanding risks](KFD_RX7800XT.md#review-20261227).
- The latest changes to KFD uploads, memory planning and tree commits await RX 7800 XT verification.
- The [CPU measurements and allocation estimates](KFD_RX7800XT.md#evidence) describe host and buffer costs only.
- On 2026-12-25 the IQ3_S and Q4_K pair reached 131.935 fixed and 98.623 chat tok/s on one headless card.
- [That run](bench-results/kfd-history-vocabulary-20261225/README.md) used PF64 and two pooled passes.
- [The 8K run](RX7800XT_MEASURED_LEDGER.md#split-ffn) reached 709.75 fresh prefill tok/s with automatic width.
- [The 2026-12-26 results](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261226) include a second GPU.

## Historical queue (2026-12-16; superseded by `Current records` and `移植設計` above)

- [Check FFN routing and DFlash-2 loading against `f2310fb92`](KFD_RX7800XT.md#ffn-review). Rebuild the binary and HSACOs together. The post-norm kernel names changed. Cloud Clang 19 failed the zero-scratch check on the same 66 kernels in both builds. Run the strict ROCm 10.2 check before any hardware trial.
- Prioritize wrong outputs, stability and frequent inference costs. Compare against `a4a1957c9` first, especially 2,048/2,049 and 8,192-token prompts, Tree16/32, short tails and strict appends. Verify the combined ACE command and vector tap layout on hardware. Check CPU detokenization timing separately.
- Rerun `python3 tools/ci_hardware_free_all.py -j 2` on the saved revision. The clean baseline failed the Python and Node gates. Compare failures before investigating lower-priority cases.
- Rebuild both host binary and HSACOs on ROCm 10.2. Verify Wave32, zero private scratch and LDS ≤ 32 KiB.
- Check SDMA startup and repeated loads. Compare load+repack+IB time separately from generation.
- [Compare against ef15fc3d5](KFD_RX7800XT.md#compare) on one RX 7800 XT using the current runner on both sides.
- Check isolated, batch and streaming modes with Japanese prompts. Investigate any changed output hashes.
- Exercise Tree32 upper branches and compressed Tree16 ring wrap separately. Check prompt replay near SWA wrap.
- Require KLD ≤ 0.006, Needle 3/3, stable execution, no swap or unintended spill, and the configured VRAM budget.

## History

The dated notes below retain their original priorities and measurements. Use `Current records` and `移植設計` above for new runs.

> **External references**: Performance-first external repository list (multi-GPU + RDNA3, incl. previously surveyed known references) is in [`docs/EXTERNAL_REFERENCES.md`](EXTERNAL_REFERENCES.md). Check it before surveying new external engines or kernels.

## 2026-12-26 — Host input and multi-turn reuse (RX 7800 XT A/B pending)

- **Changes since `7f601e19c`** — Glimmer and KFD share request parsing and chat prompt assembly. BPE uses precomputed token IDs. Multi-turn requests reuse matching chat tokens, KV prefixes and suffix index entries. KFD checks model dimensions before inference.
- **CPU evidence** — Five alternating runs pinned to one Xeon 8573C core, GCC 14.2 `-O3 -march=native`, synthetic 256 KiB mixed input and 268-token vocabulary. Median encode fell from 13.74 to 8.67 ms, decode from 8.18 to 4.66 ms, and chat JSON parsing from 3.20 to 0.94 ms. GPU throughput and end-to-end latency remain unmeasured.
- **Checks** — Glimmer 130/130, KFD Wave A–D 30/30, quick CI 19 passed and 2 skipped. Full CI still reports Python and Node failures. The baseline also reproduced 76 Python failures, 5 Python errors and 7 Node failures. Recheck full CI on a clean checkout with `python3 tools/ci_hardware_free_all.py -j 3`.
- **Next on hardware** — Confirm the target GGUF has equal tokenizer, embedding and output row counts, a vocabulary divisible by 16 and a Q6_K output tensor. With matching HSACOs and the same model hashes, compare the baseline and this revision on headless RX 7800 XT at 15,872 MiB. Record TTFT, ITL, committed tok/s, quality and zero-swap checks. Use distinct output paths for both runs.

  ```bash
  cmake -S engine/src/kfd_native -B build-kfd-native -DCMAKE_BUILD_TYPE=Release
  cmake --build build-kfd-native --target bench_host_pipeline bench_prefix_reuse strata-glimmer-kfd -j4
  ./build-kfd-native/bench_host_pipeline
  ./build-kfd-native/bench_prefix_reuse
  # Run on both revisions after rebuilding the KFD binary. The host benchmarks above are new.
  python3 tools/kfd_unified_bench.py --model "$MODEL" --draft-model "$DRAFT" --gpu2 off \
    --dflash2 tree --serve-bench --output "/tmp/host-reuse-$(git rev-parse --short HEAD).json"
  ```

## 2026-12-26 (Late) — Hardware-Free 4-Track Optimization Batch (Real-HW A/B Pending)

[Lean 4 Proofs](../proofs/lean/StrataHetero2GpuProofs.lean) (`44/44` theorems, `0 sorry/admit/axiom`) · [KFD C++23 Tests](../engine/src/kfd_native/tests/test_kfd_wave_abcd_ports.cpp) (`29/29` PASS) · [Desktop Launcher Tests](../app/host/tests/glimmer-launcher-rx7800xt.test.mjs) (`10/10` PASS) · [28 GB Packer Tests](../tools/test_universal_rx7800xt_packer.py) (`19/19` PASS)

- **Landed & hardware-free verified (0 fabricated HW numbers — rebuild HSACOs + CUDA `sm_86` + KFD binary on Ubuntu real HW before benchmarking):**
  1. **`Q4_K_M` 2-GPU Verify16 / Prefill Optimization:** Quant-aware `HeteroSplitPlan::compute` (`k=21/20` speed target + `192 MiB` safety margin → auto-selects `k=22` for 4K `Q4_K_M`, `k=43..44` for 256K FP16 KV), `gfx1101` `gemm_wmma_qk_fused_gu_silu_pf128_kernel<GateQ5, UpQ5, 256>` (`16,384 B` LDS, saves `110.5 MiB`/layer HBM traffic at M=512), and RTX 3060 `sm_86` direct FP16 `ffn_down` epilogue (`-52` launches/Verify16, `-416` launches/PF512) + generalized `ffn_gu_silu_mma_q45k_xor_kernel<GateQ5, UpQ5, MT>` covering all 4 Q4_K/Q5_K pairs.
  2. **`DFlash-2 Q8_0` (`2.76 GiB`) + Adaptive Tree × Suffix Synergy:** Added `repack_q8_0_tile16_soa_kernel` (`4,352 B`, `0 B` extra VRAM) + 4 Q8_0 Tile-16-SOA M<=16 WMMA draft kernels in `glimmer_dflash2_gfx1101.hip`, transparent Q8_0/Q4_K dispatch in `kfd_df2_speculative.hpp`, dynamic `df2_path` file-size VRAM budgeting in `strata_glimmer_kfd.cpp`, and gentler neural-agreement Bayesian decay (`0.5 * (1 + decay)`) + depth 4/5 sibling expansion in `glimmer_suffix_frontier.hpp` / `glimmer_df2_draft_fused_gfx1101.hpp`.
  3. **`strata-glimmer-kfd --serve` HTTP/1.1 + OpenAI SSE + Multi-Turn Prefix KV Reuse:** Added zero-HIP POSIX `kfd_http_server.hpp` (`/health`, `/v1/status` with AMD + RTX 3060 2-GPU + DFlash-2 + prefix-hit telemetry, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, CORS) wired into `strata_glimmer_kfd.cpp` with `PrefixKvCacheState` strict-append multi-turn reuse (verified via real loopback TCP Test 29).
  4. **Desktop Auto-Priority Quant + 28 GB Large-Model Packer:** `selectPreferredGlimmerModel` in `glimmer-launcher.mjs` & `GlimmerLocalCard.tsx` auto-prioritizes `Q4_K_M` when RTX 3060 2-GPU is active and `IQ3_S` on 1-GPU (or `gpu2=off`) while preserving manual quant & DFlash-2 drafter override selection; `tools/universal_rx7800xt_packer.py --gpu2 rtx3060` + Lean 4 Section 9 prove `Qwen4-35B-A3B` + `11.45 GiB` Q4 PLE 100% RTX 3060 VRAM residency (`0 B` DDR5 PLE / `0 B` swap), `Gemma 4 31B Q4_0`, and `Gemma 4 26B Q8_0`.
  5. **Real-HW Benchmark & CI Acceleration + Safe Repo Cleanup:** Added single-load `--batch-jsonl` / `--batch-out` to `strata-glimmer-kfd` (Test 30/30 PASS) and made single-load + stat-cached SHA-256 the default in `tools/kfd_unified_bench.py` (`--isolated` keeps legacy 14-process mode), added AMD+NV power/`tok/J`, `--serve-bench` (multi-turn SSE TTFT / ITL p50/p95 / Prefix KV Reuse), `--compare-ab` Markdown diff generator, 1-command `tools/RUN-KFD-2GPU-AB-LINUX.sh`, and `tools/ci_hardware_free_all.py --kfd-fast`; safely pruned 19 zero-reference legacy scripts/tests (`s11p15..22` + Windows `.bat`).
- **Real-Hardware 1-Command Rebuild & A/B Reproduction (run in `~/Strata` on Ubuntu 24.04.5 LTS):**
  ```bash
  # One model load per suite. Use --include-wrap to add a 14th prompt.
  bash tools/RUN-KFD-2GPU-AB-LINUX.sh --mode q4km-vs-iq3s   # 2-GPU Q4_K_M vs 1-GPU IQ3_S
  bash tools/RUN-KFD-2GPU-AB-LINUX.sh --mode df2-q8-vs-q4   # DFlash-2 Q8_0 vs INT4-Q4_K
  bash tools/RUN-KFD-2GPU-AB-LINUX.sh --mode serve-bench    # --serve Multi-Turn Prefix KV Reuse + SSE TTFT/ITL
  bash tools/RUN-KFD-2GPU-AB-LINUX.sh --mode full           # Run all 3 suites + Markdown diff tables

  # Fast hardware-free inner-loop CI (KFD / 2-GPU / Glimmer / Desktop / Lean):
  python3 tools/ci_hardware_free_all.py --kfd-fast
  ```

## 2026-12-26 — Heterogeneous 28 GB 2-GPU (`RX 7800 XT` KFD + `RTX 3060` CUDA) & `Q4_K_M` (`15.77 GiB`) Status

[Measured ledger](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261226) · [Rejected SSOT](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md) · [Lean 4 Proofs](../proofs/lean/StrataHetero2GpuProofs.lean) (44/44 theorems, `0 sorry / 0 warnings`)

- **Landed & verified on headless RX 7800 XT (`15,872 MiB`) + RTX 3060 (`12,157 MiB`, PCIe Gen3 x4, `+0` replays, `SWAP=(0,0)`):**
  - **3-Stream Double-Buffered `I8RM_F16` + `MT=4` Prefill:** 2K `779.6 → 926.1 tok/s` (`+18.8%`, `k=26`), fresh 8K `795.9 → 952.2 tok/s` (`+19.6%`, `k=26`), `hetero_wait_nv = 0.074 ms`.
  - **Zero-Extra-LDS (`32,768 B` strict) Coalesced 128B `mirror_q8` + Row-Major `mirror_scale` Verify16:** `post_attn_norm` `-50.4% to -52.0%`; `IQ3_S (k=17)` Verify16 **`36.68 → 35.69 ms/r` (`min = 34.00 ms/r`)**; `Q4_K_M (k=26)` Verify16 **`39.20 → 37.90 ms/r` (`min = 37.20 ms/r`)** — both `Argmax 16/16` exact & SILVER KLD (`max <= 0.00282`).
  - **`Q4_K_M` (`15.77 GiB`) + DFlash-2 + 256K Uncompressed FP16 Global KV:** Q6_K Tile-8-SOA + Fused Q4_K GU+SiLU MMA (`cos >= 0.99999985`, `238–270 GB/s`), fits 100% in 28 GB VRAM (`15,376 + 6,663 MiB`), `15/15` Needle PASS (`IQ3_S` 4K/32K/256K 9/9 + `Q4_K_M` 4K/256K 6/6), coding up to **`212.51 tok/s` (`acc=10.00`)**.
  - **Unified Bench & Desktop UI:** `--gpu2` / `--ffn-split-nv` in `tools/kfd_unified_bench.py`; `IQ3_S`/`Q4_K_M` quant dropdown + RTX 3060 2-GPU selector in `GlimmerLocalCard.tsx` / `glimmer-launcher.mjs` (`typecheck + build + 10/10 tests` PASS).
- **Next (priority order on resume):**
  1. **Run Real-HW A/B Verification of the 2026-12-26 Late Batch above:** Measure `Q4_K_M` `k=22` Verify16 + PF128 fused GU prefill, `DFlash-2 Q8_0` vs `INT4-Q4_K`, `strata-glimmer-kfd --serve` multi-turn prefix reuse + Desktop 1-click launch, and log results to `RX7800XT_MEASURED_LEDGER.md`.
  2. **Evaluate `Qwen4-35B-A3B` + Resident Q4 PLE (`11.45 GiB`) on 28 GB 2-GPU:** Prototype RTX 3060 VRAM PLE lookup path validated by `tools/universal_rx7800xt_packer.py --gpu2 rtx3060` + Lean 4 Section 9.
  3. **Keep Hardware & Safety Invariants:** Never re-enable Gen4 on `PCIEX16_2`; never use `cudaHostRegister(..., Mapped)` zero-copy GPU writes on RTX 3060; keep `STRATA_DRIVE_TEMP` unset, `SWAP=(0,0)`, `0 B` scratch, and `ΔKLD <= 0.006`.

## 2026-12-25 — Spend the remaining tree16 nodes on useful alternatives

[History, sliced draft head and attention results](bench-results/kfd-history-vocabulary-20261225/README.md) · [Upstream survey](research/RX7800XT_KFD_UPSTREAM_PORTS_2026_12_25.md)

1. Check KFD startup before timing. One embedding upload failed with a gfxhub fault on the earlier build. [Lifecycle tests](bench-results/kfd-history-vocabulary-20261225/lifecycle.md) isolated an unrelated event teardown error. If the upload failure returns, capture allocation, SDMA fence status and the kernel log before retrying.
2. Profile useful tokens per verification pass on the current tree16 path. Across six new chats the round count fell from 61 to 46. Scheduling still took 15 rounds. Trace top alternatives and accepted depth without extra GPU synchronization. On held-out traces compare the current policy with a fixed 15-node budget using observed survival by depth. Preserve the strong main path and spend spare nodes on high-probability siblings. Use the traces to decide whether to implement this on device. Avoid prompt-specific decisions.
3. Compare against the current build with matched models, fresh Japanese, code, reasoning, edits and quotes. Collect answer checks separately from token parity. Keep the original `d354bb1b4` KL check (≤ 0.006), root-only tree16 control, short Needle 3/3, 15,872 MiB and zero spill. Report the separate `72cd6bfdf` comparison. Investigate its long-quote divergence before claiming equivalence across revisions.

## 2026-12-25 — Packed affine and GPU history (follow-up above)

[Measurements and replay](bench-results/kfd-affine-history-20261225/README.md). Protect strong neural paths on ambiguous matches. Recheck edits and short Japanese quotes together before changing the skip threshold. Repeat timings and add multi-round KL. Rebuild both runner and HSACOs.

## 2026-12-25 — Track 1 PF128 + Track 2A BF16 Split-K=4 + `kusuriya-labs/shelf` RDNA3 Ports (`RotG4:k5v4`, Adaptive Tree w256, 3-bit `head_screen`)

[Measured ledger](RX7800XT_MEASURED_LEDGER.md#shelf-rdna3-ports-20261225) · [Rejected SSOT](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md) · [**Detailed Next-Gen Spec (Tracks #1–#10, Adversarially Reviewed)**](research/RX7800XT_NEXT_GEN_DETAILED_DESIGN_2026_12_25.md).

- **Landed & verified on headless RX 7800 XT (`15,872 MiB`, `gfx1036` iGPU, `0-HIP / 0-ROCr`, `0 B` scratch, `SWAP=(0,0)`, Lean 4 Theorems 54–61 `LEAN4_PASS`, `test_kfd_wave_abcd_ports` 19/19, `test_kfd_native_cxx23` PASS):**
  - **Prefill (`+8.38%` 8K):** `Q4_K`/`Q5_K` PF128 + all-52-layer fused 128-row IQ3 Gate+Up+SiLU + exact packed FP16 `IQ3_S` dequant + 1-pass register-cached `post_norm` (`709.63 → 769.13 tok/s` 8K, `812.6 → 901.25 tok/s` PF512).
  - **Draft (`-6.4%`):** BF16 Split-K=4 (`conv_proj_bf16 0.848 → 0.502 ms/r`) + `df2_adaptive_tree16_w256_kernel` (`+13.6%` on prose `51.90 → 58.94 tok/s`, bit-identical output, `sel_walk 249 → 174 µs/r`).
  - **Verify16 LM-Head (`-26.4%`, `-0.601 ms/r`):** 2-stage 3-bit signed `head_screen` (`501.15 MiB` VRAM-budget gated, `5.31 ms` startup build, full-rate 5-op SWAR decoder + per-128-K INT32 accumulation + 16-CU Wave32 LDS `pick_rows` + exact Q6_K refine) cut `lm_head_q6k+red` `2.281 → 1.680 ms/r` and Verify16 `41.89 → 41.02 ms/r` (`min=40.62`, `Argmax 16/16` exact).
  - **256K `RotG4:k5v4` Global KV:** `replay.py --force-cold` PASS (**18.7× / 43.3× KL reduction**: `0.0315 → 0.001684` at 1 eviction, `0.1670 → 0.003855` at 2 evictions `<= 0.006`), `1,058.43 MiB` slab at 256K, fits alongside `head_screen` (`501.15 MiB`) inside `15,872 MiB` with `SWAP=(0,0)`.
  - **Unified (`kfd_unified_bench.py --variant prefill64 --include-wrap`):** Fixed `120.924 → 124.998 tok/s` (`+3.37%`), Chat `88.705 → 91.321 tok/s` (`+2.95%`), `14/14` exact hashes (`KL=0`), `needle_ok=true`, `vram_ok=true`, `swap_ok=true`.
- **Next (priority order toward theoretical-limit spec):**
  1. **Verify16 IQ3/Q4K/Q5K HBM+VALU Breakthrough (`41.02 → < 35 ms/r`):** `ffn_gu` (18.7 ms) + `ffn_down` (10.1 ms) + `qkv` (4.9 ms) + `o_proj` (2.8 ms) account for `89%` of Verify16. Do NOT retry unguarded Per-64 (`max_kl = 0.0161`) or `acc_kb` (`+0.42 ms`). Explore outlier-channel-split `Q8_K`/`v_mad_i32_i24` (preserving `KL <= 0.006`), `o_proj_q4k`/`ffn_down_q4k/q5k` INT8 WMMA or faster dequant (`5.05 ms` combined), and fused `M_TILES=2` for `tree32` (single HBM weight read for 32 rows).
  2. **Online Suffix N-gram + Adaptive Tree Synergy:** Graft `HybridDraftArbitrator` / online suffix automaton matches directly into unused branches of `df2_adaptive_tree16_w256_kernel` so code/editing/structured prompts combine neural tree branches with zero-cost history copy in the same 16-node verify pass.
  3. **256K End-to-End Needle 3/3 + Long-Context Prefill (`769 → 1,500+ tok/s`):** Run full 96K/192K/256K Needle 3/3 on `RotG4:k5v4` and profile PF512 attention + IQ3_S/XXS dequant with `--profile-pf` to push fresh 8K prefill well beyond `769 tok/s`.
  4. **Coequal Practical Quality Track:** Run fresh reasoning/coding/Japanese/long-context benchmarks and evaluate target LoRA / precision recovery on `KLDQ-v4` without regressing throughput.

## 2026-12-24 — Four-wave Split-K and wide FFN prefill

[Measured ledger](RX7800XT_MEASURED_LEDGER.md#split-ffn) · [A/B, forced logits and replay](bench-results/kfd-split-attention-20261224/README.md). Supersedes the ordered-attention decision below. Rebuild both strata-glimmer-kfd and glimmer_hsaco_offline. The new runner resolves separate one-wave and four-wave kernels. Short prompts retain one wave. 512+ prompt tokens select four waves, with an ordered fallback for live prefixes shorter than 512. Auto prefill uses wide Gate and Up projections at 256/512 rows. No new user flags.

- **Next** — Prioritize FFN weight reuse. At 512 rows, Gate+Up and Down accounted for about 75% of sampled ticks before this prefill change. Re-profile after the change. Try 128-row mixed Gate+Up fusion with a single activation read, preserving the wide weight tile. Check LDS, private scratch, actual weight traffic and whole-request time. Avoid the rejected 64-row fusion on large tiles.
- Extend quality testing to fresh numerical reasoning and edits, new sequence lengths and multi-round teacher forcing. The answer 175 instead of 178 and the STONE-4057 truncation predate this change. Track task success separately from logit fidelity. Eight-wave attention failed KL even with matching answers. The owner's approximate 0.003 tolerance does not lift the 0.006 hard cap.
- Check sustained context growth past 512 for initially short requests before introducing another IB. Short fixed and chat controls were 0.8–0.9% lower in one pair. Retain the corrected ordered reference and both PF64 and automatic-width comparisons. The forced-accuracy probe does not validate compressed KV.

## 2026-12-24 — Ordered K/V prefetch for tree16 and Draft

[Measurements](RX7800XT_MEASURED_LEDGER.md#ordered-kv) · [commands and experimental Split-K patch](bench-results/kfd-ordered-attention-20261224/README.md). Rebuild glimmer_hsaco_offline. The 8-key ordered path replaces the previous attention loop. No new runtime flags.

- **Next** — Prefill now dominates short-answer wall time. Profile PF64 weight reads, dequantization and W12 attention over 2K–8K. Try physical K/V reuse across adjacent queries with identical reductions. Compare total time as well as committed decode. At 4483 tokens the final lookup takes 9.88 s prefill vs 0.165 s decode.
- Keep four-wave Split-K separate. Peak forced KL 0.003741 exceeds the 0.001 research goal and fails exact replay. Investigate ordered score production with a serial consumer, keeping the current output packing and matching the actual next-token distribution. The K/V prefetch result does not resolve compressed attention drift or the STONE-4057 miss below.
- Reuse the recorded Japanese and Python tasks as checks, then add unseen edits and retrieval positions. Run the corrected schema 2 benchmark with the same prompt width and shortlist. The original M32 bug invalidates comparisons to older grids.

## 2026-12-24 — KFD global KV budget and 32-row projection repair

[Measured results](RX7800XT_MEASURED_LEDGER.md#kfd-budget) · [reproduction](bench-results/kfd-kv-budget-20261224/README.md). Supersedes the fixed 1M allocation item below. Rebuild the host and HSACOs together. Regenerate unified benchmark baselines with schema 2.

- 256K capacity with tree16 fits on headless gfx1101. The single-shot runner keeps requests fitting the KV budget in FP16. Full-length 256K, long retrieval quality and sustained speed remain unverified.
- **Next** — separate numerical drift in the compressed attention kernel from the actual quantization loss. Match tree output packing, Q lane order and softmax arithmetic before testing protected channels. Compare zero, one, two and many evictions on natural continuations and exact transcription. Early eviction failed the quality gate. Preserve the exact path.
- Profile the roughly 109 ms verification and 13 ms draft rounds near 2K. Investigate shared K/V reads across tree queries and split-K prefix attention. Recheck Japanese repetition on raw r0 and task success in chat. Compare changes against the corrected Q6_K grid. Never count the change in output length or acceptance from fixing missing rows as a throughput win.

### Wave 2 Hardware A/B Execution Matrix (`rx7800xt-opt`, Cumulative v2)

| Track | Flag / Mode | Hardware A/B Target | Quality / Memory Gate |
|---|---|---|---|
| **Wave B Top-2 Shortlist** | `--dflash2 tree --df2-shortlist 49152` | Eliminate 3.75 MiB `d_logits` round-trip (`3,840 B` shortlist) | Bit-exact argmax parity vs full logits, `0 B` scratch |
| **Wave C 32-Node Tree** | `--dflash2 tree` (`GttTreeControl32`) | Raise `avg_accept` beyond 16-node ceiling on code/reasoning | `KL = 0.0` vs linear chain (`--dflash2 tree-chain`) |
| **PF64 Batched Prefill** | `--prefill32` / `--prefill64` | Cut non-GEMV dispatches `64x` (`9,984 → 156` across 52L) | `KL = 0.0` vs `--prefill1`, `2 MiB` StaticIB cap |
| **Shared-Row Attention** | `glimmer_attention_gfx1101.hsaco` | Multi-row `K/V` reuse across SWA wrap (`2047/2048/2049`) | `27,904 B <= 32 KiB` LDS, `16.25 MiB` scratch |
| **Wave D 1M 2-bit KV** | `--kv-2bit --ctx 1048576` | Fit 13L 1M context in `1,895.04 MiB` slab (`15,837 MiB` total) | `SWAP=(0,0)`, `<= 15,872 MiB` headless VRAM cap |
| **SDMA v6 Double-Buffer** | Default weight upload (`kfd_sdma_pipeline.hpp`) | Overlap host-to-GTT copy with SDMA v6 `COPY_LINEAR` | `32 MiB` staging ring cap, monotonic `sdma_seq` |


## 2026-12-24 (Late) — IQ3 ISA Bottleneck Audit, `--dflash2 tree32` M=32 Fix, & <=256K Focus

- **Landed & verified on headless RX 7800 XT (`15872 MiB`, iGPU `gfx1036`, `SWAP=(0,0)`, `0 B` scratch, `0-HIP / 0-ROCr`, Lean 4 Theorems 51–53 PASS):**
  - **`iq3s_swar_neg4_fast` + `qh4` in `glimmer_wmma_iq3s_i8_fused_gu_silu_kernel`:** Forced full-rate `v_lshlrev_b32 + v_sub_nc_u32` (eliminating 32× quarter-rate 4-cycle `v_mul_lo_u32`) and pre-shifted `qh4` (`ffn_gu_iq3s_iq3s`: `6.91 → 6.71 ms`, `-0.20 ms`, `16/16` bit-exact parity, `ΔKLD = 0`).
  - **Fixed `--dflash2 tree32` timeout:** Added `blockIdx.y` (`m_base = blockIdx.y * 16`, `m_rem = min(16, M - m_base)`) to all 6 M=16 verify/LM-head kernels + `verify_gy = (verify_m + 15) / 16` + `verify_m` tap-packing in `strata_glimmer_kfd.cpp`. `--dflash2 tree32` now completes cleanly (`branch hits=27`, `hybrid_copy_wins=24`), while M=16 `--dflash2 tree` holds **`41.87 ms/r` (`16/16` exact, `105.95 tok/s` on C++23 radix sort)**.
- **Measured Dead-Ends / Hardware Boundaries (DO NOT REPEAT):**
  - **Direct L0V `Xq`/`Xs` (removing `s_X`/`s_dx` LDS on `iq3s_i8_kernel`):** Regressed `ffn_down_iq3s` `5.74 → 7.28 ms` (`+1.54 ms`) due to L0V/`vmcnt` contention with HBM weight loads.
  - **1 KiB `iq3xxs_grid[256]` + SWAR sign-negate on `IQ3_XXS` M=16:** Regressed `41.82 → 43.99 ms/r` (`+2.17 ms`) — proved IQ3 M=16 is **VALU-dequantization bound**, not LDS-bound.
  - **`Q8_K` shared activation scales across 256 or 128 elements (`v_mad_i32_i24`):** Slashed verify to **`38.22–39.69 ms/r` (`-3.60 ms/r`)**, confirming VALU `v_cvt/v_mul/v_fma` is the core bottleneck, **but** Muse-Glimmer-1.5-30B's RMSNorm outlier channels caused precision collapse (`Argmax 4/16` at 256, `7/16` at 128). Per-32 scales must be preserved unless outlier channels are split/protected.
  - **2-wave/WG (`64t, 512 WGs`) on `ffn_gu`:** Regressed `41.82 → 44.01 ms/r` (halved `s_X`/`s_grid` reuse).
  - **Existing FP16 WMMA `gemm_wmma_iq3xxs_pair_kernel` (62 VGPR) on `qkv_xxs_pair`:** `+1.55–3.00 ms` slower than INT8 WMMA.
  - **`tree32` via `gy=2`:** Re-reads weights >64 MiB MALL (`verify=76.50 ms/r` vs `42.41 ms/r`); needs `M_TILES=2` (single HBM weight read for 32 rows) to beat `tree16`.
- **Next (Context target <= 256K; 1M deferred per owner):**
  1. **256K + DFlash-2 VRAM fit (`15,872 MiB`):** Size `--kv-2bit` slab dynamically to `--ctx` (`262144` → ~300 MiB instead of fixed 1M `1,895 MiB` slab) so `--kv-2bit --ctx 262144 --dflash2 tree` fits inside `15,872 MiB` with `SWAP=(0,0)`.
  2. **Break `41.87 ms/r` Verify (`ΔKLD <= 0.001`):** Investigate **Outlier-Protected `Q8_K` (or Per-64 `2×32`)** with `v_mad_i32_i24`, or fused `M_TILES=2` for `tree32` (`~44 ms/r` verify × higher `avg_accept`).
  3. **DFlash-2 Draft (`5.50 ms/r` → `< 4.2 ms/r`):** Profile `ib_draft16` per-stage with `emit_gpu_timestamp` and optimize the 5-layer Q4_K/BF16 kernels (`shortlist 16K/32K/65K` all measured `5.50 ms/r`, confirming the 5 layers dominate over LM-Head).
  4. **Muse-Glimmer-1.5-30B Derivatives:** Surveyed `KLDQ-v4-MCKP-Q3_K_M` (12.74 GiB), `ISTA-DASLab/GSQ-RCO-GGUF` (IQ3_S 12.52 GiB), `Kujirachan/CHiPS-Abliterated-GGUF`, and `OpenUncensored` — ready for A/B quality evaluation if requested.

## 2026-12-24 — Row-parallel KFD prefill is the default

- [Measurements](RX7800XT_MEASURED_LEDGER.md#kfd-row) · [reproduction](bench-results/kfd-row-prefill-20261224/README.md) · [RDNA3 and CUDA port decisions](research/RX7800XT_RDNA3_PORTS_2026_12_24.md). Rebuild the KFD executable and HSACOs together. Use `--prefill1` for the scalar reference. The older `--prefill16` is still an explicit, rejected WMMA experiment.
- **Retain** — Packed IQ3 projections reuse one weight tile across eight prompt rows and preserve scalar accumulation order. 37.53 → 148.76 tok/s fixed prefill. KL 0 on 102 forced rows. This resolves the prior default-path choice. It does not repair the original WMMA arithmetic.
- **Next** — Separate long-context task quality from execution drift. Investigate the 2132-token passphrase miss shared by both implementations. Measure attention and draft time across wrap, including 2047/2048/2049 and multiple cycles. Test shared K/V tiles and absolute-key partitions against the scalar oracle before widening batches.
- Profile verified work per committed token. Use the port notes for the hybrid history/draft experiment. Reopen single-wave Q4_K only for Q4_K-heavy loads. Keep the unused-output CUDA trial out of the default.

## 2026-12-24 — KFD prompt execution and practical quality

- [Measurements](RX7800XT_MEASURED_LEDGER.md#kfd-prompt) · [Reproduction](bench-results/kfd-depth-20261224/README.md). Supersedes the next-step line in the A/C entry.
- Keep the default nonterminal KV-only cut. Use `--chat` for single-turn direct answers. Keep raw fixed-token runs for speed. The primary-depth reservation was removed after 190 → 190 verification rounds.
- **Next** — Isolate M=16 drift with the saved forced rows, comparing the first prediction separately from cached-prefix effects. Check K/V split-K, GEMV versus WMMA accumulation and attention quantization against M=1 layer by layer. `--prefill16` is experimental, peak KL 0.069357. Recheck long-context SWA wrap, stability and spill before any promotion or widening to PF64.
- Revisit branching using the actual first missed successor and measure missed opportunities before changing the node budget again. Keep comparisons against other GPUs conditional on identical model, prompts, token budgets and quality gates.

## 2026-12-24 — Wave A replay fix and Wave C tree integration

- [Measured ledger](RX7800XT_MEASURED_LEDGER.md#kfd-ac) · [inputs, timings and replay evidence](bench-results/kfd-wave-ac-20261224/results.json). This entry supersedes the unmeasured Wave A/C projections below.
- **A** — Keep the signed LDS grid and single buffer. The 1 KiB and ping-pong trials lost time or spilled. Reuse separate gate/up scratch for M=1 fused INT8 outputs to eliminate inter-CTA input corruption. Run `--bench-verify16` to check repeated BOS residuals and repeated verification.
- **C** — `--dflash2 tree-chain` checks linear masks on the tree path. `--dflash2 tree` branches with a fixed 16-node budget. `--dflash2 on` remains linear. Rebuild both KFD and HSACO after this ABI change. Keep the same FP16 accumulation order for even and odd rows when evaluating tree placement.
- **Measured** — Ordered linear → tree 60.81 → 67.03 tok/s on four inputs and 96.69 → 98.28 on three fresh inputs. KL 0 across 448 rows between ordered modes. Pre-order comparison WARN_PASS. Transcription repetition and edit scope remain unresolved.
- **Next** — Repeat interleaved trials on new inputs, profile the WMMA cost and test branching based on observed acceptance. Check raw completion versus chat formatting and stop handling before scoring practical quality. Exercise SWA wrap and full-context quality separately. Wave B follows the tree validation. Wave D prefill was inspected only.

## 2026-12-24 — 0-HIP / 0-ROCr KFD Native DFlash-2 Speculative Decode Beats HIP + Wave A–D Deep Design

- **Landed & verified on headless RX 7800 XT (`15872 MiB`, iGPU `gfx1036` display, `SWAP=(0,0)`, `0-scratch`, `LEAN4_PASS`, commits `bcb4deb` / `84339da`):**
  - Pure C++23 `/dev/kfd` + PM4 + SDMA v6 runner (`strata-glimmer-kfd`, `ldd`: 0 `libamdhip64`, 0 `libhsa-runtime64`) with **Split KFD Cache Policy** (VRAM=NONCOHERENT 64 MiB MALL + GTT=COHERENT), **RDNA3 cross-SE `ACQ_GCR_GL1_INV`**, **2nd ACE async compute queue (`ctx=0.00 ms` overlap)**, **K+V Split-K 1-wave**, **FR-Spec 65K Draft shortlist (0 B extra VRAM)**, and **N-gram HistoryCopy**.
  - **Measured:**
    - M=1 AR Decode: **`35.11 tok/s`** (`28.48 ms/tok`) vs HIP `33.46 tok/s` (**+4.9%**, 24/24 bit-exact).
    - DFlash-2 Speculative Decode (64 tok, full 202K): **`57.32 tok/s`** (`52.34 ms/r`, `draft=7.28`, `verify=45.06`, `ctx=0.00`) vs HIP `57.22 tok/s` (`52.43 ms/r`, 24/24 bit-exact).
    - FR-Spec 65K Draft Shortlist + K+V Split-K: **`49.93 ms/r`** (`draft=5.77 ms`, `verify=44.17 ms`, 0 `avg_accept` drop).
    - C++23 Code (128 tok): **`53.67 tok/s`** (`+16.8%`); Code Refactor (128 tok + HistoryCopy): **`77.77 tok/s`** (`avg_accept=4.10`, `draft=4.52 ms`).
  - **Rejected (measured & rolled back):** `GRID_LDS=false` (`verify 49.6 → 262.9 ms/r`) and `#pragma unroll 2` on `iq3*_i8` (`verify 44.17 → 51.30 ms/r`, destroyed `ib32` memory ILP).
- **Next (complete hardware-grounded blueprint saved in [RX7800XT_KFD_NATIVE_VERIFY25_DRAFT3_TREE_DESIGN_2026_12_24.md](research/RX7800XT_KFD_NATIVE_VERIFY25_DRAFT3_TREE_DESIGN_2026_12_24.md)):**
  1. **Wave A (Verify `44.17 → 31–34 ms/r`):** SWAR-on-1KiB-LDS (`16 KiB → 1 KiB` grid, 2→6 CTAs/CU) + `s_X[2][16][256]` double-buffering (halves `__syncthreads()`, preserves 8× `ib32` ILP) + Lean 4 equivalence proof.
  2. **Wave C (KFD Native `DDTree + TDVB` 16-Node Tree Speculation, `avg_accept 3.0 → 5.0+`):** Wire already-compiled 0-scratch `qknorm_rope_tree` / `gqa_attn_tree_gated` / `tree_kv_compact_accepted` + 2-stage ACE overlap → target **`130–185+ tok/s`**.
  3. **Wave B (Draft `5.77 → 3.0–3.5 ms/r`):** Fused Q6_K Top-2 Shortlist LM-Head (32K fixed + 16K dynamic ATEM/JP/prompt) + Draft `Q4_K` INT8 WMMA.
  4. **Wave D (1M 0-SSD & Coequal Practical Quality):** KFD Native PF64 Prefill + 2-bit OSKAR/KIVI Global KV (`1,048,576` tokens in `15,857 MiB <= 15,872 MiB` VRAM, 0-SSD) + GPU LoRA / Thinking Budget / 0-copy grammar.

## 2026-12-23 — W20 Dedicated M=1 Tile16 GEMV (`+42.2%` AR) + 10-Flag Default-ON Promotion

- **Landed & verified ([ledger](RX7800XT_MEASURED_LEDGER.md)):**
  - Dedicated `M=1` Tile16 GEMV (`STRATA_GLIMMER_M1_TILE16_GEMV=1` default ON): `rdna3_sudot4_ss` for `IQ3_S` / `IQ3_XXS` / Fused `Gate+Up+SiLU` + `rdna3_fdot2_u32` for `Q4_K` / `Q5_K` + `forward_batched(M=1)` HIP Graph (`verify_graph_exec_m1_`).
  - Promoted 10 validated opt-in flags (`IQ3_I8_WMMA`, `MIXED_IQ3_GU`, `DF2_ATTN_SPLITK`, `SWA_WMMA_PREFILL`, `GLOBAL_Q8_WMMA`, `PREFILL_BN128`, `XXS_XOR`, `XXS_GU_XOR`, `Q4K_XOR`, `IQ3S_PF128`) to **default ON** (`0` env vars required).
- **Measured (Zero Env Vars Default, Display `15360 MiB`, `SWAP = (0, 0)`, `Max Scratch_Size = 0 B`):**
  - Non-speculative AR Decode: **`23.62 → 33.58 tok/s`** (`42.34 → 29.78 ms/tok`, **`+42.2%`**, `EXACT OUTPUT MATCH`, GPU kernel time `28.24 ms/tok` = 78.3% HBM peak).
  - Speculative Decode (`dot_product`): **`120.01 tok/s`** (`verify = 45.35 ms/r`), Fresh 4K Prefill: **`703.19 tok/s`**.
  - 8K Needle **3/3 PASS (`exact_task=True, mean_kld=0.0, max_kld=0.0`)**, Lean 4 PASS (244 theorems, 0 sorry), dedup 0 violations, CI 12/12, `glimmer_test_suite` 130/130, `--self-test` 20/20.
- **Next:**
  1. Execute [W18 speculative verification design](research/RX7800XT_W18_SPECULATIVE_VERIFICATION_DESIGN_2026_12_23.md) (candidate-source selection A & adaptive verify width 8/16 B) to cut target evaluations per committed token across editing, coding, Japanese, and low-copy prompts.
  2. Qualify 32K / 256K Needle 3/3 + KLD under the new default-ON stack and explore `PF128` (128-row) weight-reusing `IQ3_S` `half2` vector dequant or double-buffered `s_X` prefill (do not retry `i8` prefill or `PF64` fused GU).
  3. Investigate DFlash-2 `Q6_K` `lm_head` fused top-16 / selector optimization (`2.21 ms/r` draft tail) and headless `15872 MiB` profile.

## 2026-12-23 — W19 Verify (M=16) HBM bandwidth & model-agnostic optimizations

- **Landed & verified ([ledger](RX7800XT_MEASURED_LEDGER.md)):** Generic 3×3 templated 1-wave KV-Pair Split-K=4 (`Q4_K`/`Q5_K`/`Q6_K`, `5.86 → ~1.55 ms/r`, 0 B extra VRAM), model-agnostic `need_f32_norm` skip (`~104 MB/r` saved), `IQ3_S` 2-inst SWAR magic-multiply + `<false>` GU `__launch_bounds__(128, 3)`, `Q4_K` `M<=16` XOR swizzle, `Q6_K` `uint4` bit-extract **0 B scratch** fix (all dispatches `Max Scratch_Size = 0 B`), and SSOT bank-free XOR `s_X[16][256]` across all 5 `IQ3_S`/`IQ3_XXS` `i8` kernels.
- **Measured (`KLDQ-v4`, Display `15360 MiB`, `SWAP = (0, 0)`):** `verify 51.24 → 45.78 ms/r` (`-5.46 ms/r`, `-10.7%`), short-ctx Decode `67.40 → 74.39 tok/s` (`+10.4%`, `bat_and_ball` `192.23 tok/s`), 24/24 exact IDs, 8K Needle **3/3 PASS (`max_kld = 0.0`)**, Lean 4 PASS, dedup 0 violations, CI 12/12, `glimmer_test_suite` 130/130, `--self-test` 20/20.
- **Next:**
  1. Execute [W18 speculative verification design](research/RX7800XT_W18_SPECULATIVE_VERIFICATION_DESIGN_2026_12_23.md) (candidate-source selection A & verify-width 8/16 selection B) to cut target evaluations per committed token.
  2. Implement dedicated `M=1` Tile16 GEMV (W16 follow-up) to close the non-speculative AR decode gap (`20.37 → 40+ tok/s`).
  3. Profile & structurally optimize `IQ3_S PF128` (36.6% of 8K prefill) and `IQ3_S`/`IQ3_XXS` `i8` verify (`32 ms/r` remaining) with `rocprofv3` PMC cache/stall counters.

## 2026-12-23 — W17 reusable prompt history

- [Results and replay](RX7800XT_MEASURED_LEDGER.md). `STRATA_SPEC_COMPACT_PROMPT=1` changes the shared dual-order lookup when active. Glimmer also requires `STRATA_GLIMMER_HISTORY=1`. Keep opt-in. Qwen4 token traces validate host resource savings only. Verify a second active inference path before broad adoption.
- Separate resource improvements from task quality. Use `--axis compact --files PROMPT EXPECTED --kld` for new held-out examples, with stdin-independent answer files kept out of both runner commands. Keep splits frozen before tuning. Both arms failed the weekday question. Avoid tuning an answer or route to the fixture.
- Index construction saves less than a millisecond in the current Glimmer history window. Move to eliminating unnecessary target passes on low-copy inputs. Measure verify time and committed tokens per pass, with fallback on regressions.

## 2026-12-23 — Glimmer W16 target-only decode

- [W16 measurements and replay](RX7800XT_MEASURED_LEDGER.md). Use `tools/glimmer_history_ab.py --axis ar --kld-only` with a frozen DFlash reference. Reject pre-W16 unconfigured target-only speed for this mixed target. Raw projections were skipped. Keep `STRATA_GLIMMER_REPACK16` and `STRATA_GLIMMER_GSQ_RCO_MIXED` unset in the new default AR check.
- Compare an M=1 Tile16 GEMV against the width-one batched path using identical weight layout. Prioritize shared packed loads, fewer activations and fewer dispatches. Measure real GDDR reads before attributing the gap to bandwidth. Keep verify and prefill independent. Extend coverage to live streaming, cache reuse, draft offload, LoRA and realistic varied inputs before broader claims. Track exact tasks and KL independently.
- For speculative decode, measure verify cost per committed token under low acceptance. The repeated sentence is a high-acceptance probe only. The numerical Qwen4 targets remain stretch comparisons here.

## 2026-12-23 — Glimmer shared prefill W15

- See the [W15 ledger](RX7800XT_MEASURED_LEDGER.md) for fixed controls, model hashes and ABBA. New opt-ins `STRATA_GLIMMER_PREFILL_BN128=1 STRATA_GLIMMER_Q4K_XOR=1` on top of W14. Keep reference paths. Use `--axis prefill --kld-only` with the frozen W14 binary. The 8K parity check does not qualify 32K, 256K or 1M.
- Profile real application traffic before further tile changes. On the 8K trace IQ3_S occupies 36.57% of summed dispatch time after halving logical X staging. Check cache and memory counters, then compare reusing packed weights across consecutive M tiles against pre-decoding scales. Validate independent warm and fresh prompts, VGPR, LDS and scratch with `tools/rocm_timeline_summary.py --resources`. Avoid eight-wave fused XXS gate/up with this layout.
- For decode, capture a separate sustained trace and count actual target evaluations per committed token for editing, transcription and low-repetition prompts. Preserve ID, KL and exact task scoring. Short synthetic decode remains inconclusive.
- Keep short answers and calculator routing experimental. Raw reasoning beat direct on the 12-case suite. Test unseen order, unit conversion, irrelevant numbers, unsupported division and incomplete outputs. Report strict format, numeric result and latency separately. The raw inventory failure remains open.

## 2026-12-23 — Glimmer IQ3_XXS W14

- The owner clarified the original numerical specification was for Qwen4. Keep full targets as stretch comparisons for Glimmer, measure the two models separately and keep quality gates unchanged.
- Use the [W14 ledger](RX7800XT_MEASURED_LEDGER.md) for controls and commands. Both XXS switches remain opt-in on gfx1101. Preserve the fallback for N < 4096, Wave-2, non-repacked, staggered and verify paths. Do not retry padded PF128 unchanged. Use `glimmer_swa_test --xxs-bench` for 20 projection and four fused shapes, then ABBA on the model. Benchmark candidate and frozen reference with identical tokenizer and attention settings.
- `STRATA_GLIMMER_LLAMA4_SPLIT=1` recovered literal numeric strings without output cleanup. Keep off by default until multilingual regression, tool calls, interrupted cache reuse and natural long documents are covered. The historical ring issue remains separate. Use `tools/glimmer_history_ab.py --axis xxs_all --kld-only` for quick paired checks. Use `--kld` for ABBA plus separate dumps. No new 32K/256K or native 1M qualification.

- Final W13 vs W14 both on llama4 boundaries: 578.975 → 624.12 tok/s at fresh 8192. Next prioritize repeated X loads in IQ3_S (37.71% of profiled dispatch time). Try two N groups per staged tile and measure VGPR, LDS, scratch, cache traffic and useful occupancy against the current BM128 BN64 kernel. X tile requests are 9.31× logical packed weight bytes. Do not infer off-chip bandwidth from that ratio. The inventory probe remains wrong (23 vs 39). Keep task scoring separate from kernel parity.

## 2026-12-23 — PF128 on W12 and exact numeric recall

- Experimental `STRATA_GLIMMER_IQ3S_PF128=1` raised fresh 8192 prefill 556.275 → 583.945 tok/s (+4.97%). Keep off by default. [Ledger and commands](RX7800XT_MEASURED_LEDGER.md). Run `glimmer_swa_test` with PF128 on and off. Preserve narrow-grid fallback. Next profile IQ3_XXS weight reuse under W12 + PF128 with CTA and stall counters. Do not extrapolate the IQ3_S threshold to other layouts.
- Long Needle **REJECT** at 8225–8226. Fixed old target and candidate both 2/3, identical IDs. Test constrained six-digit generation against the unchanged raw fixture plus fresh codes with leading zeros, repeated digits and distractors. Preserve exact scoring. No 32K/256K or 1M qualification.
- Calculator-assisted arithmetic reached 5/6 on new tasks, 2/6 by equation RHS alone. Keep this in evaluation. Test expression validity and independent mixed operations before considering integration. Preserve refusals on incomplete expressions and measure total latency under matched budgets.

## 2026-12-23 — W12 WMMA FlashAttention-2 prefill (SWA FP16 + Global Q8)

- **Implemented & validated:** `glimmer_w12_wmma_prefill_gfx1101.hpp` (BM=16 × BN=16, 4 Q-heads sharing KV, `S^T=KQ^T`, `O^T=V^TP^T`, register P-fragment, f32/f16/fused INT8 epilogue, FP16+Q8 KV). Opt-in `STRATA_GLIMMER_SWA_WMMA_PREFILL=1` / `STRATA_GLIMMER_GLOBAL_Q8_WMMA=1`, dispatch M ≥ 32 only (decode M ≤ 16 untouched). **3.78K Prefill: 433 → 574 tok/s (+32.4%)**, token ID 21752 identical; 4.5K Needle 3/3 both arms with identical 24-token IDs; 64-token decode unchanged (107.99 → 107.96 tok/s); logit dump A/B KL ~7.7e-40. LDS 27,904 B, VGPR 248, 0 B scratch/spill; microbench M=32..512 speedup 1.95–5.42×. Details: [report](research/RX7800XT_WMMA_PREFILL_ATTENTION_2026_12_23.md), [ledger](RX7800XT_MEASURED_LEDGER.md).
- **Neutral/reverted:** IQ3_S PF64 FP16 grid LUT (4 KiB LDS) + 4-subblock qs/sg prefetch + half2 db multiply + unroll 1/sched_barrier: 3.78K prefill 6,541/6,562 → 6,515/6,552 ms (+0.3–0.4%, noise), token ID 21752 identical. Reverted; do not repeat unchanged. IQ3_S PF64 remains 36.6% of prefill kernel time and needs a structural fix.
- **Next:** (1) push `STRATA_GLIMMER_SWA_WMMA_PREFILL` / `GLOBAL_Q8_WMMA` through 32K/256K Needle + independent held-out tasks before default promotion; (2) post-WMMA prefill profile dominated by `gemm_wmma_iq3s_tile16_f16_pf64` 36.6% (2.31 s), `gemm_wmma_iq3xxs_pf64` 25.7% (1.62 s), fused GU 14.0% (0.88 s), `gemm_wmma_q4k` 9.3% (0.59 s) — get rocprof PMC/stall breakdown for IQ3_S PF64 before changing it (LUT/prefetch alone was neutral); candidates: larger BM/N tile, X staging reduction, `N`-group scheduling/wave balance; (3) `w12` optional micro-tuning (score accumulator latency, BN=32 swizzled to halve barriers) only if attention becomes material again; (4) re-test `STRATA_GLIMMER_SWA_PREFILL_SHARE` / bulk-ring / DF2-keep-if-fits independently under the new attention path.

## 2026-12-23 — Target SWA integrity and reduced prefill transfers

- The default 2064-slot target ring has a confirmed overwrite for M=512. The corrected 2560-slot target ring is experimental (`STRATA_GLIMMER_SWA_BULK_RING=1`). Historical output parity **REJECT** on early Needle, max KL 1.866. Keep the fixed reference. The full-model unwrapped KV control agrees on 64 verify rows across Needle and register. Extend to independent natural long documents and interrupted generation before promotion. DF2 remains separate. Run `glimmer_swa_test` with both sharing settings. The CLI now recognizes a completed final ATEM user turn. See [evidence and reproduction](RX7800XT_MEASURED_LEDGER.md).
- Keep `STRATA_GLIMMER_SWA_PREFILL_SHARE=1` experimental. A fourfold reduction in nominal KV loads produced only ~1% overall change on synthetic 8K. Measure the softmax dependency chain and Q8 unpack before changing tile sizes. Global Q8 still costs ~6.05 s. Check independent natural 8K and longer retrieval, cancellation and multi-turn reuse.
- `STRATA_GLIMMER_DF2_KEEP_IF_FITS=1` avoids cold draft copies under the display cap. Validate wider deployment with adapter load, global KV growth, and concurrent display usage. Keep opt-in until then. Do not add the two 8K gains because output limits differ.

## 2026-12-23 — Glimmer history, quality and fresh 8K profile

- See [measurements](RX7800XT_MEASURED_LEDGER.md) and [paired runner](../tools/glimmer_history_ab.py). Keep `STRATA_GLIMMER_HISTORY=1` and `STRATA_GLIMMER_LLAMA4_SPLIT=1` opt-in. Preserve 15360 MiB display cap and quality gates. Do not repeat unconditional 8-token substitution.
- Fresh 8192 prefill ~339 tok/s. Focus on sharing K/V reads across adjacent SWA prefill queries and reducing global Q8 unpack, together 46.2% of profiled kernel time. Test ring wrap and compare logits before adoption. Keep decode dispatch separate. For speculation at 540 GB/s the full-target traffic model requires ≥23 commits/read or fewer bytes, beyond the current 16-row block.
- Test extraction on new numbered documents and held-out reasoning with fixed answer budgets. The notice fixture continued the list instead of copying the requested passage. Verify stream cancellation, adapters, very long generations and peak VRAM before enabling history generally. No 1M validation.

## 2026-12-23 — Mixed IQ3 verify and ATEM answer evaluation

- `STRATA_GLIMMER_MIXED_IQ3_GU=1` requires `STRATA_GLIMMER_IQ3_I8_WMMA=1`. Opt-in, M≤16 and validated type order. Full unroll removed 48 launches/r and saved ~1.10 ms/r in the profiled mixed portion. Unprofiled end-to-end decode improved ~1% on the code sample and 0.68–1.00% on 3780-token retrieval. Do not repeat unroll 2 unchanged.
- Next profile IQ3_S fused gate/up (18 homogeneous layers, ~7.06 ms/r on the short trace) and the separate IQ3_S down projections. Check A/B longer stability, graph replay, adapters and VGPR before changing defaults. The actual model's K/V types include Q6_K in 12 V projections.
- CLI output now strips only a generated leading ATEM user header. Keep `--direct-answer` optional. The [12-case probe](../tools/glimmer_short_answer_ab.py) improved exact format adherence overall but lost two reasoning answers. Compare full ATEM generation with explicit final-recipient parsing on fresh tasks, equal total budgets and separate semantic scoring. See [measurements and reproduction](RX7800XT_MEASURED_LEDGER.md).

## 2026-12-23 — KLDQ-v4 MCKP-IQ3_S / DF2 Split-K4

- `STRATA_GLIMMER_DF2_ATTN_SPLITK=1` is opt-in. [Ledger and A/B commands](RX7800XT_MEASURED_LEDGER.md) cover 3780-token retrieval (+4.7–5.4% decode) and 1155-token Japanese code explanation (+2.2%). Check longer sustained runs, graph replay, short contexts and independent task scores before promotion. Profile verify (60–69 ms/r, up 0.25–0.83 ms/r) including mixed gate/up projections next.
- `--plan-only --gpu rx7800xt-display --quant MCKP-IQ3_S --ctx 262144` now reports 551 MiB embedding, counted once inside measured weights. Default 50/52 layers remains correct for that plan. With `--dflash2 on --dflash-model ~/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, Q8_0 estimates 49/52 on GPU, or 52/52 with `--embd-auto` placing the embedding on CPU (+137 MiB). These are estimates only. Validate actual allocations, latency, quality and zero spill before relying on 256K.

## Session 11 Part 82 Update (2026-12-23 — `KLDQ-v4 MCKP-IQ3_S` 4段階ボトルネック撃破・4.5K Verify `67.7 ms/r`・Prefill `433.9 tok/s`・Needle 3/3 PASS)

> Measured on RX 7800 XT `gfx1101`, Ubuntu 24.04.5 LTS + ROCm 10.2 (`Display 15360 MiB`), `STRATA_GLIMMER_IQ3_I8_WMMA=1`, `--temp 0`, `SWAP = (0, 0)`.

- **モデル整理:** オーナー承認のもと不採用モデル（`GSQ-RCO`, `IQ3_XXS`, 計 ~23 GiB）を削除し、`KLDQ-v4 MCKP-IQ3_S` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` を主軸に統一。
- **4段階の実装・実測成果（Lean 4 Thm 205–211, 計 228/228 PASS, `0 sorry`）:**
  1. `Q5_K`/`Q6_K` 16行 Tile-SOA リパック（0 B 追加 VRAM）＋ `Q6_K` `lm_head` 分割 argmax 融合（`2.04 ms` = `538 GB/s`, 持続 HBM 帯域 97.8%）。
  2. `Q6_K` `MTILE=1` Zero-LDS Direct-A（`Q6_K` GEMM `-22.3%`）＋ `IQ3_S` `fused_gu_silu` `qh` キャッシュ/先読み ＋ `IQ3_S` `i8_pair` カーネル。
  3. SWA/FP16 Split-K=4（`d_logits_` エイリアス, 0 B 追加 VRAM, 512 CTA）＋ `IQ3_S` `MTILE=4` 半ブロック `s_X[64][128]` Prefill（3 CTA/CU, 重み帯域 2× 削減）。
  4. 多形式 `Q4_K`/`Q5_K`/`Q6_K` DFlash-2 ドラフターローダー実装（`z-lab DFlash2-Q4_K_M` は v1.0 向けのため v1.5 では `acc=1.00` と確定）。
- **実測サマリ（`KLDQ-v4`, `SWAP = (0, 0)`, 24/24 トークン一致）:**
  - **4.5K 長文（Needle 3/3 PASS）:** Prefill **`433.86 tok/s`**（`+42.4%` vs `304.76`）、Verify **`67.71–67.97 ms/r`**（`1.93x` vs `130.67`）、Decode **`61.11 (mid) / 64.36 (late) tok/s`**（mid `2.39x` vs `25.57`）。
  - **短文:** `dot_product` `verify 51.33 ms/r`（`76.54 tok/s`, 24/24 一致）、`hard_logic` `84.45 tok/s`（`FINAL: 3` PASS）。
- **ゲート:** Lean 4 **228/228**, `check_kernel_dedup.py` & `--check-env-hygiene` **0 violations**, `ci_hardware_free_all.py --quick` **12 PASS / 0 FAIL / 2 SKIPPED**, `glimmer_test_suite` **130/130**, `--self-test` **20/20**, 4.5K Needle **3/3**, `SWAP = (0, 0)`.
- **Next:**
  1. **真の WMMA FlashAttention-2 SWA/FP16 Prefill（`M >= 128`）:** 現在 4.5K Prefill の最大残差である SWA アテンション（`~2.7s` = 40%+）を `v_wmma_f32_16x16x16_f16` 化し、4.5K Prefill を `434 → 750+ tok/s` へ引き上げ。
  2. **256K 長文（Global Q8_0 KV + SWA Split-K=4）ベンチ＆Needle 3/3 検証:** `KLDQ-v4` の 32K/128K/256K 0-SSD 検証と `STRATA_GLIMMER_IQ3_I8_WMMA` 既定 ON 昇格（KLD 計測付き）。
  3. **DFlash-2 受理率向上（`avg_accept 4.5–5.3 → 7+`）& `draft=14 ms → <8 ms`（4.5K 時）:** `df2_bidir_attn_flash2_gqa4_kernel` の長文最適化および Tree-Spec (`--tree-spec`) の `KLDQ-v4` A/B 検証。
  4. **デスクトップアプリでの `KLDQ-v4` + LoRA 動作確認:** Uncensored / Fable-5.1-Coder LoRA 併用時の速度・品質検証。

## Session 11 Part 81 Update (2026-12-23 — 最優秀モデル `KLDQ-v4 MCKP-IQ3_S` 選定・`IQ3_S` Tile-SOA SWAR i8-WMMA & GQA-4x 共有KV SWA 実装)

> Measured on RX 7800 XT `gfx1101`, Ubuntu 24.04.5 LTS + ROCm 10.2 (`Display 15360 MiB`), `--temp 0`, `SWAP = (0, 0)`.

- **モデル選定結果:** 3モデルの実機品質比較（チャットテンプレート統一、推論・C++20バグ修正・日本語・4.5K Needle 3/3）により、**`KLDQ-v4 MCKP-IQ3_S`** を最優秀・主軸モデルに決定（Needle 3/3 完答、Mean KL `~0.0309` で Uniform の半分以下の誤差。`GSQ-RCO` は 1/2-bit 混在による無限反復崩壊で Needle 1/3 失格）。
- **今回の最適化・実測成果（Lean 4 Thm 199–204, 計 221/221 PASS, `0 sorry`, 24/24 トークン ID 完全一致）:**
  - `IQ3_S` 16行 Tile-SOA インプレースリパック（0 B 追加 VRAM）＋ゼロテーブル SWAR 符号反転 INT8/FP16 WMMA＋Gate+Up+SiLU 融合（`0 B` スクラッチスピル）。
  - 共有 K/V GQA-4x SWA アテンション（`grid=(8, M)`, `16,384 B` LDS, 60 CU 飽和・Wave-2 テールゼロ、`STRATA_GLIMMER_SWA_GQA8X=1` 既定 ON）。
  - **`KLDQ-v4 MCKP-IQ3_S` 4.5K 長文（Needle 3/3 PASS）:** Prefill **`304.76 → 374.78 tok/s` (`+23.0%`)**、Verify **`130.67 → 78.11–78.66 ms/r` (`1.67x`)**、Decode **`25.57 → 39.91–48.46 tok/s` (`+56%〜+89%`)**。
  - **`KLDQ-v4 MCKP-IQ3_S` 短文:** `dot_product` **`111.66 tok/s`**（`verify 52.77 ms/r`）、`hard_logic` **`105.66 tok/s`**（`+19.3%`）。
  - **Uniform `IQ3_XXS` 4.5K 長文（共有 SWA 恩恵）:** Verify **`120.14 → 68.56 ms/r` (`1.75x`)**、Decode **`41.89 → 55.05 tok/s` (`+31.4%`)**。
- **ゲート:** Lean 4 **221/221**, `check_kernel_dedup.py` & `--check-env-hygiene` **0 violations**, `ci_hardware_free_all.py --quick` **12 PASS / 0 FAIL / 2 SKIPPED**, `glimmer_test_suite` **130/130**, `--self-test` **20/20**, 4.5K Needle **3/3**, `SWAP = (0, 0)`.
- **Next:**
  1. **`KLDQ-v4` `Q6_K` (`84 ms`, 13 tensors + `lm_head`) & `Q5_K` (`73 ms`, 72 tensors) 高速化:** `Q6_K` `lm_head` の split-argmax 融合（`12.93 MiB` `d_blogits_` 書き出し削減）＋`Q5_K`/`Q6_K` 16行 Tile-SOA リパック（0 B 追加 VRAM）＋`MTILE=4` prefill X ステージング。
  2. **SWA Split-K（`total_kv >= 512`）および 13 層 Global Q8_0 Attention 高速化:** 4.5K 時の残差 `+25 ms/r`（`52.8 → 78.1 ms/r`）をさらに半減し、長文 Decode 60–80+ tok/s を狙う。
  3. **`IQ3_S` 事前符号適用 LUT 化検討（`512×16` または `iq3s_i8_pair` Q/Gate 融合）:** `IQ3_S` `190 us` → `~130 us` へ短縮し、`KLDQ-v4` 短文 verify を `52.8 → ~45 ms/r`（120–130+ tok/s 級）へ引き上げ。
  4. **`z-lab` `DFlash2-Q4_K_M`（1.53 GiB）向け多形式ドラフターローダー対応:** `Q4_K` `conv_proj`/`selector` + `Q6_K` テンソル対応で `-300 MiB` VRAM 節約＆ドラフト高速化。

## Session 11 Part 80 Update (2026-12-23 — S11P79 修正・Uniform `100.82 tok/s` 突破・690 tok Prefill `562.6 tok/s`・`KLDQ-v4 MCKP-IQ3_S` GPU 対応)

> Measured on RX 7800 XT `gfx1101`, Ubuntu 24.04.5 LTS + ROCm 10.2 (`Display 15360 MiB`), fixed prompt (`Write a C++20 function that computes the dot product of two std::vector<float>.`), `--ctx 4096 --temp 0`, `SWAP = (0, 0)`.

- **3モデル実測サマリ（すべて `SWAP = (0, 0)`）:**
  - **Uniform `IQ3_XXS`（主軸・最速）:** `IQ3_I8_WMMA=1` 128 tok **`100.82 tok/s`**（3回中央値 **`100.77 tok/s`**, `verify 43.43 ms/r`, `draft 6.96`, `acc 5.08`, `VRAM free 3,252 MiB`）、690 tok Prefill **`562.61 tok/s`**（`1,226.4 ms`, `+6.7%`）。
  - **`KLDQ-v4 MCKP-IQ3_S`（11.66 GiB, Eval KL ~0.0309 誤差半減）:** `STRATA_GLIMMER_GSQ_RCO_MIXED=1 STRATA_GLIMMER_IQ3_I8_WMMA=1` 128 tok **`67.36 tok/s`**（`verify 52.79 ms/r`, `draft 8.02`, `acc 4.10`, `VRAM free 2,068 MiB`）、690 tok Prefill **`388.87 tok/s`**（`1,774.4 ms`, 690 tok 後 `acc 5.00`）。
  - **GSQ-RCO `IQ3_XXS`（10型混合）:** `MIXED=1 IQ3_I8_WMMA=1 EMBD_CPU=1` 128 tok **`92.53 tok/s`**（`verify 55.02 ms/r`, `draft 7.36`, `acc 5.77`, `VRAM free 4,534 MiB`）。
- **実施した修正・最適化:**
  1. S11P77/S11P79 のコンパイルエラー 4 ファイル修正＋DFlash-2 prefill tap commit バッファ 512 行復元＋`test_glimmer_suite.cpp:661` S11P64 仕様整合。
  2. `STRATA_GLIMMER_SWA_FLASH2` 既定 `false`＋`M >= 128` ガード（Lean 4 Thm 195）で verify +4.8 ms/r・長文 +55 ms/r 回帰を解消。
  3. 1024 スレッド＋レジスタ/LDS キャッシュ化 `post_norm_res_next_norm_batched_f16_i8_vec4_1024_kernel`＋`i8_fused_gu_silu` Gate/Up オーバーラップロード＋`i8`/`Q4_K` 先読みで Uniform **100+ tok/s 突破**。
  4. FP16 `PF64` 4-way グローバルロード先行発行で 690 tok Prefill **527 → 562.6 tok/s (+6.7%)**。
  5. `embd_iq3s_batched_kernel`＋`Q5_K`/`Q6_K` FP16 WMMA＋`w_k`/`w_v` Tile-SOA repack＋`Q6_K` WMMA `lm_head` 開放で `KLDQ-v4 MCKP-IQ3_S` を完全 GPU 常駐・HIP Graph 対応。
- **ゲート:** Lean 4 **215/215 PASS** (`0 sorry`), `check_kernel_dedup.py` & `--check-env-hygiene` **0 violations**, `ci_hardware_free_all.py --quick` **12 PASS / 0 FAIL / 2 SKIPPED**, `glimmer_test_suite` **130/130 PASS**, `--self-test` **20/20 PASS**, `--verify-gpu-cpu` **8/8 PASS**, `SWAP = (0, 0)`.
- **Next:**
  1. `KLDQ-v4 MCKP-IQ3_S` の `IQ3_S` 101 テンソル向け Tile-SOA 16-row repack＋INT8 WMMA 化（`verify 52.79 → ~45 ms/r`, 品質最高＋速度 100 tok/s 級の両立）。
  2. 690 tok〜256K 長文向け GQA-16 共有 K/V Attention カーネル改善（690 tok verify `+17 ms/r` 増と prefill Attention `173.6 ms` の削減）。
  3. Uniform `IQ3_I8_WMMA=1` および `KLDQ-v4 MCKP-IQ3_S` の公式 KLD / Needle 3/3 品質ゲート実施と `IQ3_I8_WMMA` 既定 ON 昇格判断。
  4. `z-lab` 等の `Q4_K` `conv_proj` / `Q6_K` 混在 DFlash-2 ドラフター向けローダー対応（-300 MiB VRAM 節約）。

## Session 11 Part 8c Update (2026-12-22 — GSQ-RCO IQ3_XXS 混合10型 WMMA + X LDS ステージ最適化)

> Measured on RX 7800 XT `gfx1101`, Ubuntu 24.04.5 LTS + ROCm 10.2, fixed prompt, `--ctx 4096 --temp 0`, `SWAP = (0, 0)`.

- **Report:** [docs/research/RX7800XT_GSQ_RCO_IQ3XXS_E2E_2026_12_22.md](research/RX7800XT_GSQ_RCO_IQ3XXS_E2E_2026_12_22.md) Section 4
- **GSQ-RCO 高速化:** 10 型 FP16 WMMA batched GEMM + f16 launcher を配線（`STRATA_GLIMMER_GSQ_NO_WMMA` で A/B、混合パスは `STRATA_GLIMMER_GSQ_RCO_MIXED=1` opt-in default-OFF）。`lane16/is_hi` + `shfl_xor16`、共有 LUT（IQ3_S は事前 half2 `uint2`）、wide load + HW fp16 変換、IQ4_XS half2 + shared half LUT、`MTILE=1` X 断片 16x264 LDS ステージ（4 warps 共有）、IQ2_S/IQ1_S/IQ1_M は 8-warp ブロック。
- **正当性:** 10 型 WMMA selftest M=2/16/19/40/65 の 50/50 PASS（WMMA max_err 9.1e-6..3.5e-4, cos>=0.99999978）; scalar GPU 混合 GEMM も CPU FP32 参照に max_err<=1.6e-7（計 60/60）。実モデル greedy 出力は scalar f32 混合経路と token 5 付近で分岐（FP16 活性化 X のため。均一 IQ3_XXS の FP16 WMMA と同種の数値差）。
- **既存バグ修正:** DFlash-2 prefill tap commit バッファを 64→512 行へ拡張（約 +25 MiB）。M>64 prefill で均一モデルもハング/破損していた。長文 prefill デフォルト: GSQ-RCO 653 tok 1895ms (345 tok/s), 319 tok 838ms (381 tok/s); 均一 653 tok 1285ms (508 tok/s)。
- **Needle 簡易 (raw prompt, max-tokens 24, ctx 4096):** GSQ-RCO-WMMA 2/3 (early/middle PASS), 均一 IQ3_XXS 1/3 (early のみ)。公式 3/3 は未達・要再評価。
- **実測 GSQ-RCO:** prefill 19 tok **810 → 96.1 ms (197.7 tok/s)**。64 tok Decode **verify 722 → 57.24 ms/r**, draft 7.25, round 64.50, acc 3.94, **1.37 → 61.05 tok/s**。128 tok: verify 58.12, draft 7.37, round 65.50, acc 5.77, **88.14 tok/s**。
- **均一同条件 (IQ3_XXS + DFlash INT4):** 64 tok verify 48.81, draft 6.83, acc 3.32, 59.59 tok/s; 128 tok verify 49.24, draft 6.90, acc 5.08, 90.49 tok/s。GSQ-RCO は 128 tok で -2.6%（高 acceptance でほぼ相殺）。出力内容は量子化差あり、品質ゲート未実施。
- **型別 verify (ms):** IQ3_S 10.54 (227 GB/s = 均一 226 GB/s 相当), IQ2_S 8.71, IQ4_XS 5.65, Q3_K 4.23, Q2_K 2.99, IQ2_XS 2.79, IQ2_XXS 1.93, IQ1_M 1.50, IQ1_S 1.34, Q2_0 1.03。
- **棄却/巻き戻し:** IQ2 事前 half2 LUT + 4KB 符号表（57.06→60.38 ms/r）、IQ3_S LUT 4 コピー（70.3→70.7）、共有ダミー occupancy 制限（70.3→72.0）。
- **ゲート:** `--self-test` 20/20, `glimmer_test_suite` 130/130, uniform `--verify-gpu-cpu` 8/8, `ci_hardware_free_all.py --quick` 12 PASS / 0 FAIL / 2 SKIPPED, `/proc/swaps` empty。
- **Next:** (1) 公式 Needle 3/3 / KLD をチャットテンプレート付き・十分なトークン長で実施（現状 raw max-tokens 24 は GSQ 2/3・均一 1/3）; (2) 残差 8-9 ms/r の IQ2_S/IQ2_XS/IQ2_XXS/IQ1_* decode 最適化; (3) `MTILE=2` prefill の X LDS ステージ・WMMA 最適化（19 tok 96 → <75 ms）; (4) 混合経路 HIP Graph 検証。

## Session 11 Part 8b Update (2026-12-22 — P59 回帰修正 + GSQ-RCO IQ3_XXS E2E)

> Measured on RX 7800 XT `gfx1101`, Ubuntu 24.04.5 LTS + ROCm 10.2, fixed prompt, `--ctx 4096 --temp 0`, `SWAP = (0, 0)`.

- **Report:** [docs/research/RX7800XT_GSQ_RCO_IQ3XXS_E2E_2026_12_22.md](research/RX7800XT_GSQ_RCO_IQ3XXS_E2E_2026_12_22.md)
- **P59 regression fixed (`521403b96`):** `launch_qknorm_rope_kvstore_batched` null-cache guard skipped drafter norm+RoPE (acceptance 1.12). Allowed both-null caches. Uniform default 128 tok `verify 49.14 ms/r, acc 5.08, 90.65 tok/s`; i8 opt-in `verify 45.86, acc 5.08, 96.39 tok/s`.
- **GSQ-RCO IQ3_XXS enabled:** `IQ3_S`/`Q3_K` GEMV+GEMM added to mixed header; `iq1s_grid_gpu` nibble-order bug fixed (IQ1_S/IQ1_M); all 10 mixed types GPU vs CPU max err ≤1.5e-7. BF16 token_embd auto CPU-resident + batch/drafter CPU embedding; drafter LM-head dispatch by target `output.weight` type (IQ4_XS); mixed dispatch for w_o/FFN in `forward_batched` and `forward_token`.
- **Current GSQ-RCO speed (unoptimized):** prefill 19 tok 810 ms (23.4 tok/s), 32 tok free-run 15.8 tok/s, DFlash verify 722 ms/r (draft 7.5), acc 1.00 → 1.37 tok/s. VRAM weights 9465 MiB, free 4546/16368.
- **Next:** (1) M-batched shared-weight WMMA/DP4A kernels for the 10 mixed types (dominant 722 ms verify; scalar per-token GEMM rereads weights 16x); (2) reuse existing `glimmer_mckp_q3k_iq3s_gfx1101.hip` Q3_K/IQ3_S WMMA; (3) enable HIP Graph for mixed model after validation; (4) full KLD/Needle 3/3 gate for GSQ-RCO vs uniform IQ3_XXS.

## Session 11 Part 8 Update (2026-12-21 — DPP Reduction Fix + FP16 A-Swap + Opt-in int8-WMMA IQ3 Verify)

> Measured on RX 7800 XT `gfx1101`, Ubuntu 24.04.5 LTS + ROCm 10.2, Muse Glimmer 1.5-30B IQ3_XXS + DFlash-2 INT4 Q4_K, fixed prompt (`Write a C++20 function...`), `--ctx 4096 --temp 0`, `SWAP = (0, 0)`.

- **Critical fix:** Wave32 DPP sum/max reductions (`warp_sum32`, `wave32_sum`, `wave32_max`) were suffix scans, not broadcast to all lanes. Added `__shfl(v, 0, 32)` broadcast; `--verify-gpu-cpu` restored **8/8 PASS** (`cosine 0.99999993–1.00000000`), model output quality corrected.
- **FP16 IQ3 A-swap:** Exact lane-dependent A K-offset swap in single/pair/fused_gu WMMA; bit-exact tokens, verify ~0.7–0.9 ms/r faster.
- **Opt-in int8-WMMA IQ3 verify (`STRATA_GLIMMER_IQ3_I8_WMMA=1`, default OFF):** Signed-grid LUT + Q8 activation + `v_wmma_i32_16x16x16_iu8` for verify (`M<=16 && repacked16_ && (logits_all || !compute_last_logit)`); prefill remains FP16.
  - 128 tok (3-run med): verify **51.17 -> 46.14 ms/r (-9.8%)**, draft 7.73 -> 7.69, round 58.90 -> 53.83, accept 5.08 both, **86.24 -> 94.38 tok/s (+9.4%)**.
  - 64 tok (3-run med): verify **50.59 -> 45.72 ms/r (-9.6%)**, but accept 3.32 -> 3.00, 56.94 -> 56.24 tok/s.
  - Quality proxy (4 prompts, first 16-row verify full logits): KL mean **0.000305**, median 0.000260, p95 0.000986, max 0.001739, argmax 64/64. Still opt-in until full KLD / Needle 3/3 gate.
- **Gates:** self-test 20/20, `glimmer_test_suite` 130/130, `--verify-gpu-cpu` 8/8, `ci_hardware_free_all.py --quick` 12 PASS / 0 FAIL / 2 SKIPPED, `/proc/swaps` empty.
- **Rejected (do not repeat):** global-A i8 loads (53.4/62.2 ms/r), 256-entry unsigned LUT+SWAR (48.7 ms/r), unroll4 (57.2 ms/r), split2 pair (pair 98.8 -> 110.4 us, reverted).
- **Next:** (1) reduce i8 single-kernel VGPR 241 (<=224) for 2-block occupancy; (2) extend FP16 A-swap to Q4_K/LM-head/draft; (3) full KLD/Needle gate before i8 default-ON; (4) record complete measurements in [docs/research/RX7800XT_GLIMMER_IQ3_I8_WMMA_2026_12_21.md](research/RX7800XT_GLIMMER_IQ3_I8_WMMA_2026_12_21.md).

## Session 11 Part 7 Update (on top of Part 6 — 10-Parallel Review Fixes, CI Cleanup, Lean 123/123)

> Baseline (`2c82284`, Part 3 measured on RX 7800 XT `gfx1101`, `Display 15360 MiB`, `SWAP = (0, 0)`): DFlash-2 Code **`84.16 tok/s`** (`verify = 54.53 ms`, `draft = 7.67 ms`, `ctx = 0.92 ms`), Fable 5.1 Coder LoRA **`77.60 tok/s`**, 256K + 2 Stacked LoRAs **`58.22 tok/s`**, `PF64` prefill **`532.16 tok/s`** (674 tok) / **`437.81 tok/s`** (2,690 tok), Lean 4 **`97/97 PASS`**.
> Prior patches: Part 4 (`105/105` Lean), Part 5 (`113/113` Lean, `124/124` unit tests), and Part 6 (`119/119` Lean, `130/130` unit tests) — pending RX 7800 XT board A/B.
> **No Part 7 (or Part 4/5/6) GPU `tok/s` or `ms` numbers are claimed yet** — run the A/B commands below on the RX 7800 XT board after applying the patch.

### Summary of Changes (10-Parallel Review Fixes + Part 7 CI / Cleanup / Lean 4)

1. **`IQ3_XXS` Direct-A Exact LDS Accounting (`glimmer_dflash2_gfx1101.hip`):**
   - Confirmed `[DIRECT_A ? 1 : BM][DIRECT_A ? 1 : X_STRIDE]` with `s_grid_h2_4x[4][256/258]` (`uint2`, 8 B/entry): `8,192 B` unskewed / `8,256 B` skewed + `s_X[1][1] = 2 B` = `8,258 B < 16,704 B`, `65,536 / 8,258 = 7` WGs/CU.
2. **Repack Ceiling Group Coverage & Tail Safety:**
   - Verified `((N + 15) / 16) * 16` covers every positive `N` with strictly less than 16 tail elements of padding.
3. **`--serve` SSE UTF-8 Holdback & Stop-List Deduplication (`glimmer_serve_sse_utils.hpp`):**
   - Verified UTF-8 clamped flush `f <= buf_len - (max_len - 1)` preserves at least `max_len - 1` trailing bytes for cross-chunk stop detection, with deduplicated stop list bounded to `<= 4`.
4. **LoRA Vectorized Row-Stride Alignment (`in_dim ∈ {6656, 19968, 4096}`):**
   - Verified all Glimmer 30B projection input dimensions are divisible by `8` (FP16 `uint4`) and `4` (FP32 `float4`) for safe vectorized loads.
5. **10-Parallel Review Fixes & CI / Cleanup:**
   - Consolidated review fixes and Part 7 CI/cleanup gates ahead of RX 7800 XT board validation.
6. **Lean 4 Formal Proofs (`proofs/lean/StrataOptProofs.lean`, Theorems 103–106):**
   - Added Theorems 103–106 (`iq3_direct_a_reduced_lds_exact`, `repack_n_groups_ceil_covers_tail`, `serve_sse_utf8_holdback_and_dedup_bound`, `lora_in_dim_vec_alignment_safe`), advancing **`119 → 123` theorems** (`0` errors, `0` warnings, `0` `sorry`).

### Quick Hardware-Free Verification

```bash
~/.elan/bin/lean proofs/lean/StrataOptProofs.lean   # 123/123 theorems, 0 errors, 0 warnings, 0 sorry
python3 tools/ci_hardware_free_all.py --quick
```

## Session 11 Part 6 Update (on top of Part 5 — Implemented, Pending RX 7800 XT Board A/B)

> Baseline (`2c82284`, Part 3 measured on RX 7800 XT `gfx1101`, `Display 15360 MiB`, `SWAP = (0, 0)`): DFlash-2 Code **`84.16 tok/s`** (`verify = 54.53 ms`, `draft = 7.67 ms`, `ctx = 0.92 ms`), Fable 5.1 Coder LoRA **`77.60 tok/s`**, 256K + 2 Stacked LoRAs **`58.22 tok/s`**, `PF64` prefill **`532.16 tok/s`** (674 tok) / **`437.81 tok/s`** (2,690 tok), Lean 4 **`97/97 PASS`**.
> Prior patches: Part 4 (`105/105` Lean) and Part 5 (`113/113` Lean, `124/124` unit tests) — pending RX 7800 XT board A/B.
> **No Part 6 (or Part 4/5) GPU `tok/s` or `ms` numbers are claimed yet** — run the A/B commands below on the RX 7800 XT board after applying the patch.

### Summary of Changes (4 Tracks + Serve SSE + Lean 4 + Unit Tests)

1. **`lm_head` BN=32 Split & DFlash-2 `M=15` Fused Partial (`STRATA_GLIMMER_LMHEAD_BN=64/32`, `STRATA_GLIMMER_DF2_LMHEAD_FUSED=0/1/2`):**
   - Adds BN=32 (`6,314` tiles, `808,192 B` partial for `M=16`) with exact deterministic lower-index tie-breaking equivalence vs BN=64 (`3,157` tiles), plus DFlash-2 `M=15` Direct-A (`=1`) and fused Top-2 partial reduction (`=2`, `757,680 B` at `BN=64` / `1,515,360 B` at `BN=32`, active when `STRATA_GLIMMER_DF2_SELECTOR=0` and `softcap <= 0`).
2. **`IQ3_XXS` Direct-A Kernel (`STRATA_GLIMMER_IQ3_DIRECT_A=0/1`, `STRATA_GLIMMER_IQ3_NOBANK=1/0`, `STRATA_GLIMMER_IQ3_COPY_MODE=s/w`):**
   - Eliminates `s_X` LDS staging (`8,258 B` LDS total, `0` K-loop barriers, `1` init barrier, `7 WGs/CU` max occupancy on 64 KiB LDS) with bit-exact `0.0f` parity vs LDS-staged `s_X` reference.
3. **LoRA FP32→FP16 Wave32 WMMA & Shared-`X` Phase-A (`STRATA_GLIMMER_FUSED_LORA16=1/0`, `STRATA_GLIMMER_LORA_SHARED_X=0/1`):**
   - Adds register-cast FP32→FP16 Wave32 WMMA `M=16, r<=16` LoRA path and Shared-`X` Q/K/V/Gate Phase-A reuse (`66.45 MB`/round saved when all 4 Q/K/V/G slots are active).
4. **`--serve` SSE Utilities (`glimmer_serve_sse_utils.hpp`):**
   - Multi-stop sequence parsing, cross-chunk stop boundary holdback, UTF-8 safe flush, and SSE `usage` + `timings` JSON output.
5. **Lean 4 Formal Proofs (`proofs/lean/StrataOptProofs.lean`, Theorems 97–102):**
   - Added Theorems 97–102 on top of Part 5's `113` theorems; status: **`119/119 PASS`**.
6. **Unit Tests (`engine/src/glimmer/tests/test_glimmer_suite.cpp`, `namespace s11p6_tests`):**
   - Added 5 new C++20 unit tests; status: **`130/130 PASS`** (`-Wall -Wextra -Werror` clean).

### Exact RX 7800 XT (`gfx1101`) Post-Patch Verification & A/B Commands

Run from the repository root after applying the Session 11 Part 6 patch (keep `SWAP = (0, 0)` and record `verify`/`draft`/`ctx`/`tok/s`/VRAM free + bit-exact token ID parity for every pair):

```bash
# 0. Hardware-free gates & Lean 4 verification (119/119 PASS, before board timing)
~/.elan/bin/lean proofs/lean/StrataOptProofs.lean
python3 tools/ci_hardware_free_all.py --quick

# 1. Fast incremental build on RX 7800 XT
bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer

# 2. Functional & numerical parity gates (130/130 unit tests)
strata-glimmer --self-test
strata-glimmer --verify-gpu-cpu

# 3. A/B: lm_head BN=64 vs BN=32 + DFlash-2 M=15 fused partial reduction (mode 0/1/2)
STRATA_GLIMMER_LMHEAD_BN=64 STRATA_GLIMMER_DF2_LMHEAD_FUSED=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>
STRATA_GLIMMER_LMHEAD_BN=32 STRATA_GLIMMER_DF2_LMHEAD_FUSED=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>
STRATA_GLIMMER_LMHEAD_BN=32 STRATA_GLIMMER_DF2_LMHEAD_FUSED=2 STRATA_GLIMMER_DF2_SELECTOR=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>

# 4. A/B: IQ3_XXS Direct-A (8,258 B LDS, 0 K-loop barriers, 7 WGs/CU)
STRATA_GLIMMER_IQ3_DIRECT_A=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>
STRATA_GLIMMER_IQ3_DIRECT_A=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>

# 5. A/B: Shared-X Q/K/V/Gate Phase-A + Fused LoRA16 (Fable 5.1 Coder, 66.45 MB/round saved)
STRATA_GLIMMER_FUSED_LORA16=1 STRATA_GLIMMER_LORA_SHARED_X=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --lora <FABLE_CODER_LORA> --prompt <CODE_PROMPT>
STRATA_GLIMMER_FUSED_LORA16=1 STRATA_GLIMMER_LORA_SHARED_X=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --lora <FABLE_CODER_LORA> --prompt <CODE_PROMPT>

# 6. A/B: ZE Tree Verify default-off sanity check
STRATA_GLIMMER_ZE_TREE=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>
STRATA_GLIMMER_ZE_TREE=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>

# 7. --serve SSE multi-stop, cross-chunk holdback, usage & timings JSON smoke
strata-glimmer --serve --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --ctx 262144
# Verify streaming stop sequences, no partial stop leakage, and final SSE usage + timings payload
```

## Session 11 Part 5 Update (on top of Part 4 / `2c82284` — Implemented, Pending RX 7800 XT Board A/B)

> Baseline (`2c82284`, Part 3 measured on RX 7800 XT `gfx1101`, `Display 15360 MiB`, `SWAP = (0, 0)`): DFlash-2 Code **`84.16 tok/s`** (`verify = 54.53 ms`, `draft = 7.67 ms`, `ctx = 0.92 ms`), Fable 5.1 Coder LoRA **`77.60 tok/s`**, 256K + 2 Stacked LoRAs **`58.22 tok/s`**, `PF64` prefill **`532.16 tok/s`** (674 tok) / **`437.81 tok/s`** (2,690 tok), Lean 4 **`97/97 PASS`**.
> Prior patch: Session 11 Part 4 (`STRATA_GLIMMER_IQ3_NOBANK=1/0`, `STRATA_GLIMMER_OVERLAP_CTX=1/0`, `STRATA_GLIMMER_Q8_FLASH2_PREFILL=1/0`, `STRATA_GLIMMER_Q8_SPLITK_DECODE=1/0`, `--serve` prefix KV reuse, Lean 4 Theorems 81–88 **`105/105 PASS`** — pending RX 7800 XT board A/B).
> **No Part 5 (or Part 4) GPU `tok/s` or `ms` numbers are claimed yet** — run the A/B commands below on the RX 7800 XT board after applying the patch.

### Summary of Changes (5 Tracks + Lean 4)

1. **`IQ3_XXS` Skewed Bank-Dispersed LDS Table (`STRATA_GLIMMER_IQ3_SKEW=1/0`):**
   - Replaces unskewed replicated lookup with a `[4][258]` true bank-dispersed LDS table to eliminate residual bank conflicts across lanes while keeping an explicit A/B toggle (`1` = skewed `[4][258]` path, `0` = baseline).
2. **Real E2E 16-Node Zero-Entropy Tree Verify (`STRATA_GLIMMER_ZE_TREE=0/1`):**
   - Wires real end-to-end 16-node Zero-Entropy speculative tree verification plus Top-2 margin kernel behind an explicit A/B toggle (`0` = off / linear baseline, `1` = E2E ZE tree verify + Top-2 margin).
3. **`M=16, r=16` Fused LoRA Fast-Path (`STRATA_GLIMMER_FUSED_LORA16=1/0`):**
   - Adds a fused LoRA fast-path for `M=16, r=16` targeting the `+15.36 ms` Fable 5.1 Coder gap with an explicit A/B toggle (`1` = fused path, `0` = baseline).
4. **Fused Per-Tile `lm_head` Argmax (`STRATA_GLIMMER_LMHEAD_SPLIT=1/0`):**
   - Fuses per-tile argmax reduction to avoid the `12.93 MiB` HBM logit dump for `V=202048` (`1` = fused per-tile argmax, `0` = baseline full logit writeout).
5. **Dedicated `Q8_0` Split-K Workspace (`d_q8_splitk_ws_`):**
   - Allocates a dedicated `66,560 B` `Q8_0` Split-K workspace (`d_q8_splitk_ws_`) that is HIP-Graph safe (stable device pointer across graph capture and replay).
6. **Lean 4 Formal Proofs (`proofs/lean/StrataOptProofs.lean`, Theorems 89–96):**
   - Added Theorems 89–96 on top of Part 4's `105` theorems; status: **`113/113 PASS`**.

### Exact RX 7800 XT (`gfx1101`) Post-Patch Verification & A/B Commands

Run from the repository root after applying the Session 11 Part 5 patch (keep `SWAP = (0, 0)` and record `verify`/`draft`/`ctx`/`tok/s`/VRAM free + bit-exact token ID parity for every pair):

```bash
# 0. Hardware-free gates & Lean 4 verification (before board timing)
~/.elan/bin/lean proofs/lean/StrataOptProofs.lean
python3 tools/ci_hardware_free_all.py --quick

# 1. Fast incremental build on RX 7800 XT
bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer

# 2. Functional & numerical parity gates
strata-glimmer --self-test
strata-glimmer --verify-gpu-cpu

# 3. A/B: IQ3_XXS [4][258] true bank-dispersed LDS table
STRATA_GLIMMER_IQ3_SKEW=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>
STRATA_GLIMMER_IQ3_SKEW=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>

# 4. A/B: E2E 16-node Zero-Entropy tree verify + Top-2 margin kernel
STRATA_GLIMMER_ZE_TREE=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>
STRATA_GLIMMER_ZE_TREE=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>

# 5. A/B: M=16, r=16 fused LoRA fast-path (Fable 5.1 Coder, targeting +15.36 ms gap)
STRATA_GLIMMER_FUSED_LORA16=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --lora <FABLE_CODER_LORA> --prompt <CODE_PROMPT>
STRATA_GLIMMER_FUSED_LORA16=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --lora <FABLE_CODER_LORA> --prompt <CODE_PROMPT>

# 6. A/B: Fused per-tile lm_head argmax (V=202048, avoids 12.93 MiB HBM logit dump)
STRATA_GLIMMER_LMHEAD_SPLIT=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>
STRATA_GLIMMER_LMHEAD_SPLIT=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>

# 7. Q8_0 Split-K Decode smoke (dedicated 66,560 B d_q8_splitk_ws_, HIP-Graph safe; verify VRAM free > 0 / SWAP = (0, 0))
STRATA_GLIMMER_Q8_SPLITK_DECODE=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --ctx 262144 --prompt <LONG_PROMPT>
STRATA_GLIMMER_Q8_SPLITK_DECODE=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --ctx 262144 --prompt <LONG_PROMPT>
```

## Session 11 Part 4 Update (on top of `2c82284` — Implemented, Pending RX 7800 XT Board A/B)

> Baseline (`2c82284`, Part 3 measured on RX 7800 XT `gfx1101`, `Display 15360 MiB`, `SWAP = (0, 0)`): DFlash-2 Code **`84.16 tok/s`** (`verify = 54.53 ms`, `draft = 7.67 ms`, `ctx = 0.92 ms`), Fable 5.1 Coder LoRA **`77.60 tok/s`**, 256K + 2 Stacked LoRAs **`58.22 tok/s`**, `PF64` prefill **`532.16 tok/s`** (674 tok) / **`437.81 tok/s`** (2,690 tok), Lean 4 **`97/97 PASS`**.
> **No Part 4 GPU `tok/s` or `ms` numbers are claimed yet** — run the A/B commands below on the RX 7800 XT board after applying the patch.

### Summary of Changes (4 Tracks)

1. **`IQ3_XXS` `M=16` Verify Bank-Conflict Elimination (`STRATA_GLIMMER_IQ3_NOBANK=1/0`):**
   - Replaced shared `s_grid_h2[256]` lookup with 4-copy bank-replicated `s_grid_h2[4][256]` + branchless SWAR FP16 sign-mask inside `M=16` verify to eliminate random LDS bank conflicts while keeping an explicit A/B toggle (`1` = new path, `0` = Part 3 baseline).
2. **Overlapped Side-Stream DFlash-2 Context Commit & 16-Node Zero-Entropy Tree (`STRATA_GLIMMER_OVERLAP_CTX=1/0`):**
   - Added overlapped side-stream DFlash-2 context commit (`STRATA_GLIMMER_OVERLAP_CTX=1/0` A/B toggle) to hide context-commit latency behind the next step.
   - Added 16-node Zero-Entropy speculative tree builder & HIP verify kernels (`glimmer_dflash2_zero_entropy_tree.hpp`).
3. **`--serve` Multi-Turn Prefix KV Reuse & `Q8_0` 256K FlashAttention-2 / Split-K:**
   - Added multi-turn prompt prefix KV reuse for `strata-glimmer --serve` (`glimmer_serve_prefix_reuse.hpp`, SWA-safe + LoRA-epoch-safe) to avoid re-prefilling unchanged conversation history.
   - Added `Q8_0` 256K Tiled FlashAttention-2 Prefill (`STRATA_GLIMMER_Q8_FLASH2_PREFILL=1/0`) and Split-K Decode (`STRATA_GLIMMER_Q8_SPLITK_DECODE=1/0`).
4. **Lean 4 Formal Proofs (`proofs/lean/StrataOptProofs.lean`, Theorems 81–88):**
   - Added Theorems 81–88 on top of Part 3's 97 theorems; status: **`105/105 PASS`**.

### Exact RX 7800 XT (`gfx1101`) Post-Patch Verification & A/B Commands

Run from the repository root after applying the Session 11 Part 4 patch (keep `SWAP = (0, 0)` and record `verify`/`draft`/`ctx`/`tok/s`/VRAM free + bit-exact token ID parity for every pair):

```bash
# 0. Hardware-free gates & Lean 4 verification (before board timing)
~/.elan/bin/lean proofs/lean/StrataOptProofs.lean
python3 tools/ci_hardware_free_all.py --quick

# 1. Fast incremental build on RX 7800 XT
bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer

# 2. Functional & numerical parity gates
strata-glimmer --self-test
strata-glimmer --verify-gpu-cpu

# 3. A/B: IQ3_XXS M=16 bank-replicated s_grid_h2[4][256] + branchless SWAR sign-mask
#    Compare against Part 3 baseline (84.16 tok/s, verify 54.53 ms, exact token IDs)
STRATA_GLIMMER_IQ3_NOBANK=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>
STRATA_GLIMMER_IQ3_NOBANK=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>

# 4. A/B: Overlapped side-stream DFlash-2 context commit
STRATA_GLIMMER_OVERLAP_CTX=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>
STRATA_GLIMMER_OVERLAP_CTX=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --prompt <CODE_PROMPT>

# 5. A/B: Q8_0 256K Tiled FlashAttention-2 Prefill (test with long prompt, e.g., 32K–256K & 3,112+ tok Needle)
STRATA_GLIMMER_Q8_FLASH2_PREFILL=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --ctx 262144 --prompt <LONG_PROMPT>
STRATA_GLIMMER_Q8_FLASH2_PREFILL=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --ctx 262144 --prompt <LONG_PROMPT>

# 6. A/B: Q8_0 256K Split-K Decode (verify no Display TTM eviction / VRAM free > 0 / SWAP = (0, 0))
STRATA_GLIMMER_Q8_SPLITK_DECODE=0 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --ctx 262144 --prompt <LONG_PROMPT>
STRATA_GLIMMER_Q8_SPLITK_DECODE=1 strata-glimmer --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --ctx 262144 --prompt <LONG_PROMPT>

# 7. --serve Multi-Turn Prefix KV Reuse smoke (verify SWA safety + LoRA-epoch invalidation via POST /v1/lora)
strata-glimmer --serve --model <GLIMMER_GGUF> --drafter <DFLASH2_GGUF> --ctx 262144
# Send turn 1 -> turn 2 (shared prefix) -> POST /v1/lora scale change -> turn 3 (confirm epoch invalidation & exact output)
```

> **Owner Directive (2026-12-17 — Mandatory Practice):** Proactively formalize and prove optimization invariants from first-principle axioms in **Lean 4** (`proofs/lean/StrataOptProofs.lean`, zero `sorry`, zero `axiom`, verified with `~/.elan/bin/lean proofs/lean/StrataOptProofs.lean`) — covering tile bijections, LDS/VGPR budgets, bit-tricks, sorted-merge/mask soundness, sync/barrier protocols, and quantization algebra — before or alongside kernel implementation and debugging.

## Active Priority (2026-12-20): Muse Glimmer 1.5-30B (`IQ3_XXS` + DFlash-2 + LoRAs) on RX 7800 XT (`gfx1101`)

- **Wave 1–5 Landed (`SWAP = (0, 0)`, Lean 4 `88/88 PASS`, `glimmer_test_suite` `115/115`, `strata-glimmer --self-test` `20/20`, CI `8/8`):**
  - Fast incremental build (`bash tools/FAST-BUILD-GLIMMER-LINUX.sh strata-glimmer`): **`1.06s`** (`.hip`) / **`2.77s`** (`.hip` + `.cpp`), model load **`0.88s`**.
  - Plain decode (`4K ctx`, `free = 5,140 MiB`, `VGPR 6–64, SCR = 0 B`, CPU FP32 parity `cosine = 1.00000000`): **`39.73 tok/s`** EN (peak `39.77`, `+47.9%` vs v0) / **`40.54 tok/s`** JA (`+49.7%`, `548 GB/s` on `IQ3_XXS` = 87.9% peak HBM BW); Uncensored LoRA (`F32, r=1`) **`37.09 tok/s`**; Fable 5.1 Coder LoRA (`F16, r=16`) **`31.51 tok/s`**.
- **Immediate Execution Queue (Owner-Approved 2026-12-20, Lean 4 Proofs First + RDNA3 ASM & `lxe/inference-optimization` porting):**
  1. **Step 1 — DFlash-2 + `REPACK16` + Fast LoRA + 256K `Q8_0` Global KV + Desktop App (LANDED — `84.16 tok/s` Code / `77.60 tok/s` Fable LoRA / `58.22 tok/s` 256K+2-LoRA stacked, `SWAP=(0,0)`, Lean 4 `119/119`, `strata-glimmer --serve` live UTF-8 SSE + Desktop `GlimmerLocalCard`):** Next break past the `IQ3_XXS` LDS bank-conflict ceiling (`~250 GB/s` on `s_grid_h2`) via register/DPP/VALU-only dequant or `Q4_K`/`IQ4_XS` quant comparison + overlapped side-stream DFlash-2 context commit + 16-node Zero-Entropy tree verify (`lxe/inference-optimization`) + FlashAttention-2 tiled prefill for 256K long-context prefill.
  2. **Step 2 — Long-Context 256K Prefill & Multi-Turn Prefix KV Reuse:** Add prompt prefix KV reuse in `strata-glimmer --serve` (avoid re-prefilling conversation history on multi-turn Desktop chat!) + tiled FlashAttention-2 prefill for `Q8_0` Global KV so 32K–256K prefill stays fast.

## Highest-priority next action: shorten the build and RX 7800 XT validation loop

**Start here before the next optimization wave.** Reduce the wall-clock time and hands-on effort from a code change to a trustworthy result, so more time goes to development. This changes the order of work, not the throughput, context, or quality targets.

1. **Measure the wait first.** On Ubuntu 24.04.5 / ROCm 10.2 / RX 7800 XT (`gfx1101`, no swap), record clean and incremental build times, model load and warm-up, short smoke, controlled A/B, profiling, and report generation separately. Track edit-to-first-valid-result time (the same small change across repeated runs), full qualification time, GPU occupancy time for the validation job, and hands-on steps. Keep cold and warm timings separate.
2. **Make the common iteration cheap.** Reuse the configured build directory and unchanged dependencies; rebuild only affected targets and preserve a clean-build check. Try compiler caching only where ROCm/HIP correctness and cache hits are verified. Cache validity must include source inputs, compiler/ROCm, flags, and target architecture. Run relevant host tests and Lean 4 checks before using board time; overlap independent host work where it does not disturb GPU timings.
3. **Give the board one repeatable entry point.** Run preflight → focused smoke → paired A/B → report with a recorded commit, binary, model/drafter identity, prompt IDs, context and flags. Reuse model loads or artifacts only where test isolation and reset semantics are preserved; keep cold-start measurements separate. Stop early on invalid runs or mismatches. Keep profiler/trace capture out of timing runs and use it for diagnosis only.
4. **Keep the release gates.** Fast smoke is for screening, not promotion. Before enabling a candidate by default or claiming a gain, run its existing full qualification, including controlled A/B and applicable exact-token/KLD, 32K Needle, long-context and no-swap checks. Compare the old and new loops with the same input and validation scope; report time saved and GPU time freed without counting dropped coverage as a speedup.

### Fast Build & Board Validation Loop (Implemented)

The fast RX 7800 XT (`gfx1101`, ROCm 10.2) edit-to-binary and board validation workflow is now implemented and hardware-free tested, backed by the Wave 3 default-ON live telemetry SSOT (`tools/rx7800xt_telemetry_common.py`, mapped in `docs/TELEMETRY_METRICS_MAP.md`):

- **Opt-in CMake presets & incremental helper**: `engine/CMakePresets.json` (`rx7800xt-fast-incremental`, `rx7800xt-host-fast`) backed by `engine/cmake/FastIncrementalBuild.cmake` (auto-detected `mold`/`lld`, safe `ccache`/`sccache`, split-DWARF, and Ninja compile/link job pools; default builds are untouched).
- **Fast incremental build & cold/warm timing ledger (`./tools/FAST-BUILD-RX7800XT-LINUX.sh` → `tools/rx7800xt_build_loop_timer.py`)**:
  - Reuses persistent `build-rx7800xt-fast` (skips reconfigure when `CMakeCache.txt` + `.strata_cache_key.json` match), auto-detects `Ninja` + `mold`/`lld`, and logs `precheck_s`, `configure_s`, `build_s`, `total_s`, `warm_build`, `cache_mode`, and `ccache`/`sccache` stats to a JSONL timing ledger.
  - Automatically emits `.strata_last_build_meta.json`, `ccache_delta`, `object_files_recompiled`, `target_binary_sizes_bytes`, and `host_peak_rss_mib` so downstream board runs populate `edit_to_first_valid_result_s` automatically without manual `--edit-timestamp` flags.
  - Key flags: `--target <name>` (repeatable target-scoped rebuilds, e.g., `strata`, `hip_pf_cover_test`), `--precheck` (host Nemochonk CTest + Lean 4 gate before GPU time), `--verify-cache-key` (strict ROCm/HIP/target/flag SHA-256 verification; `--no-ccache` to disable), `--clean-check` (isolated clean-build verification without wiping the warm dir), and `--dry-run`.
- **Single-entry board validation loop & Wave 3 Default-ON Live Telemetry (`./tools/RUN-FAST-BOARD-LOOP-LINUX.sh` → `tools/rx7800xt_fast_board_loop.py` + `tools/rx7800xt_telemetry_common.py`)**:
  - Stages: preflight (0-swap & git/binary/model/drafter provenance) → focused smoke → controlled paired A/B (separated cold/warm measurements) → structured JSON + Markdown report.
  - **Default-ON live telemetry (zero GPU perturbation)**: Samples `/sys/class/drm` (AMDGPU sysfs + `hwmon`) and `/proc` at **200 ms** in a background thread **during** every run by default—recording live GPU busy (`mean`/`p95`/`max`), VRAM/GTT peak, edge/junction/mem temperatures, power (W), SCLK/MCLK, fan RPM, swap/`pgmajfault` deltas, and process max RSS—and parses all 5 Strata binary output formats (`strata`, `strata-q4-lite`, `strata-q36`, `strata-nemochonk`, `strata-inkling`) for `ttft_ms`, `prefill_tok_s`, `decode_tok_s`, `tpot_ms`, `mtp_accept_rate`, and `hip_graph_hits`.
  - **Strict timed-run isolation**: Intrusive engine timers (`--stage-timing`, `STRATA_COMMIT_TIMING`, `STRATA_DRAFT_TIMING`, `STRATA_MTP_PROFILE`, `STRATA_IO_STATS`, `STRATA_ROUTE_STATS`, `STRATA_VERIFY_PROFILE`, `STRATA_Q4_PROFILE`) and external profilers (`rocprofv3`, `rocprof`, etc.) are rejected during timed runs and strictly isolated to `--profile-stage` (diagnostic-only).
  - Native screening uses the freshly built `build-rx7800xt-fast/strata` by default. From the repository root, run:
    ```bash
    bash tools/FAST-BUILD-RX7800XT-LINUX.sh --target strata
    bash tools/RUN-FAST-BOARD-LOOP-LINUX.sh --mode smoke --model "$GGUF" --tokens-file "$PROMPT_IDS"
    ```
    For a paired comparison use `--mode ab` (one prompt file per run, up to eight smoke output tokens, then `--max-new` tokens in each measured arm). Use `--context-len` large enough for prompt plus output. DFlash2 needs `--drafter "$PACK"` and common engine flags such as `--extra-args="--spec 5 --mtp-draft-vocab $VOCAB"`; use the same runtime inputs across both arms. `--profile-stage` is separate from timed runs.
  - A native result requires the expected prompt receipt, complete output token IDs, and positive decode throughput. A/B requires comparable matching IDs by default. Build timestamps only come from metadata associated with the selected binary path (or from the explicit timestamp / local edit fallback).
  - **Screening is not release qualification.** Native `--mode qualify` stops before launch until gate orchestration is wired. Use the existing [KLD gate](../tools/verify_kld_gate.py) and [long-context / Needle runner](../tools/BENCH-LONGCTX-RX7800XT-LINUX.sh); preserve all quality, 32K Needle and zero-swap requirements. Mock qualification never counts as board evidence.

## Session 10 Update (2026-12-18) — **Front #4 Wave 1 Landed: 8K Fresh Prefill `4,643.2 → 4,866.41 tok/s` (`-80.9 ms`, `+418 tok/s` vs Session 7 Peak), `native_h11p` VGPR `256 → 144/147` (`IQ2_XXS` Spill `20 → 0`), `gr_write_norm_rs_4s` (`8,224 → 32 B` LDS), `kernel_bf16_n1`, Pipelined QSA Pair & Lean 4 Theorems 57–61 (`78` Proved)**

- **Completed (all `SWAP = (0, 0)`, Linux swap OFF, `0` flat-scratch spills across all kernels via `llvm-readelf`, `hip_pf_cover_test` ALL OK, CI `8/8 PASS`, Lean 4 `v4.37.1` `78 + 12 + 3 PASS` `0 sorry / 0 axiom / 0 warnings`):**
  - **Complete `rocprofv3` + `gfx1101` ISA X-Ray of 8K Fresh Prefill (`1,763.9 ms` clean baseline, `99.0%` GPU busy):**
    - `native_h11p` (`532.6 ms`, only `28.8–29.5 TFLOPS` vs `pfg`'s `65.9 TFLOPS`!) + `moe_combine16` (`30.0 ms`) = `562.6 ms` (31.9%); `pfg` dense WMMA = `501.3 ms` (28.4%); `prompt_attn_wmma_pair` (`199.3 ms`, only `12.1 TFLOPS`!); HC residual (`gr_write_norm_rs` `115.2 ms` + `gr_upmix_v2` `71.9 ms` = `187.1 ms`); GDN prefill (`gdn_wmma_scan` `76.4 ms` on only 32/60 CUs + `conv_l2` `26.7 ms` + `ab` `13.2 ms`); `rocblas_gemvt` (`34.8 ms` JIT gap + `5.3 ms` GPU = `40.1 ms`!).
  - **5 Lean-4-Proved Wave 1 Kernel Overhauls (Theorems 57–61):**
    1. **`pfg::kernel_bf16_n1`** (`STRATA_PF_BF16_N1` default ON, `VGPR=21, SCR=0`): eliminates `rocblas_gemvt_kernel` (`34.8 ms` JIT + `5.3 ms` GPU) on `shared_expert_gate`.
    2. **`gr_write_norm_rs_4s_kernel`** (`STRATA_PF_GR_WRITE_4S` default ON, `VGPR=56, LDS=32 B` vs `8,224 B`, `SCR=0`): 1 block/token across all `HC=4` streams (`4×` less `bo` traffic, single barrier, register `ss` reduction).
    3. **`pfg::kernel_hcdown_silu`** (`VGPR 224 → 209, SCR=0`): ping-pong LDS barrier scheduling (`pfg::kernel_bk64` `b_nxt` spilled `12 B` at `256` VGPRs → reverted immediately to `VGPR=250, SCR=0`).
    4. **`prompt_attn_wmma_pair_kernel`** (`VGPR=233, SCR=0`): split-phase software pipeline (`fetch_v(cur)` overlapped with `QK`+softmax; `fetch_k(next)` overlapped with `V` DPP transpose + `PV` WMMA on both dense and sparse paths).
    5. **`native_h11p_kernel`** (`moe_fused_iq_hip_h11p.cuh`): ping-pong `A0/A1 + B_cur/B_nxt` + `__builtin_amdgcn_sched_barrier(0)` eliminates LLVM's 32-`ds_load` (`178`-VGPR) hoisting burst: **`IQ3_XXS GU 256→147` VGPRs, `Down 248→144` VGPRs, `IQ2_XXS GU 256→157` VGPRs & `SCR 20→0`!!**
  - **Measured Smoke Verification (`fresh8.ids`, `--no-prefill-borrow`, `SWAP=(0,0)`):** `1,763.9 ms` (`4,643.22 tok/s`) → **`1,683.0 ms` (`4,866.41 tok/s`, `-80.9 ms` / `+4.81%`, `+418.2 tok/s` vs Session 7 peak!)**, 8/8 greedy tokens bit-identical (`247327 52122 177474 96284 149063 105242 178498 14876`).
  - See [Session 10 ledger](RX7800XT_MEASURED_LEDGER.md#2026-12-18-session-10--front-4-wave-1-8k-fresh-prefill-isa--architectural-overhaul-46432--486641-toks--809-ms-418-toks-vs-session-7-peak-native_h11p--109-vgprs--iq2_xxs-0-spill-gr_write_norm_rs_4s-8224--32-b-lds-kernel_bf16_n1-pipelined-qsa-pair--lean-4-theorems-5761-78-proved).
- **Immediate Next Queue (Start Here Next Session — Front #4 Wave 2 `4,866 → 12,000 tok/s`, Lean 4 Proofs First):**
  1. **Wave 1 Full Qualification & `rocprofv3` Delta Check:** Run 3-run alternating A/B on `fresh8.ids`, `verify_kld_gate.py` (`ja.ids`/`code.ids`/`fresh8.ids`, gate `KLD <= 0.006`), **32K Needle `3/3`**, and fresh `rocprofv3` kernel breakdown of the `1,683 ms` binary to confirm exact per-kernel deltas!
  2. **Wave 2A — `native_h11p_v2` Breakthrough (`532.6 ms → ~280–340 ms`, Target `-190..250 ms`!):**
     - **Immediate Free Test (`0` code edits needed first!):** Now that `native_h11p` dropped from `256 → 144..157` VGPRs (`0` spills!), test **`STRATA_PF_H11P_B_SHORT=0`** (which overlaps `B` global loads `b0..b3` 100% with the 32 WMMAs without spilling!) and verify `llvm-readelf` `SCR=0`!
     - **Architectural Overhaul (with Lean 4 Proofs + RDNA3 Inline ASM):**
       - Double-buffered `BK=32` (`wt[2][128][40] + bt[2][128][40] = 40,960 B` — fits in SAME LDS budget, cuts **2 `s_barrier`s → 1 `s_barrier` per K-stage**, and lets `put(raw)` + `B` store write into `buf ^ 1`!).
       - **`NW_ROWS = 64, TP = 256` (`2` M-waves × `4` N-waves)** for heavy experts (`nrows > 128`): cuts IQ3/IQ2 dequantization VALU work **IN HALF** (`16` weights/thread vs `32`) while keeping identical `acc[2][4]` (`64` VGPRs) & `32` WMMAs/wave!
       - **Fuse `moe_combine16` (`30.0 ms`)** or atomic-free scatter into `native_h11p` Down epilogue.
  3. **Wave 2B — `prompt_attn_wmma_pair_v2` Breakthrough (`199.3 ms → ~90–120 ms`, Target `-80..110 ms`!):**
     - Parallelize sparse 2-pointer merge (or fast-path identical `ids0 == ids1` blocks, which cover `80–95%` of adjacent queries!), test `WCH = 64` (halving barriers & softmax passes), and reduce `VGPR 233 → <= 160` (`4` WGs/CU) via RDNA3 inline-ASM `v_perm_b32`/`v_wmma`.
  4. **Wave 2C — HC Prefill Residual `R` (`187.1 ms → ~75–100 ms`) + Dense `pfg` (`501 ms → ~420 ms`) + 60-CU Fused GDN Scan (`76.4 ms → ~40 ms`):**
     - Experimentally screen **FP16 Prefill Residual `R`** (`268 → 134 MiB`, halving HBM traffic of BOTH `gr_write_norm_rs_4s` AND `gr_upmix_v2`, strictly gated by `KLD <= 0.006` + Needle `3/3` + 18-task `GOLD >= 16/18`!).
     - Fuse GDN `in_proj_qkv` (`8192`) + `in_proj_z` (`4096`) into a single `N = 12,288` GEMM (fixing `in_proj_z`'s `39.8 TFLOPS` drop and reading `X` once instead of twice!).
     - Fuse `gdn_out_norm` into 2-split `gdn_wmma_scan_split_kernel` (`64` blocks on `60` CUs instead of `32` blocks leaving 47% of GPU idle!).
  5. **Fronts #5–#6 (After Prefill Wave 2):** Break-bandwidth decode (`118.5 → 260 plain`, `224.8–234.7 → 1,000 spec`) & Headless iGPU (`15872 MiB`) + `M2_248K` (`+670 MiB` total → `1M` ALL-RESIDENT `10,240/10,240`).

## Session 9 Update (2026-12-18) — **Fronts #1–#3 Landed: DFlash2 2-Bit Screened Draft Head (`+104..158 MiB` VRAM, `-0.17 ms/r`, GTT Eviction Eliminated), PLE `mmap + row-cache` (`10×–19×` Host Cut), `rdna_kq_fused_kernel` (`T=2..8` QKV+Z Fusion), `native_gu_fused_n64_kernel` (`58–63` VGPRs) → `118.51` Plain / `219.93–224.76` DF2 Code (`14.36 ms/r` Peak!) / `177.96` DF2 JA / `143.90` 32K Needle `3/3 PASS` & Lean 4 Theorems 52–56 (`73` Proved)**

- **Completed (all `SWAP = (0, 0)`, Linux swap OFF, `0` flat-scratch spills, Lean 4 `v4.37.1` `73 + 12 + 3` PASS, `hip_swift_session7_ab` 1/1 PASS `0.28s`, CI 8/8 PASS):**
  - **Front #1 — DFlash2 2-Bit Screened Draft Head (`STRATA_DF2_HEAD_SCREEN_2BIT=1|2`, `STRATA_DF2_HEAD_SCREEN_K=64|128|256`, Lean Theorems 52–54):**
    - Mode 1 (`=1`, pruned `95K`, `52.5 MiB < 64 MiB` MALL) cuts draft head `0.488 → 0.317 ms/r` (`K=256`) / `0.258 ms/r` (`K=64`), DFlash2 wall `1.769 → 1.599 ms/r`, reclaims **`+104 MiB` VRAM**, eliminates the `RadixArk Q8` AMDGPU GTT eviction cliff, and beats exact Q6_K on `Agent Q4+BF16sel` (`224.76` med / `225.63` peak, **`14.42 ms/r` med / `14.36 ms/r` peak**, `free=1,566 MiB`, 3/3 bit-exact `51db8196917e`).
    - Mode 2 (`=2`, zero-weight reuse of `NativeHead` `248K` 2-bit screen) reclaims **`+158 MiB` VRAM** (`0.2 MiB` scratch, full `248,320` vocab). Updated `df2_head_bytes()` in `generate.cpp`.
  - **Front #2 — PLE `mmap + row-cache 262144` + `STRATA_ONE_TOKEN_COMMIT=1`:** Cut `verify window: host` `0.395 → 0.021 ms/r` (Plain `T=1`) and `0.701 → 0.049–0.069 ms/r` (DFlash2) with strict `SWAP = (0, 0)` under `MemorySwapMax=0`.
  - **Front #3 — `STRATA_RDNA_KQ_FUSED=1` (Lean Theorem 56) & `STRATA_GU_FUSED_N64=1` (Lean Theorem 55):**
    - `rdna_kq_fused_kernel` (`66–104` VGPRs, `scr=0`, `lds=0`, `ΔKLD=0`) fuses `QKV+Z` and `Q+K+V` at `T=2..8` (`+0.43%` Code `14.82→14.76 ms/r`, `+0.42%` JA `12.68→12.63 ms/r`, 100% bit-exact).
    - `native_gu_fused_n64_kernel` cuts VGPRs `196–208 → 58–63` (`scr=0`, `ΔKLD=0`, Plain `T=1` Code `118.51` med / `118.57` peak), proving `native_gu_fused` is HBM-bandwidth saturated.
  - **Verified Records (`10,240/10,240`, `SWAP=(0,0)`):** Plain `T=1` **`118.51` Code / `118.42` JA** (`8.44 ms/r`, 3/3 exact); DF2 `RadixArk Q8` Code **`219.93 tok/s`** (`14.73 ms/r`, 3/3 exact `144687745b03`); DF2 `Agent Q4+BF16sel` Code **`224.76 tok/s`** (peak `225.63`, **`14.42 ms/r`**, 3/3 exact); DF2 `Agent Q4` JA **`177.96 tok/s`** (`12.62 ms/r`, 3/3 exact); **32K Needle `3/3 PASS`** at **`143.90 tok/s`** (`16.47 ms/r`, exact `dd47845c8bde`).
  - **Rejected & Reverted:** `head_screen_2bit_p1` row prefetch (`+6` VGPRs), `bf16_f32_mmvf_w32` (`-2.94%/-3.35%` T=1, `+0.08 ms/r` DF2), standalone `STRATA_GDN_COMMIT_FACTORS=1` (`-0.99%`), `STRATA_PLE_FUSED_WAIT_COPY=1` (`-0.59%`).
  - See [Session 9 ledger](RX7800XT_MEASURED_LEDGER.md#2026-12-18-session-9--boundary-breaking-fronts-13-dflash2-2-bit-screened-draft-head-104158-mib-vram--017-msr-drafter-ple-mmap--row-cache-host-0701--00210069-msr-rdna_kq_fused_kernel-t28-qkvz-fusion-native_gu_fused_n64_kernel-196208--5863-vgprs--lean-4-theorems-5256-73-proved).
- **Immediate Next Queue (driving toward `260 plain / 1,000 spec / 12,000 8K prefill / 1M all-resident` + coequal quality):**
  1. **Front #4 — Track 1 Wave 2: 8K Fresh Prefill (`4,448 → 12,000 tok/s`) & Long-Context Prefill (`1,522 → 4,000+ tok/s` at 1M):** Fresh `rocprofv3` profile of `native_h11p` (`~520 ms`), `pfg::kernel_bk64` (`~374 ms`), `prompt_attn_wmma_pair` (`~193 ms`), `gr_write_norm_rs` (`~116 ms`).
  2. **Break-Bandwidth Decode Overhaul (`118.5 → 260 plain`, `234.7 → 1,000 spec`):**
     - **Data-Volume Reduction (Principle #7):** Active `T=1` weight reads (`~3.73 GiB`) impose a `155.8 tok/s` hardware ceiling at `624 GB/s`; explore lower-bit HC weights (`800 MiB` BF16 → Q4/Q8 `200–400 MiB` under strict KLD `<= 0.006` + 18-task `GOLD >= 16/18` gate) and eliminate remaining `~2.0 ms/tok` non-HBM overhead.
     - **Higher-Acceptance Speculative Drafter (`tpr 3.3–3.75 → 6–10+`, Principle #4):** Evaluate tree/multi-branch DFlash2 drafting, higher `--draft-cap 8` with `M1/M2` 2-bit draft head, and self-distilled Heretic-matched drafter training.
  3. **Headless iGPU (`15872 MiB`) + `1M` All-Resident (`10,240/10,240`):** Combine `STRATA_DF2_HEAD_SCREEN_2BIT=2` (`+158 MiB`) + headless iGPU (`+512 MiB`) = **`+670 MiB`** to close the `542 MiB` gap and fit `1,048,576`-token context with `10,240/10,240` ALL-RESIDENT experts!

## Session 8 Update (2026-12-18) — **Native `1M` (`1,048,576`) Context `Needle 3/3 PASS` (`0-SSD PASS`), Plain `T=1` New Record (`118.20/118.33 tok/s`, `8.45 ms/r`, `+166 MiB` VRAM, Bit-Exact), Board Gates (`16/16` + NemoChonk `3/3`), Citron & QSA Page Scan A/B, & Lean 4 Theorems 46–51 (`68` Proved)**

- **Completed (all `SWAP = (0, 0)`, Linux swap OFF, Lean 4 `v4.37.1` 68+12+3 theorems PASS `0 sorry / 0 axiom`, CI 8/8 PASS):**
  - **Board Gates:** `hip_swift_session7_ab` **16/16 PASS (`0.27s`)**; NemoChonk Nano model-free HIP fixtures (`nemochonk_board_router`, `gdp`, `dsa`) **3/3 PASS (`0.15s`)** on RX 7800 XT (`gfx1101`).
  - **Unmeasured `8eaa4c500` Ports A/B:**
    - `STRATA_DF2_PLE_BLOCK_READAHEAD=1`: neutral on warm RAM (`+0.08%` Code / `+0.18%` JA, exact) — keep OFF.
    - `STRATA_DF2_CITRON_WINDOW_MS` (calibrated on `cal.ids`, active via `--adapt-swaps 0`): neutral (`-0.20%` Code / `+0.27%` JA, `shortened=2`, exact) — keep opt-in OFF.
    - **`STRATA_SWIFT_VERIFY_QSA_PAGE_SCAN=1`** (`96K` streamed KV, `Needle 3/3 PASS`, exact `35df6abc2432`): **`+0.55%` (`128.63→129.34`)** at `--kv-resident 16384` and **`+0.74%` (`127.89→128.84`)** at `16448` — **ADOPT opt-in** for streamed long-context!
  - **Track 2B Bit-Exact Decode Wins (Roofline `rocprofv3`-driven, `0` spills, `ΔKLD=0`, Lean 4 Theorems 48/49/51):**
    - Added `STRATA_ROUTER_8WAVE=1` (`router_top10.cu`, 8-wave parallel bit-exact FP64 `exp`, `vgpr=31`), `STRATA_GR_EXACT_UP_PREFETCH=1` (`rdna_gr.cu`, double-buffered `ntload2` in Compact Exact-Q8 Up), `STRATA_GR_128_BLOCKS=1` (`T==1` 128-block 1-wave Up), and `native_down_lds_n16` `cn==2` register cache (`iq_kernels_lds_fused.cuh`, `vgpr=61`).
    - **Plain `T=1` 3-Run Medians (100% Bit-Exact, `free=2,134 MiB`):** Code **`118.20 tok/s`** (peak `118.46`, `8.46 ms/r`), JA **`118.33 tok/s`** (peak `118.49`, `8.45 ms/r`) — **NEW ALL-TIME PLAIN `T=1` RECORDS**.
    - Opt-in `STRATA_KQ_USE_DS_Y=1` (Lean 4 Theorem 50, `Q8_1::ds.y`): `-0.13 to -0.25 ms/r` on `Q4_K`/`Q5_K`, non-exact vs integer `s2`, kept default OFF pending KLD/18-task gate. Rejected & reverted: `rdna_kq_rows2`, `rdna_q6k_rows2`, `STRATA_GR_T6_XS_F16`, `48k` draft vocab on DFlash2.
  - **Track 3 — Native `1,048,576`-Token (`1M`) Context Milestone (`Needle 3/3 PASS` across ALL 5 Tiers, `SWAP=(0,0)`):**
    - **`96K`** (`128K` ctx, `10,240` all-resident + `kvres=16384` + `PS=1`): pf `2,477.4`, dec **`137.76 tok/s`** (`+23.7%` vs Win11 `111.35`), **`3/3 PASS`**, `free=1,444 MiB`.
    - **`192K`** (`256K` ctx): pf `2,217.2`, dec **`107.92 tok/s`** (`+12.0%` vs Win11 `96.39`), **`3/3 PASS`**, `free=2,194 MiB`.
    - **`256K`** (`270K` ctx): pf `2,123.3`, dec **`91.97 tok/s`**, **`3/3 PASS`**, `free=2,378 MiB`.
    - **`512K`** (`540K` ctx): pf **`1,845.5`**, dec **`100.22 tok/s`**, **`3/3 PASS`**, `free=2,202 MiB`.
    - **Native `1M`** (`1,048,512` tok / `1,048,576` ctx): pf **`1,522.1 tok/s`** (`TTFT 693.46s`), dec **`62.64 tok/s`**, **`3/3 PASS`** (`TQ-81736、OX-49215、SZ-63084`), **`free=2,218 MiB`**, **`SWAP=(0, 0)`**!
  - See [Session 8 ledger](RX7800XT_MEASURED_LEDGER.md#2026-12-18-session-8--board-gates-hip_swift_session7_ab-1616--nemochonk-33-citron-dflash2-ab-track-2b-bit-exact-decode-1182011833-toks-plain-t1--native-1m-1048576-context-needle-33-pass-0-ssd-pass).
- **Immediate Next Queue (driving toward `260 plain / 1,000 spec / 12,000 8K prefill` + coequal quality, applying the 10 Structural Principles & Lean 4 first):**
  1. **Break-Boundary Decode Overhaul (`118.3 → 260 plain`, `234.7 → 1,000 spec`):**
     - **DFlash2 2-Bit Screened Draft Head (Principle #7):** Replace `95K` `Q6_K` `dhead_` (`160 MiB/r`, `432 us/r`, `152.7 MiB` VRAM) with `head_screen_2bit` (`52 MiB/r` or reuse `248K` 2-bit screen at `0` extra VRAM + full 248K vocab!).
     - **Eliminate `gdn_fused_commit_kernel` (`191–206 us/r`, `126 MiB` R+W/r) & `wait_flag_ge_kernel` (`264 us/r`) & `1.5–2.2 ms/r` GPU Idle Gap (Principles #1, #2, #8):** In-place GDN state update for `T=1` (zero rollback needed) and ping-pong state pointers / async PLE overlap for `T>1`.
     - **Cut `native_gu_fused<21>/<22>` VGPR (`200/208 → <=128`, `1,837 us/r`) & `bf16_f32_mmvf` (`101 calls/r` launch fusion, `433–801 us/r`) + `kq_dense` (`3,032 us/r`, `T=4..6` dense QKV+Z fusion + KLD gate on `STRATA_KQ_USE_DS_Y=1`).**
     - **Self-Distilled / Higher-Acceptance Drafter (`tpr 3.75 → 6–8+`, Principle #4):** Necessary to cross `400–1,000 tok/s` speculative decode.
  2. **Track 1 Wave 2 — 8K Fresh Prefill (`4,448 → 12,000 tok/s`) & Long-Context Prefill (`1,522 → 4,000+ tok/s` at 1M):** Fresh `rocprofv3` profile of `bffe2e31a+` targeting `native_h11p` (`~520 ms`), `pfg::kernel_bk64` (`~374 ms`), `prompt_attn_wmma_pair` (`~193 ms`), `gr_write_norm_rs` (`~116 ms`), plus long-context `O(N^2)` QSA indexer acceleration.
  3. **Headless iGPU (`15872 MiB`):** Reclaim `+512 MiB` display VRAM so `1M` context fits `~10,240` ALL-RESIDENT experts and `--serve` fits `RadixArk Q8` all-resident.

## Session 7 Update (2026-12-17) — **Track 1 8K Prefill Overhaul (`4,413.10` med / `4,448.23` peak tok/s wall, `4,703.2` / `4,742.9` chunk, `+16.6%`–`+24.1%`), Hybrid DFlash2 `Agent Q4+BF16sel` (`233.78 tok/s` Code, `+20.5 tok/s` & `+238 MiB` VRAM), & Lean 4 Formal Proofs 23–28 (`28/28 PASS`)**

- **Completed (all `SWAP: 0 0`, Lean 4 28/28 theorems PASS `0 sorry / 0 axiom`, CI 8/8 PASS):**
  - **Track 1 — 8K Fresh Prefill Kernel Overhaul (committed `6047d2333` + `n_q >= 256` guard):**
    - **Wave P1 (`pfg::kernel_bf16_bk64` + `pfg::kernel_gdn_ab_wmma`, `STRATA_PF_BF16_WMMA`, default ON):** Replaced slow rocBLAS `MT64x32x8` (~7.4 TFLOPS, `125.83 ms` → `~30.8 ms`) and scalar `narrow_gsu3<2048,64>` (`21.98 → 11.85 ms`) with RDNA3 BF16 WMMA (`gemm_bf16_parity`: 0 failures, `rel = 9.9e-7..2.67e-5`, **4.8×–6.4× faster** than rocBLAS). Also optimized `pfg::kernel_bk64` `store_acc_grid` & `b0..b3` interleaving (`389.7 → 373.6 ms`, `hip_pf_cover_test` FP16 100% PASS).
    - **Wave P2 (`native_h11p_kernel` `BSHORT` under `D16` + vectorized `uint4` `D16` epilogue):** Decoupled `b_try` from `!d16_h` (`moe_fused_iq_api.cuh`, keeping `IQ2_XXS` `GU` off `BSHORT`) and folded `D16` epilogue via `permlanex16` (`-15 ms`, `0` spills, `hip_prefill_h11p_products_parity` 12/12 exact).
    - **Wave P3 (`gr_upmix_v2_kernel` + NT `gr_write_norm_rs_kernel`, `STRATA_PF_GR_UPMIX_V2`, default ON):** `64×32` `BK=64` LDS-staged (`27 KiB`, `2 WG/CU`, `VGPR=176, scr=0`) with `__builtin_nontemporal_load`/`store` on 256 MiB `R`, cutting `gr_upmix` **`172.42 → 71.58 ms` (`2.41×` faster!)** and `gr_write_norm_rs` `124.98 → 116.02 ms` (`hip_prefill_gr_write_norm_parity` bit-identical).
    - **Wave P4 (`prompt_attn_wmma_pair_kernel` + bit-exact `i8_to_h` `v_perm_b32+v_pk_add_f16`, `STRATA_PA_PAIR`, `n_q >= 256`):** Packs 2 consecutive queries (`16` rows = 100% WMMA M-utilization) with Lean-4-proven 4-cell sorted union merge (`-60.1 ms` on 8K QSA). Direct `PAIR=0` vs `PAIR=1` differential test (`nq = 43..8191`, dense+sparse, gated=0/1, pad=0/64): `max_diff = 0.015625` (exact 1 ULP of FP16 at scale 31.4); `n_q >= 256` keeps short prompts `< 256` tokens `ΔKLD = 0.000000` bit-exact.
    - **Measured Prefill Gains:** 8K fresh prefill (`fresh8.ids`, `0` streamed) jumped `3,783.5 → 4,413.10` median (peak **`4,448.23 tok/s`** wall / **`4,703.2`–`4,742.9 tok/s`** chunk, **`+16.6%`–`+17.8%`**); under `--expert-cache 10240 --resident-experts` slot-lending (`2,225` DMA experts, 16K ctx) jumped `3,240.56 → 4,021.97 tok/s` wall (**`+24.1%`**, `4,259.6` chunk **`+25.5%`**); **32K Needle `3/3 PASS` (`TQ-81736`, `OX-49215`, `SZ-63084`)** verified by full tokenizer decode; `SWAP_DELTA = 0`.
  - **Track 2A — Hybrid `Q4_0 layers + BF16 selector` DFlash2 Packs (`387 MiB`, `-128 MiB` vs Q8):**
    - Packed `~/models/heretic-iq3xxs/dflash2-q4-selbf16.df2p` and `dflash2-agent-q4-selbf16.df2p` (`terminal/tools/dflash2_pack.py --q4_0`).
    - **`dflash2-agent-q4-selbf16.df2p` Code 3-Run Median (`cap6`, `1,604 MiB` free VRAM):** **`233.78 tok/s`** (peak **`233.80`**, `tpr=3.56`, `74.2%` acc, `15.21 ms/r`, **`+20.5 tok/s` / `+9.6%`** over `Agent Q4` `213.27` while saving **`+238 MiB`** free VRAM vs `RadixArk Q8` `1,366 MiB`!). JA: `164.89 tok/s` (`Agent Q4` remains best on JA at `187.39`).
    - **`dflash2-q4-selbf16.df2p`:** Code `222.39` / JA `169.77` (`RadixArk` benefits from Q8 transformer layers as well as BF16 selector).
  - **Track 2B Diagnostic Finding (reverted cleanly before commit):** Replacing `wv4[2][4]` 8-way upfront `ntload` in `rdna_gr_bf16_fused` Phase 1 with 2-deep streaming-`q` regressed Plain `T=1` (`115.84 → 112.98 tok/s`) because `T=1` needs full 8-way MLP (`4` `q`-steps in flight) to hide GDDR6 latency. Keep upfront `wv4[2][4]` for `T <= 4`, and test `rdna_kq_rows2_kernel` (`1,485 us/r` target) and `native_down_lds_n16` `cn==2` register caching **in isolation** next!
  - **Lean 4 Formal Verification (`proofs/lean/StrataOptProofs.lean`, Theorems 23–28):** Formally proved `i8_to_h` FP16 bit-trick exactness, QSA pair 4-cell sorted-union soundness (`sep0 && sep1`) & 64-int LDS window safety, `both_dense` chunk bitmask exactness, `kernel_bf16_bk64` / `gr_upmix_v2` tile bijections & LDS budgets, and `n_q >= 256` pairing bijection.
  - See [Session 7 ledger](RX7800XT_MEASURED_LEDGER.md#2026-12-17-session-7--track-1-prefill-kernel-overhaul-441310-med--444823-peak-toks-wall-47429-chunk-32k-needle-33-hybrid-dflash2-agent-q4bf16sel-23378-toks-code-238-mib-vram--lean-4-proofs-2328).
- **実機のカーネル確認:** [Swift Session 7の実機ゲート](research/SWIFT_SESSION7_BOARD_GATE.md)でBF16 PFG、FP16 BK32/BK64、GDN A/Bをモデルなしで確認できます。
- **Immediate Resume Queue (driving toward `260 plain / 1,000 spec / 12,000 8K prefill / 1M ctx` + coequal quality, with Lean 4 formal proofs upfront):**
  1. **Track 2B — Isolated Pure-GPU Decode Kernel Overhaul (`115.84 → 260 plain` / `15.2 → <11 ms/r` at `T=6`):**
     - Isolate & A/B **`rdna_kq_rows2_kernel`** (2 rows/warp on `Q4_K`/`Q5_K`/`IQ4_XS`/`IQ3_S` for `NC >= 2`, Lean 4 proof of row-pair coverage & `s2` sharing first!).
     - Isolate & A/B **`native_down_lds_n16_kernel`** (`cn==2` register-cached activation + `native_gu_fused<21>` `970.6 us/r` audit).
     - Test **FP16 `smem.down.xs[T][H]`** specifically for `T >= 5` in `rdna_gr_bf16_fused` (cuts LDS `24,768 → 12,480 B`, lifting `48 → 72` co-resident blocks while keeping `T <= 4` untouched & bit-exact; gate with `verify_kld_gate.py <= 0.001`).
  2. **Track 3 — Long-Context Scaling (`96K / 192K / 256K → 1M` Native Context) + Needle `3/3`:** Measure `96K`, `192K`, `256K`, `512K`, `1M` prefill/late-decode/VRAM/Needle `3/3` under strict `0-SSD PASS` (`MemorySwapMax=0`, `SWAP: 0 0`) with `--kv int8` + `--kv-resident`/`--kv-grow`.
  3. **Track 1 Next Wave (`4,448 → 12,000 tok/s` 8K Prefill):** Fresh `rocprofv3` profile of `6047d2333+` to target remaining `native_h11p` (`~520 ms`), `pfg::kernel_bk64` (`~374 ms`), `prompt_attn_wmma_pair` (`~193 ms`), and `gr_write_norm_rs` (`~116 ms`), plus eliminate slot-lending DMA overhead on `--expert-cache 10240`.
  4. **Headless iGPU (`15872 MiB`):** Reclaim `+512 MiB` display VRAM for `10,240/10,240` ALL-RESIDENT `--serve` with `RadixArk Q8` and higher long-context KV residency.

## Session 6B Update (2026-12-17) — **`234.73 tok/s` Code (`RadixArk Q8`) / `187.39 tok/s` JA (`dari-ai Agent Q4`) / `154.74 tok/s` 32K Needle (`BE`) / `16/18 GOLD` (`ja_score 98.3`, `20.70s` / `175.7 tok/s` End-to-End via `--serve`)**

- **Completed (all `SWAP: 0 0`, Lean 4 22/22 PASS, CI 8/8 PASS):**
  - Wired explicit Swift Qwen4 DFlash2 packs in `terminal/strata_control/drafting.py` and enabled `STRATA_HC_MTP_COMPACT_Q8=1` (`-150 MiB` VRAM) for single-request `--serve` in `engine/src/program/generate.cpp:6184`.
  - Downloaded & packed `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` (`Q4`/`Q8`) and `BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2` (`Q4`), plus tested `RadixArk` `Q8` vs `Q8-selq4` vs `Q4`:
    - **Code 3-Run Median (`RadixArk Q8`, `dflash2-q8.df2p`, `cap6`, `10,240/10,240`)**: **`234.73 tok/s`** (peak **`235.45`**, `tpr=3.75`, `1,366 MiB` free, **`+45.8%`** vs Win11 `161.03`), **32K Needle 3/3 PASS**, **18-Task `16/18 GOLD` (`ja_score=98.3` vs `93.3` base, `20.70s` / `175.7 tok/s` end-to-end = `+57.6%` vs base)**.
    - **JA 3-Run Median (`dari-ai Agent Q4`, `dflash2-agent-q4.df2p`, `cap6`, `10,240/10,240`)**: **`187.39 tok/s`** (peak **`187.74`**, `12.86 ms/r`, `tpr=2.42`, `1,668 MiB` free, **`+48.2%`** vs Win11 `126.42`), **32K Needle 3/3 PASS**, **18-Task `16/18 GOLD` (`ja_score=96.7`, `21.06s`)**.
    - **32K Needle Decode Record (`BlackwellBoy BE Q4`)**: **`154.74 tok/s`** (`3/3 PASS`, exact `dd47845c8bde`), **rejected for general use** because 18-task quality dropped to `15/18` (`ja_01_tech_rdna3`).
    - **Selector Precision Rule:** `--q4_0-selector` dropped Code acceptance (`3.75 → 3.29`, `-20.8 tok/s`) and 18-task pass (`16/18 → 15/18`); prefer **BF16 selector codebooks** for quality & acceptance.
  - See [Session 6B ledger](RX7800XT_MEASURED_LEDGER.md#2026-12-17-session-6b--community-dflash2-drafter-campaign-radixark-q8-dari-ai-agent-q4q8-blackwellboy-be-serveserverpy-swift-dflash2----serve-compact-q8-hc-up--23473-toks-code--18739-toks-ja--15474-toks-32k-needle--1618-gold-ja_score-983-1757-toks-end-to-end).
- **Immediate Next Queue (driving toward `260 plain / 1,000 spec / 12,000 8K prefill / 1M ctx` + coequal quality):**
  1. **8K Fresh Prefill Overhaul (`3,783.5 → 12,000 tok/s`):** Attack `native_h11p` (`494.5 ms`), `pfg::kernel_bk64` (`385.7 ms`), `gr_upmix+norm+hcdown` (`378.0 ms`), and `prompt_attn_wmma` (`250.8 ms`).
  2. **Pure-GPU Decode Overhaul (`115.84 → 260 plain` / `15.4 → <11 ms/r` at `T=6`):** Attack `native_gu_fused<21>` + `down_lds<21>` (`1,840 us/r`), `rdna_kq_kernel` (`1,485 us/r`), `rdna_gr_bf16_fused<6>` (`1,420 us/r`), plus test `Q4_0 layers + BF16 selector` DFlash2 hybrid pack (`RadixArk` & `Agent`).
  3. **Headless iGPU (`15872 MiB`) & Native 1M Context:** Reclaim `+512 MiB` display VRAM (allowing `RadixArk Q8` to fit `10,240/10,240` ALL-RESIDENT even in `--serve`!) and verify 96K / 192K / 256K → 1M Needle 3/3.

## Session 6 Update (2026-12-17) — **`226.83 tok/s` (peak `230.27`) Code / `174.30 tok/s` (peak `177.91`) JA** on DFlash2 Q4 `cap6`, **`194.74` / `167.85` MTP** (`12.18–12.27 ms/r`), **`115.84` Plain T=1**, **`3,783.5` 8K Prefill**, **32K Needle 3/3 PASS**, **18-Task `16/18 GOLD`**

- **Completed (Lean 4 22/22 PASS, CI 8/8 PASS, `SWAP: 0 0`, `10,240/10,240` ALL-RESIDENT, `PCIe 0.00/L`):**
  - Fixed two ROCm 10.2 build blockers from R56–R60 (`verify_record.inl:619`, `prefill_init.inl:661`).
  - Restored aligned `__builtin_nontemporal_load` in `rdna_gr.cu`, `mtp_q4_packed.cuh`, `head_screen_2bit.cu`, and `dflash2_kernels.cuh` (eliminating the `+174–310 us/r` R44–R51 MALL-thrash regression and speeding up DFlash2 `gemm4_rows_kernel` `-26.4%`).
  - Fixed `head_screen_2bit` dispatch limit `HT <= 6` → `HT <= 8` (`verify_record_post.inl:512`), eliminating the `6,951.6 us/r` PCIe fallback cliff (`DF2 cap8` Code jumped `147.05 → 208.74 tok/s`, `+41.9%`).
  - Extended `STRATA_HC_MTP_COMPACT_Q8=1` (`-150 MiB` net VRAM, `ΔKLD=0`) to DFlash2 (`generate_cli.hpp:268`) and fused `rdna_gr_bf16_fused` across `T=1..6` (`72` blocks for `T<=5`, `48` blocks for `T=6`), setting new records across Plain `T=1` (`115.84 / 115.52 tok/s`, `2,128 MiB` free), MTP (`194.74 / 167.85 tok/s`, `12.18–12.27 ms/r`, `1,458 MiB` free), DFlash2 `cap6` (**`226.83` median / `230.27` peak Code**, **`174.30` median / `177.91` peak JA**, `1,668 MiB` free), 32K Needle 3/3 (`136.38` MTP / `135.59` DF2, `3/3 PASS`), 8K Fresh Prefill (`3,783.5 tok/s`, chunk `3,992.4`), and 18-Task Quality (`16/18 GOLD`, `ja_score=96.7`).
  - Screened & rejected (keep OFF): `STRATA_HC_EXACT_Q8_FUSED=1` (Exact-Q8 Down VALU-bound), `STRATA_MMVQ_NT_WEIGHTS=1`, `STRATA_GDN_STATE_VEC4=1`, `STRATA_HEAD_SCREEN_WAVE_RESCORE/WAVE_PICK/X_CACHE=1`, `STRATA_DF2_GEMM_TC=1`, `STRATA_PLE_BATCH_PREFETCH=1`, `STRATA_VERIFY_EARLY_PLE_FLAG=1`.
  - See [Session 6 ledger](RX7800XT_MEASURED_LEDGER.md#2026-12-17-session-6--head-33e1e530b-build-fixes-nt-streaming-load-recovery-head_screen_2bit-t--8--t16-fused-compact-exact-q8-hc-up--22683-toks-peak-23027-code--17430-toks-peak-17791-ja-on-dflash2-q4-linux-display-15360-mib-compute).
- **Immediate Next Queue (driving toward `260 plain / 1,000 spec / 12,000 8K prefill / 1M ctx` + coequal quality):**
  1. **Heretic/Agent-Matched DFlash2 Drafters (`300–450+ tok/s`):** Download & convert `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` and `BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2` (`terminal/tools/dflash2_pack.py --q4_0 --q4_0-selector`) to lift acceptance from `3.60 → 5.0+ tok/rnd` on `cap6`/`cap8`, and enable DFlash2 in `terminal/serve/server.py` for Swift Qwen4.
  2. **8K Fresh Prefill (`3,783.5 → 12,000 tok/s`):** Attack the `rocprofv3`-proven top-4 prefill bottlenecks: `native_h11p_kernel` (`494.5 ms`, `23.9%`), `pfg::kernel_bk64` (`385.7 ms`, `18.6%`), `gr_upmix + gr_write_norm_rs + hcdown_silu` (`378.0 ms`, `18.2%`), and `prompt_attn_wmma_kernel` (`250.8 ms`, `12.1%`).
  3. **Pure-GPU Decode (`115.84 → 260 plain` / `15.44 → <11 ms/r` at `T=6`):** Attack `rdna_kq_kernel` (`1,485 us/r`), `native_gu_fused<21>` + `down_lds<21>` (`1,840 us/r`), and `rdna_gr_bf16_fused<6>` (`1,420 us/r`).
  4. **Headless iGPU (`15872 MiB`) & Native 1M Context:** Reclaim `+512 MiB` display VRAM and verify 96K / 192K / 256K → 1M context with Needle 3/3.

## Session 5 Update (2026-12-16) — **`194.44 tok/s` Code / `168.65 tok/s` JA** (100% Bit-Exact, 3-Run Median) via Zero-Spill 2-Bit `head_screen`, Multi-WGP `router_plan`, `72`-Block `rdna_gr_bf16_fused` & DFlash2 Bring-Up

**R32 external ports (not measured):** Radiance, Plasm, llama.cpp and FlashInfer adaptations (未収録: `research/SWIFT_EXTERNAL_PORTS_R32_2026_12_17.md`). Start with isolated GDN FP32 and MoE metadata controls and the DFlash2 mask reuse pair; none are a replacement for the Session 5 measured baseline.

**Follow-up code (not measured):** Session 5 optimization and verification notes (未収録: `research/SWIFT_SESSION5_OPTIMIZATION_FOLLOWUP_2026_12_16.md`). R29 speculative-work budget and matched checks (未収録: `research/SWIFT_SPEC_WINDOW_WORK_R29_2026_12_16.md`). DFlash2 cap 4/cap 6 matched comparison (未収録: `research/SWIFT_DF2_PREFIX_AB_R30_2026_12_16.md`) covers the new opt-in final-layer active-prefix path, not a measured speedup.

- **Completed (all opt-in, Lean 4 22/22 theorems PASS, CI 8/8 PASS, `SWAP: 0 0`):**
  - Zero-LUT/zero-bank-conflict/zero-spill byte-striped `head_screen_2bit.cu` (`821.2 → 331.7 us` `2.48×`, `maxT=8`, configurable `K=256|512`).
  - Multi-WGP parallel `router_top10_resident_plan` (`STRATA_FUSE_ROUTER_PLAN=1`, `gridDim.x=n_tokens`, agent-scope self-resetting arrival counter).
  - LDS-safe `72`-block persistent `rdna_gr_bf16_fused` (`STRATA_GR_BF16_FUSED=1`, `6 WGPs` compositor margin, eliminated `T=4` stalls: DFlash2 `cap4` recovered `42.22 → 155.99 tok/s`).
  - Low-VGPR `native_gu_fused` (`STRATA_EXP_MODE_DEC=8`, `STRATA_GU_FUSED_OCC=4`) + `STRATA_GDN_FUSE_HISTORY=1`.
  - **3-Run Medians (Linux Display `15360 MiB`, `COMPUTE`, `1,273–1,277 MiB` free VRAM, `0` PCIe experts):**
    - **Code Spec 256 tok:** **`194.44 tok/s`** (`194.68 / 194.23 / 194.44`, `12.42 ms/rnd`, **`+7.62%`** vs Session 4 `180.68`, **`+20.75%`** vs Win11 `161.03`, 3/3 bit-exact `a35687824c45`).
    - **JA Spec 256 tok:** **`168.65 tok/s`** (`168.65 / 168.40 / 168.84`, `12.34 ms/rnd`, **`+7.80%`** vs Session 4 `156.44`, **`+33.40%`** vs Win11 `126.42`, 3/3 bit-exact `e83f823436ef`).
    - **DFlash2 Q4 (`RadixArk/Qwen4-35B-A3B-Dflash2` → `~/models/heretic-iq3xxs/dflash2-q4.df2p`, `392 MiB` VRAM):** **`155.99 tok/s`** (`cap4`, `12.82 ms/rnd`) / **`158.55 tok/s`** (`cap6`, `13.68 ms/rnd`), `0` stalls (`hash=ed887c64d879`).
    - **Opt-in `STRATA_HC_EXACT_Q8_FUSED=1` (mirror `+340 MiB`):** 100% bit-exact (`a35687824c45` / `e83f823436ef`), `0` stalls, but mirror VRAM spilled to GTT on display mode (`175.05 / 151.52 tok/s`) — keep OFF on display mode until compact mode (`-150 MiB` net VRAM) or headless `15872 MiB`.
  - See [Session 5 ledger](RX7800XT_MEASURED_LEDGER.md#2026-12-16-session-5--zero-lutzero-spill-head_screen_2bit-multi-wgp-parallel-router_top10_resident_plan-72-block-lds-safe-rdna_gr_bf16_fused-low-vgpr-native_gu_fused-occ4--dflash2-bring-up--19444-toks-code--16865-toks-ja-100-bit-exact-on-linux-display-15360-mib-compute).
- **Immediate Resume Queue (Next Session — driving toward `260 plain / 1,000 spec / 12,000 8K prefill / 1M ctx` + coequal quality):**
  1. **Verification Gates for Session 5 Stack:** Run **32K Needle 3/3** (`needle.ids`), **Plain `T=1` decode** (without `--mtp`, using `--spec 5 --suffix-draft 0 --mtp-max-t 1` + `STRATA_FUSE_DENSE_T1=1`), **18-task Quality Harness** (`tools/task_quality_harness.py --compare-reports` vs `docs/bench-results/swift-quality-18task-base-20261215.json`), and fresh **`rocprofv3`** trace of the `12.42 ms/rnd` stack.
  2. **Multi-Step DFlash2 Breakthrough (`300–500+ tok/s`):** Evaluate `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` (reported `5.0+ tok/rnd` on coding/agent loops) and `BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2` (uncensored derivative) via `terminal/tools/dflash2_pack.py --q4_0 --q4_0-selector`, plus optimize `T=4..8` verify kernels.
  3. **Compact Exact-Q8 HC Up (`-150 MiB` net VRAM + `-150 MiB/rnd` GDDR6 reads, `ΔKLD=0`) + Dense MMVQ / GDN Fusion:** Avoid mirror GTT overhead by skipping the 320 MiB BF16 `hc_*_up` copy (already supported for prefill restore in `prefill_helpers.inl`), and profile/optimize 8K Prefill (`4,080 → 12,000 tok/s`).
  4. **Headless iGPU (`15872 MiB`):** Reclaims `+512 MiB` display VRAM for `>1,750 MiB` free headroom, 32K–1M context, and Exact-Q8 fused HC without GTT pressure.

## Session 4 Update (2026-12-16) — `180.68 tok/s` Code / `156.44 tok/s` JA via 2-Bit `head_screen` & 100% ALL-RESIDENT (`10,240/10,240`)

- **Completed:** QSA rounding fix (`705f45635`) relinked & verified (9/9 HIP parity tests + `verify_parity --selftest --require-gate` PASS on `WAVE32=0/1`). Screened 21 Decode/Spec arms (`STRATA_FETCH_REBASE=1` + `STRATA_FUSE_HITS=1` + `STRATA_MOE_RANK_DIRECT=1` adopted opt-in). Implemented Lean 4-verified `STRATA_Q6_PACKED_INPLACE=1` (`-397.9 MiB` VRAM) and `ROCm/plasm`-inspired `STRATA_HEAD_SCREEN_2BIT=1` (`-659.2 MiB` VRAM, 1 KiB LDS `s_lut[256]` + RDNA3 `sudot4` + exact Q6_K Top-256 rescore), fitting **100% ALL-RESIDENT (`10,240/10,240`, `PCIe 0.00/L`)** inside `15360 MiB` display cap: **Code `180.68 tok/s` (peak `181.18`) / JA `156.44 tok/s` (3-run median) / 32K Needle `3/3 PASS` (`4,079.5` prefill, `130.40 tok/s` decode, `+27.5%`) / `SWAP 0 0` / CI 8/8 PASS**. See [Session 4 ledger](RX7800XT_MEASURED_LEDGER.md#2026-12-16-session-4--zero-duplicate-in-place-q6_k-head-rocmplasm-inspired-2-bit-lloyd-max-head_screen-1-kib-lds-lut--exact-q6_k-top-256-rescore--100-all-resident-1024010240-on-linux-display-15360-mib-compute).
- **Next High-Impact Steps toward `260 plain / 1,000 spec / 12,000 8K prefill / 1M ctx` (no LoRA):**
  1. **Multi-step Drafter (`DFlash2 B=8` / self-distilled Swift drafter):** Current 1-layer `mtp-heretic` caps acceptance at `~2.44 tok/rnd`; `ROCm/plasm` demonstrated `445–535 tok/s` on Qwen4-35B-A3B using `DFlash2 (B=8)`. Acquire/convert a Swift-matched DFlash2 pack via `tools/q4_dflash2_convert.py`.
  2. **Dense MMVQ & BF16 GEMV Fusion (`3.73 ms/rnd`) + Fused HC (`2.21 ms/rnd`)**: Next largest remaining GPU bottlenecks now that PCIe/CPU-sync and LM-head costs are eliminated.
  3. **Headless iGPU (`15872 MiB`)**: Reclaims `+512 MiB` display VRAM so full 32K–128K context + 100% ALL-RESIDENT keeps `>1,500 MiB` free with zero GTT contention.

## Paused by owner on 2026-12-16 — no LoRA

See [board results](RX7800XT_MEASURED_LEDGER.md#2026-12-16--linux-display-board-measurements-interrupted-by-owner). GDN bundle neutral. MoE wave8 incomplete, layer-major KV planned only. No jobs scheduled. On resumption preserve the measured binary, rebuild strata with the QSA rounding fix and rerun HIP tests, JA/code, KLD and 32K Needle before adoption. Restart MoE and KV with fresh output directories and matched binaries. Earlier LoRA plans are suspended.

**Last Updated**: `2026-12-16`
**Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM) + AMD Ryzen 7 9700X (with iGPU) on **ASUS TUF GAMING B650-PLUS WIFI**
**Preferred Ubuntu Target**: Permanent Ryzen 7 9700X iGPU display (board DP 1.4) + **headless RX 7800 XT (`15872 MiB` / `15.50 GiB`)** in `~/Strata`
**Working branch**: `rx7800xt-opt` is the integration mainline; isolate local experiments and recheck the head before publishing.
**CI Status**: check both [hardware-free workflows for the exact revision](https://github.com/pengin0503/strata-RX7800XT/actions); green host checks do not imply a physical GPU run.
**Active measured configuration**: Use the native `strata` GGUF executable (`q4_lite`), **Swift Qwen4 Heretic GSQ-RCO IQ3_XXS** single-GGUF trunk, direct Q8_0 PLE, the **Swift-matched `mtp-heretic` native Q4_K/Q4_K** pack and the 95,324-ID JA+Code draft vocabulary from [Session 3](RX7800XT_MEASURED_LEDGER.md#2026-12-15-session-3--lean-4-formal-proofs-top-k-first-router_top10-low-vgpr-native_gu_lds_n1n2-mtp-heretic--vram-cap-headroom-recovery). Pin the actual profile and model files with the [in-place receipt](SWIFT_Q4LITE_AB.md#repeat-the-measured-layout-swift-heretic-comparison). The older `mtp-rt-q4` and `strata-mix` / `mix-s.mix` are distinct references, not interchangeable baseline assets. Keep kernels and scheduling independent of the model name where practical.

> **Cold-Start Entry Point**: Starting a fresh coding-agent session on Ubuntu (`~/Strata`) with zero prior chat history? Start with [`AGENTS.md`](../AGENTS.md), run `python3 tools/agy_context_pack.py --compact` (or `bash tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh`), and follow this runbook. For copy-paste Japanese prompts, see [`AGY_LINUX_COLDSTART_PLAYBOOK.md`](AGY_LINUX_COLDSTART_PLAYBOOK.md). For **ASUS TUF GAMING B650-PLUS WIFI** BIOS & permanent DP 1.4 swap steps, see [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md). For Wave 5 `~/Strata` bring-up & Priority 1→5 auto-pipeline, see [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md). For 5-pillar Zero-Config Auto-Tuner ("おまかせ / Auto" mode), see [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md). For Swift-native PLE (`Q8_0` vs `BF16`), +12 GB RTX 3060, MTP/DFlash2, LoRA, and sampling guidance, see [`RX7800XT_SWIFT_PLE_MTP_LORA_GUIDE.md`](ARCHIVE_RX7800XT_HISTORICAL_LOGS.md).

## Current records — 2026-12-16 native LoRA and MTP

- [Paired MTP QKV and LoRA checks](RX7800XT_MEASURED_LEDGER.md#2026-12-16--paired-mtp-qkv-and-lora-target-checks-linux-rocm102-display) matched all three plain targets on the 32K screen. Paired QKV 111.98 → 112.54 committed tok/s in one pair, unconfirmed. The following historical scores used mismatched short-read widths.

- On Linux display, Swift IQ3_XXS with direct Q8_0 PLE scored 13/15 plain and 10/15 with matched MTP. STEM RFT v4 + MTP took 25.848 s for 2274 tokens, 11/15 with two length stops. Single sweep, no new default.
- [Verified output IDs and reconstructed inputs](bench-results/native-lora-replay-20261216.json) cover all 105 requests in [the seven arms](bench-results/native-lora-replay-20261216.json). Plain vs MTP differed on 6 base, 6 Japanese-Fix and 7 STEM prompts. The first difference occurs at token 1 on two base prompts.
- [Native LoRA conversion](NATIVE_LORA.md) worked for Japanese-Fix and STEM. Preserve dense BF16 where the pack requires it. Full Super-LoRA still needs SSM alpha/beta support.

## Next action queue — 2026-12-16 on rx7800xt-opt

- [Width crossover](bench-results/swift-window-early-20261216.json) isolated the three early divergences to --spec. Keep --spec 5 for both arms and vary --mtp-max-t 1 vs 3. The [full base replay](bench-results/swift-window-all-20261216.json) matched all plain IDs and passed the 32K screen. Run sustained alternating Japanese/code comparisons without dumps and measure peak VRAM. Trace the first differing layer at short-read widths 3 and 5 before changing arithmetic.
- Both LoRAs matched their own 15 archived plain outputs at width 5. [Short exact answers](bench-results/swift-transfer-20261216.json) scored 1/12 on all three targets. [Adding the GGUF effort turn](bench-results/swift-effort-20261216.json) scored 2/12 vs 1/12 on a different set. Next compare the same input IDs on a higher-precision reference, isolating template, quantization and execution effects. Score numerical correctness separately from output format. Use fresh tasks for adoption and retain per-target quality, stability and spill checks.
- For paired QKV repeat PAIR_QKV=0/1 in reversed order with long runs and peak VRAM telemetry. Keep it opt-in. Investigate the dominant expert and GDN costs before spending more time on draft launches.

## 2026-12-16 — Quality and decode follow-up

Use [Swift T1](../tools/swift_quality_t1.env) as an opt-in exactness candidate. See [paired data](bench-results/swift-recovery-20261216.json) and the ledger. Repeat in reversed process order with sustained load and fresh 8K timing without dumps. Isolate HC and GDN changes against this control. Keep the 4110.75 path experimental. The extra Python verification prompt lost one correct answer and increased total latency. For another target or LoRA, freeze a new independent suite including executable coding tasks, retain PLE Q8 or higher, and compare the fixed old target under the same budget. Use `python3 tools/task_quality_harness.py --compare-reports BASE.json CAND.json` with the matching dataset. Check per-task pass, truncation, token counts, TTFT and request time alongside throughput. Revalidate each target against its own reference.

## 2026-12-16 — Swift fresh 8K comparison for prefill work

Use the [measured configurations](RX7800XT_MEASURED_LEDGER.md#2026-12-16--swift-four-output-hc-inject-on-linux-display)
and [run data](bench-results/swift-inject4-20261216.json). Compare new speed work with
the full Session 2 switches, no borrowing and [paired GDN projections](RX7800XT_MEASURED_LEDGER.md#2026-12-16--paired-gdn-alpha-and-beta-on-gfx1101)
(`STRATA_PF_GDN_AB=1`, **4110.75 tok/s** median), while keeping
the fixed unfused reference for quality. The fast runs failed KLD on identical history.
Keep both routes experimental. At fixed 5400/8K no-borrow, both HC fusion and the chunked GDN pair
independently changed layer 0 routing. Compare HC Down/SiLU/Up and GDN state before
the first router, separately. For cache-only changes, trace the first verify step
with identical prefill routes and compare resident versus PCIe expert output. Repeat on real Japanese and code documents, then test with
the matched MTP and sustained load. Preserve direct Q8_0 or higher PLE precision.
The separate `STRATA_PF_INJECT4=1` kernel passed the unfused 8K screen and one
32K retrieval pair. It is bypassed when HC Down already computes inject.

## 最適化の優先順位を決める基準

> 8つのうち、①と⑥は同じデータ移動の予算で管理するのが効率的です。②の融合・非同期化と⑦の境界変更は、転送・起動・待ちのどれも減らないなら後回し。③は重みの複製ではなく、今回のように使う表現と寿命を分けるのが有効です。⑧は⑤で比較の信頼性が取れてから広げるのがよいです。

実装例：HC Upの圧縮常駐とPrefill用の一時復元 (未収録: `research/SWIFT_COMPACT_HC_UP_2026_12_16.md`)。

## Measured Swift follow-up — 2026-12-16

Use the matched physical A/B plan (未収録: `research/SWIFT_RX7800XT_MEASURED_FOLLOWUP_2026_12_16.md`)
to isolate true T=1 dense projection pairing, ordered 95K packed MTP at T=3,
and H11P IQ3 prefill. Code 156.06 / JA 127.67 tok/s were Session 3
**speculative** records, not the repaired router's baseline. The old
logit-first route can reproduce those settings but is not FP32-exact.
Keep the new performance routes opt-in pending physical speed and quality.

The second hot-path follow-through (未収録: `research/SWIFT_RX7800XT_HOT_PATHS_R6_2026_12_16.md`)
adds isolated HC Up, direct MTP rows, GDN register normalization and QSA
compact-radix comparisons. GPU candidates stay opt-in; start with the
content-pinned native receipt and recheck each arm separately.


The R7 dataflow and verification follow-up (未収録: `research/SWIFT_RX7800XT_ARCHITECTURE_R7_2026_12_16.md`)
separates PCIe pointer publication, BF16 projection dispatch, prefill-to-draft
input transforms, and late QSA selection. Verify each arm independently
with the corrected placement and fallback checks.


Follow the R8 boundary-first roadmap (未収録: `research/SWIFT_RX7800XT_BOUNDARY_REDESIGN_R8_2026_12_16.md`):
stop microtuning until the physical counters identify a limit, prioritize
deleting bytes and work, and do not promote a structural arm on synthetic
or compiler evidence alone.

The exact HC Up trial (未収録: `research/SWIFT_EXACT_HC_UP_2026_12_16.md`) is an
ordinary-decode contrast, not a replacement for BF16 elsewhere. Match
the fixed expert placement before comparing the 170 MiB trial slab.
Do not infer a physical win from the 150 MiB/token projection reduction.
The compact follow-up (未収録: `research/SWIFT_COMPACT_HC_UP_2026_12_16.md`)
removes the duplicate BF16 Up set, using a single scoped prefill image.
Keep the separate prefill cost and the unchanged decode parity gates in the
same experiment before deciding whether the extra capacity is useful.

The Prefill reuse follow-up (未収録: `research/SWIFT_PREFILL_REUSE_2026_12_16.md`)
starts with direct compact S23, immutable QSA step records and pooled
score inputs. Compare each separately against the same reader and layout.

The arithmetic-elision follow-up (未収録: `research/SWIFT_COMPUTE_ELISION_2026_12_16.md`)
isolates dead indexer-query rows in mixed Prefill and repeated GDN state–key
products in split verification. Check the dispatched rows and exact outputs
before crediting any change in TTFT or Decode throughput.

The live-compute follow-up (未収録: `research/SWIFT_LIVE_COMPUTE_R14_2026_12_16.md`)
separates terminal-layer history-only Prefill, shared low-rank HC input,
and one-shot final commit removal. Check each receipt and exact output
before any default change.

The shared-input follow-up (未収録: `research/SWIFT_SHARED_INPUT_MATH_R15_2026_12_16.md`)
tests Prefill GDN Gram sharing, the HC fold at T2/T3, and bounded CPU PLE
key reuse as separate changes. Keep the physical A/B and quality gates.


The repeated-work follow-up (未収録: `research/SWIFT_REPEATED_WORK_R16_2026_12_16.md`)
isolates GDN scan decay sharing, HC residual normalization reuse, and
unused MTP confidence. Keep their A/B runs separate.


The R17 work-removal ledger (未収録: `research/SWIFT_WORK_REMOVAL_R17_2026_12_16.md`)
keeps each GDN, MoE and HC reuse experiment isolated, and separates
exact host-side maintenance savings from unmeasured GPU performance.


The R18 work-removal ledger (未収録: `research/SWIFT_WORK_REMOVAL_R18_2026_12_16.md`)
ties new staged QSA, exact Down reading, MTP projection, and MoE arms
to independent receipts. Match residency and preserve physical quality
checks before comparing speed.


## R24 integration follow-through — 2026-12-16

The consolidation and work-removal ledger (未収録: `research/SWIFT_CONSOLIDATION_WORK_REMOVAL_2026_12_16.md`)
separates host-verified work reduction from unmeasured gfx1101 candidates.
For board time, run the isolated GDN, MoE or layer-major KV registered arms
using pinned assets, not the R19 research backlog or an R22 simulation.

The Decode route wiring and reuse follow-up (未収録: `research/SWIFT_DECODE_WIRING_AND_REUSE_2026_12_16.md`)
adds controlled Q6_K full-projection T1 and native Swift T3 MTP arms,
with positive runtime receipts. Use those registered names, not inherited
ambient flags, when comparing pinned assets on the board.

The route inventory (未収録: `research/SWIFT_ROUTE_INVENTORY.md`) and
R27 integration ledger (未収録: `research/SWIFT_ROUTE_REFORM_R27_2026_12_16.md`)
show which source-read flags have standalone or short/32K A/B coverage.
Use the reached-route, exact-logit and matched-placement checks before
counting a candidate as measured. Fixture-only contracts remain separate.

## Swift cache and kernel validation — 2026-12-15

See the [per-layer cache screen](RX7800XT_MEASURED_LEDGER.md#2026-12-15--swift-per-layer-expert-cache-under-the-linux-display-cap) and [run data](bench-results/swift-cap-20261215.json). On native q4_lite Linux HIP with auto per-layer slots, compare unset vs `STRATA_VRAM_FIT_MODE=cap`. Leave it opt-in. Retain the existing allocation guard. The HIP-only prototype exceeded the card-wide limit and is rejected. Keep `STRATA_QSA_GATE_WAVE32` off by default.

1. Repeat clean, idle-host code and Japanese pairs at stock power with swap disabled. Record card-wide peak, TTFT, CPU/GPU expert routing, output IDs, verify windows and KLD. Test default CPU sharing separately from `STRATA_PREFILL_CPU_SHARE=0 --pcie-frac 1`. The latter gave stable code IDs in six runs. The default-placement code KLD screen reached the warning zone.
2. Extend the single 32K retrieval pair to at least three alternating pairs. Check sustained operation and held-out quality before any default changes. Reprofile the exposed verify wait after reducing host expert reads.
3. Repeat the passing q4_lite tests with `ctest --test-dir "$BUILD" -R '^(gr_parity.*|rope_parity.*|verify_parity.*|hc_down_pair_parity_mode.*|qsa_mtp_live_chunks_parity_.*|hip_prefill_shared_pfg_parity|auto_cache_test)$' --output-on-failure`. Measure MTP live chunks and paired HC independently in full-model runs.

## Additional gfx1101 validation for QSA and MTP

Use the full HIP build directory in `$BUILD`. Full-model measurements remain pending.

```bash
cmake --build "$BUILD" --target verify_parity gr_parity rope_parity mmvq_fused_parity
STRATA_Q81_VEC4=1 STRATA_QSA_GATE_Q8=1 "$BUILD/verify_parity" --selftest --require-gate --bench
STRATA_QSA_GATE_Q8=0 "$BUILD/verify_parity" --selftest
STRATA_Q81_VEC4=0 "$BUILD/verify_parity" --selftest
STRATA_NORM_ROPE=1 ctest --test-dir "$BUILD" -R '^(gr_parity|rope_parity|mmvq_fused_off|mmvq_fused_parity_ts[01])$' --output-on-failure
```

The required gate check compares all six packed Q8_1 outputs with two separate launches. The benchmark times both orders for 24 heads. `STRATA_QSA_GATE_Q8=0` restores the two-stage gate on gfx1101. The single-token norm/RoPE path respects `STRATA_NO_NORM_ROPE=1`. Neither switch reverts the staging layout or MTP row reuse. Compare the complete branch against its base with the same Swift weights, 95K draft vocabulary, context, seed and power limits. Compare generated IDs and acceptance counts with graph replay both on and off before interpreting throughput. Include short JA, code and the 32K needle workload.

## Current Records — Swift, Linux display, 2026-12-13

The [measured ledger](RX7800XT_MEASURED_LEDGER.md) records the Swift baseline at `ee5cd1799`: stock `auto` power, `15360 MiB` display cap, `--spec 3 --kv int8 --resident-experts`, direct PLE Q8_0, no OS swap or unintended spill. Use the same model artifacts, prompts and settings in both arms.

- **16K prefill**: 4,278.3 tok/s for the prefill chunk; 4,046.9 tok/s including overhead.
- **32K Needle**: 4,211.6 tok/s prefill chunk, 150.97 tok/s after prefill, 3/3 needles.
- **Short JA / Code**: 113.13 / 154.77 tok/s with the 95K draft vocabulary. Code 156.20 tok/s used a separate 64K vocabulary; don't compare it as if the vocabulary were unchanged.

### Historical Linux display reference — mix-s, 2026-12-13

- **Historical pair**: `~/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix` with `Qwen4-35B-A3B-PLE-Q8_0.gguf` in the same directory.
- **Historical executable**: `build-mix-router/strata-mix`.
- **32K Determinism Fixed + Zero-`ds_bpermute` Decode + Bucketed WMMA Prefill Gains** (`rx7800xt-opt`, stock `auto` profile, MTP e45bb952, spec 3, int8 KV, no LoRA, `0-SSD PASS`):
  - **Priority 1 RESOLVED**: Making `STRATA_MIX_PF_HIPBLASLT_AUTOTUNE` opt-in (default OFF) restored **100% byte-exact 32K Needle repeatability (`KLD = 0.000000`, `max_abs_diff = 0.0`)**. Fixed double-sigmoid bug in `mix_router_topk_sg_kernel`. Merged `dot/correctness-pass` (PLE lifecycle wait fix) and `dot/inference-review` (PLE spec-mismatch prefetch reuse + QSA MALL fix).
  - **Decode (3-run median, 100% bit-exact `KLD = 0.000000`)**: JA **`91.09 → 96.88 tok/s` (+6.36%; `--spec 2` = `103.92 tok/s`, +14.1%)**, Code **`149.66 → 158.87 tok/s` (+6.15%, peak `160.03`)** via zero-`ds_bpermute` direct unaligned `load_raw_word<3>/<5>`, reduced-VGPR `moe_dedup` (`cnt==2` split + `__launch_bounds__`), fused `router+dedup_plan`, fused PLE `key+value`, and balanced dual-stream HIP-Graph overlap.
  - **Out-of-the-Box Prefill**: Default `prefill_chunk = -1` + `STRATA_QSA_PREFILL_FUSE_GFX11=1` + `STRATA_MIX_PF_WMMA_ROUTER=1` + `STRATA_MIX_PF_HC_FUSE=1` + GPU bit-bucket compaction & low-VGPR `bm64` WMMA (`mix_mad1_bm64_split.cuh`) jumps 16K prefill from **`1,064.0 → 2,878.6–2,881.3 tok/s` (+171% vs 1,064 / +36.2% vs 2,115)** and 32K Needle to **`2,672.3 tok/s`** (**+32.5% vs 2,017.5**, post-32K decode **`90.17 tok/s`**, Needle **`3/3` PASS**: `AMBER-7419` / `Morimoto` / `418.75`, `0-SSD PASS`).
  - **Opt-in Accelerators**: `STRATA_MIX_SHORT_BATCH_PF=1` (opt-in; faster 29-tok TTFT but lowers JA MTP accept `30.1% → 24.5%`, keep default OFF), `--spec 2` (`103.92 tok/s` JA), `--spec auto` (tuned `k2`/`k3` hysteresis).

## 1. Linux VRAM Profiles (Keep Historical Windows Comparisons Separate)

Every benchmark, build and runtime check must declare its profile. The supported target is Linux; Windows/WDDM rows below are historical comparison records only. Do not reuse their caps, driver settings or throughput as a Linux baseline.

| OS Profile | Driver / Runtime | Display Output | `STRATA_HIP_SAFE_CAP_MIB` | Effective Cap | `STRATA_HIP_GRAPH` | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Windows 11 (WDDM)** | TheRock ROCm 10.2 | RX 7800 XT (dGPU) | **`14848`** | `14.50 GiB` | `0` (WDDM blocked) | Verified baseline (`2026-12-07`) |
| **Ubuntu 24.04.5 LTS (KFD, Headless dGPU)** | apt ROCm 10.2 (`gfx1101`) | Ryzen 7 9700X iGPU | **`15872`** | `15.50 GiB` | `0` (baseline) → **`1` (A/B target)** | **Preferred Active Day-1 Target (`2026-12-09`)** |
| **Ubuntu 24.04.5 LTS (KFD, dGPU Display)** | apt ROCm 10.2 (`gfx1101`) | RX 7800 XT (dGPU) | **`15360`** | `15.00 GiB` | `0` (baseline) → `1` (opt-in) | Fallback if display remains on dGPU |

## 2. Historical Windows 11 measurements (`2026-12-07` — Authoritative Win11 Baseline)

These are the recorded WDDM results, not a baseline for Linux A/B. Preserve them without using them to infer a Linux speedup.

### Local Windows Paths (Preserved)
- **Repository Root**: `K:\Strata`
- **Qwen 4 PR20 Model Directory**: `D:\Models\Qwen4-35B-A3B-PR20`
- **Qwen 4 Strata IQ3_S Directory**: `K:\Qwen4-35B-A3B\strata-iq3s`

### Historical throughput (`STRATA_HIP_SAFE_CAP_MIB=14848`, `STRATA_HIP_GRAPH=0`, `0-SSD`)

- **`IQ3_XXS` 32K decode**: `ja 126.42 tok/s` (no LoRA) / `109.73 tok/s` (GPU LoRA) | `code 161.03 tok/s` (GPU LoRA)
- **`IQ3_XXS` + GPU LoRA 16K prefill**: `3,904.19 tok/s` (chunk `4,092.4`), post-prefill decode `87.21 tok/s`
- **`UD-IQ3_S` 32K/96K/192K**: `ja 118.00 / code 143.47`, `p16k 4,152`, `96K 3,732 (needle 3/3)`, `192K 3,271 (needle 3/3)`
- **40-layer verify window anchor (Win11)**: `~11.86–12.01 ms/round` (GDN / QSA / MoE / `lm_head` / MTP `3.0 ms/round`)

| Quant / Configuration | Context / Workload | Measured Result | Notes |
| :--- | :--- | :--- | :--- |
| **`IQ3_XXS`** (no LoRA) | 32K decode (`ja`) | **`126.42 tok/s`** | Peak Win11 Japanese decode baseline |
| **`IQ3_XXS`** + GPU LoRA | 32K decode (`ja`) | **`109.73 tok/s`** | GPU-resident LoRA active |
| **`IQ3_XXS`** + GPU LoRA | 32K decode (`code`) | **`161.03 tok/s`** | Peak Win11 code decode baseline |
| **`IQ3_XXS`** + GPU LoRA | 16K prefill (`p16k`) | **`3,904.19 tok/s`** (chunk **`4,092.4`**) | Post-prefill decode: **`87.21 tok/s`** |
| **`UD-IQ3_S`** | 32K decode (`ja` / `code`) | **`ja 118.00 tok/s` / `code 143.47 tok/s`** | Full 32K reference |
| **`UD-IQ3_S`** | 16K prefill (`p16k`) | **`4,152 tok/s`** | Win11 WDDM reference |
| **`UD-IQ3_S`** | 96K prefill + needle | **`3,732 tok/s`** (**needle `3/3`**) | 0-SSD verified |
| **`UD-IQ3_S`** | 192K prefill + needle | **`3,271 tok/s`** (**needle `3/3`**) | 0-SSD verified |

Full historical detail: [`RX7800XT_2026-12-07_SUMMARY.md`](ARCHIVE_RX7800XT_HISTORICAL_LOGS.md) and [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md).

## 3. Ubuntu 24.04.5 LTS + apt ROCm 10.2 Environment (`2026-12-09`)

### Verified Stack
- **OS**: Ubuntu 24.04.5 LTS (native Linux only, default repo path `~/Strata`)
- **ROCm Distribution**: apt ROCm 10.2 packages (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`; never run `amdgpu-install`)
- **GPU Detection**: `rocminfo` confirms **`Agent 2 = gfx1101`** (AMD Radeon RX 7800 XT)
- **Preferred Display Topology**: Monitor permanently connected to **ASUS TUF GAMING B650-PLUS WIFI** rear DisplayPort 1.4 (Ryzen 7 9700X iGPU, `UMA Frame Buffer Size = 512M`) so RX 7800 XT runs **headless** at `15872 MiB` (`15.50 GiB`, `+512 MiB` over dGPU display / `+1,024 MiB` over Win11 WDDM)
- **Legacy archives only (not required for active Swift)**:
  - Windows `K:\Models` (`nvme1n1`) mounted **read-only** at `/mnt/win-k-models`
  - Mount script: `tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh`
  - **Safety Rule**: Never mount the Windows NTFS volume read-write while Windows Fast Startup / hibernation could exist; always use the read-only helper script.

### Pre-Flight Verification Commands (Linux `~/Strata`)
```bash
# 1. Check telemetry/build deps (amd-smi, sensors, rocprofv3, cmake, ninja, ccache) & apply 0-SSD sysctl
bash tools/CHECK-TELEMETRY-DEPS-LINUX.sh
sudo bash tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh --apply

# 2. Build the Swift native GGUF executable from source
cmake -S engine -B build-swift-gfx1101 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DGPU_TARGETS=gfx1101 \
  -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2 -DSTRATA_ENABLE_KV_FP8=OFF \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/lib/llvm/bin/clang++
cmake --build build-swift-gfx1101 --target strata -j 6

# 3. Verify 9700X iGPU display + headless RX 7800 XT (15872 MiB) & 0-SSD
bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh
bash tools/ZERO-SPILL-AUDIT-LINUX.sh --json
python3 tools/agy_pr24_readiness_report.py
```

Detailed Linux setup guides: [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md), [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md), [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md), [`WIN11_TO_LINUX_TOOL_MATRIX.md`](WIN11_TO_LINUX_TOOL_MATRIX.md), [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md), [`RX7800XT_WAVE3_OPERATIONS_GUIDE.md`](RX7800XT_WAVE3_OPERATIONS_GUIDE.md), and [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](ARCHIVE_RX7800XT_HISTORICAL_LOGS.md).

## 4. Next Action Queue — Swift + PLE Q8_0

**2026-12-15 sole primary architecture objective:** [Theoretical-limit performance specification and structural redesign](research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md). Directly pursue non-speculative 260 tok/s, speculative 1,000 committed tok/s, prefill 12,000 tok/s, native 1M context and the complete context-length/resource/quality targets. No staged, intermediate or reduced performance targets, regardless of present performance. Rebaseline and prioritize measured HC/MMVQ/speculative-decode critical-path elimination and structural replacement rather than accumulating local tweaks. Breaking replacements are permitted within AGENTS.md; preserve quality, stability, zero unintended spill and rollback. These targets are unmeasured. Keep the existing validation queue where applicable as engineering work, not a substitute objective or stopping condition.

**Coequal quality objective (owner decision):** actively improve practical target-model quality, not just preserve it. See §3.6 of the linked specification. Reuse the existing experimental loop for precision/quantization recovery, PLE precision, numerical fidelity, target LoRA/distillation and inference-policy experiments. Measure held-out JA/EN, math, code, agent and long-context task outcomes against fixed current Swift and, where available, its high-precision source. Keep the same speed/resource goals and distinguish target capability gains from draft acceptance or logit parity. No quality score or improvement is claimed without evidence.

**2026-12-15 architecture implementation:** use the [matched Swift and true context-ceiling runner](SWIFT_LONG_AB.md) for the unchanged binary first. For the new paths, isolate single-row shared Q8 fusion (未収録: `research/RX7800XT_SHARED_Q8_DIRECT_SWIGLU_2026_12_15.md`), [MTP lookup handoff](research/SWIFT_MTP_LOOKUP_HANDOFF_2026_12_15.md), selected-page KV prefill (未収録: `research/SWIFT_KV_HOT_WINDOW.md`), and [compact Direct PLE](research/swift_ple_compact_2026_12_15/README.md). The switches remain off without physical evidence. Test same-size Q8_0 precision recovery (未収録: `research/swift_ple_q8_fit_2026_12_15.md`) as an intentional target change, not execution parity against different bytes. Run [matched held-out task quality](TASK_QUALITY_PAIRED.md) separately from sampled numerical fidelity. Use firmware/driver/cap-consistent same-artifact controls; no new rates, context-capacity result or 24h stability result has been assumed.

**Further structural cuts from c502110:** isolate recorded GDN commit (未収録: `research/SWIFT_GDN_RECORDED_COMMIT_2026_12_15.md`) and exact HC Up FP16 (未収録: `research/RX7800XT_HC_UP_EXACT_FP16_2026_12_15.md`) separately, including short and late long-decode bins. Test the QSA score slab and pair-local RoPE (未収録: `research/RX7800XT_QSA_PREFILL_SCORE_SLAB_2026_12_15.md`), MTP KV-only arena (未収録: `research/RX7800XT_MTP_KV_ONLY_ARENA_2026_12_15.md`), prefill route grouping (未収録: `research/SWIFT_GFX1101_PREFILL_ROUTE_LOCAL.md`) and [Direct PLE range/queue experiments](research/swift_ple_compact_2026_12_15/README.md) without changing the original performance and quality objectives. Use the projection-guarded PLE fit (未収録: `research/swift_ple_projection_fit_2026_12_15.md`) as a separate matched-quality target, not an execution parity gate against different weight bytes. Measure real drift, speed and placement before promotion; no target-device scores have been inferred from CPU or compiler results.

**Follow-through from 30e5bd8:** test the Q6_K single-row DPP head (未収録: `research/RX7800XT_Q6_HEAD_DPP_2026_12_15.md`) against the same W32 NT control and sampled/proposal verifier changes (未収録: `research/SWIFT_VERIFY_SAMPLE_TAIL_2026_12_15.md`) with verified dispatch before looking at speed. Separate QSA page candidates (未収録: `research/SWIFT_KV_HOT_WINDOW.md`), short B staging (未収録: `research/SWIFT_GFX1101_H11P_SHORT_B.md`) and [in-flight Direct PLE joins](research/swift_ple_compact_2026_12_15/README.md). Neither compiler resources, synthetic full-length log receipts nor the [host prompt parser measurements](research/native_prompt_stream_2026_12_15/README.md) certify target inference. The [six-guard PLE refinement](research/swift_ple_projection_refine_2026_12_15/README.md) missed the frozen holdout gate and is not an alternate production encoder.

**Follow-through from fc902d6:** test the paired HC Down (未収録: `research/RX7800XT_HC_DOWN_PAIRED_CTA_2026_12_15.md`), wide QSA mask replay (未収録: `research/RX7800XT_QSA_WIDE_MASK_REPLAY_2026_12_15.md`), MTP live attention chunks (未収録: `research/SWIFT_MTP_LIVE_ATTN_CHUNKS_2026_12_15.md`), shared S23 prefill fusion (未収録: `research/SWIFT_GFX1101_SHARED_PFG_SWIGLU.md`) and [dense Direct PLE](research/swift_ple_compact_2026_12_15/README.md) separately against their matched stock routes on RX 7800 XT. Use the [private native stability runner](SWIFT_NATIVE_STABILITY.md) for a real 24-hour known-answer soak; it does not replace the absolute speed, native context and held-out quality checks. The Swift chat-effort fix (未収録: `research/swift_chat_effort_2026_12_15.md`) restores the public template's accepted settings without running the model on the cloud.

The 2026-12-14 Swift review follow-up (未収録: `research/STRATA_SWIFT_POST_REVIEW_FIXES_2026_12_14.md`) records the host-verified fixes and the remaining hardware run order. First compare the unchanged Q8_0 Direct default against the prior binary, then isolate streamed KV and PLE cases. Do not reuse historical throughput as a result for this revision.

1. **Reachable Swift paths, first**: A/B the existing GDN commit, verify/sampler guard, mapped commit/PLE wait and stream overlap options individually. Run the native GGUF executable, not `strata-mix`; reject an arm that produces a flag banner but does not take the expected kernel on the Swift workload.
2. **Swift-only ports**: Prioritize exact dense projection fusion and draft head execution, then measure suffix-assisted speculation separately. Verify target logits/accepted tokens and measure accepted tokens per second, not just launch or acceptance counts. Keep experiments off by default.
3. **Quality-sensitive and long-context paths**: Gate adaptive routing and cold KV changes separately against baseline hashes, 32K Needle, memory pressure, and longer contexts before considering adoption. Existing single-format host/GPU paging alone does not prove mixed-format cold KV.
4. **Model assets**: Build a Swift expert-frequency profile from Swift JA and code runs; do not reuse the older `UD-IQ3_S` frequency table as a candidate. Keep training and hardware changes separate from code A/B.

See the Swift cross-port design (未収録: `research/STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md`) and [measured ledger](RX7800XT_MEASURED_LEDGER.md). Verify the Swift GGUF artifact and `PLE LOADED` with `format=Q8_0`; a `MIX1 LOADED` run is not a Swift measurement. Use matched host, VRAM cap, binary source, prompts, MTP/vocabulary and PLE I/O. Require KLD ≤ 0.006, Needle 3/3, repeatability and no unintended spill before enabling a new default.

### Swift experiment branch handoff

Use [the Swift-only A/B runner](SWIFT_Q4LITE_AB.md) on the same GGUF and MTP assets in both arms. It compares individual switches and keeps a separate short logits check. It does not certify dispatch, full-context quality or a performance gain by itself.

| Design | Implemented path | What remains |
|---|---|---|
| T2-1 | Packed draft-only Q4_0 head (未収録: `research/SWIFT_MTP_Q4_PACKED.md`), `--mtp-q4 head` + `STRATA_MTP_Q4_PACKED=1` | Measure both generic-Q4 vs packed-Q4 and original-Q6 vs packed-Q4. |
| T2-2 | Same-input dense MMVQ (未収録: `research/SWIFT_DENSE_MMVQ_T2_2.md`), `STRATA_FUSE_DENSE_PROJ=1` | Confirm the fused dispatch on Swift; flags that select other kernels can bypass it. |
| T2-3 | Native Swift bounded suffix lookup, `STRATA_MTP_AUTOSAM=1` | Compare memory, JA/code acceptance and end-to-end speed. Smaller host working set does not imply higher throughput. |
| T2-4 | Adaptive middle-layer Top-K (未収録: `research/SWIFT_MID_TOPK.md`) on the partial-residency device-hit path | Run a separate quality A/B. Fully resident and batched paths are unchanged. |
| T2-5 | INT8 QSA hot-window residency (未収録: `research/SWIFT_KV_HOT_WINDOW.md`) | A/B residency separately. Single-request fixed cold prompt pages can use Q4_64; rolling demotion, GGML Q4_0 and serving snapshots are not implemented. |

T1-6 remains opt-in: the Swift HIP experiment (未収録: `research/STRATA_SWIFT_GFX1101_NIBBLE_MIRROR.md`) mirrors one 2048×512 gate/up layer and keeps the existing prefill and CPU/PCIe path. It is not an all-layer replacement. T4-4 already reaches Swift's generic FP32 upload path with `STRATA_PLE_COPY_STREAM_GENERIC=1` when the prompt uses chunk-major prefill and the copy buffers are pinned. The compact path is for memory-backed IQ4_NL, not Swift's direct Q8_0 PLE. T4-6 defaults remain off; the new cold-wait-only MALL path needs a fresh controlled A/B against off, not a replay of the previously rejected unrestricted mode. A new Swift expert profile (T4-7) and distilled MTP asset (T4-8) must be produced separately on a suitable machine.

## 5. Authoritative References (Verified Links)

- [`AGENTS.md`](../AGENTS.md) — Repo-wide agent contract, invariants, and workflow rules
- [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md) — 5-pillar Zero-Config Auto-Tuner ("おまかせ / Auto" mode) specification
- [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md) — Wave 5 `~/Strata` bring-up, `sysctl`/HugePages/`mlock`, & Priority 1→5 auto-pipeline
- [`AGY_LINUX_COLDSTART_PLAYBOOK.md`](AGY_LINUX_COLDSTART_PLAYBOOK.md) — Zero-history Japanese/English cold-start prompts
- [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md) — Exact ASUS TUF GAMING B650-PLUS WIFI BIOS & permanent DP 1.4 guide
- [`WIN11_TO_LINUX_TOOL_MATRIX.md`](WIN11_TO_LINUX_TOOL_MATRIX.md) — Win11-to-Linux tool reuse matrix (98 `.py` + Wave 1–4 `.sh` ports)
- [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md) — Ryzen 7 9700X iGPU display + headless RX 7800 XT (`15872 MiB`) guide
- [`RX7800XT_WAVE3_OPERATIONS_GUIDE.md`](RX7800XT_WAVE3_OPERATIONS_GUIDE.md) — Day-1→Priority 5 operations & `31 JPY/kWh` telemetry runbook
- [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md) — Canonical Win11 & Linux benchmark ledger
- [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](ARCHIVE_RX7800XT_HISTORICAL_LOGS.md) — Ubuntu 24.04.5 LTS + apt ROCm 10.2 setup & dual-OS guide
- [`RX7800XT_2026-12-07_SUMMARY.md`](ARCHIVE_RX7800XT_HISTORICAL_LOGS.md) — Preserved Win11 `2026-12-07` milestone summary


---

## Wave 3: Ubuntu 24.04 / ROCm 10.2 RX 7800 XT One-Shot Build & A/B Runbook

### 1. Apply Cumulative v3 Patch & Build Offline HSACO (`--strict-gfx1101`) + Native KFD Binary
```bash
git checkout rx7800xt-opt
gzip -dc strata_rx7800xt_kfd_wave_abcd_cumulative_v3_from_59f494b4.patch.gz | git apply

cmake -S engine/src/kfd_native -B build-kfd-native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_BUILD_OFFLINE_HSACO=ON
cmake --build build-kfd-native --target glimmer_hsaco_offline strata-glimmer-kfd test_kfd_native_cxx23 test_kfd_wave_abcd_ports
```
*Note*: `glimmer_hsaco_offline` now runs `gen_hsaco_metadata.py --strict-gfx1101` automatically, failing the build if any gfx1101 kernel has `scratch_bytes > 0`, `static_lds_bytes > 32768`, or `wavefront_size != 32`.

### 2. Verify Zero HIP/ROCr Linkage & Run Hardware-Free C++23 Suites
```bash
ldd build-kfd-native/strata-glimmer-kfd | grep -E "amdhip|hsa-runtime" && exit 1 || echo "0 HIP / 0 ROCr OK"
./build-kfd-native/test_kfd_native_cxx23
./build-kfd-native/test_kfd_wave_abcd_ports
```

### 3. Run Unified A/B Benchmarks (`kfd_unified_bench.py`)
```bash
# Baseline (default prefill16 + tree16)
python3 tools/kfd_unified_bench.py \
  --binary build-kfd-native/strata-glimmer-kfd \
  --hsaco-dir build-kfd-native/hsaco \
  --model /path/to/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf \
  --draft-model /path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --variant default --dflash2 tree --ctx 4096 \
  --output /tmp/kfd_bench_baseline.json

# Wave 3 Candidate (PF64 prefill + Tree32 adaptive speculative decode)
python3 tools/kfd_unified_bench.py \
  --binary build-kfd-native/strata-glimmer-kfd \
  --hsaco-dir build-kfd-native/hsaco \
  --model /path/to/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf \
  --draft-model /path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --variant prefill64 --dflash2 tree32 --ctx 4096 \
  --baseline-json /tmp/kfd_bench_baseline.json \
  --output /tmp/kfd_bench_wave3_tree32.json
```
