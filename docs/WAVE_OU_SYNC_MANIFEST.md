# Wave O–Y Sync Manifest

<!-- docs-status: historical -->
> **履歴 / Historical reference.** PR #20 と Wave O–Y の当時の同期記録。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

- **Updated**: 2026-12-07 (Wave O–U baseline snapshot `2026-12-07 01:01:39 UTC` + Wave V–Y & `patches/wave_ow/*.patch` PR #20 sync update)
- **Local Branch / Base HEAD**: `feat/rx7800xt-breakthrough-phase-abc` @ `f1b8a2a` (`origin/rx7800xt-opt`)
- **PR #20**: `pengin0503/Strata#20` (open) — head `feat/rx7800xt-breakthrough-phase-abc`
- **Local Working Tree**: 78 modified tracked files (`git diff --stat`: `78 files changed, 7903 insertions(+), 1138 deletions(-)`) + untracked Wave O–Y docs/tests/tools/patches (including `patches/wave_ow/` 11 split patches)
- **Wave O–W Split Patches (`patches/wave_ow/*.patch`)**: **11 / 11 pushed to PR #20** (deterministic lexical order `01`..`11`, applied idempotently via `./tools/APPLY-WAVE-OW-LARGE-PATCHES.sh --apply`)
- **Original Wave O–U Snapshot Breakdown** (pre-Wave W/X/Y split-patch push @ `f46bc48`, 117 files):
  - Already pushed & identical in PR #20: **42**
  - Pending push (modified locally after PR #20): **19**
  - Pending push (not yet in PR #20): **56** (large-file deltas subsequently packaged into `patches/wave_ow/01..11*.patch` and pushed to PR #20)
  - Present in PR #20 remote only (not in local working tree): **1** (`docs/RX7800XT_PHASE_I_ULTIMATE_OPT.md`)

## Wave O–W Split Large-File Patches (`patches/wave_ow/*.patch` — 11 / 11 Pushed to PR #20)

All 11 split patches covering the large modified engine/terminal files are synced and pushed to PR #20 (`pengin0503/Strata#20`). Apply or verify them on bare-metal Ubuntu 24.04.5 + ROCm 10.2.0 using `./tools/APPLY-WAVE-OW-LARGE-PATCHES.sh --check` / `--apply` (or `--dry-run` / `--reverse`).

| # | Patch File | Target File(s) | Lines | Bytes | SHA-256 | PR #20 Status |
|---:|---|---|---:|---:|---|---|
| 01 | `patches/wave_ow/01_cmake_and_core_small.patch` | `engine/CMakeLists.txt`, `engine/cmake/strata_gpu_engine.cmake`, `engine/src/core/{conversation_snapshot,dflash2,expert_source,layer,verify}.cpp` | 494 | 30,978 | `b3b7b45b267ed56fa081e5ae2b92dcf53e3db56b86d1677e3715be83fb5b64d9` | Pushed (PR #20) |
| 02 | `patches/wave_ow/02_core_mtp_and_cpu_pool.patch` | `engine/src/core/mtp.cpp`, `engine/src/kernels/cpu/pool.cpp` | 731 | 39,973 | `37a99e3adfb12f9e40670b6625bc4c66d57ac67ee62d34f4b19000f1ec893448` | Pushed (PR #20) |
| 03 | `patches/wave_ow/03_cpu_iq_avx512.patch` | `engine/src/kernels/cpu/iq_avx512.cpp` | 716 | 47,719 | `528f9836303bf089cfd4fa8d5cb7d9684f5179c970e7b4f2f1edc1edba5ce518` | Pushed (PR #20) |
| 04 | `patches/wave_ow/04_cuda_iq_kernels_part1.patch` | `engine/src/kernels/cuda/iq_kernels.cu` (part 1) | 591 | 35,517 | `8330a9577bac44c9393b6746d6bdc116e02d62e00203202a7cdc523cf486841f` | Pushed (PR #20) |
| 05 | `patches/wave_ow/05_cuda_iq_kernels_part2.patch` | `engine/src/kernels/cuda/iq_kernels.cu` (part 2) | 358 | 26,725 | `4681b2888c5a03c63bbe1a24fd183491b21215e53f705fdc9f38897603c300d0` | Pushed (PR #20) |
| 06 | `patches/wave_ow/06_cuda_qsa_decode_prompt.patch` | `engine/src/kernels/cuda/i8_expert.cuh`, `engine/src/kernels/cuda/qsa_decode_attn.cu`, `engine/src/kernels/cuda/qsa_prompt_attn.cu` | 720 | 43,006 | `275fb9718b67df1109630302864c52bd4e93cacde21653190fb683f8d795a182` | Pushed (PR #20) |
| 07 | `patches/wave_ow/07_cuda_qsa_select_and_verify.patch` | `engine/src/kernels/cuda/qsa_select.cu`, `engine/src/kernels/cuda/verify_kernels.cu` | 840 | 40,488 | `cd036defa9e07ed54fdd80fd29ad3444fb30240e05b9ddd2b3dbd4eb08897611` | Pushed (PR #20) |
| 08 | `patches/wave_ow/08_prefill_kernels.patch` | `engine/src/prefill/kernels.cu` | 608 | 37,408 | `583e388a4231eb32630ea079e6ac3d805bb5babf9b48c341933122eade605df1` | Pushed (PR #20) |
| 09 | `patches/wave_ow/09_prefill_cpp_and_q4lite_terminal.patch` | `engine/src/prefill/prefill.cpp`, `engine/src/q4lite/q4_engine.cu`, `engine/src/q4lite/q4_main.cpp`, `terminal/tools/qwen4_intake.py` | 512 | 37,448 | `68224ae762043773819d179960c670cbd7b2740135796b5f45b6e93b28068462` | Pushed (PR #20) |
| 10 | `patches/wave_ow/10_program_generate_part1.patch` | `engine/src/program/generate.cpp` (part 1) | 556 | 37,465 | `1e991ced04b441b18669a8ae8287e14e3795498a282ec67f292a8f14e1da6eae` | Pushed (PR #20) |
| 11 | `patches/wave_ow/11_program_generate_part2.patch` | `engine/src/program/generate.cpp` (part 2) | 431 | 29,883 | `1edf247e4039cf5a0e34edea5f7c29e096b015bbef25b7804883d8df86e938b6` | Pushed (PR #20) |

## Wave X & Wave Y RDNA3 (`gfx1101`) Opt-In Speed Flags

All 7 flags default to **OFF** when unset (preserving `ΔKLD = 0.0` baseline behavior) and are gated for bare-metal ROCm 10.2.0 A/B evaluation under Stage `05b_kld_gate` (`Gold <= 0.001`, `Silver <= 0.005`, `> 0.005` immediate REJECT):

| Flag | Source File | Default (`gfx1101`) | Summary |
|---|---|---|---|
| `STRATA_ROUTE_WIN=1` | `engine/src/core/verify.cpp` | OFF | Batched MoE routing across the verify window (bitwise equal outputs; keep `=0` on long context if neutral/regressed). |
| `STRATA_Q4_HC_WAVE32_FUSE=1` | `engine/src/q4lite/q4_hc.cu` | OFF | Wave32 fused hyper-connection norm + FWHT-128 (`k_hc_norm_rot_w32` for `D == 2048`): 32 B LDS (vs 8,320 B), single-pass `float4` I/O, 1 WGP-safe barrier. |
| `STRATA_Q4_MIXERS_WAVE32=1` | `engine/src/q4lite/q4_mixers_fn.cu` | OFF | 1-Wave32/block `fwht128_wave32_kernel` for small-M (`n128 <= 256`) spreading 32+ blocks across 60 CUs + extended `gemv_f32_pair` fusion up to `N/B <= 16`. |
| `STRATA_Q4_MTP_WAVE32=1` | `engine/src/q4lite/q4_mtp.cu` | OFF | Wave32 `float4` vectorized MTP kernels: zero-spill single-pass RMSNorm (`dim == 2048`), broadcast add, SwiGLU, and fused `hc_down_act` + `w_up` GEMV + `hc_mix`. |
| `STRATA_QSA_ROWS=1` | `engine/src/kernels/cuda/qsa_select.cu` | OFF | QSA decode/verify block scores (`block_scores_rows_kernel`) keeping up to 4 queries in registers (bitwise-exact vs `block_scores_multi_kernel`). |
| `STRATA_MTP_HIP_PRIO=1` | `engine/src/core/mtp.cpp` | OFF | High-priority HIP draft stream for MTP speculative decoding (default on `gfx1200`/`gfx1201`, opt-in `=1` on `gfx1101`, `=0` off). |
| `STRATA_ATTN_PRE75=1` | `engine/src/kernels/cuda/qsa_decode_attn.cu` | OFF | PR #540 Wave32 DPP chunked QSA decode/verify attention kernel (fewer shuffles, bit-exact; `=0` restores default kernel). |

## Bare-Metal Ubuntu 24.04.5 + ROCm 10.2.0 Turnkey Flow & Wave X/Y Artifacts

Execution order on bare-metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 (`gfx1101`, keeping `HSA_OVERRIDE_GFX_VERSION` and `GPU_MAX_HW_QUEUES` unset):

1. `./tools/APPLY-WAVE-OW-LARGE-PATCHES.sh --apply` — idempotently apply all 11 `patches/wave_ow/*.patch` files (`--check` / `--dry-run` / `--reverse` supported).
2. `./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply` — configure ROCm 10.2.0, `render`/`video` groups, `memlock unlimited`, and kernel tuning.
3. `./tools/DOWNLOAD-QWEN4-STACK-LINUX.sh` — fetch `IQ3_XXS` + `Q5_1` PLE + `ja-kit` (`output-head-ja-cond-a20-q6_k.gguf`).
4. `wave_vw_regression_test` — compile and run standalone host C++17 regression suite (`g++ -std=c++17 -O2 -Iengine/include engine/tests/core/wave_vw_regression_test.cpp -o /tmp/wave_vw_regression_test && /tmp/wave_vw_regression_test`).
5. `./tools/ROCM-TELEMETRY-WATCH-LINUX.sh` + `./tools/AGY-VERIFY-RX7800XT-LINUX.sh --write-report` — run 6-stage verification + Stage `05b_kld_gate` while recording live VRAM/GPU/RAM/Swap (`zero_ssd_ok`) telemetry.
6. `./tools/SERVE-RX7800XT-LINUX.sh --profile 256k-coding` (or `512k-zero-ssd` / `japanese-chat` / `baseline`) + `./tools/BENCH-JAPANESE-QUALITY-LINUX.sh` (`--self-test` and live `/v1/chat/completions` Japanese + coding quality check).
7. `./tools/INSTALL-SYSTEMD-USER-SERVICE.sh --profile 256k-coding --enable` — render and enable `~/.config/systemd/user/strata-rx7800xt.service` from `tools/strata-rx7800xt.service.template`.

| File | Lines | SHA-256 | Role |
|---|---:|---|---|
| `engine/tests/core/wave_vw_regression_test.cpp` | 882 | `6e31d90bffc106984abc070381137ccc938c47d9ae227d9d1996bd3a00b68f6f` | Wave X5 standalone host C++17 regression test (opt-in defaults OFF, `linux_mem_tune`, `photon_hip`, `qsa_idx8`, `kv_grow_rules`, 0-SSD invariants) |
| `tools/APPLY-WAVE-OW-LARGE-PATCHES.sh` | 141 | `6b9900cfb52c0f02c79f688d225e2ff3f539ae3b372f6d4c50d5e2bac871a945` | Idempotent applier/checker/reverser for all 11 `patches/wave_ow/*.patch` files |
| `tools/BENCH-JAPANESE-QUALITY-LINUX.sh` | 1,096 | `64d37f2b7cb847436601ecfa10ed4891fcd969d72bb4e1888bba1e25e104d273` | Wave X2 Japanese + Coding dual-use quality suite (`--self-test`, `--dry-run`, zero Hanzi/Cyrillic/Hangul leakage, AST/JSON validation) |
| `tools/ROCM-TELEMETRY-WATCH-LINUX.sh` | 705 | `11f5c7048a6673786a3a0291ef56ef6273b2b9d90f34f7fa116a586739047e9c` | Wave X3 live RX 7800 XT VRAM/clock/temp/power + `/proc/meminfo` + strict `zero_ssd_ok` watcher (`table`/`csv`/`jsonl`) |
| `tools/INSTALL-SYSTEMD-USER-SERVICE.sh` | 281 | `a2a4e0491b4eecfa336efaeff62d054ddafbcdcb5bbc94f102290dfc1a089067` | Installs `~/.config/systemd/user/strata-rx7800xt.service` (`--profile`, `--dry-run`, `--enable`, `--uninstall`) |
| `tools/strata-rx7800xt.service.template` | 24 | `a2ba3d2d4dade58664f45e285b0fed5bd20ea9df950783563bb27f027a17d2dc` | `systemd --user` unit template for `SERVE-RX7800XT-LINUX.sh` |
| `tools/ANTIGRAVITY-ONECLICK-PROMPT.md` | 171 | `21e29f0c084d5bdfdc8d8e0c48cba03a91a07e25d887f520f45fbc4981bc3eef` | Copy-paste `agy` verification & operations prompts (Steps 1–5) |
| `tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh` | 851 | `2735c788c9bd5d92901e21cf50c290d1fe4337921cdc1c5965a06a6395f9d889` | Ubuntu 24.04.5 LTS + ROCm 10.2.0 (`gfx1101`) turnkey OS/permission/kernel setup |
| `tools/DOWNLOAD-QWEN4-STACK-LINUX.sh` | 589 | `337eccc5685f423cf4d580244d60ef092a65832c75d754931a37a04eb2468669` | Official `IQ3_XXS` + `Q5_1` PLE + `ja-kit` stack downloader |
| `tools/SERVE-RX7800XT-LINUX.sh` | 522 | `1548e3ce1bfb04e43db25e6dbabe4fba987ea14e28d4e65ada2d05684633bd10` | Profiled Linux OpenAI-compatible server launcher (`256k-coding`, `512k-zero-ssd`, `japanese-chat`, `baseline`) |
| `docs/QWEN4_AGENT_CLIENTS_GUIDE.md` | 212 | `183050c80d719c8a7086bf155eee44cc476bbe42735924e01d531663f3cc63b3` | Agent client integration guide for local Qwen4 serving |

## Category Summary (Wave O–U Baseline Snapshot)

| Category | Total | Modified (`M`) | Untracked (`??`) | Pushed (PR #20) | Pending (Updated) | Pending (New to PR) |
|---|---:|---:|---:|---:|---:|---:|
| Engine CUDA/HIP Kernels | 36 | 34 | 2 | 6 | 6 | 24 |
| Engine Core/CPU/Platform | 48 | 41 | 7 | 20 | 4 | 24 |
| Tests | 9 | 1 | 8 | 5 | 2 | 2 |
| Tools/Scripts | 19 | 2 | 17 | 7 | 6 | 6 |
| Docs | 5 | 0 | 5 | 4 | 1 | 0 |
| **Total** | **117** | **78** | **39** | **42** | **19** | **56** |

## Engine CUDA/HIP Kernels (36 files)

| Git | File | Diff | Lines | SHA-256 | PR #20 Status |
|---|---|---|---:|---|---|
| `M` | `engine/include/strata/hip_compat/intrinsics.hpp` | `+52/-0` | 218 | `32d8a78cd14e6fea45b881820e6c2c2df119b8dd5c55671c35908d78c5b22182` | Pushed (PR #20) |
| `M` | `engine/include/strata/kernels/octave_kv_gfx1101.hpp` | `+57/-8` | 311 | `672d389c9c3d23c887b96b97a875558745378408df8aafac70910ec958e44f01` | Pushed (PR #20) |
| `M` | `engine/include/strata/kernels/qsa_decode_attn.hpp` | `+8/-3` | 90 | `51ac804aef567d42a1a3e449554a861f6d4a6bceed86e7f30ce24a4d19875bab` | Pending push (not in PR #20) |
| `M` | `engine/include/strata/kernels/qsa_indexer_int8.hpp` | `+95/-34` | 672 | `c521a052ae147c760900d850fac0c5ac84e73831b178fbdcdfde3b17da041e25` | Pushed (PR #20) |
| `??` | `engine/include/strata/kernels/qsa_indexer_int8_hip.cuh` | `+665/-0 (new)` | 665 | `43f290d15bdd989869e3b8ac98467b019c3c097b673081f8bbfb037266c578fa` | Pending push (not in PR #20) |
| `??` | `engine/include/strata/kernels/qsa_photon_hip_wave32.hpp` | `+1277/-0 (new)` | 1277 | `30fc2b2c17b23e0c8fb54e19548c77395a449aa5bf17df5625d1dc4abde9ce9a` | Pending push (not in PR #20) |
| `M` | `engine/include/strata/kernels/rdna3_bf16_wmma_fa.hpp` | `+12/-4` | 589 | `3582a12c26f669fbcdadd42c16a12d5b155b04d25e9836fe68f8ebc4ff3ba28c` | Pending push (not in PR #20) |
| `M` | `engine/include/strata/kernels/verify_kernels.hpp` | `+14/-0` | 272 | `7ff1ad4204ce92e2c6e87c245c8a1be53b2595aa4f8d2a0120afa0527812aab8` | Pending push (not in PR #20) |
| `M` | `engine/src/core/device.cu` | `+17/-1` | 485 | `ec53434adc19662c4f57614f9fd6e635cadb9160c128a2c9ecce7ff25abe97a2` | Pending push (not in PR #20) |
| `M` | `engine/src/kernels/cuda/dequant_bf16.cu` | `+51/-16` | 554 | `c0e2f94ffa0b0278f7b14c36e28c883e71f39158beadf9deb4ee7fbab68fbe3d` | Pushed (PR #20) |
| `M` | `engine/src/kernels/cuda/elementwise.cu` | `+8/-0` | 490 | `b7e20ba4a523810a27d7df329a63c72aeec808703ec0b3a9080bc9df8bf8d83d` | Pending push (not in PR #20) |
| `M` | `engine/src/kernels/cuda/fused_gdn.cu` | `+302/-5` | 522 | `63cb77449838dccfe63c26656ad6bc26186e2167b3ce060e46927fc68c093a7a` | Pending push (updated since PR #20) |
| `M` | `engine/src/kernels/cuda/i8_expert.cuh` | `+4/-2` | 1253 | `a884ca0ca3745bb7ca740ed5d75a0822435bf54bf008e1c0e828fca6407203d2` | Covered by `patches/wave_ow/06` (Pushed to PR #20) |
| `M` | `engine/src/kernels/cuda/iq_kernels.cu` | `+480/-86` | 8376 | `01c87ca94f86ca200c580d12e9951947137d719af84f24fee6ca142ac53865e8` | Covered by `patches/wave_ow/04`–`05` (Pushed to PR #20) |
| `M` | `engine/src/kernels/cuda/kv_q4.cu` | `+69/-13` | 351 | `6aaefd5634c3767a8c3a17c9690f23bf1f53e9bef7184b7d3ce5144594996055` | Pending push (not in PR #20) |
| `M` | `engine/src/kernels/cuda/kv_q8.cu` | `+86/-24` | 335 | `d7017a4cafb907edaf528b700d92db38c3add99a132056a0849fd28edd8355e4` | Pending push (not in PR #20) |
| `M` | `engine/src/kernels/cuda/native_rope.cu` | `+7/-3` | 244 | `90ca08f23a91a8d1861ca437d70c2bbb14ebbcab6f7fbbbbe29138f7d8b41f92` | Pending push (not in PR #20) |
| `M` | `engine/src/kernels/cuda/qsa_decode_attn.cu` | `+130/-20` | 1480 | `c47fa5ff283be41eea41a62c2e6f54b831f2a31d7bed5e8b77bd0cb2e5387c79` | Covered by `patches/wave_ow/06` (Pushed to PR #20) |
| `M` | `engine/src/kernels/cuda/qsa_pattn.cu` | `+37/-3` | 492 | `9fecccb0fa24bd0931cdaee67baf6ab3ecd14c1729fa6e66cedc92c4cf43bc6c` | Pending push (not in PR #20) |
| `M` | `engine/src/kernels/cuda/qsa_prompt_attn.cu` | `+110/-27` | 2663 | `314a8051e3a7b50d9371e64afed8e2b02552e8f8655bb78ab2958b2d76e76394` | Covered by `patches/wave_ow/06` (Pushed to PR #20) |
| `M` | `engine/src/kernels/cuda/qsa_select.cu` | `+54/-32` | 4046 | `bba3ee2212e2ccb7e1a7e3999d021fab9aa4596456074aad742139dd4d346c72` | Covered by `patches/wave_ow/07` (Pushed to PR #20) |
| `M` | `engine/src/kernels/cuda/rdna_mmvq.cu` | `+98/-9` | 600 | `b05d30562752ef7b7076182d1444425862e97a6173ca867063b416ee60e21239` | Pushed (PR #20) |
| `M` | `engine/src/kernels/cuda/verify_kernels.cu` | `+276/-2` | 2494 | `cedb6d457da6292e93d33d9e90d875ccb04576124c0dd459fd6d2fd21cabf648` | Covered by `patches/wave_ow/07` (Pushed to PR #20) |
| `M` | `engine/src/prefill/kernels.cu` | `+211/-100` | 3917 | `6e3c026c78f3ddebb2dd85f3a3f28774391f4c8cab44c7f0bc7ac92587523612` | Covered by `patches/wave_ow/08` (Pushed to PR #20) |
| `M` | `engine/src/prefill/wmma_gemm.cu` | `+155/-15` | 990 | `d6f73e44d8bce27a015a0a03fecaf64846e2caed6dbcb93797f8e106a8dea0ac` | Pending push (not in PR #20) |
| `M` | `engine/src/prefill/wmma_gemm.h` | `+11/-0` | 66 | `912a31fd91610e3516fc7f359a07c13b83722329e7eaf004c54593b1d965be44` | Pending push (updated since PR #20) |
| `M` | `engine/src/q4lite/q4_elastic.cu` | `+156/-11` | 842 | `ff85805de43b37887ccaf01a6a594e399c61681c75fcd15f790b5822e913b14d` | Pending push (not in PR #20) |
| `M` | `engine/src/q4lite/q4_engine.cu` | `+63/-12` | 1229 | `e0fd35ed5553cb30a243c4ee6f6758b0752862f875a45a99c114770ff183b992` | Covered by `patches/wave_ow/09` (Pushed to PR #20) |
| `M` | `engine/src/q4lite/q4_gemv.cu` | `+154/-0` | 476 | `ac4729181571dfbbe6927ec3e5ee14830257ccedc469384c465ec67b942adfc5` | Pending push (updated since PR #20) |
| `M` | `engine/src/q4lite/q4_glue.cu` | `+8/-7` | 290 | `52d3c86b3eb53a7e27d42d88ac6c2a993accbb7951c2dcdcc5da3673bbf3d988` | Pending push (updated since PR #20) |
| `M` | `engine/src/q4lite/q4_hc.cu` | `+64/-4` | 651 | `4006bd1fa701787cb850421193e3f718f7b9f24d897e83d21e6f882848d2f983` | Pending push (Wave X/Y `STRATA_Q4_HC_WAVE32_FUSE`) |
| `M` | `engine/src/q4lite/q4_mixers_fn.cu` | `+23/-1` | 717 | `f42d994420a1ab87bf7a0407f885fad4f97967b13ee405c7db968d37a62e9f2d` | Pending push (Wave X/Y `STRATA_Q4_MIXERS_WAVE32`) |
| `M` | `engine/src/q4lite/q4_moe_i8_direct.inc` | `+49/-48` | 350 | `2266e64918e49ae0da2dfa252229ccc2618938bb8fbba0063ddb0fd82528ec46` | Pushed (PR #20) |
| `M` | `engine/src/q4lite/q4_mtp.cu` | `+130/-13` | 1181 | `a3cae9e6d8dc8fb68972afa36ce21273cbb7de5fcb9ad299519976e2b9e14f5c` | Pending push (Wave X/Y `STRATA_Q4_MTP_WAVE32`) |
| `M` | `engine/src/q4lite/q4_router.cu` | `+119/-1` | 263 | `2a67e72b950730d6bd6dc0cfcb401fc4de427a077d8a1f53d2df80b45974e818` | Pending push (updated since PR #20) |
| `M` | `engine/src/q4lite/q4_spec.cu` | `+72/-0` | 192 | `36a416aeaddfa504446dc2675494434aebd853bfe93851414aca9d119a64e3f9` | Pending push (updated since PR #20) |

## Engine Core/CPU/Platform (48 files)

| Git | File | Diff | Lines | SHA-256 | PR #20 Status |
|---|---|---|---:|---|---|
| `M` | `engine/CMakeLists.txt` | `+8/-0` | 1097 | `facb72203d77d18a07ce665f00e5d469b4e9adaf75f91cdf4edc4ba9a1aee2b9` | Covered by `patches/wave_ow/01` (Pushed to PR #20) |
| `M` | `engine/cmake/strata_gpu_engine.cmake` | `+8/-0` | 1419 | `7bd62dd6c3d9aded9127ed1ebab307f61b3ce26312c662aac29c20912cdd7444` | Covered by `patches/wave_ow/01` (Pushed to PR #20) |
| `M` | `engine/include/strata/core/cold_dynamic_topk.hpp` | `+86/-0` | 406 | `34dc914748baa04638f156c4f7a1dcf61ec80a348ae3db661116e34f4cf6bf0c` | Pushed (PR #20) |
| `??` | `engine/include/strata/core/format_agnostic_opt.hpp` | `+116/-0 (new)` | 116 | `beecf47bb5315df190c86481d1b4214b8524231b0e49c219c0899b42867460fd` | Pushed (PR #20) |
| `M` | `engine/include/strata/core/kv_1m_budget_planner.hpp` | `+362/-70` | 1037 | `6154de0e315db4375d0e6247827b67c677eaed1061726097eca04e4fc945f634` | Pending push (not in PR #20) |
| `M` | `engine/include/strata/core/kv_grow_rules.hpp` | `+392/-8` | 432 | `32be244b4b4e25d7eac54a8c1519da095c7fff98cb461f3a54c13e4a947464af` | Pending push (updated since PR #20) |
| `??` | `engine/include/strata/core/phase_sampling.hpp` | `+213/-0 (new)` | 213 | `e96bd670e7435d5e6eaf151e808dcfe9f82d86b915518bca678785d931207051` | Pushed (PR #20) |
| `??` | `engine/include/strata/core/qsa_host_kv_offload.hpp` | `+571/-0 (new)` | 571 | `b30d67d2427ad26c5fab93675893ca972d3a8044ce01ac5e5ca3aa5d22659d91` | Pushed (PR #20) |
| `??` | `engine/include/strata/core/qsa_photon_residual.hpp` | `+520/-0 (new)` | 520 | `883bc035e48613d6c7c85dcf011df7f01c2938991d19dd1a1753080826711b6f` | Pushed (PR #20) |
| `M` | `engine/include/strata/core/resident_ram_copy.hpp` | `+8/-2` | 71 | `85c82f527746922b848387177018dd60372291c4f3694ff53a0ac9ef239254ce` | Pushed (PR #20) |
| `??` | `engine/include/strata/core/wddm_anti_sawtooth.hpp` | `+123/-0 (new)` | 123 | `190252f3284e20fe662c35a6511e6283d705e29e891cd3f361ab3c63c26025e8` | Pushed (PR #20) |
| `M` | `engine/include/strata/core/zero_copy_moe_mailbox.hpp` | `+10/-0` | 254 | `7e337713f66ccad9b57a1a55f28b3a1c0a8be8a2cec02718107bfd4a26d90a6e` | Pushed (PR #20) |
| `M` | `engine/include/strata/kernels/cpu/iq_avx512.hpp` | `+4/-4` | 41 | `1fecc6762e69dea9866d4838d25749089a081fb5f40ef740ecfee376abf5265f` | Pushed (PR #20) |
| `M` | `engine/include/strata/kernels/cpu/pool.hpp` | `+7/-1` | 483 | `47095f73f55b7c1cad3332d175102acb9779c5fdfe2ad70b74ea803a5cfc3473` | Pending push (not in PR #20) |
| `M` | `engine/include/strata/kernels/cpu/pool_plan.hpp` | `+10/-2` | 363 | `a7e661819419d9590cc2fef0e6915016e6dbbc1c9f601cfaad6500f0c1754e5f` | Pending push (not in PR #20) |
| `M` | `engine/include/strata/ngram/ple_reader.hpp` | `+2/-0` | 102 | `b248dfc63e8cc2a86fa0ccd7c2dc464e72b709c4c5091e66ec10cfe33e55a68a` | Pending push (not in PR #20) |
| `??` | `engine/include/strata/platform/large_pages_win32.hpp` | `+107/-0 (new)` | 107 | `6a147ec2ec0e68e29a44c4a8d46bf21c9b0c9268582277c5d8b389c20a316fe4` | Pushed (PR #20) |
| `??` | `engine/include/strata/platform/linux_mem_tune.hpp` | `+467/-0 (new)` | 467 | `6414bd9ea8fec6b2737a129b020ec7ce02415529bb2f5dbb82d3bb31bb122ee3` | Pending push (not in PR #20) |
| `M` | `engine/include/strata/spec/mtp_cum_window.hpp` | `+76/-1` | 226 | `73b9f48d4825c58c0560725f88fe197f47e7d07d11edfe8f8913fee6bfb326c9` | Pending push (updated since PR #20) |
| `M` | `engine/include/strata/spec/suffix_drafter.hpp` | `+7/-0` | 90 | `1174b3c4174f5df4cdb131ac16cbb8c02c1d0900721c731f29956c797231f927` | Pushed (PR #20) |
| `M` | `engine/src/core/conversation_snapshot.cpp` | `+4/-3` | 1253 | `fcd8053b9a7371aedab88fb76ddd4cd02c42b82684f589c221f4e7a192d69ee2` | Covered by `patches/wave_ow/01` (Pushed to PR #20) |
| `M` | `engine/src/core/dflash2.cpp` | `+17/-3` | 1289 | `e3714c1657c396c404a7b336a4457facd6a5cc64d6d5b01c59ff3a0d3b04032a` | Covered by `patches/wave_ow/01` (Pushed to PR #20) |
| `M` | `engine/src/core/expert_cache.cpp` | `+38/-5` | 1138 | `013fa302a610c7bb44790af424ec03ddaf5e18f93f0ddc285dd5688befe52d00` | Pending push (not in PR #20) |
| `M` | `engine/src/core/expert_source.cpp` | `+6/-1` | 7424 | `b157f9bb67dc4471b771a0755d3806570600a66a729c691d7f603bd1b95275db` | Covered by `patches/wave_ow/01` (Pushed to PR #20) |
| `M` | `engine/src/core/layer.cpp` | `+8/-5` | 1839 | `ce7dde8b41a3dba0a341bd9c1a46131a29bf711b400a00ea82e88529fffedfa1` | Covered by `patches/wave_ow/01` (Pushed to PR #20) |
| `M` | `engine/src/core/mtp.cpp` | `+199/-89` | 2984 | `8b617ed1870d5e3861129f65df543fcea1b4a47a75f4cb3b80d0a6eec5b7e7f7` | Covered by `patches/wave_ow/02` (Pushed to PR #20) |
| `M` | `engine/src/core/native_dense.cpp` | `+3/-1` | 799 | `81efd8b7d771e67652e55a4b8da03cfd7a8009605c2bfda5f9b860534a56e6dd` | Pending push (not in PR #20) |
| `M` | `engine/src/core/verify.cpp` | `+139/-16` | 6489 | `c8edd49759262431f0bfcbef0a286730b25663426e0530c9b7882d3eebefa792` | Covered by `patches/wave_ow/01` (Pushed to PR #20) |
| `M` | `engine/src/kernels/cpu/iq512_gather_parity.cpp` | `+48/-13` | 111 | `7b9797427eecefeed56f530f7859d7191759234d61c62ae897aac6095a2a19ec` | Pushed (PR #20) |
| `M` | `engine/src/kernels/cpu/iq_avx512.cpp` | `+495/-93` | 1299 | `17550b93cf4a282fc816fb80b0d62c55e554a66c7df55ba6900467c1d9d1c331` | Covered by `patches/wave_ow/03` (Pushed to PR #20) |
| `M` | `engine/src/kernels/cpu/native_arithmetic_parity.cpp` | `+14/-1` | 141 | `704234c8d2b291e0f8dbdc20b350ce014b58065ac6a451413f6825b1f5e5f8b2` | Pushed (PR #20) |
| `M` | `engine/src/kernels/cpu/native_expert.cpp` | `+80/-21` | 834 | `6bbbf05de781ca4120eb71c6033f8bf7b4c1552a42bc1b99e7712552dc711940` | Pending push (not in PR #20) |
| `M` | `engine/src/kernels/cpu/pool.cpp` | `+96/-14` | 1964 | `91feef5b29e0a94c932e29ad52fb1033fd064c0b8c95388938f052de771ae2cb` | Covered by `patches/wave_ow/02` (Pushed to PR #20) |
| `M` | `engine/src/kernels/ngram.cpp` | `+91/-2` | 1016 | `629db3a18c9bc068b90f389ea7e73722cd659e6e39e2455bb94eaf6e4c521277` | Pending push (not in PR #20) |
| `M` | `engine/src/ngram/ple_reader.cpp` | `+106/-3` | 966 | `b7e1af95a80345cc8f22cb9f2a2c6069cea009eaea0d00053b9e75a9d30ee72e` | Pending push (not in PR #20) |
| `M` | `engine/src/prefill/prefill.cpp` | `+129/-32` | 9888 | `8cee91d1bffe8669e7422b3994bdf3594ea0588a6f5b57f8965ad0d173ffe139` | Covered by `patches/wave_ow/09` (Pushed to PR #20) |
| `M` | `engine/src/program/generate.cpp` | `+328/-46` | 26037 | `745c90774a6766296a1f18a03f8d7314a8051a621cd3db3ace4f6327ee615f86` | Covered by `patches/wave_ow/10`–`11` (Pushed to PR #20) |
| `M` | `engine/src/q4lite/q4_elastic.hpp` | `+1/-0` | 96 | `68b000593c111e4032f1258c8a872869167b956196572cfe9f01d28e1869f0ec` | Pushed (PR #20) |
| `M` | `engine/src/q4lite/q4_engine.hpp` | `+2/-0` | 141 | `8a61e9b9065a06f70522a580a288389f423049e9ab25ff41d79c8e44157edca1` | Pushed (PR #20) |
| `M` | `engine/src/q4lite/q4_gemv.hpp` | `+4/-0` | 20 | `7e57c96346d4c91d81b2d578ccece0d451ff9faa9a3a9dc48549aa9ad9e19f9b` | Pushed (PR #20) |
| `M` | `engine/src/q4lite/q4_glue.hpp` | `+1/-1` | 45 | `6d6c1c736019ed468e42ec521759bec9f05c23237b656351ee81c9d93553d9ff` | Pending push (updated since PR #20) |
| `M` | `engine/src/q4lite/q4_main.cpp` | `+5/-1` | 896 | `f0c7c3b7b619bb9071940204e8ee9f5e20c9129a3105cb4aff3615fcef36fdf4` | Covered by `patches/wave_ow/09` (Pushed to PR #20) |
| `M` | `engine/src/q4lite/q4_mixers.hpp` | `+2/-0` | 85 | `919ed7657b2b360b37bd1d847e03bc87ea25d2bbc172573e69d455aae23443ba` | Pushed (PR #20) |
| `M` | `engine/src/q4lite/q4_mtp.hpp` | `+5/-0` | 144 | `3c17f149d860a2d82ffa3a4eb902a28b5b042456f8040a40e517b5b230b5f6e2` | Pushed (PR #20) |
| `M` | `engine/src/q4lite/q4_serve.hpp` | `+35/-8` | 553 | `ca55777862731370fefd390e16abc56a494138aa895fba8f3565a0a0c891a5a3` | Pending push (not in PR #20) |
| `M` | `engine/src/q4lite/q4_serve_batch.hpp` | `+2/-1` | 435 | `643ed7258605ec5bbeaa99e24e41e341afc3c4fbb5ed946ccc720677d397aa4e` | Pushed (PR #20) |
| `M` | `engine/src/q4lite/q4_spec.hpp` | `+12/-0` | 42 | `61cd67d2e0c2de78f9bbad64be6e29df7f44179c517488749192276ca652ed49` | Pending push (updated since PR #20) |
| `M` | `engine/src/spec/suffix_drafter.cpp` | `+44/-2` | 362 | `96c52127ca68b55b3fe9ed473f358c31224f7177e50540854bc62650e05158b4` | Pushed (PR #20) |

## Tests (10 files)

| Git | File | Diff | Lines | SHA-256 | PR #20 Status |
|---|---|---|---:|---|---|
| `M` | `engine/tests/core/kv_grow_rules_test.cpp` | `+457/-2` | 512 | `ed360c1e81714d8cdc371be08586bac8f9ee2937c3e0ee99b22c79c2b72a2f86` | Pending push (updated since PR #20) |
| `??` | `engine/tests/core/linux_mem_tune_test.cpp` | `+324/-0 (new)` | 324 | `d9a8e8687f6b369d52d27b64c43d9e5c7d37a13f476a37a7dc9d536a82a201af` | Pending push (not in PR #20) |
| `??` | `engine/tests/core/qsa_host_kv_offload_test.cpp` | `+241/-0 (new)` | 241 | `affd0aacd9aae8a3db3414f8b1b72e59a333678c455f1fd3c7646006a7749bf9` | Pushed (PR #20) |
| `??` | `engine/tests/core/qsa_indexer_int8_test.cpp` | `+329/-0 (new)` | 329 | `abc2cf8e8e3e9e831232671b5c97f3558705d8838c35b552510325e5f59e8ae3` | Pushed (PR #20) |
| `??` | `engine/tests/core/qsa_photon_hip_wave32_test.cpp` | `+371/-0 (new)` | 371 | `d929e22078e573ea0ca81008336f39cd5c549673de4e4af6fa9a741edf83c154` | Pending push (not in PR #20) |
| `??` | `engine/tests/core/qsa_photon_residual_test.cpp` | `+262/-0 (new)` | 262 | `e799fe2ed639e88bed12bea68ff3c6ffce5ed83e7010183657254826a81b75c3` | Pushed (PR #20) |
| `??` | `engine/tests/core/wave_vw_regression_test.cpp` | `+882/-0 (new)` | 882 | `6e31d90bffc106984abc070381137ccc938c47d9ae227d9d1996bd3a00b68f6f` | Wave X5 host regression suite |
| `??` | `engine/tests/core/wddm_anti_sawtooth_test.cpp` | `+55/-0 (new)` | 55 | `b1664b39c88c2478ee07ba417c7437e2a31de9ac5e1b7973f199e44ddb77854b` | Pushed (PR #20) |
| `??` | `engine/tests/rx7800xt_breakthrough_phase_bc_test.cpp` | `+228/-0 (new)` | 228 | `3aa8cad9772b4be10ce599bcc57db96712eae3ab94dc9d7195e93a5631706023` | Pushed (PR #20) |
| `??` | `engine/tests/rx7800xt_phase_ef_test.cpp` | `+214/-0 (new)` | 214 | `a4216f08d86b5f35c336e6300986c30de1e382123366e21d8f7d50bbbafa7bb4` | Pending push (updated since PR #20) |

## Tools/Scripts (Wave O–U Baseline — 19 files; see Turnkey Table above for Wave V–Y additions)

| Git | File | Diff | Lines | SHA-256 | PR #20 Status |
|---|---|---|---:|---|---|
| `??` | `patches/rx7800xt_breakthrough_phase_bc_large_files.patch` | `+792/-0 (new)` | 792 | `af8b08ce50e206b74b130c993fb12f13ff09337ce9eab3574be7e97351cf63cc` | Pending push (updated since PR #20) |
| `??` | `patches/rx7800xt_breakthrough_phase_bcde_consolidated.patch` | `+1734/-0 (new)` | 1734 | `1c2430e175e94e5db7d6937705a05bdd21baa72b0f60094b47e535f309b9e9c2` | Pending push (updated since PR #20) |
| `??` | `patches/rx7800xt_breakthrough_phase_d_format_agnostic.patch` | `+129/-0 (new)` | 129 | `bb7c99b18ed2222dabd36476e2a03617e41f22004477f3b4d7d2300629beed4d` | Pushed (PR #20) |
| `??` | `patches/rx7800xt_breakthrough_phase_f_delta.patch` | `+789/-0 (new)` | 789 | `c218586b9abab69d67452edcdb4df994f799fc29c24f569d1ba46683f96c123b` | Pushed (PR #20) |
| `??` | `patches/rx7800xt_phase_h_large_files.patch` | `+638/-0 (new)` | 638 | `246bb1292cf4cc816543e7cdb9b8c028dc95a7f542b5c9fa15cfe6addecd9cbb` | Pending push (not in PR #20) |
| `??` | `patches/rx7800xt_phase_ij_large_files.patch` | `+1068/-0 (new)` | 1068 | `84460576fe72497a8d80d8c19ee2e7f69f1f6b68d3626ea00ad3f85a6150833f` | Pending push (not in PR #20) |
| `M` | `terminal/strata_control/q36_types.py` | `+1/-1` | 94 | `8c52ff49a344a680822596b31db0b3dcb86a1c022ec5a10cc8e3c7aff0a7df42` | Pushed (PR #20) |
| `M` | `terminal/tools/qwen4_intake.py` | `+1/-1` | 1137 | `022e0c088cdd45a5ccf6c4da2c3be3148c362a81c86dc0e673c9d877f23c1314` | Covered by `patches/wave_ow/09` (Pushed to PR #20) |
| `??` | `tools/AGY-VERIFY-RX7800XT-LINUX.sh` | `+1011/-0 (new)` | 1011 | `6c28446aa780bf047a536fce693adccf8f47d334714d639527fde61c8ade2143` | Pending push (not in PR #20) |
| `??` | `tools/APPLY-PHASE-BC-PATCH-WIN11.ps1` | `+48/-0 (new)` | 48 | `8c114245ba433cefb63cdf39e7059227c9d7c76ec578a984a593efe309006e89` | Pending push (updated since PR #20) |
| `??` | `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh` | `+426/-0 (new)` | 426 | `32e21e28ecfdc4f41e5940aa4faed39db9b405fb5a60a3bc6eedab160c76834e` | Pending push (updated since PR #20) |
| `??` | `tools/BENCH-GSQ-RCO-IQ3XXS-WIN11.ps1` | `+211/-0 (new)` | 211 | `8a7ac024ba0859b5d3c88f1c688fac8035b03b760a7dbdd499c3e976043373b6` | Pending push (updated since PR #20) |
| `??` | `tools/BENCH-LONGCTX-RX7800XT-LINUX.sh` | `+1011/-0 (new)` | 1011 | `e6fa6d51a683c07b450516300bdefa7091e32fbbad43772a1423bb06804b1153` | Pending push (not in PR #20) |
| `??` | `tools/BENCH-PHASE-A-RX7800XT-WIN11.ps1` | `+191/-0 (new)` | 191 | `6652d7ad1e44b4af875207b3bcfbae9c1d546dbf05f0f055e2d7a1d6d79d0aa8` | Pushed (PR #20) |
| `??` | `tools/BENCH-PHASE-BC-RX7800XT-WIN11.ps1` | `+113/-0 (new)` | 113 | `09fda6a6070b27ecf595a099559d629e4c92721782d7e532115b6dca69167483` | Pushed (PR #20) |
| `??` | `tools/BENCH-PHASE-D-FORMAT-AGNOSTIC-WIN11.ps1` | `+115/-0 (new)` | 115 | `40db4cdc1f10c2058a2198a410a3395193eaceb189c40017b5eaef6e51f449ce` | Pushed (PR #20) |
| `??` | `tools/BENCH-PHASE-EF-RX7800XT-WIN11.ps1` | `+169/-0 (new)` | 169 | `f7b8fca44c77b85388a6c837006e9153902bee4c47eafde18f382f060c8525a1` | Pending push (updated since PR #20) |
| `??` | `tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh` | `+631/-0 (new)` | 631 | `d33811c24c7195e93cdc6fa01c4669dab3832d13f5256b53cd03175461c231d1` | Pushed (PR #20) |
| `??` | `tools/verify_kld_gate.py` | `+1005/-0 (new)` | 1005 | `632d2d356b52de8828f36681b329622c7dac171ec46c70525904d39749d57184` | Pending push (not in PR #20) |

## Docs (7 files)

| Git | File | Diff | Lines | SHA-256 | PR #20 Status |
|---|---|---|---:|---|---|
| `??` | `README-RX7800XT.md` | updated (2026-12-07) | — | updated locally | Pending push (updated since PR #20) |
| `??` | `docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md` | `+247/-0 (new)` | 247 | `aa1b0572cdae30c30eb6c209f178657004411682535700451e7cb9355feee263` | Pushed (PR #20) |
| `??` | `docs/QWEN4_AGENT_CLIENTS_GUIDE.md` | `+212/-0 (new)` | 212 | `183050c80d719c8a7086bf155eee44cc476bbe42735924e01d531663f3cc63b3` | Pending push (Wave X/Y) |
| `??` | `docs/RX7800XT_PHASE_G_WEB_BREAKTHROUGHS.md` | `+41/-0 (new)` | 41 | `a8e8b8bd79bc793b374b86fd135b69894e4d427b7350ed1046acdde08fb6859b` | Pending push (updated since PR #20) |
| `??` | `docs/RX7800XT_PHASE_H_X_GITHUB_SYNTHESIS.md` | `+37/-0 (new)` | 37 | `a82f3d36279f735bde57dff95149835544869ed42e7ce5151f3365091c55930b` | Pushed (PR #20) |
| `??` | `docs/RX7800XT_PHASE_J_DUAL_ENGINE_SYNTHESIS.md` | `+62/-0 (new)` | 62 | `5e9388a0817e2586b422752e5a9c83d1b247f1600271f1b25eab31c0762855af` | Pushed (PR #20) |
| `??` | `docs/WAVE_OU_SYNC_MANIFEST.md` | updated (2026-12-07) | — | self | Pending push (updated since PR #20) |
