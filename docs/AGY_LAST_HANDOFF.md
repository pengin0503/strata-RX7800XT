# AGY Last Handoff

- **Timestamp (UTC)**: `2026-12-31T12:43:32+00:00`
- **Repository**: `/home/pengin0503/Strata`

## Git State
- **Available**: `True`
- **Branch**: `rx7800xt-opt`
- **HEAD**: `91e4722e7`
- **Dirty Files**: `5`
- **Recent Commits**:
  - `91e4722e7 fix(desktop): restore native Glimmer routing and remove system swap launch vetoes`
  - `b372beffc perf(gfx1101,sm_86): Stage 4 Wave 4F universal 4067 tok/s 256K prefill, Group 1..16 QSA WMMA Q4, WQT=32 QSA scorer & zero-flag 1.48 ms/r RTX 3060 DFlash2`
  - `1d00433ed perf(gfx1101): Stage 4 Wave 4E universal assets, 256K 181.7 tok/s decode & fast dev gate`
  - `c7b05bd69 R11: harden execution ownership and reusable model/build/host assets`
  - `9f73996e1 R10: audit execution boundaries, loader integrity and reusable host paths`

## OS Profile
- **Profile ID**: `linux-headless` (simulated: `False`)
- **Platform**: Ubuntu 24.04.5 LTS (Headless, 2-GPU Hetero) (ROCm KFD native + CUDA sm_86 (--gpu2, OCuLink Gen3 x4))
- **Safe VRAM Cap**: `STRATA_HIP_SAFE_CAP_MIB=15872` (15.50 GiB)
- **HIP Graph Policy**: `STRATA_HIP_GRAPH=opt-in A/B`
- **Note**: Ubuntu 24.04.5 LTS only. RX 7800 XT (gfx1101) headless 15872 MiB cap (iGPU display) + RTX 3060 12 GB (sm_86, --gpu2).
- **Note**: STRATA_HIP_GRAPH is opt-in A/B only (default OFF, requires KLD gate).

## Linux Live Probes
- **ROCm**: available=`True`, hipcc=`/usr/bin/hipcc`, dirs=`['/opt/rocm']`
- **Model Mount (`/mnt/win-k-models`)**: mounted=`False`, read_only=`False`, fstype=`None`
- **Swap (0-SSD Check)**: ok=`False`, swappiness=`0`, active_swaps=`['/swap.img']`

## Hard Invariants
- **0-SSD**: Zero unintended SSD spill and OS swap; deliberate PLE SSD placement is allowed.
- **GPU_MAX_HW_QUEUES**: Must remain UNSET (do not export or override in launch scripts).
- **STRATA_HC_Q8=0**: Reference baseline 0; controlled experiments may vary it, adoption requires quality gates.
- **STRATA_KV_FP8=0**: Reference baseline 0; controlled experiments may vary it, adoption requires quality gates.
- **2-GPU Hetero Topology**: Active: RX 7800 XT 16 GB (gfx1101, 15872 MiB headless cap) + RTX 3060 12 GB (sm_86, OCuLink Gen3 x4, --gpu2). iGPU drives display.
- **No Frozen Paths**: Zero protected/frozen engine source paths. Preserve historical benchmark/research/progress evidence.
- **Adoption Gates**: Adoption requires measured gains, KLD <= 0.006, Needle 3/3, stability, 0 PCIe replays/rollovers, and zero unintended spill.

## Current Records
- [Desktop latency measurements and design](superpowers/specs/2026-12-31-desktop-response-latency.md) (2026-12-31). The swap probe above checks configuration. The desktop measurements saw 0 B used and no page-ins or page-outs to swap.
- **2026-12-29 (`rx7800xt-opt` real-HW verified, RX 7800 XT headless `15,697 MiB` budget + RTX 3060 Gen3 x4 `Rollovers=0`, `SWAP=(0,0)`, Lean 4 Sections 9–10 PASS, `test_kfd_wave_abcd_ports` 36/36 PASS, CI `--kfd-fast` 11/11 PASS):** See [2026-12-29 measured ledger](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261229).
- **Design 1 — `RotG4:k5v4` Cooperative Multi-Q + Split-K Decode (COMPLETE & ADOPTED):** `VGPR=114, LDS=8192 B, 0 B scratch, Wave32, lds_barrier()` (0 `buffer_gl0_inv`). Microbench (`bench_kfd_rotg4_gfx1101`, `max_diff ≤ 4.75e-6`): **`6.72×–20.23×`** (`38.4K M=1 15.64×`, `38.4K M=16 6.72×`, `128K M=16 8.59×`, `256K M=16 20.23×`, `256K M=64 11.72×`). Real E2E (`1-GPU IQ3_S`, `compressed=1`, 11.1K Needle 3/3): Verify16 **`132.30 → 67.90 ms/r` (`1.95×`)**, Decode **`54.46 → 102.22 tok/s` (`+87.7%`)**, Prefill **`332.37 → 426.33 tok/s` (`+28.3%`)**, 16/16 exact Token IDs.
- **Design 2 (Pillar 2C) — `65/35` Vocab-Parallel 202K `Q6_K` LM-Head (COMPLETE & ADOPTED):** `V_amd=131,328 / V_nv=70,720`, `128 B` D2H merge (`KL=0`, `0 B` ptxas spills, `sign_mul` scale-matched, `Df2KfdEngine` `V_out_w_` clamp). Real `2-GPU Q4_K_M` 1-Var A/B: `lm_head_q6k+red` **`2.081 → 1.383 ms` (`-33.5%`)**, Verify16 **`34.001 → 33.508 ms/r` (`min 33.406`)**, **`-368.5 MiB` AMD VRAM reclaimed**, 100% exact Token IDs across V16 + 11K Needle; combined `2-GPU Q4_K_M` `256K` `compressed=1` Needle 3/3 hit **`104.59 tok/s` decode / `488.93 tok/s` prefill** (`amd_vram 15,204.6 MiB`, 16/16 exact Token IDs).
- **Qwen4-35B-A3B Swift GGUF 28 GB 2-GPU — Stage 1 COMPLETE & REAL-HW VERIFIED (`libstrata_cuda_ple_sm86.so`, `STRATA_PLE_CUDA_VRAM=1`, Lean 4 Section 11 PASS, `0 B` ptxas spills):**
- **Same-process HIP (ROCr 10.2) + CUDA (ClosedRM `595.112.07`) coexistence PASS (`EXIT_RC=0`, `Replays 902→902 [+0]`, `Rollovers=0`, `SWAP=(0,0)`)** on `build-linux-gfx1101-q4lite/strata` (`Heretic IQ3_XXS + PLE-Q8_0 + dflash2-q8.df2p`, `STRATA_PLE_CUDA_RESERVE_MIB=2048`, `STRATA_STRICT_ZERO_SSD=1`, `CUDA_VISIBLE_DEVICES` UNSET).
- **Real 8-arm 1-Var A/B (100% bit-exact Token IDs across all arms):** 8K Prefill PLE stall **`151.4 ms (direct) / 223.4 ms (mmap) → 3.5 ms (-97.7% / -98.4%)`**, 8K Prefill **`2,661 / 2,574 → 2,766 tok/s (+3.94% / +7.45%)`**, TTFT **`-266.9 ms`**, Decode `verify host` **`0.275 → 0.032–0.037 ms/r (-86.5% to -88.4%)`**, `148.95 → 150.51 tok/s`, **`0 SSD reads`**, **`-9.70 GiB` DDR5 RAM saved** vs full RAM while keeping `2,048 MiB` RTX 3060 reserve.
- **Stage 2 COMPLETE & REAL-HW VERIFIED (`libstrata_cuda_dflash2_sm86.so` + `sm_86` 2-bit screened draft head + decoupled `native_gu_fused_n64_kernel<16/17/18/21/22>` + `SIDE_MIXER=2` + `DF_BRANCH=1`, Lean 4 Sections 12–13 PASS, `0 B` ptxas spills, `rocprofv3 SCR=0B`, `KL = 0.000000 GOLD`, `Rollovers=0`, `SWAP=(0,0)`):**
- Decoupled `native_gu_fused_n64_kernel` from `qwen4_subwarp` & extended to all 5 Swift IQ formats `{16,17,18,21,22}` → **`VGPR 200–208 → 64`** (4 waves/SIMD), unlocking CU overlap with `STRATA_SIDE_MIXER=2 + STRATA_DF_BRANCH=1` (inter-kernel bubbles **`3.61 → 0.87 ms/r [-76%]`**).

## Next Action Queue
- **GPU なしで進める**　S1 のツール切替と X21 の連続する system 指示を分けて再利用位置を検査する。X22 は専用 prefill 領域の概算で起動できない場合だけ精算を試す。M1 の分割 GGUF（本家18検査中2件に差）、R1 の更新候補の起動検査も進める。
- **実機比較の前に**　D1 の接続済み KFD 計測を使い、冷起動・全ヒット・一部再利用を分け、D2 で Swift の32K固定と保存設定を揃える。
- **実機で判断する**　G1 の RTX 3060 側 KV 記録待ちを短文・64K・128K で分けて測る。X24 は G1 と別に、現行と本家で DFlash2 の検証幅が変わるかを先に記録し、違いが出た入力で確定 tok/s を比較する。G2 の Q8 レイアウトは gfx1101 で実際に通る読取経路を確認する。
- **長文の転送量と常駐率**　X03 の短い別要求による退避、X04 の入力終端までの KV 作業領域、X05 の KV・expert 固定 RAM 合算を個別に比較する。X11 で計測対象の物理 GPU を確認する。
- **38,401 入力の経路を確認**。[判定根拠](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#route) と [再現手順](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#measure) を参照。現行 KFD は圧縮時に `--profile-v16` を拒否する。68.91 ms の RotG4 への帰属は保留。
- **単体で配置を比較**。[36 入力38,401・生成上限512で FP16 と RotG4 を比較](research/RX7800XT_GLIMMER_PORTS_36_47.md#measure) は現行バイナリで試せる。その後、FP16 は [28 同じ行の2ヘッド](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#fp16)、RotG4 は設計 A の4行共有を評価。
- **圧縮サーバー**では [44 境界をまたぐ編集](research/RX7800XT_GLIMMER_PORTS_36_47.md#p44) と、新規入力の [47 先頭の広いタイル](research/RX7800XT_GLIMMER_PORTS_36_47.md#p47)・[29 圧縮開始後の行列積128行](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#pf128) を別々に調べる。通常のチャットは [34 入力中の切断](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#cancel) と [35 同じ指示の再利用](superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#system)。
- **混成2枚**で旧2ビットを使う場合は [46 分割前の容量見積もりと実確保の差](research/RX7800XT_GLIMMER_PORTS_36_47.md#p46) を先に確認。会話退避は設計 B、LM-Head 分割前に Draft の上位語彙タイルを保護するのは設計 C。

## Historical Failures (Reassess Changed Mechanisms)
- **`STRATA_HC_EXACT_Q8_FUSED=1` (Exact-Q8 Down + Compact Up, `+20 MiB` net VRAM):** Even without GTT paging (`free = 1,482–1,958 MiB`), consistently slower than BF16 Down + Compact Up across all 6 cases (`115.84 → 115.13`, `194.68 → 191.51`, `230.27 → 223.95`, `174.25 → 173.47`) because Exact-Q8 Down unpack is VALU-bound on RDNA3. Keep OFF.
- **`STRATA_MMVQ_NT_WEIGHTS=1` (`rdna_mmvq.cu` unaligned K-quant dense projections):** `-0.3 to -1.1 tok/s` across T=1, MTP, DF2. Keep OFF.
- **`STRATA_GDN_STATE_VEC4=1`**, **`STRATA_HEAD_SCREEN_WAVE_RESCORE/WAVE_PICK/X_CACHE=1`**, **`STRATA_GR_FUSED_BLOCKS=60/90`**, **`STRATA_DF2_GEMM_TC=1`**, **`STRATA_PLE_BATCH_PREFETCH=1`**, **`STRATA_VERIFY_EARLY_PLE_FLAG=1`** (`-0.47 ms/r`), **`STRATA_PF_GEMM=0`** (`1,668 tok/s`): neutral or slower. Keep OFF.
- **CI & Formal Verification:** `~/.elan/bin/lean proofs/lean/StrataOptProofs.lean` (`LEAN_OK`, 22/22 theorems), `python3 tools/ci_hardware_free_all.py --quick` (`8/8 PASS`).
- **Remaining Gap to Theoretical-Limit Spec (`260 plain / 1,000 spec / 12,000 8K prefill / 1M ctx`):** Plain `T=1` `115.84 tok/s` (`2.24×` gap), Spec `226.83` (peak `230.27`) Code / `174.30` (peak `177.91`) JA (`4.41×` gap), 8K Prefill `3,783.5 tok/s` (`3.17×` gap). Next highest-leverage fronts: (1) Heretic/Agent-matched DFlash2 drafters (`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`, `BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2` to push `tpr` `3.60 → 5.0+` = `300–450+ tok/s`), (2) 8K Prefill top-4 kernels (`native_h11p` `494.5 ms`, `pfg::kernel_bk64` `385.7 ms`, `gr_upmix+norm+hcdown` `378.0 ms`, `prompt_attn_wmma` `250.8 ms`), (3) `server.py` DFlash2 enablement for Qwen4 Swift, and (4) headless iGPU (`15872 MiB`) + native 1M context.

## Available Skills
- `dead-end-audit` (`.agents/skills/dead-end-audit`): Mandatory pre-flight audit BEFORE implementing, toggling, or benchmarking any new Strata RX 7800 XT optimization hypothesis. Checks historical ledgers, historical failures, and OS-specific failure boundaries so zero-history agy sessions avoid unchanged retries.
- `linux-bench` (`.agents/skills/linux-bench`): Run reproducible RX 7800 XT A/B benchmarks, long-context needle tests, and fixed-baseline KLD verification on Ubuntu 24.04.5 LTS + ROCm 10.2 (gfx1101) for Qwen4-35B-A3B (IQ3_XXS + PLE Q5_1 + GPU LoRA) with zero prior chat history.
- `linux-bottleneck-hunt` (`.agents/skills/linux-bottleneck-hunt`): Hunt RX 7800 XT (gfx1101) kernel bottlenecks and optimization keys on Ubuntu 24.04.5 LTS + ROCm 10.2 by combining rocprofv3 traces, agy_bottleneck_hunter.py, agy_dead_end_checker.py, and Strata's 98 cross-platform Python analysis tools.
- `linux-build` (`.agents/skills/linux-build`): Configure, build, and smoke-test `strata` and `strata-q4-lite` on Ubuntu 24.04.5 LTS with apt-installed ROCm 10.2 (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`) targeting AMD Radeon RX 7800 XT (`gfx1101`).
- `linux-day1-pipeline` (`.agents/skills/linux-day1-pipeline`): Execute the unified Priority 1 to Priority 5 Ubuntu 24.04.5 LTS ROCm 10.2 optimization pipeline in ~/Strata, enforce 0-SSD sysctl/HugePages/mlock, hunt bottlenecks, compare against Win11 2026-12-07 records, and emit structured ledger/PROGRESS.md updates.
- `linux-igpu-headless` (`.agents/skills/linux-igpu-headless`): Configure, verify, and benchmark headless Radeon RX 7800 XT (gfx1101) compute with Ryzen 7 9700X iGPU (gfx1036) display offload on Ubuntu 24.04.5 LTS / ROCm 10.2 (15872 MiB safe cap). Trigger whenever working on iGPU, headless, 15872, 9700X, dual-GPU pinning, VRAM reclamation, or ヘッドレス, ディスプレイ移行, iGPU出力, デュアルGPU setups and benchmarks.
- `linux-longctx` (`.agents/skills/linux-longctx`): Run Priority 5 long-context 96K, 192K, and 256K VRAM-Fast + Needle-in-a-Haystack 3/3 verification on Ubuntu 24.04.5 LTS headless RX 7800 XT (15872 MiB) with /proc/vmstat 0-SSD swap guard, KLD regression gate (<= 0.005 target / <= 0.006 hard cap), and 2-GPU RX 7800 XT + RTX 3060 256K Needle 3/3 verification. 長文コンテキスト（96K/192K/256K）、ニードル3/3、VRAM-Fast、0-SSD検証、KLD品質ゲートに使用。
- `linux-power-cost` (`.agents/skills/linux-power-cost`): Measure RX 7800 XT (gfx1101) and Ryzen 7 9700X power draw, thermal safety limits, and 31 JPY/kWh electricity cost (JPY/hour, JPY/1M tokens, tok/J) on Ubuntu 24.04.5 LTS + ROCm 10.2 using amd-smi --json/--csv and lm-sensors (sensors -j). 消費電力、温度監視、サーマルゲート、電気代計算（31円/kWh）、tok/J 効率計測に使用。
- `linux-profile` (`.agents/skills/linux-profile`): Profile AMD Radeon RX 7800 XT (gfx1101) HIP kernels on Ubuntu 24.04.5 LTS with ROCm 10.2 using Linux-native rocprofv3 kernel traces, llvm-objdump/readelf VGPR and flat-scratch spill audits, amd-smi and sysfs hwmon telemetry, and 31 JPY/kWh power-efficiency analysis.
- `log-result` (`.agents/skills/log-result`): Record every measured Strata RX 7800 XT (gfx1101) + RTX 3060 (sm_86) 2-GPU benchmark win, neutral result, regression, or dead end on Ubuntu 24.04.5 LTS (Linux-only), refresh zero-history handoff state, run hardware-free CI, and push safely.
- `rx7800xt-real-hw-autofix` (`.agents/skills/rx7800xt-real-hw-autofix`): Autonomous agy runbook to resolve the remaining real-hardware and upstream-CI gates (LGPL v3 sync, ComposerControls ring wiring, upstream terminal/tools & cpu CMake triage, and mix-s A/B real-hardware verification) on pengin0503/strata-RX7800XT.
- `session-resume` (`.agents/skills/session-resume`): Zero-history cold-start workflow for continuing RX 7800 XT (gfx1101) optimization in pengin0503/strata-RX7800XT across Ubuntu 24.04.5 LTS (ROCm 10.2) and Windows 11. Automatically activates on fresh chats or when the user says "resume", "continue optimization", "pick up where we left off", "cold start", "続きから", "最適化を再開", "チャット履歴なし", or "Linux移行".
- `zero-config-autotune` (`.agents/skills/zero-config-autotune`): Automatically tune temperature, dynamic 0-SSD context size, prompt-length-adaptive batch size, acceptance-rate-adaptive MTP drafter n, and min-p/top-p/repeat-penalty via tools/strata_zero_config_autotuner.py.
