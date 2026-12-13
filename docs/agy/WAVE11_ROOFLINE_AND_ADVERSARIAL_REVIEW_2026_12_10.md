# Wave 11 Roofline Analysis, System/ROCm Design & Adversarial Review (`2026-12-10`)

- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GiB VRAM, `1050 mV` stable undervolt) + Ryzen 7 9700X (8C/16T Zen 5, 384 KiB L1d / 8 MiB L2 / 32 MiB L3, AVX-512) + 32 GB DDR5-5600
- **OS / Stack**: Ubuntu 24.04.5 LTS (`vmlinuz-7.0.0-44-generic`) + apt ROCm 10.2 (`linux-display`, `STRATA_HIP_SAFE_CAP_MIB=15360`)
- **Baseline HEAD**: `4576343a2` (`rx7800xt-opt`) — Code `145.97 tok/s`, JA `103.67` (`103.47` +LoRA), 16K Prefill `2,687.0 tok/s`, 256K Needle `3/3 PASS` (`749.7 tok/s`), 1M Hybrid KV Step 1/2 (`0-SSD PASS`).
- **Status**: **Design & Red-Team Record Only** (no implementation yet; user-approved policy recorded below).

---

## 1. Hardware Roofline & Next Optimization Design

### 1.1 Decode Roofline (`Code 145.97` / `JA 103.67 tok/s`)
- **Bandwidth Physics (`T=4` Verify round, `--spec 3`)**:
  - Active weights per verify round: `~2.22 GB` main (`mix-s`) + `~0.42 GB` MTP 3-step draft.
  - At RX 7800 XT effective GDDR6 bandwidth (`~540 GB/s`), physical floor is `~6.6–7.0 ms/round` → **Code theoretical ceiling `~150–155 tok/s`**.
  - Current `145.97 tok/s` (`6.85 ms/tok`) is already **94–96% of GDDR6 bandwidth**.
- **User-Approved Decode Direction (No Tree-Verify)**:
  - **REJECT Tree-Speculative Verification** for `Qwen4-35B-A3B`: 30 of 40 layers are GDN (recurrent SSM) with `61.4 MiB` FP32 state `S`; branching/forking 30 layers of recurrent state destroys the bandwidth win.
  - **ADOPT Linear Chain + Composite Drafter**: Combine **`suffix-v3` (zero-draft-cost prompt/history suffix match) + `MTP-1207` + break-even adaptive `K = 1..3`** (`S(K, α)`) to raise JA expected accepted tokens (`E[τ]`) above `1.66` (`103.5 → 110–118+ tok/s`).
  - **Kernel Micro-Trim (remaining 4–6%)**: Reduce `moe_dedup_gate_up<4>` (`139.7 ms`, `VGPR=152`) and `moe_dedup_down<4>` (`93.9 ms`, `VGPR=150`) to `<= 128 VGPR` (10 → 12 waves/SIMD).

### 1.2 Prefill Roofline (`16K 2,687.0 → 3,000+ tok/s` & Long-Ctx 256K/512K)
- **`bm64<B>` Template Split**: Split `mix_mad1_moe_prefill_wmma_bm64_kernel` (`1,354 ms`, `22.2%`, `VGPR=236`) into `template <int B>` (`bits=2/3/4`) + `#pragma unroll 2` to hit **`VGPR <= 192`** + **`32.0 KiB` XOR-swizzled LDS** simultaneously (`1 → 2 WG/CU`), targeting `2,850–2,950 tok/s`.
- **Long-Ctx `phase-aliased-vram-lending`**: Temporarily lend `lm_head` (`508 MiB`) + MTP (`455 MiB`) = `~963 MiB` during long prefill to raise 256K `chunk=128 → 512` and VRAM KV residency `7/10 → 9/10` (`749 → 1,200+ tok/s`).

### 1.3 Ryzen 7 9700X CPU Cache & Linux / ROCm 10.2 System Findings
- **Active**: `amd-pstate-epp = performance`, `0-SSD` `Q5_1` PLE `mmap` + `MADV_WILLNEED`.
- **Untapped Gains**:
  1. **CPU `-march=znver5` (AVX-512)**: Currently built with plain `-O3`; enabling Zen 5 AVX-512 accelerates CPU `Q5_1` PLE dequant, embedding lookup, and prefill bucket sort.
  2. **PLE `gather_batch` `_mm_prefetch` + 8-core physical-core parallelism** (`taskset -c 0-7`, single 32 MiB L3 CCD) + `nice -n -10`.
  3. **GPU `COMPUTE` Power Profile**: Currently `0 BOOTUP_DEFAULT*` (`auto`); switch to `5 COMPUTE` (`SCLK_UP_HYST=0, SCLK_DOWN_HYST=5`) only during inference with `trap` auto-restore (keep stable `1050 mV`).
  4. **GRUB `iommu=pt`**: Currently absent from `/proc/cmdline`; bypasses software IOMMU translation for PCIe DMA (directly helps `Q5_1` PLE and 256K–1M Hybrid KV Pinned RAM).
  5. **ROCm 10.2 Per-Process Env A/B**: `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0`, `HIP_FORCE_DEV_KERNARG=1`, `HSA_NO_SCRATCH_RECLAIM=1`, `HSA_ENABLE_SDMA=0|1`, and `HSA_ENABLE_INTERRUPT=0` (must check `W` & `tok/J`!).
  6. **Link Flag `-Wl,--enable-new-dtags`**: `strata-mix` currently embeds `DT_RPATH` (which overrides `LD_LIBRARY_PATH`); switching to `DT_RUNPATH` enables zero-risk per-process `~/strata-rocm-overlay/lib` `.so` A/B without touching `/opt/rocm`.

---

## 2. Adversarial Red-Team Review Findings (Actionable Backlog)

### P0 — Critical (Measurement Integrity & Long-Context Quality)
1. **512K (`133.02 tok/s`) & 1M (`119.84 tok/s`) Numbers Are Empty-KV (`pos=15`) Allocation Speeds, NOT Filled-Context Decode Speeds**:
   - At filled `pos = 1,048,576`, scanning `1,280 MiB` FP32 `ix_pooled` costs **`+2.37 ms/round`** + PCIe cold KV fetch (`15.9 MiB/tok`) adds **`+1.2–2.4 ms/round`** → realistic filled-1M decode is **`~70–88 tok/s`**.
   - *Action*: Clearly label existing 512K/1M rows as `alloc/smoke (pos=15)` and run filled-KV benchmarks.
2. **YaRN RoPE Scaling (`--yarn-orig-ctx`) Missing in `mix_main.cpp` Past 256K**:
   - `Qwen4-35B-A3B` native context is `262,144` (256K). Without YaRN scaling wired into `K::rope_scaling()`, 512K/1M runs allocate cleanly but attention/Needle recall past 256K will degrade.
3. **Pairwise `ΔKLD` Drift — Cumulative `ΔKLD` vs Fixed `exact` Baseline Unverified**:
   - Sum of pairwise deltas (`0.00471 + 0.000299 + 0.00084 + 0.000105 = 0.00595`) approaches the `0.006` hard cap. Must run a single cumulative `ΔKLD` test with all active flags ON vs all-OFF `exact` reference.

### P1 — High (Kernel Traps & Code Edge Cases)
4. **`MADV_HUGEPAGE` on File-Backed `Q5_1` PLE `mmap` Is a No-Op on This Kernel**:
   - `/boot/config-7.0.0-44-generic` has `# CONFIG_READ_ONLY_THP_FOR_FS is not set` and `shmem_enabled = [never]`. `MADV_HUGEPAGE` only works on `MAP_ANONYMOUS` RAM (`--ple-io ram`, 14.31 GiB anonymous RAM) or `tmpfs huge=advise`, NOT ext4 file `mmap`.
5. **Tree-Verify Rejected for Hybrid GDN+QSA** (see Section 1.1 — 30L GDN state forking cost).
6. **Wave 11A `mix_bf16_gemm_n4_kernel` Missing Opt-In Guard**:
   - Currently unconditionally active, adding `ΔKLD = 0.00084` (DPP reduction order) even when all opt-in flags are OFF. Gate behind `STRATA_MIX_DPP_REDUCE=1` / `STRATA_MIX_PF_FUSE=1` to keep `exact` baseline bit-exact (`0.000000`).
7. **Avalon `--prefill-chunk auto` Lower-Bound Overflow & Prefill LoRA FP16 `z` Parity**:
   - If `headroom_b < ws(128)` (e.g., 512K/1M + MTP + LoRA), `best_c` still defaults to `128` without warning (risk of GTT spill/OOM); add `64, 32` candidates + explicit warning.
   - `pf_dense_lora_add` rounds intermediate `z` to FP16 for `hipblasGemmEx`, whereas decode uses FP32 `z`; verify parity against `forward_batch`.

### P2 — Medium (Structural Scaling & Trade-Offs)
8. **1M `ix_pooled` (`1,280 MiB` FP32 VRAM)**: Main reason 1M + MTP dropped expert residency from `100.0% → 97.3%` and adds `2.37 ms/round` scan cost at filled 1M. Compressing `ix_pooled` to INT8/4-bit (`LeanSparse`) recovers `~1.0 GiB` VRAM and speeds up filled-1M `block_scores` 4–8×.
9. **`bm64<B>` 2 WG/CU Requires BOTH `VGPR <= 192` AND `<= 32 KiB` LDS**: Missing either keeps occupancy at `1 WG/CU` (zero gain).
10. **`HSA_ENABLE_INTERRUPT=0` Power Cost**: Busy-polling pins 1 CPU core at 100% (`+15–20 W`); evaluate on both `tok/s` and `tok/J` (`31 JPY/kWh`).
