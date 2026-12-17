# RX 7800 XT (`gfx1101`) & SWIFT Optimization Index (R1–R57)

Consolidated index of durable architectural invariants, roofline anchors, and milestone outcomes from historical RX 7800 XT / SWIFT research, `docs/agy/`, `docs/r24/`, and `docs/superpowers/` logs (superseded `.md` notes pruned in R56–R57; full history remains in git).

## 1. Target Hardware & Workload Profile

- **Primary GPU**: Single AMD Radeon RX 7800 XT (`gfx1101`, RDNA 3, 60 CUs / 30 WGPs, Wave32, 64 MiB MALL, 16 GiB GDDR6, 624.0 GB/s nominal / ~540 GB/s empirical sustained bandwidth, 74.6 TFLOP/s raw / ~56.0 TFLOP/s sustained FP16, `STRATA_HIP_SAFE_CAP_MIB=15872`).
- **Host / OS**: AMD Ryzen 7 9700X (Zen 5 AVX-512, 32 GiB DDR5), Ubuntu 24.04.5 LTS, ROCm 10.2 (`amdrocm10.2-gfx1101`).
- **Primary Workload**: Single resident model in Strata Desktop app with broad tool-use (local files/commands, web/browser search, MCP) and multi-turn conversations.

## 2. Hard Architectural Invariants

1. **Quality & Exactness**: Track A optimizations strictly enforce `Delta-KLD = 0.0` (0-ULP parity on exact host/device paths; greedy-ID agreement alone is insufficient). Track B experimental co-design knobs remain opt-in (`default OFF`) behind dedicated quality/KLD gates.
2. **Zero Unintended SSD Spill (`0-SSD`)**: Unconditional VRAM cap enforcement (`<= 16 GiB` auto-headroom 512 MiB), `advise_willneed` clamped to safe physical RAM, and `POSIX_FADV_DONTNEED` on cold disk streams.
3. **RDNA 3 (`gfx1101`) Kernel Hygiene (`P0=0 P1=0 P2=0`)**:
   - **MALL preservation**: Zero `__builtin_nontemporal_load` on hot weight/KV/router/MoE paths (use cached loads / `__ldg`).
   - **DPP safety**: Zero unchecked `bound_ctrl=false` / `bound_ctrl:0` in Wave32 DPP shuffles (`bound_ctrl=true` required).
   - **LDS & Wave32**: 16-byte aligned LDS (`alignas(16)` / `__align__(16)`), 5-step Wave32 butterfly reductions (`permlanex16` + DPP `row_xmask`), and two-arg `__launch_bounds__`.
4. **Runtime Environment Hygiene**: Zero `static const ... std::getenv(...)` caches on dynamic paths; zero raw `std::atoi(std::getenv(...))` (use `std::strtol`/`std::strtoll` or per-run RAII env snapshots).
5. **Protected Subtrees**: `engine/src/split/` and `engine/src/inkling2/` remain untouched by RX 7800 XT single-GPU optimization rounds.
6. **Hardware Verification Policy**: Host CPU, ASan/UBSan, static roofline/alignment audits, and synthetic IPC measurements never substitute for physical RX 7800 XT ABBA board runs; unmeasured GPU/prefill/KV/sampling paths stay opt-in (`default OFF`) until board-validated.

## 3. Roofline Anchors & Bottleneck Hierarchy

Grounded in [`SWIFT_ROOFLINE_R8_2026_12_16.md`](SWIFT_ROOFLINE_R8_2026_12_16.md) and [`R21_L10_CUMULATIVE_LEDGER.md`](R21_L10_CUMULATIVE_LEDGER.md) (Swift-Qwen4-35B-A3B `IQ3_XXS` + BF16 HC + Q8_0 PLE, T=1 decode logical payload **2,540.9 MB/tok**; 260 tok/s plain-T1 ceiling requires `<= 2,400.0 MB/tok` at 624 GB/s):

| Rank | Projection / Subsystem | Logical Bytes / T1 Tok | Primary Optimization Lever |
|---:|---|---:|---|
| 1 | **GDN (30 layers)** | 641.1 MB (611.4 MiB) | Compact decode weight layout, VGPR/float4 state residency, Wave32 DPP prefix sum |
| 2 | **Target Output Head + Final HC** | 425.6 MB (405.9 MiB) | Q6_K owner-aligned head reduction (`q6-head-reduce`), DPP argmax |
| 3 | **Routed MoE (40L × top-8)** | 378.4 MB (360.9 MiB) | Cross-row expert dedup, MALL-preserving cached loads, zero-weight early-skip |
| 4 | **HC Attention + FFN** | 359.3 MB (342.7 MiB) | Paired-CTA / compact Up & Down mirrors (opt-in), `float4` norm/rot |
| 5 | **QSA (10 layers)** | 201.7 MB (192.4 MiB) | Fused verify-band scoring, split-KV 60-CU merge, tight KV growth (`+4K/+16K/+32K`) |
| 6 | **Shared Experts** | 133.9 MB (127.7 MiB) | Direct Q8 SwiGLU fusion, shared activation reuse |

Non-double-counted accounting (R20–R22): every lane owns a unique `claim_key` and explicit `budget_pool`; DRAM bytes/tok must be monotonic non-increasing across waves, with DRAM, LDS, FLOPs, and launch compaction tracked orthogonally.

## 4. Round-by-Round Milestone Ledger (Waves 1–25 & R6–R57)

### Early Waves, Phase C & Pruned Historical Design Notes (2026-12-05 to 2026-12-14)
- **Waves 1–9 & KVQ Stages 0–4**: Established Qwen4 RX 7800 XT transfer map, two-tier KV codec/capture contracts (preserved in `kvq-stage{0..4}-results.md`), baseline WDDM vs. Linux ROCm 10.2 migration guides, and Inkling 2 Mini decode ceiling reconciliation against settled DFlash 2 work.
- **Phase C, `docs/agy/` Blueprints & Waves 10–25**: Cataloged external RDNA 3/Strata techniques (Avalon dynamic `ubatch`/GDN fusion, `hipBLASLt`/Triton `gfx1101` tuning, ROCm 10.2 per-process overlays & `rocprofv3` M10–M13 counter rules), 10-track `gfx1101` prefill/GDN/MoE/Desktop blueprints, 1M hybrid QSA tiered KV design, composite drafter (MTP + Auto-SAM + DFlash 2) cost model, and Desktop `app/host` test deduplication.
- **Superpowers Plans (2026-12-13 to 2026-12-14)**: Defined the training-free 7-adapter Swift Super-LoRA preset (omitting `heretic_v3` and `atomic_repair` from the legacy 9-adapter `mix-s` preset) and rank-owned MoE direct combine (eliminating materialized CPU parts copies during partial-residency verification).

### SWIFT & RX 7800 XT Core Architecture Rounds (R6–R35)
- **R6–R8 (Boundary Redesign & Roofline)**: Established exact logical byte accounting (`SWIFT_ROOFLINE_R8_2026_12_16.md`) and decode-200 architecture redesign (`RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md`); prioritized removing redundant work before micro-tuning kernels.
- **R14–R19 (Work Removal & 9-Pillar Roadmap)**: Eliminated dead prefill LDS/decay/RMS/conv-norm arithmetic, reused identical-input math across QKV/shared experts, removed redundant MoE metadata/copy work, and established the 9-pillar Track A/B optimization roadmap.
- **R20–R24 (30-Lane Roofline, Prototype Suite & GPU-MCU)**: Delivered 30 disjoint lanes across GDN compact decode/VGPR/conv1d-SiLU ring fusion, Q6 head norm prune, MoE cross-row DMA & token-group pack, QSA split-KV 60-CU & hot-window, MALL residency scheduler, zero-copy KV rollback, SwiGLU register fusion, and cumulative ledger (`R21_L10_CUMULATIVE_LEDGER.md`). Consolidated R24 GPU-MCU Lanes 1–9 (CU/WGP partition, AQL doorbell chain, micro-FSM, spill-zero cert, autonomous decode burst, dynamic MoE, constrained sampling, speculative loop, online monitor) into [`../r24/LANE_10_R24_GPU_MCU_MASTER_SUMMARY.md`](../r24/LANE_10_R24_GPU_MCU_MASTER_SUMMARY.md) (Exclusive 29 WGP for memory-bound decode; Shared-WGP0 or HIP-Graph bypass for compute-bound Prefill 8K).
- **R27–R31 (Route Reform, DFlash2 & 83-Point Audit)**: Reformed runtime routes, added compact HC Up for native MTP (opt-in), exact DFlash2 Top-16 lane winners and causal-prefix replay, and audited 83 concrete work-reduction points across decode, speculative paths (Qwen4 2048-width `df2_host_log` chunks saving 18 MiB at 32K / 576 MiB at 1M), and prefill.
- **R32–R35 (External Ports, Whole-Tree Review & Upstream v0.2.33)**: Ported selective Strata upstream v0.2.30–v0.2.33 fixes (DFlash2 model-side taps, deferred tap location, converted-pack lookup, adaptive suffix width, bounded untimed suffix probes), hardened STOP/BSTOP attribution, Safetensors short-read checks, MPI/NCCL bounds, Linux ROCm telemetry, and layer-major PLE Q8 native GGUF paths.

### Hardening, Wiring & 10-Way Parallel Rounds (R38–R57)
- **R38–R45 (Waste Elimination, Quality & MixedGPU Prep)**: Eliminated duplicate verifier inputs, logit readback waste, and repeated hot/validation work; hardened long-prefill quality observability; ported shelf chunked prompt ingest, Gumbel-Max sampling foundations, and MixedGPU zero-copy RPC primitives.
- **R46 (10-Way Subsystem Opt)**: Zen 5 AVX-512 FP8 E4M3 decoder (4.89×) & GGUF Q4_K/Q5_K/Q6_K/IQ4_XS (up to 5.18×), O(1) quant `DispatchCache` (5.8×), flat `SamDrafter` (2.00×), `spec_verify_row` stack hash (6.23×), prefill `ScopedRunEnv` (399.9× env lookup), `SharedRegion` hugepage/seal + `pidfd` shutdown (9.6×), and `GFX1101_DPP_BOUND_CTRL_FALSE` P0 audit rule.
- **R47 (Complete Opt-In Wiring & External Ports)**: Wired all 11 HIP prototypes in `engine/CMakeLists.txt` + `rx7800xt_hip_optin_wiring.hpp`; ported `llama-cpp-rdna-boosts` fused QSA verify-band (`STRATA_QSA_VERIFY_FUSED`) & UTF-8 radix prefix splice; ported `shelf` deterministic Gumbel-Max speculative sampling coupling (`STRATA_SPEC_SAMPLING_COUPLING`); ported `turboquant-hip` AVX-512/Wave32 FWHT + Lloyd-Max 3b/4b + QJL (`STRATA_TURBOQUANT_KV`); closed 1-to-1 parity between Desktop `optin-control.mjs` and A/B bench.
- **R48 (10× Physical Dev-Loop)**: Added single-arch Linux `gfx1101` + Zen 5 CMake presets (`sprint`/`release`/`mixed`), `STRATA_HIP_FAST_BUILD`, `--sprint`/`--early-prune`/`--resume` A/B runner modes, and parallel/changed-only `ci_hardware_free_all.py`.
- **R49 (10-Way Single-GPU Autonomous Decode)**: GPU-autonomous embed gather + ring commit (`STRATA_GPU_AUTONOMOUS_DECODE`), `step_logits` HIP Graph capture & `hipGraphUpload` warmup, Wave32 argmax + O(W) stack-hash penalty window, `float4` elementwise/BF16/GDN state paths, cooperative Wave32 QSA merge, MTP GPU chain (`STRATA_MTP_GPU_CHAIN`), and double-buffered chunked prefill overlap.
- **R50 (10-Way VRAM Reduction & Redundant-Compute Elimination)**: Opt-in `STRATA_KV_ELASTIC_TRIM`, `STRATA_KV_GROW_TIGHT` (-37.5% KV VRAM past 64K), `STRATA_EXPERT_CACHE_LFU_GUARD` (-84.4% simulated evictions), `STRATA_MTP_VRAM_TIGHT` (-102–267 MiB reserve), unconditional tier VRAM cap + free-before-reallocate, and cleared nontemporal loads across MoE/router/HC/GEMV/MTP.
- **R51 (Full-Codebase 250 GPU Files `P0=0`)**: Swept all 250 GPU kernel files outside `split/` and `inkling2/` from `P0=149 P1=5 P2=8` to **`P0=0 P1=0 P2=0`** on both `audit_shared_align.py` and `audit_rdna3_roofline.py`.
- **R52 (10-Way Model- & Quant-Agnostic Engine Core)**: O(1) VMM tracking & coalesced unmap, direct-pinned H2D coalescing, pooled `SyncEventPool`, reusable `SessionLoopScratch`, O(1) conversation KV lookup & zero-byte/unchanged-prefix skips, non-blocking verify queries, trigram/64-bit `SuffixDrafter`, single-pass `ManifestIndex` + 4 MiB coalesced AIO/POSIX reads, adjacent small-tensor H2D coalescing, and AVX-512 lossless sampler + `ServeBufferPool`.
- **R53 (10-Way Desktop Tool-Use & Multi-Turn E2E)**: Lazy `OnPayload` GGUF open & zero-alloc sorted offset check, `resize_for_overwrite()` + 1 MiB conversation disk persistence, double-buffered prefill `PinnedUpload` & hoisted `run_scratch`, plus Desktop multi-turn tool-use host/server fast paths.
- **R54 (10-Way Desktop Agent, Prefix-KV & Engine Graph/Cache)**: Zero-spread Desktop `TurnProjector` & `VERB_ENTRY_CACHE`, O(1) tool/symbol workspace indexing & fused FNV-1a `embedTextInt8`, memoized browser audit/snapshot & deduplicated timeskip persistence, plus engine graph/prefill-plan/expert-cache tuning.
- **R55 (10-Way Desktop Control, Codecs & Storage)**: See [`SWIFT_R55_DESKTOP_CONTROL_CODECS_10WAY_2026_12_17.md`](SWIFT_R55_DESKTOP_CONTROL_CODECS_10WAY_2026_12_17.md).
- **R56–R57 (Docs Slimming & Consolidation)**: Pruned strictly unreferenced historical `.md` logs across `docs/research/`, `docs/r24/` (Lanes 1–9), `docs/agy/`, and `docs/superpowers/` while preserving all code-, test-, tool-, and config-referenced specs, JSON registries, and probe artifacts.

## 5. Retained Active References

- **`docs/research/`**: `swift_deep_device_2026_12_14/**`, `kvq-stage{0..4}-results.md`, `phase-c-wave8-11-review-and-candidates-2026-12-10.md`, `SWIFT_ROOFLINE_R8_2026_12_16.md`, `RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md`, `SWIFT_MTP_LOOKUP_HANDOFF_2026_12_15.md`, `R21_L10_CUMULATIVE_LEDGER.md`, `SWIFT_R55_DESKTOP_CONTROL_CODECS_10WAY_2026_12_17.md`, `think-budget-sweep-howto.md`, `rx7800xt-linux-rocm-vs-win11-migration-2026-12-09.md`, `qwen4-*-results.md`, `kvq-{ab,followup}-results.md`, and all non-markdown probe scripts/artifacts.
- **`docs/agy/`**: `HARDWARE_FREE_TRACK1_4_HANDOFF_2026_12_10.md`, `EXISTING_JA_LORA_AB_EVAL_SPEC.md`, `LORA_SELECTION_AND_AB_POLICY.md`, `MULTI_MODEL_BUDGET_MATRIX.md`, `KERNEL_ANVIL_MIX1_AUTOTUNE_BLUEPRINT.md`, and all 10 structured `*.json` registries.
- **`docs/r24/`**: `LANE_10_R24_GPU_MCU_MASTER_SUMMARY.md`.
