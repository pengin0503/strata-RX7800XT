# Next Action — RX 7800 XT (`gfx1101`) Linux Authoritative Runbook

**Last Updated**: `2026-12-13`
**Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM) + AMD Ryzen 7 9700X (with iGPU) on **ASUS TUF GAMING B650-PLUS WIFI**
**Preferred Ubuntu Target**: Permanent Ryzen 7 9700X iGPU display (board DP 1.4) + **headless RX 7800 XT (`15872 MiB` / `15.50 GiB`)** in `~/Strata`
**Working branch**: use the current experiment branch based on `rx7800xt-opt`; PR #24 is historical.
**CI Status**: `RX 7800 XT Hardware-Free Invariants CI` **100% PASS**
**Active inference configuration**: The `strata` native GGUF (`q4_lite`) executable with packed **Swift Qwen4 Heretic GSQ-RCO IQ3_XXS**, `Qwen4-35B-A3B-PLE-Q8_0.gguf` using `--ple-io direct`, `mtp-rt-q4`, and the 95K JA+Code draft vocabulary. Use this pair for current optimization and quality runs. `strata-mix` / `mix-s.mix` remains a historical reference and source of candidate implementations, not a substitute for the Swift baseline. Keep kernel and scheduling logic independent of the model name where practical.

> **Cold-Start Entry Point**: Starting a fresh coding-agent session on Ubuntu (`~/Strata`) with zero prior chat history? Start with [`AGENTS.md`](../AGENTS.md), run `python3 tools/agy_context_pack.py --compact` (or `bash tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh`), and follow this runbook. For copy-paste Japanese prompts, see [`AGY_LINUX_COLDSTART_PLAYBOOK.md`](AGY_LINUX_COLDSTART_PLAYBOOK.md). For **ASUS TUF GAMING B650-PLUS WIFI** BIOS & permanent DP 1.4 swap steps, see [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md). For Wave 5 `~/Strata` bring-up & Priority 1→5 auto-pipeline, see [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md). For 5-pillar Zero-Config Auto-Tuner ("おまかせ / Auto" mode), see [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md).

## Architectural experiments — 2026-12-14 (design only, UNMEASURED)

Owner explicitly welcomes reversible architectural/breaking changes. Optimize the Linux gfx1101 engine rather than preserving old implementation boundaries. Do not remove Linux CUDA sm_86, split-device or portable CPU fallback. Retain model bytes and quality/spill gates during runtime A/B; preserve the baseline binary and Git rollback. No new default adoption without target evidence.

1. **First experiment: rank-owned MoE output and direct combine.** The current partial-residency path in `verify_record_post.inl` computes GPU hits into `hit_out_`, copies CPU parts from mapped `h_ymiss_` to `parts_`, then adds GPU hits and combines (the existing `native_moe_combine_multi_hits_added` only folds the add, not the mapped copy). Older Linux profile recorded `copy_rows_from_mapped_kernel` at 0.81 ms/round; this is not a current Swift measurement. First prove current reachability and exclusive rank ownership (resident GPU, staged PCIe GPU, CPU, zero); preserve the old route/reduction order, rounding and +0 semantics. Prototype one combine consumer selecting the authoritative source per rank, with existing plan/CPU-ready/transfer fences; no new cross-CU barrier. Start with G=1, supported aligned shapes, no remote reduction, no device-plan bypass, no profiling/fused-gate special path; fall back for every unproven case. Do not allocate an extra full output slab. Test all-hit, all-CPU, mixed resident/staged/CPU, zero and invalid routes, duplicate expert IDs with distinct ranks, signed zero/nonfinite, multiple tokens, cancellation and guard gaps. Compare raw parts/output and accepted tokens; inspect actual GPU traffic and wait time before attempting to remove redundant materialized buffers. Reject if mixed-source PCIe reads cost more than the removed copy or arithmetic differs beyond quality gates.
   - Implementation `a1c630dc` and follow-up: `STRATA_MOE_RANK_DIRECT=1` (default OFF) bypasses the materialized parts copy in eligible single-group Linux HIP partial-resident device-hit and host-plan paths. Set `STRATA_FUSE_HITS=1` and native combine in both arms, verify dispatch kind 4; device hit arm requires `STRATA_VERIFY_DEVICE_HITS=1 --pcie-frac 0`; host-plan arm explicitly disables device-hit and bypass planning and exercises actual PCIe staging. Profile separately with eligible 2–8-token windows. Split, batch, device-plan bypass, adaptive gate, peer scatter, remote and profiling paths retain baseline. The direct kernel preserves rank order and the old rounded zero addition for hits; no additional slab, but the original slab is still allocated for fallback. Measure real mapped reads, GPU traffic and latency, including all-hit/all-CPU and mixed cases, before adoption or allocation removal.
2. **Second experiment: dependency-driven resource scheduling.** Replace fixed per-layer CPU/GPU/transfer sequencing where independent work is provable with bounded jobs and explicit ownership/ready generations. Reuse existing graph, copy stream, PLE and scheduler primitives; do not introduce a separate speculative framework. Pilot one window/stage, then split devices; distinguish true dependencies from synchronization introduced by implementation. No unconstrained spinlock/grid-wide barrier (prior GR fused spinlock regressed code decode 132.24 to 123.65 tok/s). Preserve deterministic output and bounded recovery from failed launch, I/O or copy.
3. **Third experiment: lifetime-planned RAM/VRAM scratch and tier placement.** Audit simultaneously live allocations across prefill, verify, draft and commit before replacing allocator boundaries. Reuse nonoverlapping lifetime spans only when events and graph-captured addresses prove safety. Allocate per-device pools under existing caps, preserve intentional SSD placement but never use SSD for unplanned spill. Measure peak RSS/VRAM and whether freed capacity reduces expert misses; avoid predicting performance from theoretical capacity alone.

For each, compare alternatives against the current exact path and abandon redundant abstractions. The first experiment is selected because it removes a concrete operation rather than adding another switch around an already optimized path. The current Swift baseline and historical profile differ; no additive speedup or target GPU timing is claimed.

## Shared runtime candidates — 2026-12-14 (target GPU UNMEASURED)

Owner priority: Linux RX 7800 XT (gfx1101) first; reusable model/quantization-independent improvements. Windows support is retired; preserve prior Windows results as historical evidence only. Continue common runtime profiling and implementation instead of adding more Swift-only switches. The current Swift assets remain a convenient within-model baseline.

- Experiment branch `chatgpt/universal-runtime-hotpaths-20261214` based on `2f8db4d6`: dispatch full-shape hash and optional thread-local counter cache (`30266df5`), bounded H2D staging growth (`ce9c81b6`). Both are actual common runtime code changes, not a new model format.
- Dispatch: compare original binary with candidate hash fix, with dispatch stats enabled in both; separately compare candidate with `STRATA_DISPATCH_FAST_COUNT=0/1`. The cache is default OFF: single-thread synthetic measurements did not favor it. Include `STRATA_DISPATCH_STATS=0` as a diagnostic arm, not as an equivalent telemetry baseline.
- H2D: use existing `STRATA_UNIVERSAL_ASYNC_PREFETCH=1` in both arms; compare `STRATA_UNIVERSAL_H2D_GROWTH=0/1` while exercising variable-sized pageable transfers (a fully resident or pinned-only path may never hit growth). The flag is default OFF. Inspect peak pinned/RSS, allocator/fence cost and verify copied bytes. The 52 MiB staging cap, ownership and drain rules remain unchanged; exact-size retry on OOM.
- H2D follow-up (`c78d8ce`, `5ec12418`): compare handoff reuse against the preceding binary with async prefetch ON and packing OFF; only already-published pinned batches avoid the redundant event record/wait, never the final fence. Separately A/B `STRATA_UNIVERSAL_H2D_PACK=0/1` with identical growth settings and multipart pageable transfers that have contiguous destinations and spare staging capacity. Packing is default OFF. Since `92949de0`, a required allocation may size for contiguous runs up to 256 KiB per slot, with exact-size retry on OOM; an already usable buffer is never grown solely for packing. The overall 52 MiB cap is unchanged. Test cold and warm buffers separately; the extra pinned capacity is optional and must be measured. Use a transfer/API trace to prove the path is reached; compare H2D submissions, waits, pinned/RSS, prefill/decode and full quality/spill gates. Mock counts are not GPU timings. Target hardware gains UNMEASURED.
- PLE direct I/O (`ff9ac384`): A/B `STRATA_PLE_WIDE_SUBMIT=0/1` (set before opening the reader) at matched queue depth, row cache, pairing and power settings. Linux only; 32 vs up to 128 requests per submission. Begin with depth 256 and a cold long-prefill workload, then measure shallow decode and warmed cache separately. Count actual `io_submit`/`io_getevents` syscalls, submit and collect latency (p50/p95/p99), throughput, CPU usage, SSD power, RSS and quality/spill gates. Prefer baseline unless gains are reproducible and tail latency remains acceptable. Local pump mock evidence is not NVMe or inference performance; integration CI pending.
- PLE window read-ahead (`e83ed0dd`): A/B `STRATA_PLE_BATCH_PREFETCH=0/1` on normal, pipelined and batched verifier windows (direct I/O). Missing exact token keys are grouped into one reader ticket, reusing the 16-slot storage; full/oversized windows use the existing fallback. Record actual dedup rows, SSD reads, time-to-first layer, throughput and quality. Separately A/B `STRATA_PLE_BATCH_OVERLAP=0/1` (`3694be2d`) on synchronous run_slot_rows with stage 0 owning layers 0–1 and no device-plan bypass; gather after launch and before the existing layer-1 doorbell, with error release. No effect on batch_launch or mmap. These flags are independently opt-in.
- Graph launch (`3a158106`): `STRATA_VERIFY_ASYNC_LAUNCH=1` in both arms, A/B `STRATA_VERIFY_REUSE_LAUNCH_THREAD=0/1` for per-verifier lazy host launcher reuse. Compare cold/warm launch latency, per-window CPU overhead and real throughput. Busy worker falls back to a dedicated thread; existing sync launch path unchanged. Target gfx1101 and split-device behavior require hardware runs. No GPU timing inferred from mock counts.
- Partial PLE read-ahead (`74e58204`): isolated A/B `STRATA_PLE_PARTIAL_PREFETCH=0/1` on speculative windows that reuse some earlier keys and add new ones. Only extend when all unique missing keys fit in the existing 16 slots. Measure outstanding reads, duplicate requests, collect wait and window latency; no-hit or full-store fallback remains.
- Mapped copy grids (`3fe9c3af`): A/B `STRATA_MTP_MULTI_COPY_PACK_GRID=0/1` with `STRATA_MTP_MULTI_COPY=1` on reachable multi-copy calls, including `STRATA_VERIFY_INPUT_MULTI=1` and `STRATA_BATCH_COMMIT_MULTI=1` as applicable. Launch the packed grid only when it has fewer workgroups; compare actual gfx1101 timings and byte parity. Adjacent active batch commit transfers (`9b0f819c`) are coalesced within the existing commit multi-copy opt-in; compare against the per-slot path and check inactive slots are untouched.
- Direct PLE streamed gather: isolated A/B `STRATA_PLE_STREAM_GATHER=0/1` on native Direct long prefill (>4096 PLE rows, diagnostics off, non-RAM/non-CP2). The candidate collects one 4096-row chunk and issues the next before decoding the current; up to 8192 rows of temporary raw storage instead of the entire prompt. Compare actual read count, dedup/cache hits, p95 collect time, CPU decode overlap, RSS and TTFT; chunk boundaries can reduce within-ticket page dedup and global sorting. No target speed or adoption claim. Short windows, diagnostic, RAM and CP2 use the prior path.
- Direct PLE parallel decode: independently A/B `STRATA_PLE_DIRECT_PARALLEL_DECODE=0/1`, first with streamed gather OFF, then only consider combined trials after isolated validation. The existing persistent PLE CPU team handles >=2048 raw rows, with >=256 rows/worker and disjoint output spans. Diagnostic and CP2 paths stay serial. Measure CPU utilization, contention with I/O/expert workers, decode stage wall time, TTFT, RSS and bit parity. No extra raw slab or new pool; no target timing claim.
- PCIe completion generation: isolated A/B `STRATA_FLAG_B_COMPLETION=0/1` (Linux HIP, process-lifetime, default OFF) on partial expert residency with actual DMA staging and subsequent empty plans. All pending upload/callback work must finish before a direct flag advance; every new upload still queues its completion. Keep final stream drains, compare actual callback count and host wait/dispatch time; test repeated windows, split/batch, quality and no spill. No target speed claim.
- Direct PLE indexed job order: isolated A/B `STRATA_PLE_INDEXED_JOB_ORDER=0/1` (read at open, default OFF). 256–4096 distinct pages sort compact offset/index records rather than Job objects; preserve exact order, pairing and payloads. Extra retained index requested at most 64 KiB on x86_64, released at close. Compare issue planning time and long-prefill latency; all other counts and bytes should match. Host-only sort/emit benchmark and conditional end-to-end estimate in ledger; do not promote based on the microbenchmark.
- Direct PLE retired-slot reuse: isolated A/B `STRATA_PLE_RETIRED_PAGES=0/1` (Linux, default OFF, at reader open). Reuse only full pages in completed free I/O slots, invalidate before every submission including keepalive/failed submissions, discard on close. No extra page payload or pinned RAM; 4 KiB index on x86_64. Inspect retired-page hits, actual SSD reads/bytes and CPU planning overhead, cold/warm and long-context, quality/no spill. Separate from row-cache hit metric; no claim of reduced SSD writes.
- Demand-only Direct PLE keepalive: `STRATA_PLE_KEEPALIVE_DEMAND_ONLY=0/1` (Linux, read at open, default OFF), retain same period/window for first A/B. Cache-only requests do not extend the keepalive window, actual queued reads rearm via existing notification. Compare keepalive reads separately from demand bytes, NVMe power, first cold-miss/p99/TTFT and throughput. Can combine with shorter `STRATA_SSD_KEEPALIVE_WINDOW` only after isolated measurements. Read I/O reduction is not an SSD write-endurance claim.
- Reduce development and runtime SSD writes at the source: avoid identical file rewrites, duplicate model conversions, unnecessary artifact copies, and redundant compilation. Preserve existing correctness gates and incremental builds; no arbitrary write-budget stops or forced restarts. Measure logical bytes avoided and distinguish them from physical SSD writes.
- CP2 artifact persistence: same-size existing payload and binding are compared byte-for-byte before creating any temp file. Identical output preserves inode/mtime, no payload rewrite or fsync; changed output still uses atomic temp+fsync+replace. Check repeated conversion, modified input, corrupted output and peak memory on target. Full quantization and comparison reads remain, so do not equate logical writes avoided with energy or NAND writes.
- Verify commit metadata work elimination: self-committing one-token windows skip all mapped commit words (no consumer); captured graph paths retain identical full word layout, using a separate contiguous tail fill. PLE history advances in two assignments instead of replaying every accepted token, including the pipelined path. Host parity tested; compare commit CPU time on target, no throughput claim until measured.
- Short PLE decode wait/copy fusion: `STRATA_PLE_FUSED_WAIT_COPY=0/1` (Linux HIP, default OFF, capture-time), only where a PLE wait already exists, non-batch/unprofiled windows T<=8 and vector-aligned width<=8192. Reuse the existing per-row system-fenced wait kernel with a compile-time no-mask specialization. One graph node instead of two, same payload and no extra GPU allocation. Compare cold/warm flag-ready latency, mapped transfer time, tok/s, KLD and Needle; measure small-row bandwidth/extra polling before adoption. Existing masked MoE specialization, no-wait path and long windows unchanged.
- Split stage handoff: `STRATA_VERIFY_HANDOFF_MULTI=0/1` (Linux HIP, default OFF, honors `STRATA_MTP_MULTI_COPY=0`); pack/unpack three aligned disjoint ranges with existing mapped-copy batch. Six launches become two per ordinary boundary, same bytes. Overlapped publication already fused and unchanged; existing receive wait/timeout and stream ordering unchanged. No effect on single-GPU. Test split parity, timeout, performance and small-copy occupancy before adoption.
- Verify each change on target Linux with the existing universal A/B harness or a supported native runner, identical model assets per arm, at least three alternating pairs. Record actual selected path, prompt/decode latency, KLD <= 0.006, Needle >=3/3, stability, no unintended SSD spill. Repeat on another supported model/quant combination before broad default adoption. Do not stack arms until individually measured.
- Host checks: `python3 -m unittest discover -s tests -p test_dispatch_stats_cache.py -v`; build `cmake -S engine -B build-host -DSTRATA_CHECKS_ONLY=HOST -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_KV_FP8=OFF`, then `cmake --build build-host --target universal_h2d_test` and `ctest --test-dir build-host -R '^universal_h2d_test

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

## 1. Strictly Separated OS VRAM Profiles (Never Mix Across OSes)

Every benchmark, build, and runtime check MUST declare its OS profile explicitly. Never reuse a Linux VRAM cap on Windows WDDM, and never benchmark Linux under the conservative Windows WDDM cap unless running a controlled A/B comparison.

| OS Profile | Driver / Runtime | Display Output | `STRATA_HIP_SAFE_CAP_MIB` | Effective Cap | `STRATA_HIP_GRAPH` | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Windows 11 (WDDM)** | TheRock ROCm 10.2 | RX 7800 XT (dGPU) | **`14848`** | `14.50 GiB` | `0` (WDDM blocked) | Verified baseline (`2026-12-07`) |
| **Ubuntu 24.04.5 LTS (KFD, Headless dGPU)** | apt ROCm 10.2 (`gfx1101`) | Ryzen 7 9700X iGPU | **`15872`** | `15.50 GiB` | `0` (baseline) → **`1` (A/B target)** | **Preferred Active Day-1 Target (`2026-12-09`)** |
| **Ubuntu 24.04.5 LTS (KFD, dGPU Display)** | apt ROCm 10.2 (`gfx1101`) | RX 7800 XT (dGPU) | **`15360`** | `15.00 GiB` | `0` (baseline) → `1` (opt-in) | Fallback if display remains on dGPU |

## 2. Historical Windows 11 measurements (`2026-12-07` — Authoritative Win11 Baseline)

All Windows 11 numbers below remain the authoritative WDDM reference for Linux A/B delta evaluation. Do not overwrite or discard these records when adding Linux measurements.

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

Full historical detail: [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) and [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md).

## 3. Ubuntu 24.04.5 LTS + apt ROCm 10.2 Environment (`2026-12-09`)

### Verified Stack
- **OS**: Ubuntu 24.04.5 LTS (Dual-boot alongside Windows 11, default repo path `~/Strata`)
- **ROCm Distribution**: apt ROCm 10.2 packages (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`; never run `amdgpu-install`)
- **GPU Detection**: `rocminfo` confirms **`Agent 2 = gfx1101`** (AMD Radeon RX 7800 XT)
- **Preferred Display Topology**: Monitor permanently connected to **ASUS TUF GAMING B650-PLUS WIFI** rear DisplayPort 1.4 (Ryzen 7 9700X iGPU, `UMA Frame Buffer Size = 512M`) so RX 7800 XT runs **headless** at `15872 MiB` (`15.50 GiB`, `+512 MiB` over dGPU display / `+1,024 MiB` over Win11 WDDM)
- **Shared Model Storage (Read-Only NTFS)**:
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

Detailed Linux setup guides: [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md), [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md), [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md), [`WIN11_TO_LINUX_TOOL_MATRIX.md`](WIN11_TO_LINUX_TOOL_MATRIX.md), [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md), [`RX7800XT_WAVE3_OPERATIONS_GUIDE.md`](RX7800XT_WAVE3_OPERATIONS_GUIDE.md), and [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md).

## 4. Next Action Queue — Swift + PLE Q8_0

The [2026-12-14 Swift review follow-up](research/STRATA_SWIFT_POST_REVIEW_FIXES_2026_12_14.md) records the host-verified fixes and the remaining hardware run order. First compare the unchanged Q8_0 Direct default against the prior binary, then isolate streamed KV and PLE cases. Do not reuse historical throughput as a result for this revision.

1. **Reachable Swift paths, first**: A/B the existing GDN commit, verify/sampler guard, mapped commit/PLE wait and stream overlap options individually. Run the native GGUF executable, not `strata-mix`; reject an arm that produces a flag banner but does not take the expected kernel on the Swift workload.
2. **Swift-only ports**: Prioritize exact dense projection fusion and draft head execution, then measure suffix-assisted speculation separately. Verify target logits/accepted tokens and measure accepted tokens per second, not just launch or acceptance counts. Keep experiments off by default.
3. **Quality-sensitive and long-context paths**: Gate adaptive routing and cold KV changes separately against baseline hashes, 32K Needle, memory pressure, and longer contexts before considering adoption. Existing single-format host/GPU paging alone does not prove mixed-format cold KV.
4. **Model assets**: Build a Swift expert-frequency profile from Swift JA and code runs; do not reuse the older `UD-IQ3_S` frequency table as a candidate. Keep training and hardware changes separate from code A/B.

See the [Swift cross-port design](research/STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md) and [measured ledger](RX7800XT_MEASURED_LEDGER.md). Verify the Swift GGUF artifact and `PLE LOADED` with `format=Q8_0`; a `MIX1 LOADED` run is not a Swift measurement. Use matched host, VRAM cap, binary source, prompts, MTP/vocabulary and PLE I/O. Require KLD ≤ 0.006, Needle 3/3, repeatability and no unintended spill before enabling a new default.

### Swift experiment branch handoff

Use [the Swift-only A/B runner](SWIFT_Q4LITE_AB.md) on the same GGUF and MTP assets in both arms. It compares individual switches and keeps a separate short logits check. It does not certify dispatch, full-context quality or a performance gain by itself.

| Design | Implemented path | What remains |
|---|---|---|
| T2-1 | [Packed draft-only Q4_0 head](research/SWIFT_MTP_Q4_PACKED.md), `--mtp-q4 head` + `STRATA_MTP_Q4_PACKED=1` | Measure both generic-Q4 vs packed-Q4 and original-Q6 vs packed-Q4. |
| T2-2 | [Same-input dense MMVQ](research/SWIFT_DENSE_MMVQ_T2_2.md), `STRATA_FUSE_DENSE_PROJ=1` | Confirm the fused dispatch on Swift; flags that select other kernels can bypass it. |
| T2-3 | Native Swift bounded suffix lookup, `STRATA_MTP_AUTOSAM=1` | Compare memory, JA/code acceptance and end-to-end speed. Smaller host working set does not imply higher throughput. |
| T2-4 | [Adaptive middle-layer Top-K](research/SWIFT_MID_TOPK.md) on the partial-residency device-hit path | Run a separate quality A/B. Fully resident and batched paths are unchanged. |
| T2-5 | [INT8 QSA hot-window residency](research/SWIFT_KV_HOT_WINDOW.md) | A/B residency separately. Single-request fixed cold prompt pages can use Q4_64; rolling demotion, GGML Q4_0 and serving snapshots are not implemented. |

T1-6 remains opt-in: the [Swift HIP experiment](research/STRATA_SWIFT_GFX1101_NIBBLE_MIRROR.md) mirrors one 2048×512 gate/up layer and keeps the existing prefill and CPU/PCIe path. It is not an all-layer replacement. T4-4 already reaches Swift's generic FP32 upload path with `STRATA_PLE_COPY_STREAM_GENERIC=1` when the prompt uses chunk-major prefill and the copy buffers are pinned. The compact path is for memory-backed IQ4_NL, not Swift's direct Q8_0 PLE. T4-6 defaults remain off; the new cold-wait-only MALL path needs a fresh controlled A/B against off, not a replay of the previously rejected unrestricted mode. A new Swift expert profile (T4-7) and distilled MTP asset (T4-8) must be produced separately on a suitable machine.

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
- [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md) — Ubuntu 24.04.5 LTS + apt ROCm 10.2 setup & dual-OS guide
- [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) — Preserved Win11 `2026-12-07` milestone summary
 --output-on-failure`.
- PinnedRing (`3e07d332`): compare `STRATA_PINNED_RING_READY_SLOT=0/1` on alternating uploads with several streams and sizes. The feature reuses a completed adequately sized slot before blocking or reallocating; default OFF because polling overhead and serial-workload benefit are UNMEASURED. Always-on correctness change keeps pending staging buffers until a successful event or device fence; persistent errors may leak an allocation at destruction rather than permit use-after-free.
- Conversation token matching (`4125ae89`): exact, vectorizable blocked mixed-width comparison and same-width block scan for longest shared prefixes; integrated with conversation coverage, checkpoint lookup and retained K/V reuse. Compare base/candidate with long shared prompts, early and late edits, identical image/steering inputs and warm cache; verify the same restored prefix and outputs. Host microbenchmark is not a measured TTFT or inference gain.
- Additional HOST checks: build `pinned_ring_test` and `conversation_token_match_test`, then run `ctest --test-dir build-host -R '^(pinned_ring_test|conversation_token_match_test)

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

## 1. Strictly Separated OS VRAM Profiles (Never Mix Across OSes)

Every benchmark, build, and runtime check MUST declare its OS profile explicitly. Never reuse a Linux VRAM cap on Windows WDDM, and never benchmark Linux under the conservative Windows WDDM cap unless running a controlled A/B comparison.

| OS Profile | Driver / Runtime | Display Output | `STRATA_HIP_SAFE_CAP_MIB` | Effective Cap | `STRATA_HIP_GRAPH` | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Windows 11 (WDDM)** | TheRock ROCm 10.2 | RX 7800 XT (dGPU) | **`14848`** | `14.50 GiB` | `0` (WDDM blocked) | Verified baseline (`2026-12-07`) |
| **Ubuntu 24.04.5 LTS (KFD, Headless dGPU)** | apt ROCm 10.2 (`gfx1101`) | Ryzen 7 9700X iGPU | **`15872`** | `15.50 GiB` | `0` (baseline) → **`1` (A/B target)** | **Preferred Active Day-1 Target (`2026-12-09`)** |
| **Ubuntu 24.04.5 LTS (KFD, dGPU Display)** | apt ROCm 10.2 (`gfx1101`) | RX 7800 XT (dGPU) | **`15360`** | `15.00 GiB` | `0` (baseline) → `1` (opt-in) | Fallback if display remains on dGPU |

## 2. Historical Windows 11 measurements (`2026-12-07` — Authoritative Win11 Baseline)

All Windows 11 numbers below remain the authoritative WDDM reference for Linux A/B delta evaluation. Do not overwrite or discard these records when adding Linux measurements.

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

Full historical detail: [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) and [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md).

## 3. Ubuntu 24.04.5 LTS + apt ROCm 10.2 Environment (`2026-12-09`)

### Verified Stack
- **OS**: Ubuntu 24.04.5 LTS (Dual-boot alongside Windows 11, default repo path `~/Strata`)
- **ROCm Distribution**: apt ROCm 10.2 packages (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`; never run `amdgpu-install`)
- **GPU Detection**: `rocminfo` confirms **`Agent 2 = gfx1101`** (AMD Radeon RX 7800 XT)
- **Preferred Display Topology**: Monitor permanently connected to **ASUS TUF GAMING B650-PLUS WIFI** rear DisplayPort 1.4 (Ryzen 7 9700X iGPU, `UMA Frame Buffer Size = 512M`) so RX 7800 XT runs **headless** at `15872 MiB` (`15.50 GiB`, `+512 MiB` over dGPU display / `+1,024 MiB` over Win11 WDDM)
- **Shared Model Storage (Read-Only NTFS)**:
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

Detailed Linux setup guides: [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md), [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md), [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md), [`WIN11_TO_LINUX_TOOL_MATRIX.md`](WIN11_TO_LINUX_TOOL_MATRIX.md), [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md), [`RX7800XT_WAVE3_OPERATIONS_GUIDE.md`](RX7800XT_WAVE3_OPERATIONS_GUIDE.md), and [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md).

## 4. Next Action Queue — Swift + PLE Q8_0

The [2026-12-14 Swift review follow-up](research/STRATA_SWIFT_POST_REVIEW_FIXES_2026_12_14.md) records the host-verified fixes and the remaining hardware run order. First compare the unchanged Q8_0 Direct default against the prior binary, then isolate streamed KV and PLE cases. Do not reuse historical throughput as a result for this revision.

1. **Reachable Swift paths, first**: A/B the existing GDN commit, verify/sampler guard, mapped commit/PLE wait and stream overlap options individually. Run the native GGUF executable, not `strata-mix`; reject an arm that produces a flag banner but does not take the expected kernel on the Swift workload.
2. **Swift-only ports**: Prioritize exact dense projection fusion and draft head execution, then measure suffix-assisted speculation separately. Verify target logits/accepted tokens and measure accepted tokens per second, not just launch or acceptance counts. Keep experiments off by default.
3. **Quality-sensitive and long-context paths**: Gate adaptive routing and cold KV changes separately against baseline hashes, 32K Needle, memory pressure, and longer contexts before considering adoption. Existing single-format host/GPU paging alone does not prove mixed-format cold KV.
4. **Model assets**: Build a Swift expert-frequency profile from Swift JA and code runs; do not reuse the older `UD-IQ3_S` frequency table as a candidate. Keep training and hardware changes separate from code A/B.

See the [Swift cross-port design](research/STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md) and [measured ledger](RX7800XT_MEASURED_LEDGER.md). Verify the Swift GGUF artifact and `PLE LOADED` with `format=Q8_0`; a `MIX1 LOADED` run is not a Swift measurement. Use matched host, VRAM cap, binary source, prompts, MTP/vocabulary and PLE I/O. Require KLD ≤ 0.006, Needle 3/3, repeatability and no unintended spill before enabling a new default.

### Swift experiment branch handoff

Use [the Swift-only A/B runner](SWIFT_Q4LITE_AB.md) on the same GGUF and MTP assets in both arms. It compares individual switches and keeps a separate short logits check. It does not certify dispatch, full-context quality or a performance gain by itself.

| Design | Implemented path | What remains |
|---|---|---|
| T2-1 | [Packed draft-only Q4_0 head](research/SWIFT_MTP_Q4_PACKED.md), `--mtp-q4 head` + `STRATA_MTP_Q4_PACKED=1` | Measure both generic-Q4 vs packed-Q4 and original-Q6 vs packed-Q4. |
| T2-2 | [Same-input dense MMVQ](research/SWIFT_DENSE_MMVQ_T2_2.md), `STRATA_FUSE_DENSE_PROJ=1` | Confirm the fused dispatch on Swift; flags that select other kernels can bypass it. |
| T2-3 | Native Swift bounded suffix lookup, `STRATA_MTP_AUTOSAM=1` | Compare memory, JA/code acceptance and end-to-end speed. Smaller host working set does not imply higher throughput. |
| T2-4 | [Adaptive middle-layer Top-K](research/SWIFT_MID_TOPK.md) on the partial-residency device-hit path | Run a separate quality A/B. Fully resident and batched paths are unchanged. |
| T2-5 | [INT8 QSA hot-window residency](research/SWIFT_KV_HOT_WINDOW.md) | A/B residency separately. Single-request fixed cold prompt pages can use Q4_64; rolling demotion, GGML Q4_0 and serving snapshots are not implemented. |

T1-6 remains opt-in: the [Swift HIP experiment](research/STRATA_SWIFT_GFX1101_NIBBLE_MIRROR.md) mirrors one 2048×512 gate/up layer and keeps the existing prefill and CPU/PCIe path. It is not an all-layer replacement. T4-4 already reaches Swift's generic FP32 upload path with `STRATA_PLE_COPY_STREAM_GENERIC=1` when the prompt uses chunk-major prefill and the copy buffers are pinned. The compact path is for memory-backed IQ4_NL, not Swift's direct Q8_0 PLE. T4-6 defaults remain off; the new cold-wait-only MALL path needs a fresh controlled A/B against off, not a replay of the previously rejected unrestricted mode. A new Swift expert profile (T4-7) and distilled MTP asset (T4-8) must be produced separately on a suitable machine.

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
- [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md) — Ubuntu 24.04.5 LTS + apt ROCm 10.2 setup & dual-OS guide
- [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) — Preserved Win11 `2026-12-07` milestone summary
 --output-on-failure`. Full integration tests and target HIP inference remain required.
- Next after profiling: prioritize verified common buffer lifetime/reuse, GPU graph dispatch and transfer-overlap bottlenecks; keep model-specific optimizations only when evidence justifies them.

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

## 1. Strictly Separated OS VRAM Profiles (Never Mix Across OSes)

Every benchmark, build, and runtime check MUST declare its OS profile explicitly. Never reuse a Linux VRAM cap on Windows WDDM, and never benchmark Linux under the conservative Windows WDDM cap unless running a controlled A/B comparison.

| OS Profile | Driver / Runtime | Display Output | `STRATA_HIP_SAFE_CAP_MIB` | Effective Cap | `STRATA_HIP_GRAPH` | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Windows 11 (WDDM)** | TheRock ROCm 10.2 | RX 7800 XT (dGPU) | **`14848`** | `14.50 GiB` | `0` (WDDM blocked) | Verified baseline (`2026-12-07`) |
| **Ubuntu 24.04.5 LTS (KFD, Headless dGPU)** | apt ROCm 10.2 (`gfx1101`) | Ryzen 7 9700X iGPU | **`15872`** | `15.50 GiB` | `0` (baseline) → **`1` (A/B target)** | **Preferred Active Day-1 Target (`2026-12-09`)** |
| **Ubuntu 24.04.5 LTS (KFD, dGPU Display)** | apt ROCm 10.2 (`gfx1101`) | RX 7800 XT (dGPU) | **`15360`** | `15.00 GiB` | `0` (baseline) → `1` (opt-in) | Fallback if display remains on dGPU |

## 2. Historical Windows 11 measurements (`2026-12-07` — Authoritative Win11 Baseline)

All Windows 11 numbers below remain the authoritative WDDM reference for Linux A/B delta evaluation. Do not overwrite or discard these records when adding Linux measurements.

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

Full historical detail: [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) and [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md).

## 3. Ubuntu 24.04.5 LTS + apt ROCm 10.2 Environment (`2026-12-09`)

### Verified Stack
- **OS**: Ubuntu 24.04.5 LTS (Dual-boot alongside Windows 11, default repo path `~/Strata`)
- **ROCm Distribution**: apt ROCm 10.2 packages (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`; never run `amdgpu-install`)
- **GPU Detection**: `rocminfo` confirms **`Agent 2 = gfx1101`** (AMD Radeon RX 7800 XT)
- **Preferred Display Topology**: Monitor permanently connected to **ASUS TUF GAMING B650-PLUS WIFI** rear DisplayPort 1.4 (Ryzen 7 9700X iGPU, `UMA Frame Buffer Size = 512M`) so RX 7800 XT runs **headless** at `15872 MiB` (`15.50 GiB`, `+512 MiB` over dGPU display / `+1,024 MiB` over Win11 WDDM)
- **Shared Model Storage (Read-Only NTFS)**:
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

Detailed Linux setup guides: [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md), [`STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md`](STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md), [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md), [`WIN11_TO_LINUX_TOOL_MATRIX.md`](WIN11_TO_LINUX_TOOL_MATRIX.md), [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md), [`RX7800XT_WAVE3_OPERATIONS_GUIDE.md`](RX7800XT_WAVE3_OPERATIONS_GUIDE.md), and [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md).

## 4. Next Action Queue — Swift + PLE Q8_0

The [2026-12-14 Swift review follow-up](research/STRATA_SWIFT_POST_REVIEW_FIXES_2026_12_14.md) records the host-verified fixes and the remaining hardware run order. First compare the unchanged Q8_0 Direct default against the prior binary, then isolate streamed KV and PLE cases. Do not reuse historical throughput as a result for this revision.

1. **Reachable Swift paths, first**: A/B the existing GDN commit, verify/sampler guard, mapped commit/PLE wait and stream overlap options individually. Run the native GGUF executable, not `strata-mix`; reject an arm that produces a flag banner but does not take the expected kernel on the Swift workload.
2. **Swift-only ports**: Prioritize exact dense projection fusion and draft head execution, then measure suffix-assisted speculation separately. Verify target logits/accepted tokens and measure accepted tokens per second, not just launch or acceptance counts. Keep experiments off by default.
3. **Quality-sensitive and long-context paths**: Gate adaptive routing and cold KV changes separately against baseline hashes, 32K Needle, memory pressure, and longer contexts before considering adoption. Existing single-format host/GPU paging alone does not prove mixed-format cold KV.
4. **Model assets**: Build a Swift expert-frequency profile from Swift JA and code runs; do not reuse the older `UD-IQ3_S` frequency table as a candidate. Keep training and hardware changes separate from code A/B.

See the [Swift cross-port design](research/STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md) and [measured ledger](RX7800XT_MEASURED_LEDGER.md). Verify the Swift GGUF artifact and `PLE LOADED` with `format=Q8_0`; a `MIX1 LOADED` run is not a Swift measurement. Use matched host, VRAM cap, binary source, prompts, MTP/vocabulary and PLE I/O. Require KLD ≤ 0.006, Needle 3/3, repeatability and no unintended spill before enabling a new default.

### Swift experiment branch handoff

Use [the Swift-only A/B runner](SWIFT_Q4LITE_AB.md) on the same GGUF and MTP assets in both arms. It compares individual switches and keeps a separate short logits check. It does not certify dispatch, full-context quality or a performance gain by itself.

| Design | Implemented path | What remains |
|---|---|---|
| T2-1 | [Packed draft-only Q4_0 head](research/SWIFT_MTP_Q4_PACKED.md), `--mtp-q4 head` + `STRATA_MTP_Q4_PACKED=1` | Measure both generic-Q4 vs packed-Q4 and original-Q6 vs packed-Q4. |
| T2-2 | [Same-input dense MMVQ](research/SWIFT_DENSE_MMVQ_T2_2.md), `STRATA_FUSE_DENSE_PROJ=1` | Confirm the fused dispatch on Swift; flags that select other kernels can bypass it. |
| T2-3 | Native Swift bounded suffix lookup, `STRATA_MTP_AUTOSAM=1` | Compare memory, JA/code acceptance and end-to-end speed. Smaller host working set does not imply higher throughput. |
| T2-4 | [Adaptive middle-layer Top-K](research/SWIFT_MID_TOPK.md) on the partial-residency device-hit path | Run a separate quality A/B. Fully resident and batched paths are unchanged. |
| T2-5 | [INT8 QSA hot-window residency](research/SWIFT_KV_HOT_WINDOW.md) | A/B residency separately. Single-request fixed cold prompt pages can use Q4_64; rolling demotion, GGML Q4_0 and serving snapshots are not implemented. |

T1-6 remains opt-in: the [Swift HIP experiment](research/STRATA_SWIFT_GFX1101_NIBBLE_MIRROR.md) mirrors one 2048×512 gate/up layer and keeps the existing prefill and CPU/PCIe path. It is not an all-layer replacement. T4-4 already reaches Swift's generic FP32 upload path with `STRATA_PLE_COPY_STREAM_GENERIC=1` when the prompt uses chunk-major prefill and the copy buffers are pinned. The compact path is for memory-backed IQ4_NL, not Swift's direct Q8_0 PLE. T4-6 defaults remain off; the new cold-wait-only MALL path needs a fresh controlled A/B against off, not a replay of the previously rejected unrestricted mode. A new Swift expert profile (T4-7) and distilled MTP asset (T4-8) must be produced separately on a suitable machine.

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
- [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md) — Ubuntu 24.04.5 LTS + apt ROCm 10.2 setup & dual-OS guide
- [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) — Preserved Win11 `2026-12-07` milestone summary
