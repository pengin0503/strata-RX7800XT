# External inference engine comparison — RX 7800 XT (2026-12-14)

Status: research snapshot / candidate backlog, not a migration decision or a verified performance claim. This document records the 2026-12-14 comparison discussion. External measurements were reported in that discussion; their original benchmark permalinks and exact revisions have not been independently rechecked when archiving this note. Repository links below are discovery entry points, not necessarily the measurement sources.

## Scope and decision

Target: RX 7800 XT (gfx1101, 16 GiB), Ryzen 7 9700X (Zen 5), 32 GB DDR5-5600, Ubuntu 24.04.5 LTS; possible future RTX 3060 12 GiB expansion. Main workload: single-user Qwen4-35B-A3B inference for coding and long-context development, including Swift/MIX1 GGUF.

**Keep the optimized Strata fork as the primary engine.** No external engine has been demonstrated to beat it end-to-end on the same machine, weights, context, quality and memory limits. Radiance is the highest-priority external performance challenger; InferSSD is a complementary large-model experiment; upstream Strata remains a continuous source of improvements. llama.cpp is a useful independent compatibility and correctness baseline.

## Local baseline

Source: [project README](../../README.md), Round 32 status and earlier measurements (not necessarily measured on the R32 commit); see also [measured ledger](../RX7800XT_MEASURED_LEDGER.md), [Qwen4 notes](../QWEN4_35B.md) and [December 7 summary](../RX7800XT_2026-12-07_SUMMARY.md).

| Model/configuration | Decode (tok/s) | Prefill (tok/s) | Notes |
|---|---:|---:|---|
| Qwen4 IQ3_XXS | 126.42 | — | Japanese, no LoRA, 32K setting |
| Qwen4 IQ3_XXS + LoRA | 109.73 / 161.03 | — | Japanese / code, 32K setting |
| Qwen4 UD-IQ3_S | 118.00 / 143.47 | — | Japanese / code |
| Qwen4, 16K prompt | — | 3,989 / 4,152 | Default / tuned prefill, peak 4,163 |
| Qwen4, 96K prompt | 111.35 | 3,732 | 128K context, needle 3/3 |
| Qwen4, 192K prompt | 96.39 | 3,271 | 256K context, needle 3/3 |
| llama.cpp b12973 Vulkan (local comparison) | 36.26 / 40.85 | — | MTP on; see README for comparison caveats |

Local README reports ~24 GB system RAM for Qwen4 and ~11.5 GB PLE table backed by SSD at the time of those measurements. Do not assume this memory figure applies unchanged to the current Swift configuration, newer PLE precision or every prompt. R32 highlights include fused PLE, Wave32 DPP consolidation, Linux-only scope and preservation of CUDA/split-engine support. Fused PLE delta-KLD=0.0 is reported by the project, not a blanket guarantee of model parity.

## External engine candidates

| Engine | Research priority | Reason / constraints |
|---|---|---|
| [Radiance (RDNA3 fork)](https://github.com/elestril/radiance) | P0 | HIP/RDNA3 kernels, EXL3 path, MoE decode and prefill; validate 32 GB RAM compatibility |
| [Strata upstream](https://github.com/Niko1221/Strata) | P0 | Closest architectural match; selectively import validated improvements |
| [InferSSD](https://github.com/wici-ai/inferssd) | P1 | SSD-backed MoE for larger models; cold/warm cache and storage costs |
| [llama.cpp-rdna](https://github.com/SelfRef/llama.cpp-rdna) | P1 | Vulkan RDNA optimizations, expert cache, long-context attention; compatibility baseline |
| [RustingStrata](https://github.com/RustingStudio/RustingStrata) | P1 | CPU/GPU scheduling, expert placement and Zen 5 utilization |
| PolyStrata | P2 | Alternative Strata implementations; identify exact repository/revision first |
| YASAKANI | P2 | RDNA support/compatibility to be verified |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) Vulkan/HIP | P1 | Independent correctness, GGUF and portability baseline |
| ExLlamaV3-RDNA | P2 | Verify exact fork, model coverage, quantization and mixed residency |
| [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang) | P3 | Mainly investigate when batching/concurrency or GPU capacity changes; single-user 16 GiB constraints |

### Reported external benchmark observations — provisional

These values are transcribed from the comparison discussion, not fresh tests and not a leaderboard. Do not use them in release claims until original sources are pinned and replicated.

| Engine/configuration | Decode tok/s | Prefill tok/s | Reported conditions / gaps |
|---|---:|---:|---|
| Radiance EXL3 4.5 bpw | 131.3 | 1,828.9 | RX 7800 XT, Ryzen 9 9950X, ~62 GB RAM, Fedora 46, 65,536 configured context; actual processed length, MTP and memory unknown |
| Upstream Strata 0.1.76 | 106 | — | RX 7800 XT; exact test details unpinned |
| Upstream Strata 0.1.79 | 103.8 | 495.9 | Reported Dec 13; confirm whether both values come from identical run |
| PolyStrata 0.1.66 | 93.6 | — | Exact quant/context unpinned |
| llama.cpp IQ3_XXS | 90.1 | — | External result, distinct from local b12973 baseline |
| llama.cpp, ~102K | 61.9 | 294 | Actual prompt length/cache and revision to verify |
| InferSSD | 34 | 3,424 warm / ~480 cold | RTX 5060 Ti, not directly comparable to RX 7800 XT; reported Dec 14 PC Watch article |

Radiance's 131.3 tok/s is not evidence of superior performance on the target 32 GB system or superior quality. Likewise, the local 161.03 tok/s code sample is not a general speed claim. Prompt type, quantization, MTP acceptance, cache state, context length, batch, CPU, RAM and OS differ. Original benchmark URLs were not retained in the comparison transcript as portable links; recover before relying on them.

## Research backlog

- P0 Radiance: inspect gfx1101 kernel dispatch, Wave32/LDS/register usage, MoE grouped GEMM/GEMV, EXL3 unpack/dequant, attention, MTP and memory placement. Verify exact project revision, license and model support before adapting code. EXL3 is not automatically compatible with GGUF.
- P0 Upstream Strata: review latest changes; measure on gfx1101 before enabling. Preserve previously rejected experiments as disabled unless new evidence changes the decision.
- P1 InferSSD: evaluate expert/PLE storage layout, asynchronous prefetch, cache eviction, direct/buffered I/O, hot/cold behavior and SSD read/write counters; distinguish expert offload from existing PLE SSD placement. Investigate larger models separately from Qwen4.
- P1 RustingStrata: investigate CPU/GPU overlap, CPU AVX-512/Zen 5 kernels, expert scheduling and host/device transfer overhead.
- P1 llama.cpp-rdna: investigate Vulkan RDNA3 attention, quantized expert kernels and cache management. Compare upstream llama.cpp Vulkan and HIP as independent baselines.
- P2 Future RX 7800 XT + RTX 3060: test heterogeneous split, avoid treating 28 GiB combined VRAM as a unified memory pool; measure actual PCIe bandwidth, synchronization and cross-vendor transfers. No performance gain assumed.

## Reproducible acceptance protocol

1. Pin engine commits, compiler/ROCm/Vulkan versions, GPU clocks/power settings, model hash, tensor quantization, LoRA, KV format, context, batch size and MTP parameters. Record available RAM/VRAM and SSD configuration.
2. Compare identical weights when supported. For EXL3 vs GGUF use a separate quality-matched comparison, not a kernel-only speed claim.
3. Test prompt lengths 4K, 16K, 32K, 96K and 192K where supported; use Japanese and code prompts, fixed generation length and separate plain vs speculative decode. Record unsupported lengths and OOM rather than excluding them silently.
4. Separate cold/warm weights and prefix/KV cache hits; repeat at least three times, report median/range, TTFT, prefill, decode, total wall time, MTP acceptance, peak RAM/VRAM, swap/page faults, disk reads/writes, power and errors.
5. Verify greedy parity or appropriate numerical tolerance on identical weights, KLD/perplexity and task-level correctness when formats differ, long-context retrieval and multi-turn stability. Needle tests alone do not establish model quality.
6. Adopt only reproducible improvements with acceptable quality/memory/stability; keep changes independently switchable and avoid copying incompatible licensed code. Candidate threshold for prioritization: >=10% end-to-end improvement or meaningful memory/quality gain (proposal, not an existing project policy).

## Outcome

No engine migration or source code changes are authorized by this research note. First validate Radiance on the actual machine and continue upstream tracking; use other engines as complementary workloads or reference implementations. Update this document with original source permalinks and measured results as they become available.
