# RDNA3 inference source survey, 2026-12-25

The current target is a dense Glimmer text decoder plus DFlash-2 under KFD. External numbers below are self-reports for other models. None are counted in the [local results](../bench-results/kfd-history-vocabulary-20261225/README.md).

## Sources behind the experiments

- [Chinook committed-window lookup](https://github.com/danexpo/chinook/blob/c00a6c60608686ff01fb2aab0c6bedb198af410a/fn/runtime/ngram_lookup.h) hashes up to six tokens, compares exact windows and can inspect their left context. We already indexed committed four-grams. We compare the available successors of all equal-best matches and cap proposed depth at the first conflict.
- [SAM-Decoding arbitration](https://github.com/hyx1999/SAM-Decoding/blob/aaf939819223147ce544e3a80f65758ac7758076/samd/draft.py) and its [dynamic automaton](https://github.com/hyx1999/SAM-Decoding/blob/aaf939819223147ce544e3a80f65758ac7758076/samd/sam/dyn_sam.py) motivate using match length and available continuation. No new static corpus, model, automaton state or dependency. [DDTree](https://github.com/humanrouter/ddtree-mlx/blob/4b12590abc9909fb03bfdf7dd736e76cef7ebdb0/ddtree_mlx/tree.py) provides a reference for the fixed-node constraint.
- [BridgeSpec architecture](https://github.com/kdheeraj-p/bridgespec/blob/2b846f2ff1eb95ac84e4b0488882b7e4066bff14/docs/architecture.md) and [asset preparation](https://github.com/kdheeraj-p/bridgespec/blob/2b846f2ff1eb95ac84e4b0488882b7e4066bff14/tools/prepare_assets.py) describe sliced rows and ID translation. Here each slot maps to a resident group of 16, preserving the physical dequantization layout. A sorted index makes ties deterministic. The selector always consumes original IDs.
- [Strata-rdna3 WMMA interface](https://github.com/nicejunjie/Strata-rdna3/blob/ad11c0af627012d1550074e819804c2cfee56f3a/src/prefill/wmma_gemm.h) and [KT expert scheduling](https://github.com/kvcache-ai/ktransformers/blob/HEAD/doc/en/kt-kernel/experts-sched-Tutorial.md) inform future work. This experiment changes neither expert placement nor the target prefill arithmetic.

## Triage

The table records the README and the top-level LICENSE file where available. A missing file at that path is not a licensing determination. These are independent implementations of ideas. No external source files or weights were imported.

| Upstream | Root LICENSE observed | Decision |
|---|---|---|
| [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) | MIT | Grouped WMMA prefill and fused expert projections. Inspect tile order on dense FFN first. Their headline 6.8K at 8K is Qwen4 UD-IQ4_XS on a 7900 XTX. |
| [dzubakin/strata-scoria](https://github.com/dzubakin/strata-scoria) | MIT | The Qwen4 2353 prefill entry reports one start on gfx1101. Reuse its emphasis on repeated pairs, separate memory pressure and cold starts. Expert residency belongs to MoE. |
| [kdheeraj-p/bridgespec](https://github.com/kdheeraj-p/bridgespec) | MIT | Adapted the sliced head and ID translation to existing REPACK16 groups, keeping the target verifier intact. |
| [danexpo/chinook](https://github.com/danexpo/chinook) | MIT | Adapted exact checking of committed windows and checking preceding context. Retained our online 4-token index with bounded traversal. |
| [kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers) | Apache 2.0 | Expert placement by mask. Evaluate in the MoE engine when the active experts exceed GPU capacity. |
| [OpenCPIL/prima.cpp](https://github.com/OpenCPIL/prima.cpp) | MIT | Use per-layer costs to model the placement problem. The current run has one GPU and no disk paging. |
| [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | MIT | Reference for quantized prefill and chunked GDN. Match attention geometry before transferring a tile. |
| [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) | Unconfirmed | The Codeberg project, API and raw README were inaccessible here. No code or performance claim verified. |
| [nasone32/llama.cpp-RDNA3-7900xtx-opt](https://github.com/nasone32/llama.cpp-RDNA3-7900xtx-opt) | MIT | Measure tile size by active output width. No multi-GPU communication in this runner. |
| [jesdga95/basalt](https://github.com/jesdga95/basalt) | MIT | Use scheduling and reuse ideas only. Blackwell-specific instructions cannot execute on gfx1101. |
| [ROCm/aiter](https://github.com/ROCm/aiter) | MIT | Compare fused attention and GEMM data layouts after checking architecture coverage. |
| [jdominick05/caminus](https://github.com/jdominick05/caminus) | AGPL v3 | AGPL. Concept only. A persistent launch must outperform the existing PM4 command buffers. |
| [Azcar15/Arcan](https://github.com/Azcar15/Arcan) | MIT | Compare verified tree branch coverage. Inkling timings cannot predict the dense Glimmer rate. |
| [yassinsolim/caldera](https://github.com/yassinsolim/caldera) | MIT | Inspect wider WMMA tiling for large N while protecting occupancy at smaller widths. |
| [hzeng2000/Ocyroe](https://github.com/hzeng2000/Ocyroe) | Apache 2.0 | Study verification split and learned tree scoring separately from inference-only changes. |
| [fvliang/DART](https://github.com/fvliang/DART) | Apache 2.0 | Parallel token prediction and continuity scoring. DFlash already predicts multiple slots per pass. |
| [humanrouter/ddtree-mlx](https://github.com/humanrouter/ddtree-mlx) | Unconfirmed | Fixed-budget best-first tree selection matches the existing approach. Inspect depth distribution, no code reuse. |
| [sgl-project/SpecForge](https://github.com/sgl-project/SpecForge) | MIT | DFlash training path if the project later has matched data, a training budget and a frozen evaluation set. |
| [hyx1999/SAM-Decoding](https://github.com/hyx1999/SAM-Decoding) | Unconfirmed | Adapted longest-suffix arbitration. Our bounded tied-match consensus is independent of its automaton implementation. |
| [synchopate/llama-modchip](https://github.com/synchopate/llama-modchip) | Apache 2.0 | Trie and prefix reuse only after KV lifetime and template identity are represented across requests. |
| [EfficientMoE/MoE-Infinity](https://github.com/EfficientMoE/MoE-Infinity) | Apache 2.0 | Activation-aware expert placement for the MoE path. No automatic SSD tiering. |
| [efeslab/fiddler](https://github.com/efeslab/fiddler) | Apache 2.0 | Compare sending activations with moving entire experts on a nonresident MoE. |
| [jy-yuan/KIVI](https://github.com/jy-yuan/KIVI) | MIT | Asymmetric K/V grouping is a cold-cache candidate. Measure evictions against the existing rotated K5/V4 path. |
| [mit-han-lab/Quest](https://github.com/mit-han-lab/Quest) | MIT | Prioritize query-dependent page bounds when long-context attention dominates. Check full recall on adversarially placed needles. |
| [microsoft/MInference](https://github.com/microsoft/MInference) | MIT | Investigate sparse global prefill only with same-prefix KL probes and long retrieval gates. |
| [LMCache/LMCache](https://github.com/LMCache/LMCache) | Apache 2.0 | Consider prefix reuse in a long-lived process. A CLI cold launch offers no persistent KV owner. |
| [AlbertCodex/quinarylut](https://github.com/AlbertCodex/quinarylut) | Apache 2.0 | Validate memory accounting for codebooks and residuals before considering ADC. No headline extrapolation. |
| [NemoNobody/seppia-hip](https://github.com/NemoNobody/seppia-hip) | BUSL 1.1 | Business Source License. Concept only. Reassess low-bit KV separately with cold-page fidelity measurements. |
| [SaschaOnTour/turboquant](https://github.com/SaschaOnTour/turboquant) | Unconfirmed | Check rotation and residual correction using measured bytes including metadata. No source reuse. |
