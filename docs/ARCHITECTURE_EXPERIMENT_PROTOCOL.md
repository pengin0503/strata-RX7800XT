# Architecture experiment protocol

AGENTS.md is authoritative. This protocol applies to any coding agent, not just Antigravity.

## Experiment loop

1. Select a measured bottleneck, or label the hypothesis unmeasured. Record baseline commit, model and quantization hashes, prompt, context, sampling/speculation settings, OS, driver, clocks and memory placement.
2. Identify the limiting resource and estimate the attainable end-to-end improvement. Consider eliminating work, changing data layout, fusion, scheduling, quantization and CPU/GPU partitioning before micro-tuning.
3. Implement a reversible candidate on an isolated branch. Preserve the baseline executable and historical evidence. Revisit historical failures only with a concrete changed mechanism.
4. Compare same-host baseline and candidate, alternating order where practical. Separate cold start and warm runs; record at least three repetitions when feasible, median and range. Measure accepted decode tokens/s, prefill tokens/s, latency, peak RAM/VRAM, intentional SSD I/O and unintended spill. Include representative Japanese and code prompts, long context and sustained execution as relevant.
5. Apply KLD <= 0.006, Needle at least 3/3, stability and zero unintended spill gates. Missing evidence is not a pass. A faster kernel alone is not grounds for adoption. Resource savings (SSD reads/writes separately, CPU work, PCIe traffic, RAM/VRAM, power) are valid goals even without throughput gains; quantify the saved resource, measure latency/throughput tradeoffs, and distinguish read reduction from SSD write endurance. Document tradeoffs and retain rollback.
6. Record the result in the existing measured ledger and update NEXT_ACTION with the next highest-value experiment. Avoid creating duplicate status documents.

## Reusable runtime acceptance

- Prefer removing work on the common dispatch, execution, allocator, transfer or cache path over model-specific switches. Reuse existing infrastructure; separate model/format adapters from hardware policy.
- A shared optimization may use operation, shape, stride, type, alignment, backend capabilities and measured costs. Never infer compatibility from a filename. Unknown or incompatible inputs must take a validated fallback or report unsupported, not silently select an inappropriate kernel.
- For each claimed supported path, validate correctness with a nontrivial set of shapes/types, including boundaries, and check quality, memory and end-to-end latency on at least two actually supported model/quantization combinations before broad default adoption. Prefer different architecture families and quantization layouts when available; if only one fixture is available, state the limitation and do not claim universal performance.
- Within each A/B pair keep identical model bytes, quantization, context, sampling/draft policy, workload and device placement. Do not compare cross-model tok/s as the gain of an optimization. Report results per combination (including regressions and unsupported cases).
- Keep caches keyed by all relevant layout/shape/device/state identities. Test eviction, rehash, invalidation, concurrency and errors when applicable. Extra RAM/VRAM consumption and transfer synchronization are part of the cost. Never weaken the no-unintended-spill or quality gate.

## Quality improvement experiments

Quality improvement is a coequal primary objective, not merely a regression check. Follow the [quality specification, §3.6](research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md). Keep the existing experiment loop and gates for runtime changes.

- Separate identical-target execution A/B from deliberate changes to the target model, quantization, adapters or sampling. For an intentional target change, compare engine fidelity to the candidate's own reference with the existing KLD/needle/stability/spill gates, then independently compare the candidate to the fixed old target on task quality. Quantization comparisons also use the same high-precision source. Do not silently redefine a reference to pass an existing runtime regression gate.
- Hold evaluation prompts, task definitions, evaluator, inference budget, hardware and relevant sampling settings constant where possible. Freeze held-out cases before tuning; record hashes, seeds, sample size, dispersion, confidence intervals where applicable, quality per domain and regressions. Test code execution, reasoning, Japanese, multilingual, agent success and long-context retrieval plus integration, not merely one token or one needle.
- Measure both committed tokens/s and time-to-correct-solution, resources, power, and any additional thinking tokens. A change in draft acceptance is not an improvement in target intelligence when exact verification is preserved.
- A demonstrated quality gain at matched speed/resource/stability is a valid candidate even without speed improvement. If there is a tradeoff, report it and keep it experimental until justified; do not lower any primary performance goal or accept unmeasured claims. No arbitrary intermediate quality scores or invented theoretical capability ceilings.

## Handoff

Record baseline and candidate SHA, exact commands, artifact paths, measured results or explicit UNMEASURED status, failure mechanism, and the next executable action. Remote agents may implement and test hardware-free changes but must not fabricate hardware results. Continue independent work while hardware validation is pending.

## Candidate directions (hypotheses, not measured wins)

- Reduce verification-window work and speculative rejection overhead.
- Explore persistent/fused MoE scheduling and RDNA3-specific data layout.
- Measure CPU/GPU overlap and deliberate PLE placement under the 32 GiB host limit.
- Evaluate long-context KV allocation and bandwidth without relaxing quality gates.

Rank these by current profiling, not by this list's order.
