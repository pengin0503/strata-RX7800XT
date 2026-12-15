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

## Handoff

Record baseline and candidate SHA, exact commands, artifact paths, measured results or explicit UNMEASURED status, failure mechanism, and the next executable action. Remote agents may implement and test hardware-free changes but must not fabricate hardware results. Continue independent work while hardware validation is pending.

## Candidate directions (hypotheses, not measured wins)

- Reduce verification-window work and speculative rejection overhead.
- Explore persistent/fused MoE scheduling and RDNA3-specific data layout.
- Measure CPU/GPU overlap and deliberate PLE placement under the 32 GiB host limit.
- Evaluate long-context KV allocation and bandwidth without relaxing quality gates.

Rank these by current profiling, not by this list's order.
