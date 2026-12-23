# Architecture experiment protocol

AGENTS.md is authoritative. This protocol applies to any coding agent.

## Experiment loop

1. Select a measured bottleneck, or label the hypothesis unmeasured. Record baseline commit, model and quantization hashes, prompt, context, sampling/speculation settings, driver, clocks and memory placement.
2. Identify the limiting resource and estimate the attainable end-to-end improvement. Prioritize eliminating work, bypassing runtime overhead (e.g. direct `/dev/kfd` + PM4 + SDMA), changing data layout, fusion, scheduling, quantization, and CPU/GPU partitioning before micro-tuning.
3. Implement directly without keeping compatibility shims, legacy fallbacks, or default-OFF crutches. Git commits serve as rollback.
4. Compare same-host baseline and candidate, alternating order where practical. Measure accepted decode tokens/s, prefill tokens/s, latency, peak RAM/VRAM, intentional SSD I/O and unintended spill.
5. Apply `KLD <= 0.006`, Needle `3/3`, stability, and zero unintended spill gates. Adopt winning changes directly and delete superseded slow paths.
6. Record the result in the measured ledger and update `docs/NEXT_ACTION.md` with the next highest-value experiment.

## Quality improvement experiments

Quality improvement is a coequal primary objective, not merely a regression check. Follow the [quality specification, §3.6](research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md).

- Separate identical-target execution A/B from deliberate changes to the target model, quantization, adapters or sampling. For an intentional target change, verify fidelity with KLD/needle/stability/spill gates and compare task quality against the fixed old target.
- Hold evaluation prompts, task definitions, evaluator, inference budget, hardware and sampling settings constant where possible.
- Measure both committed tokens/s and time-to-correct-solution, resources, power, and thinking tokens.

## Handoff

Record baseline and candidate SHA, exact commands, artifact paths, measured results or explicit UNMEASURED status, failure mechanism, and the next executable action. Remote agents may implement and test hardware-free changes but must not fabricate hardware results.
