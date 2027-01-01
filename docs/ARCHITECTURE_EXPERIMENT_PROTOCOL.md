# Architecture experiment protocol

AGENTS.md is authoritative. This protocol applies to any coding agent.

## Experiment loop

1. Select a measured bottleneck, or label the hypothesis unmeasured. Record baseline commit, model and quantization hashes, prompt, context, sampling/speculation settings, driver, clocks and memory placement.
2. Identify the limiting resource and estimate the attainable end-to-end improvement across both **RX 7800 XT (`gfx1101`, 16 GB, `15,872 MiB` headless)** and **RTX 3060 (`sm_86`, 12 GB, OCuLink Gen3 x4, `--gpu2` 2-GPU hetero partitioning)**. Prioritize eliminating work, bypassing runtime overhead (e.g. direct `/dev/kfd` + PM4 + SDMA), changing data layout, fusion, scheduling, quantization, and CPU/2-GPU partitioning before micro-tuning.
3. Implement directly; preserve real supported fallback paths. Unmeasured acceleration may be wired default-OFF, with an actual dispatch receipt and a separate board task. Adopt and remove superseded paths only after qualification; Git commits serve as rollback.
4. Compare same-host baseline and candidate, alternating order where practical. Measure accepted decode tokens/s, prefill tokens/s, latency, peak RAM/VRAM, intentional SSD I/O and unintended spill.
5. Apply `ΔKLD <= 0.005` (hard cap `0.006`), Needle `3/3`, stability, and `0 B` swap / zero unintended spill gates. Adopt winning changes directly and delete superseded slow paths.
6. Record the result in the measured ledger and update `docs/NEXT_ACTION.md` with the next highest-value experiment.

## Keep hardware off the development critical path

- Classify each change by the evidence it actually needs. Host differential tests, formal proofs, compiler/HSACO audits and model-free fixtures can invalidate a candidate before loading a large model. They cannot establish target GPU throughput.
- Prepare immutable artifacts and prompts ahead of the board slot (not concurrently with timed runs). [Quick search](KFD_2GPU_RELAY.md#配置候補が多数ある場合の短時間探索) can pre-hash inputs, share fresh baselines, and optionally defer consistently dominated candidates after complete matched rounds. Defer means **not fully tested**, not a regression verdict.
- For 64K/256K, use actual long-position component replay only for development diagnostics, then run fresh, matched actual-length E2E for each adoption; never promote by shorter inputs, synthetic screening, stale state or reuse of prior timing/quality. See [long-context replay](SWIFT_LONG_AB.md#reduce-full-context-development-time-without-reducing-qualification).
- Record only necessary board work in NEXT_ACTION's BOARD row; keep developing independent host-tested work. Ordered screens and per-arm progress receipts reduce repeated work. Do not mix times from different binary/weight/prompt/physical placement or interrupted runs. Run final matched long/short, KLD, Needle, stability and spill gates on the actual board before enabling an acceleration by default.

## Quality improvement experiments

Quality improvement is a coequal primary objective, not merely a regression check. Follow the [quality specification, §3.6](research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md).

- Separate identical-target execution A/B from deliberate changes to the target model, quantization, adapters or sampling. For an intentional target change, verify fidelity with KLD/needle/stability/spill gates and compare task quality against the fixed old target.
- Hold evaluation prompts, task definitions, evaluator, inference budget, hardware and sampling settings constant where possible.
- Measure both committed tokens/s and time-to-correct-solution, resources, power, and thinking tokens.

## Handoff

Record baseline and candidate SHA, exact commands, artifact paths, measured results or explicit UNMEASURED status, failure mechanism, and the next executable action. Remote agents may implement and test hardware-free changes but must not fabricate hardware results.
