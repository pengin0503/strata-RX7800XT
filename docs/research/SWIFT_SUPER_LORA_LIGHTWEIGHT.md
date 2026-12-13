# Swift lightweight Super-LoRA

Opt-in `swift_super_lora` uses seven capability adapters, excluding heretic_v3 and atomic_repair. Legacy mix-s defaults remain unchanged. Atomic repair is an independent ablation, not assumed redundant. Verify adapter lineage and tensor shapes against the exact Swift GGUF before loading; the preset name alone is not proof of compatibility.

## Training-free implementation plan

- [x] Add seven-adapter preset with explicit scales.
- [ ] Add regression tests for preset resolution, exact scales and legacy defaults.
- [ ] Add model identity and tensor compatibility preflight; reject known mismatches, report unknown lineage.
- [ ] Sweep existing KnOTS/TIES/DARE and rank budgets 160/128/96/64 MiB, sequentially to limit RAM. Record actual payload, peak memory, SNR and build time; budget is not a guaranteed file size.
- [ ] Compare baseline Swift, seven-adapter merge, and atomic_repair ablation on Japanese, coding, STEM, long-context and completion latency. Use held-out prompts and repeated runs; reject quality regressions before Pareto selection.
- [ ] Add activation-weighted compression using forward-only diagonal input second moments, then expert-aware rank allocation with minimum rare-expert protection. No backpropagation.
- [ ] Evaluate mixed precision only with supported native kernels and measured benefit; keep Q8_0 as default.
- [ ] Consider direct base-weight integration separately, with requantization quality gates and original model retained.

## Initial commands

```sh
python scripts/mix_lora_tool.py build-super-lora --preset swift_super_lora --dry-run
python scripts/mix_lora_tool.py build-super-lora --preset swift_super_lora --rank-budget-mib 128
```

Do not interpret dry-run estimates as measured compressed size. Preserve existing VRAM caps, HC/KV settings and Swift PLE configuration. No training, no swap, no new runtime SSD spill. Real gfx1101 testing remains required.
