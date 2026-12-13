# Swift Super-LoRA design

Approved direction: training-free seven-adapter Swift preset, preserving the legacy nine-adapter mix-s preset. Swift already contains Heretic changes; omit heretic_v3 and atomic_repair by default, compare repair separately. Do not assume identical base weights or behavioral parity.

## Approaches
- Modify legacy preset: rejected because it breaks mix-s compatibility.
- Separate Swift preset using existing Native Q8_0 merge pipeline: selected.
- Full model merge or post-training: deferred due to hardware and quantization risks.

## Constraints
RX 7800 XT 16 GiB, 32 GiB host RAM, no unintended SSD spill or swap; HC_Q8=0, KV_FP8=0. Preserve existing OS caps and CUDA path. Explicitly distinguish intentional PLE reads from spill.

## Design
swift_super_lora: japanese_fix_lite@1, omp_v3@0.8, antislop_v2@1, swiftfly_2_0@0.6, pi_coding_070@0.5, stem_rft_v4@0.5, cot_compress_rft@0.8. Catalog estimate: 200 MiB FP16 / approximately 106.25 MiB Q8_0 unmerged; not measured merged size. Reuse KnOTS, ALS, pruning and rank allocation. Compare unconstrained, 96, 80, 64 MiB budgets (exploration, not guaranteed feasibility). Compare TIES and orthogonal. No training. Verify tensor compatibility with actual Swift GGUF, including MoE layout and base provenance; do not infer compatibility from names. Preserve seven-adapter baseline and compare no-LoRA, optional repair, and merged variants. Quality gates: held-out Japanese, code, STEM, instruction following, long context, KLD against unmerged seven, actual VRAM and no spill; report tok/s and answer completion time. Activation-aware and expert-aware compression are subsequent stages, using inference-only statistics. Do not promote unmeasured candidates as defaults.
