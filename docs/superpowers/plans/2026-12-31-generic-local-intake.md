# Generic model intake implementation sequence

1. Test actual Desktop picker with known shape, changed geometry, mixed/unknown tensor encodings and shards; preserve the native Swift pack identity checks.
2. Collect actual GGUF tensor encodings during the existing header walk. Select native candidates via matching profile, not the label. Record route reasons and separate runtime verification.
3. Connect explicit two-GPU layer placement to the existing Desktop external launcher. Query the chosen binary; require the actual AMD and NVIDIA devices, VRAM headroom, no swap and an unambiguous topology. Reject instead of silently using one GPU. Keep explicit runtime-managed mode.
4. Check local mock processes and real lightweight GGUF where an engine exists. Promote a model to native only after target-hardware comparisons; don't count mock/device discovery as an inference measurement.

Current implementation boundary: steps 1–2 and the zero-copy native row/repack
contract are wired. Exercise supported and rejected layouts and grid/argument
families with `check-kfd-host`, build the real `strata-glimmer-kfd` target, and test
the Desktop selector with sparse positive/negative files. Step 3 is a follow-up,
not a claimed automatic dual-GPU route; keep explicit device-plan tooling in use.
