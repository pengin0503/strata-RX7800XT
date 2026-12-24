# KFD Wave A replay and Wave C entry

**Goal** — Reproduce the same-input instability at 3d30a8817 on gfx1101 and isolate the first differing result before integrating tree speculation.

- [x] In `engine/src/kfd_native/strata_glimmer_kfd.cpp`, compare all 16 greedy IDs on every existing `--bench-verify16` replay with the first verification. Keep independent AR comparison separate. Reproduce with the Japanese binary search prompt recorded in the ledger.
- [x] Probe identical token/position and layer prefixes using temporary StaticIB views. Compare residuals and narrow the first divergence to a producer or a dependency. Test one change at a time and retain a regression check in `engine/src/kfd_native/tests/test_kfd_native_cxx23.cpp` when applicable.
- [x] Run `cmake --build build-kfd-native --target test_kfd_native_cxx23 strata-glimmer-kfd`, the test binary, and same-input hardware replays in independent processes. Document swap counters, agreement, timing, and unmeasured gates.
- [x] Only after stable replay, use the existing TreeSpec16 masks and accepted paths to check a linear tree against M=16, then test branching, target KV compaction and draft context commits. Require KLD, Needle and zero spill before adoption.
