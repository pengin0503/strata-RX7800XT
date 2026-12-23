# Shared prompt history index

Keep proposal verification authoritative. The owner accepts different proposals with low KL. Start with an exact implementation to isolate lookup costs and preserve an independent baseline.

- [x] Freeze W16 and run tests/test_spec_0236_wired.cpp. Add differential tests for prompt collisions, reset, copy, cursor, append and speculative tails.
- [x] Share position-only probing with SuffixDrafter. Build both orders from one hash prefix per token start. Keep generated history incremental and retain the baseline behind a runtime switch.
- [x] Measure construction and lookup separately on code, prose, repetitive and high-cardinality inputs. Check memory, not just time. Validate on held-out examples. Compare end-to-end Glimmer with history enabled in both arms.
- [x] Record failures and limits. Keep opt-in pending independent model/quantization coverage.
