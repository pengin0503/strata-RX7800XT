# Glimmer history proposals implementation plan

**Goal** Skip draft passes and reduce target passes on edits and quotations without accepting unverified tokens.

**Architecture** Build a request-local bounded suffix index from prompt and committed target tokens. Probe it before DFlash on the CPU. Keep normal linear verification, context updates and stream dependencies. Disable history for tree mode. Use the existing hybrid cooldown after misses.

**Tech stack** C++20, HIP, Glimmer CLI and server, Python A/B harness.

**Spec** The [experiment protocol](../../ARCHITECTURE_EXPERIMENT_PROTOCOL.md) applies to changed speculative boundaries. Compare identical emitted IDs and align target logit rows by committed position.

- Exercise a short edit, periodic history, misses, mismatches and empty/disabled paths in CPU tests.
- Share greedy acceptance and candidate selection across CLI and streaming paths. Record bypass and verify counts separately from prefill.
- Compare on-device edits, quote extraction and novel generation. Check swap, quality, actual round counts and the cost of misses. Store the command and limitations in the measured ledger.
