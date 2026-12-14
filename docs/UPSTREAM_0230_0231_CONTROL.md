# Selected Strata v0.2.30 and v0.2.31 changes: Host and Terminal

Compared [v0.2.29 → v0.2.30](https://github.com/Niko1221/Strata/compare/v0.2.29...v0.2.30)
(`3f72fa282` → `68d642db5`) and [v0.2.30 → v0.2.31](https://github.com/Niko1221/Strata/compare/v0.2.30...v0.2.31)
(→ `53f58154d`) against fork `d86fe4f28`. These are source backports, not a version bump or a release feed change.

## v0.2.30

| Upstream commits | What the fork takes |
| --- | --- |
| `5981bc6fc` | Tuning keeps held values through baseline, trial and recheck. Explicit zero and false still count. |
| `c1fb2a037`, `3da252681`, `f9fe657af` | Suppress the last one-token decode rate and averages without enough output tokens. No change to live rates or prefill. |
| `99a72e59e` | Retain the Models page's draft selection on navigation. The separate Ling and Loop controls from `098431de0` are absent. |
| `635f3a1f3` | Direct Chat leaves recommended sampling defaults to the model. Non-default Expert values, desktop RX overrides (including 0) and explicit request options remain in that order of precedence. |
| `9742b1922` | Before reusing matching settings, check local health. Do not infer failure from an unreadable reply. This fork distinguishes intentional unload from an engine that stopped; replacing a stopped engine requires consent or `--restart`. |

## v0.2.31

| Upstream commit | What the fork takes |
| --- | --- |
| `94301cfda` | Generated OpenCode settings advertise image input only for an exact model match reporting support. CLI checks loopback health without a key; the monitor uses current telemetry. This never enables a reader. |
| `56c227d17` | [Optional ranged transfers](../tools/packaging/UPDATES.md#commands) for explicitly requested engine packages only. Off by default. Reuse setup, preserve signed size/hash checks and resume a sparse partial safely after opt-out. |
| `89653959c` | Control and MCP already understood `--max-ctx`. Apply the last effective max-context option in place in launch previews, and use it for Host slot sizing, autotuning, draft and VRAM estimates. Saved `--flag=value` forms are recognized without extending the engine CLI. |

**Not imported:** upstream Qwen4 catalog registration, v3 conversion, tokenizer rebuild, MTP acquisition and picture defaults
(`38c7e4c90`, `fb9246b0e`, `77e944303`, `bd9a17051`, `01f640746`, `757c57406`, `33677fb21`, `d7dc4cb80`, `53f58154d`).
This fork identifies [native Swift GGUF](SWIFT_Q4LITE_AB.md) for a read-only handoff with separate pack, PLE and draft artifacts.
It has no corresponding upstream Qwen4 installer or standalone vision batch route (`6beedd2b6`, `016dcec2c`).
Do not infer that a recognized trunk validates its sidecars. No new model downloads, auto-updates or release packages.

Tests use local fixtures, including a loopback range server, a signed test feed with a stubbed final test start,
and Host memory estimates. None measure physical RX 7800 XT throughput or validate a new engine binary.
