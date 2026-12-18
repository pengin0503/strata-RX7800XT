# Citron and Strata 0.2.34 backports

Sources: [Citron 4c3325f](https://github.com/kazuho/citron/tree/4c3325f4d340afb235dcd2149c364047f129916f), [Strata 0.2.34](https://github.com/Niko1221/Strata/releases/tag/v0.2.34).
The fork keeps its native Swift GGUF path and its Linux HIP/CUDA split support.

## Citron: issue PLE read-ahead by speculative block

Citron issues read-ahead for the known embedding/PLE rows of the short verification block before consuming it. Strata already grouped PLE keys inside the verifier, but the earlier DFlash2 look-ahead in both CLI and serial serving still submitted one token at a time. The new opt-in `STRATA_DF2_PLE_BLOCK_READAHEAD=1` collects the same anchor and admitted draft prefix (at most eight rows) and submits the exact same chained PLE keys under one grouped ticket. It uses the existing bounded PleTable API and falls back to the existing per-token path when disabled or used outside the grouped case. No change to draft choice, model data, output math or default I/O policy. The existing Direct fixture counts four same-page read requests in individual mode and one in grouped mode with identical returned bytes; this is not a physical SSD or GPU benchmark.

To compare on RX 7800 XT, use identical commit, ROCm, model/drafter hashes, cache state and prompts (short JA/code and 32K+). Toggle only `STRATA_DF2_PLE_BLOCK_READAHEAD`; leave `STRATA_PLE_BATCH_PREFETCH=0` to isolate early DFlash2 look-ahead from the downstream verifier switch. Record exact output IDs, widths, accepts, PLE reads/bytes, TTFT, decode, and zero swap. Keep it off unless the gain repeats; warm RAM-resident runs may get nothing.

## Strata 0.2.34

- Keep explicit context on MTP layer install/repair (#9972).
- Keep pinned and previous engine packages through pruning (#10015), while retaining this fork's per-backend retention for mixed HIP/CUDA installs.
- Fix CSV/TSV record truncation (#9526), code-fence parsing in chat and preview (#9422), and passive re-pinning during streaming (#9893).
- Use the pre-AppImage environment for the external browser (#9349), and avoid stopping for repeated status checks separated by real progress (#9401).

The release's AMD lane-cell benchmark is upstream hardware evidence, not a Swift result. The fork's gfx1101 defaults do not select the upstream lane-cell scorer; do not turn a user's explicit flag into a new default. The .strata package migration does not replace native Swift, and the Windows KV allocator, gfx1150 and RDNA4-specific defaults were not copied. Citron's GLSL pipelines are not directly callable from HIP. Its quantized/cache layout changes were not copied. The second pass below adapts the width policy without importing the 7900 XTX timing table.

## Second pass: adaptive verify width and selected-board dispatch

### Citron-style verify width, using this board's costs

The optional `STRATA_DF2_CITRON_WINDOW_MS` arm adapts [Citron's DFlash2 expected-yield policy](https://github.com/kazuho/citron/blob/4c3325f4d340afb235dcd2149c364047f129916f/lib/citron/dflash2.rb) to native Swift on Linux gfx1101 Wave32. The older fork experiment and Citron's RX 7900 XTX measurements are not evidence that this arm is faster. The default is unchanged.

- Solo CLI, native Swift IQ3_XXS, greedy, DFlash2, no suffix/chain, split, phase switching, adaptive residency or forced width. The normal confidence rule and context bound still determine the widest eligible window.
- Supply the target machine's measured positive round costs in milliseconds, starting at width 1 (anchor only). Supply every width through the configured cap, with no gaps. The first 12 rounds that have proposals preserve the baseline. Later the candidate narrows only for a predicted gain above 3%, keeping a baseline probe every sixteen completed rounds so a change in acceptance can still be detected. Nonfinite or missing confidence leaves the baseline unchanged. No GPU arithmetic, drafter proposals, verifier acceptance rule or commit path is replaced.
- The target-only host replay processes exactly the same 256 IDs for a deliberately poor drafter: 1,536 baseline verify rows versus 396 with the candidate. This is a synthetic row count, not a speed, GPU parity, or acceptance-rate result.

On the RX 7800 XT, first measure costs with the candidate unset on the same pinned model, quantization, clock, context range, and existing flags. Use `STRATA_SPEC_T_CYCLE=1,2,...` covering all widths through the chosen cap. Use the reported `window cost (ms/round)`; repeat with rotated widths and discard short runs and sparsely sampled widths. Prefer per-width medians of repeated runs. Do not calibrate on the held-out comparison prompts, or import costs from another board. Then remove `STRATA_SPEC_T_CYCLE` and the diagnostic trace from the timing runs, and compare unset versus the comma-separated table in ABBA order. The output includes whether the candidate was active, observed rounds and narrowed windows. Compare exact token IDs before reporting speed; changed verify widths may expose pre-existing width-dependent rounding. Compare short and long generation, KLD, Needle, acceptance, and zero spill/swap. Keep disabled unless these pass and the improvement repeats.

The DFlash2 look-ahead from the first pass now honors `--no-ple-prefetch` before either the grouped or individual DFlash2 hint path does work. This allows the early look-ahead to be isolated from normal PLE demand reads.

### Strata 0.2.34 selected-board fixes

- CUDA drafting plans and starts use reported physical GPU indices, not array offsets after an unreadable `nvidia-smi` row. A partially unknown selection preserves the old vendor-wide fallback rather than silently substituting a different device. This is a capability/selection correction, not a GPU speed claim.
- A Linux component start with a resolvable HIP selection requires the package's reported architecture list to cover those selected cards, not just any installed card. An explicit compatible package wins over a newer package for a different architecture. An opaque ROCR remap retains the old selection policy instead of guessing its physical mapping. Explicit binary paths are not rewritten.

### Build and host verification

The changed Swift `generate.cpp` translation unit compiled to a Release object with AMD ROCm 10.2 (gfx1101, `q4_lite`). That build exposed five pre-existing non-escaped newlines in CLI diagnostic format strings; the fix preserves the intended error messages. This was not a full engine link or a physical GPU run. The 132 hardware-free checks, 19 targeted Python CI cases, and 128 mock DFlash2 PLE windows (including explicit no-prefetch) passed.
