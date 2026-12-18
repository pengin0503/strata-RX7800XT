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

The release's AMD lane-cell benchmark is upstream hardware evidence, not a Swift result. The fork's gfx1101 defaults do not select the upstream lane-cell scorer; do not turn a user's explicit flag into a new default. The .strata package migration does not replace native Swift, and the Windows KV allocator, gfx1150 and RDNA4-specific defaults were not copied. Citron's GLSL pipelines are not directly callable from HIP. Its adaptive length policy and quantized/cache layout changes were not copied: the fork already has width-sensitive verification and earlier DFlash2 adaptive experiments were slower. Revisit with same-token traces and measured gfx1101 costs, not the 7900 XTX timing table.
