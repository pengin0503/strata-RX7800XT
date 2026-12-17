# Strata v0.2.33 selective upstream port (2026-12-17)

Base: [725cb7db](https://github.com/pengin0503/strata-RX7800XT/commit/725cb7dbb378cd9b0d36ecabc42238aba0ca7e4c). Upstream: [v0.2.33 / 4f07a6b](https://github.com/Niko1221/Strata/releases/tag/v0.2.33), also [v0.2.32](https://github.com/Niko1221/Strata/releases/tag/v0.2.32), [v0.2.31](https://github.com/Niko1221/Strata/releases/tag/v0.2.31), [v0.2.30](https://github.com/Niko1221/Strata/releases/tag/v0.2.30). Compared the release notes, the tag range, and the local call sites. This is not an engine, pack, or model migration. Upstream MIT notices remain in effect for imported portions.

| Decision | Upstream source | Fork application |
|---|---|---|
| Port: DFlash2 model-side taps | [5c54188b](https://github.com/Niko1221/Strata/commit/5c54188b9691f8d6958a2b9a361d03bc35d7f9a5), cobra91 | CLI override first, then pack metadata, then model family. Unmarked Swift/Qwen4 uses block-input; unmarked Flash-Next keeps output. Normalize the accepted CLI spelling. Incompatible tap layouts fail before drafter VRAM allocation and obey the selected fallback. |
| Port: deferred DFlash2 tap location | [24c3bb41](https://github.com/Niko1221/Strata/commit/24c3bb413e373ed84e7c0c1be6b06c07c9bf65dc), Khaled Almathkour | Deferred serve rounds use the same device-local/gathered buffer as other rounds, including when suffix lookup beats the draft. Single-device CLI is unchanged. This is the existing same-backend layer split, **not** the experimental mixed HIP/CUDA route; that route still refuses speculation. |
| Port: converted-pack lookup | [bf0036d0](https://github.com/Niko1221/Strata/commit/bf0036d05aac0ad10f0c745c88096b0264264afa), Niko1221 | Locate the data root for main/metal tier-shaped paths without changing the Swift GGUF pack and MTP layouts. Legacy Mac speed settings were not copied. |
| Port: adaptive suffix width | [4179c749](https://github.com/Niko1221/Strata/commit/4179c749f9b770a3e09a069b5b369905003d7e69), Alfonso Andrés López Molina | An already-profitable short window cannot permanently hide an unmeasured wider one. Reuse the same confidence, observation budget, allowed widths, and fixed-policy gates; verification still decides what gets committed. |
| Port: bounded untimed suffix probes | [d5dc813c](https://github.com/Niko1221/Strata/commit/d5dc813c), Strata upstream | An executed lookup without a trustworthy per-slot time spends a probe without reporting a zero wall time. The fork already bounds proposal width by executable slot room; keep its scheduler rather than importing another. |

## Not enabled or copied

- **HIP IQ2/IQ3 Wave32 and interleaved MMVQ:** the fork already carries both paths, including a dedicated gfx1101 row-table switch. Upstream copies would duplicate work or remove local guards.
- **v0.2.33's Q4S WMMA tiles and one-engine AMD migration:** these target the official container expert path, not Swift IQ3_XXS's native GGUF route. The fork does not carry that Q4S WMMA file. Do not interpret the release's prompt gains as a Swift uplift.
- **Batched router and fixed draft depth:** the fork already has the HIP router switch, with gfx1101 opt-in. Preserve it and the existing Swift draft settings until same-model board tests justify changes. Do not replace fixed controls by upstream's DFlash2 window 5 or MTP depth 4.
- **NVIDIA profile migration and RTX30 EXACT default:** upstream's new default is for cards of at least 20 GB, not RTX 3060 12 GB. The profile changes expert order and can change output; it was not enabled on either device. Likewise no stock run config, feed, or weights have been installed.
- **Wider QSA score windows:** upstream widened the attention batch to 16 and then fixed score dispatch to use 8-row chunks. This fork still caps that branch at 8 rows; revisit the split if that cap is raised.
- **Qwen4 setup / MTP sidecar changes from v0.2.31 and later:** their model catalog differs from the fork. Do not add settings keys the fork does not read, change a saved drafter, or fetch another pack to match upstream initialization.

## Board gate

For Swift on gfx1101, keep identical pack and drafter hashes, prompt token IDs, seed, context, and draft width. Compare old/new with explicit equal tap style, then verify automatic selection against the explicit arm. Compare late decode, short decode, TTFT and 8K/32K throughput, emitted IDs, suffix probes and accepted spans. For a same-backend split also exercise deferred lookup with taps spanning both stages. Build and host checks do not establish output parity or speed on physical GPUs.
