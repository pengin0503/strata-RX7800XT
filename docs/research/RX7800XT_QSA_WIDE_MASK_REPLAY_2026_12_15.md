# gfx1101: keep exact wide QSA selection masks through emit

Baseline: `fc902d6b50ee1da7f896dda8b787819f1fbd66c3`.
In the wide selector, four weighted radix passes find the cutoff. The
subsequent count and emit passes both stream and remap every score, even
though only up to 2,051 cells can be selected. The new **default-off**
`STRATA_QSA_WIDE_MASKS=1` option keeps the count pass's strict-winner and
equal-cutoff ballots. Each Wave32 lane holds the two masks for one
chronological 32-block segment per round. Emit uses lane reads to recover
the masks and only visits nonempty segments that can still contribute.
It never reads or converts scores again.

The radix, scorer, cutoff and tie order do not change. In particular the
existing IEEE order-key mapping handles negative scores, signed zero,
infinities and NaNs. For each segment (GT,EQ) are disjoint, and their
weighted prefix is exactly four cells per bit minus the incomplete
tail's deficit. A lane writes all its GT cells and up to its remaining
share of the EQ budget; its position is the earlier GT cells plus the
earlier EQ cells that fit. Earlier segments and waves use the same
prefix rule, so partial threshold blocks and chronology match stock.
The empty dummy block after an exact multiple of four has no weight.
No extra global buffer, LDS reservation, or kernel launch.

Admission is Linux/HIP, gfx1101 Wave32, Swift 2,048-cell budget and the
existing wide route. Single-stage native verify opts into its existing
length-keyed graph slot at 131,072 live cells; each replay still reads
live steps, including after a rewind. Short, batch and split verify
keep the stock selection path. The mask route does not allocate the
CUDA long route's multi-CTA scratch or opt into a different indexer.
The second executable graph can still incur capture time/metadata on
the opted-in path.
Counted prefill tiles may qualify when their active bound reaches
32,768 blocks and the stock wide route is selected. The pitch limit
accepts the 1M capacity plus its two guard blocks.

| 1M synthetic score shape | Final score probes: stock → masks | Emit segment visits: stock → masks |
|---|---:|---:|
| Diffuse IEEE FP32 | 262,144 → 0 | 8,192 → 501 |
| Mixed NaNs, infinities and signed zeros | 262,144 → 0 | 8,192 → 183 |
| Equal negative scores | 262,144 → 0 | 8,192 → 17 |
| Zero ties with a sparse winner | 262,144 → 0 | 8,192 → 17 |
| Diffuse negative scores | 262,144 → 0 | 8,192 → 492 |
| 32 adjacent score levels | 262,144 → 0 | 8,192 → 323 |

These are logical work counts for the emit stage, not byte traffic,
physical speed, or quality. The histogram and count still examine the
full candidate set. The mask count adds votes, and extra registers and
larger code can offset some or all of the savings. Compare the strong
stock **wide** implementation, not only the generic radix kernel.

With LLVM 19.1.7 and real ROCm headers, gfx1101 ELF has no global load
after the mask kernel's final workgroup barrier; the stock emit loop
has a global score load. Both use 33,064 B LDS, Wave32, no private
scratch or static spills, and the compiler reports occupancy 16. The
mask candidate uses 41 vs 26 VGPR, 34 vs 32 SGPR, and 12,836 vs 3,472 B
kernel text. All 51 pre-existing device kernel text sections of
`qsa_select.cu` match baseline byte-for-byte after accounting for the
stock wide template's symbol rename. None of this measures elapsed
GPU time, actual occupancy, or end-to-end model output.

* `qsa_wide_masks_test` compares 621 rows with stable weighted sort,
  including adversarial ties, partial tails, 1M, and the two guard blocks.
  Test with q4_lite hardware-free CTest or
  `c++ -O2 -std=c++17 -Iengine/include engine/tests/qsa_wide_masks_test.cpp -o /tmp/qsa-wide && /tmp/qsa-wide`.
* gfx1101 on the normal engine build: run
  `ctest -R '^qsa_topk_wide_mask_replay$' --output-on-failure`.
  Since the [physical-wave fix](SWIFT_QSA_COMPACT_2026_12_16.md),
  the GPU fixture checks the dispatched stock wide kernel and the
  mask candidate separately against the non-ballot reference; neither
  timing ratio is a direct A/B speedup. It covers 1M capacity at dense,
  intermediate and full depths, 0–3-cell tails, continuous/tied/all-equal
  scores, adjacent keys and IEEE specials. Absence of gfx1101 skips;
  compiling does not execute it.
* On real Swift, compare the same binary/assets with the switch unset
  or `0` vs `1`. For decode, require the actual
  `qsa topk: gfx1101 wide mask replay decode` marker, not only the
  prefill marker. Compare short controls and matched long windows with
  the same full greedy IDs, sampled controls, logits/KLD and needles
  before interpreting speed. Report prefill and throughput separately.
