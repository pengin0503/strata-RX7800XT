# Swift QSA: compact radix suffixes and physical HIP ballots

**No RX 7800 XT speed or output claim.** The [Session 3](../RX7800XT_MEASURED_LEDGER.md)
32,767-token prompt used a 33,280-cell capacity, i.e. a pitch of 8,322
four-token blocks. That fits the register selector, not the wide selector.
The two changes below therefore have different audiences.

## Optional 32K + 8K selector

Use [the long runner](../SWIFT_LONG_AB.md) with `--arm qsa-compact`,
`--max-context 40960` and [pinned assets](../SWIFT_Q4LITE_AB.md#repeat-the-measured-layout-swift-heretic-comparison).
This is an incremental test against [prefix](swift_qsa_prefix_2026_12_14.md),
**not** against stock. `STRATA_QSA_PREFIX=1` on both sides;
`STRATA_QSA_COMPACT=0` in A and `1` in B. Shelf wave takes precedence if
requested separately. For stock-vs-prefix use the original `qsa-prefix` arm.
Require the correct markers for both sides (`prefix` / `compact`, pitch
10,242); `tools/profile_swift_qsa.py` checks the actual kernel names in a
separate diagnostic run. A dispatch marker does not prove a narrow suffix.

- Same eligibility as prefix: uncounted 1–8 rows, pitch 8,192–11,264,
  gfx1101 Wave32, four-cell blocks, top-k 2,048 and output width capacity
  2,051. Dense rows return identity before histogram work. No graph key,
  allocation, extra launch, score arithmetic or output-order change.
- The winning histogram bin carries a flag for the **next** digit when
  it holds at most 512 cells. Since only the last block may be partial,
  at most 128 nonempty keys can then contribute. Those waves update one
  shared row instead of 32 private rows. The single owner of each bin
  resets row 0 after reading it, before the existing workgroup barriers;
  no wave clears that shared row on entry. The rank, ties and chronological
  emission still use the same weighted prefix. Dense digits retain their
  per-wave clear. Reset costs up to 256 additional stores per nonfinal
  digit (including an early stop); collisions may still cost more.
- AMD Clang 24 omits `__AMDGCN_WAVEFRONT_SIZE` in the tested ROCm 10.2
  build. Only the compact experiment explicitly checks `warpSize` to
  recover the two 16-lane DPP scans plus lane-15 carry on gfx1101.
  Do not force a device macro globally.

Host stable-sort replay over 32 synthetic rows per pattern, with the same
prefix stops, counted logical histogram bins read by the fold (not atomics,
writes, bandwidth or time): continuous ReLU 786,432 → 532,480; rounded
1,048,576 → 588,288; all equal 1,048,576 → 1,048,576; diffuse order keys
557,056 → 271,360. The 512/513-cell boundary and stale private rows are
covered. ROCm 10.2 Release q4_lite gfx1101 ELF, prefix → compact:
66 → 62 VGPR, static ds_bpermute sites 15 → 0, 32,908 B LDS, no scratch or
spills. More unrolling grows code from 11,364 to 16,544 B. Reject on worse
short controls, long decode bins, ID/logit or independent quality failures.

## Correctness fix, independent of the compact arm

HIP ballots return a 64-bit **type** even in Wave32 code. Assuming Wave64
when a macro was absent zeroed odd logical groups on gfx1101. A CPU
one-hot replay of the two old expressions lost 512/1,024 votes across the
32 QSA groups and 64/128 across the four expert groups. The shared helper
selects the high half only on physical Wave64 and odd logical groups.
Both replays now have zero losses; simulated Wave64 remains exact. This
affects wide QSA (e.g. a 1M pitch), multi-CTA votes and the public S2
multi-hit API. No current engine caller of the latter was found.
It does **not** establish corruption of the recorded 33,280-cap run.

```bash
ctest --test-dir build-host -R '^qsa_(prefix|wide_masks)_test$' -V
cmake --build build-swift-gfx1101 --target qsa_topk_parity s2_expert_grouped_parity
ctest --test-dir build-swift-gfx1101 -R '^(qsa_topk_(compact|wide_mask_replay)|s2_hit_select_parity)$' -V
```

On the host, 621 wide replay rows agree with stable sort. GPU fixtures
were built and linked; all three returned skip 77 without a GPU, **not**
a pass. On device, compare both stock wide and cached masks independently
to the reference, not just to each other. Recheck Needle, KLD, matched
slots, power, swap, spill, short controls and 24-hour stability separately.
