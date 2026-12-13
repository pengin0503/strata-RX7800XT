# Swift Q4-Lite: INT8 hot-page placement (T2-5, stage 1 only)

This is an **opt-in eviction policy** for the main QSA stream in `strata`. It does not
preload pages, reserve new memory, change attention, or compress the host copy. It is
not the mixed INT8/Q4_0 store proposed in
[the Swift design](STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md), § T2-5.

## Running the experiment

Keep the Swift model, PLE placement, MTP, vocabulary, prompt, seed, and memory
budgets identical across runs. Use a context larger than the existing streaming
pool (for example `--max-context 262144 --kv int8 --kv-resident 32768` if memory
permits). Run each variant in a new process:

| Environment | Policy |
| --- | --- |
| Both variables unset | Existing CLOCK (control) |
| `STRATA_KV_HOT_RECENT=8192` | Prefer first 16 and latest 8,192 cells |
| `STRATA_KV_HOT_RECENT=16384 STRATA_KV_HOT_SINK=0` | Prefer latest 16,384 cells only |

Values are decimal cell counts (0 through 2147483647). Invalid input or a missing
or zero recent count disables the policy. The config is read at state creation.
Fully resident KV, the MTP ring, and FP16, Q4_0 and K8V4 streams are unchanged.
A short fully resident run is **not** a test of this feature.

## Invariants

- The QSA-selected IDs always have priority. No extra pages are read to warm a window.
  Unselected sink and recent pages already in VRAM get two CLOCK passes of protection.
  The first clears references; the second can reclaim every unselected cold page.
  A third can take every unselected hot page. The threshold uses the **lane offset**
  in the scan, so the last pass is complete even for 1,025 slots and 1,024 lanes.
  The existing requirement that the selected page union fit in the slots still applies.
- The live end is the maximum device `kStepNKv` in this sequence's current verify
  rows, not the largest selected ID, another sequence's length, or a persistent high
  water mark. A shorter replay after a rejected draft therefore stops protecting
  future pages. Boundary pages are kept whole. Host writes, resident mirroring,
  page-table reset on snapshot restore and prefix handling retain the existing contracts.
- The pinned host pool still stores **all** INT8 pages, 1,056 bytes/cell/layer for
  two 256-wide heads, and a miss still reads 4,224 bytes. This can reduce traffic
  only through fewer misses, not by shrinking pages. An oversized window may add
  scan time or displace useful older pages. No new file, spill path or allocation
  of KV data is involved.

## Verification and adoption

Run `kv_hot_window_test` with the HOST checks. On gfx1101, build and run
`kv_stream_parity` and `kv_window_parity`. The former compares streamed attention
bitwise against resident KV and probes single and grouped eviction, rollback, and
a fully hot cache with a disjoint replacement set. Also test actual prefix reuse,
save/restore, speculative rejection and multiple simultaneous sequences. Reject
any mismatch or overflow. Compare the serve log's cumulative KV hit rate and RAM
reads, tail latency and throughput at equal loads. Require repeatable hardware gains,
KLD ≤ 0.006, Needle 3/3, budget compliance and zero unintended spill; keep
`STRATA_DRIVE_TEMP` unset. Deliberate PLE SSD placement is tracked separately.

**Remaining work:** cold Q4_0 needs a separate authoritative layout and conversion
on demotion/promotion. Existing K8V4 mixes keys and values, not ages. Q4_0 uses
rotated rows and 144 bytes/head for 256 dimensions (576 bytes/cell/layer for both
K and V), so neither byte-copying into INT8 slots nor changing only the allocation
size is valid. Prefill DMA, speculative partial-page overwrite, prefix reuse, snapshot
format/compatibility and pin accounting must all agree before switching stores.
