# Swift Q4-Lite: INT8 hot-page placement and fixed Q4_64 cold prompt (T2-5)

Stage 1 is an **opt-in eviction policy** for the main QSA stream in `strata`. It does not
preload pages, reserve new memory, change attention, or compress the host copy. It is
not the mixed INT8/Q4_0 store proposed in
[the Swift design](STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md), § T2-5.

## Stage 1: placement only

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

## Placement invariants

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
- With only stage 1, the pinned host pool still stores **all** INT8 pages, 1,056 bytes/cell/layer for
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

## Stage 2: opt-in compressed cold prompt

For single-device, one-shot native Swift generate, add
`STRATA_KV_COLD_Q4=1 STRATA_KV_HOT_RECENT=8192 STRATA_KV_HOT_SINK=16`
to the streamed INT8 setup. Keep the launch flags, including `--kv int8`,
`--kv-resident`, model, PLE and MTP, identical to the stage 1 control.
Look for `KV cold Q4_64` with exact bytes saved per layer. Requests without an
eligible cold page or an active main stream fail rather than silently benchmarking
dense KV. No saved state, server mode, peer device, or split stages are supported.

The table is frozen **before** allocating the mapped host pool. For a prompt of
P tokens the cacheable history is [0, P−1), excluding the final decode seed.
Whole four-cell pages completely inside [sink, P−1−recent) use Q4_64. The rest
of the prompt, every generated token and the MTP ring retain INT8. No attempted
or rejected speculation can move the cutoff or make a stale page hot. The
eviction preference itself still tracks the live window. This is not a rolling
demotion policy for long generation or an implementation of GGML Q4_0.

Q4_64 uses 15 symmetric code levels including zero and both extrema. Each pair
of adjacent codes shares a byte. The existing FP16 scale per 64 elements is
unchanged. Thus a cold layer-cell takes 544 rather than 1,056 bytes (2,176
instead of 4,224 bytes per page). For 262,144 cacheable prompt cells and the
above defaults, 253,936 cold cells save 130,015,232 bytes per layer before
alignment. VRAM slots, prefill staging and indexer memory are **not** reduced.

Prefill and single- and multi-token append round a cold code exactly once,
writing its canonical expansion to any live slot or staging entry. Refill on
a miss and staging the next chunk both unpack directly from the same host
bytes. In particular, dense D2H DMA is disabled for packed appends, including
a partially filled page. The ordinary INT8 snapshot layout rejects this store.

Run `kv_cold_q4_test` for host format/offset checks and `kv_stream_parity`
for the GPU code/scale round trip, single-token overwrite, restaging and
grouped miss check. On hardware compare against stage 1 on long prompts at
different chunk boundaries and with repeated history retrieval. The 9-code-step
bound is a **local quantizer error**, not a quality guarantee. This is a lossy
experiment: apply all the above adoption gates before considering it for use.
Unsetting `STRATA_KV_COLD_Q4` restores dense host storage on the next run.

**Remaining design work:** adaptive demotion as generation advances, compatible
state and prefix restore, and evaluation against rotated GGML Q4_0 (576 bytes
per layer-cell). K8V4, which mixes keys and values rather than ages, is separate.
