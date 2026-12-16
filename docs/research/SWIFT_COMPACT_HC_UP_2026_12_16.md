# Swift: keep one HC Up representation instead of two

The [exact HC Up trial](SWIFT_EXACT_HC_UP_2026_12_16.md) removed
150 MiB of modeled weight reads per T1 token but added a 170 MiB resident
mirror. This trial removes the duplicate storage instead of accepting
an expert-cache penalty as the cost of the faster reader.

## Admission and ownership

Only native Linux gfx1101 standalone generation can opt in through
`STRATA_HC_EXACT_Q8_COMPACT=1`. It must have actual T1 options
(`--mtp-max-t 1`, at least two rows of verifier capacity, no draft,
lookup, oracle, forced follow, batch, split, image, or width override)
and the applicable RDNA HC reader without competing HC flags. It is off
by default, independent of the earlier exact mirror, and the existing
uncompressed path remains unchanged.

Estimate and allocate the compact arena without the 80 canonical Up
rows. Before uploading ordinary pack tensors, use the same parsed
pack metadata and the original Q8_0 source data to verify *every* raw
BF16 value. Nonfinite scales, missing/duplicate/type/shape/extent
mismatches or a single wrong bit reject the entire transaction. No
partial pointer or canonical upload escapes. Optional admission failure
retains the stock BF16 route; failure of the ordinary pack still reports
an error. In compact mode the original BF16 values never cross PCIe in
either direction at startup.

One immutable code/scale slab serves all 80 Up matrices. Decode keeps
the existing fused T1 Up kernel, rounds the operand before the original
FP32 accumulation, and makes no full BF16 view. On an incompatible window
the verifier stops before recording rather than treating compressed bytes
as BF16. Both prefill loops instead restore one 4 MiB BF16 matrix into
their existing stream-owned scoped view immediately before they need it.
Each next restore is ordered after its preceding consumer. This preserves
the prefill GEMMs, K/V and output format; it is not another global model
copy or a change to the decode graph. Prefill adds work: in chunk-major
order, 80 view writes total 320 MiB per complete chunk, plus reading the
compressed inputs. Charge the restore to the HC stage in either prefill
schedule, and judge TTFT and long prefill separately.

| HC Up storage payload | Stock | Prior mirror | Compact |
|---|---:|---:|---:|
| Persistent BF16 matrices | 320 MiB | 320 MiB | 0 |
| Code/scale slab | 0 | 170 MiB | 170 MiB |
| Scoped BF16 prefill view | 0 | 0 | 4 MiB |
| Sum including view | 320 MiB | 490 MiB | 174 MiB |

The payload savings are **146 MiB vs stock** or **316 MiB vs mirror**.
Allocation padding and granularity are separate. Relative to the mirror,
the compact path also removes the 320 MiB BF16 H2D and 320 MiB validation
D2H passes at startup. It still reads the canonical pack on the host to
validate it. No measured VRAM, SSD or tok/s claim.

## Measure all relevant boundaries

Use the standalone [Swift A/B](../SWIFT_Q4LITE_AB.md) runner's
`--arm hc-up-compact-q8 --expert-cache-slots N --decode-wall-receipt`.
Select one fixed expert placement fitting both arms and the intended
same 7800 XT cap. Require the complete compact size receipt, actual
prefill view restore and exact T1 dispatch; the mirror or canonical
fallback cannot impersonate a compact run. Verify exact output and
sampled logits. Compare short and 32K plus long continuation separately;
report TTFT, prefill time, committed decode wall, full process time and
measured card-wide VRAM. Compare `hc-up-exact-q8` separately at the same
slots to isolate the footprint/layout effects. Do not automatically
adopt based on a mock, code size, or a forecast of extra expert residency.

The host mock runs the full-size 80-matrix roster from sparse fixtures,
forces the final BF16 word to disagree and then retries bit-exact data.
It observes no canonical device transfer, no partial table or slab
publication, and retained slab accounting through the native loader.
The gfx1101 parity fixture further tests the materialized view and
compact T1 values with true kernels when a device is present.

## How the eight goals fit together

- Treat memory placement (#1) and bytes/transfers removed (#6) as one
  budget. Charge persistent copies, temporary views and startup together.
- Fusion/async (#2) and changed granularity (#7) serve removal of work on
  the critical path. A fusion that raises register pressure or a queue
  with no independent work is not an improvement by definition.
- Use the Prefill/Decode boundary (#3) for distinct readers and lifetimes,
  not to permanently duplicate weights. Measure the cost on both sides.
- Co-design (#4) must preserve real outputs/quality and useful accepted
  rows. Do not lower the token budget or substitute proposal counts.
- The fast loop (#5) should reduce time to reject. Automated search (#8)
  must use trustworthy paired receipts and stop uncompetitive arms
  without weakening the acceptance contract for successful ones.
