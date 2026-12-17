# Swift R43: quality, recovery and hardware bring-up

Exact starting point: `3c29a00b8f525bfad2c8b9e3a906385016244029` on
`rx7800xt-opt`. Both hardware-free GitHub workflows passed on that base.
This pass is not counted as part of the previous 68 processing reductions.

## Reliable interruption and session state

- Stopping a response now takes precedence over a late MCP tool reply.
  Already-cancelled requests do not restart a worker, write to its stdin,
  or begin an HTTP tool call. If Stop arrives between the visible call event
  and dispatch, the unstarted call is closed as skipped. A tool that has
  already acted cannot be rolled back by cancelling it.
- The real fake-engine/stdio cancellation test now parses the SSE JSON
  instead of matching a hard-coded space that compact JSON never emits. It
  waits for the fake tool to start, closes the stream, checks the cancellation
  notice and asserts that a second inference round never starts.
- Parked conversation KV only becomes restorable after its transfer has
  succeeded. A failed host copy cannot be reused as a prefix or overwrite a
  good file. A fully populated, independently verified VRAM slot remains
  valid. Limit disk-loaded tokens before allocating them, using the shortest
  real capacity of the target, its QSA layers and drafter, including partial
  pages. The disk format is unchanged.

## RX 7800 XT + RTX 3060

- Isolate the CUDA child's stdin/stdout from the host serving protocol
  before exec; diagnostics go to stderr even before the child's CLI loads.
  Tested with a real child process and protocol sentinel.
- `--serial-prefill` prepares a config with
  `STRATA_MIXED_PF_SERIAL=1` (default OFF). One synchronous worker RPC and
  one prompt hand-off slot; the CUDA fence and exact output plan remain.
  Explicit read-ahead is mutually exclusive. Omits 32/128/256 MiB of shared
  locked host space for chunk sizes 1,024/4,096/8,192 respectively. This is
  not a per-device VRAM reduction or lower PCIe payload. Real GPU operation
  still needs both cards. See [mixed config](../SWIFT_MIXED_NATIVE_CONFIG.md).

## Reproducible physical A/B

`tools/bench_swift_q4lite.py` now accepts:

- `--arm swift-verify-ple-q8` for the packed Direct-Q8 verifier. Fix native
  T1, no drafter or pipeline, pinned in-place assets, fixed per-layer
  expert slots and the decode-wall receipt. Require an actual gfx1101
  native receipt in both arms and the exact packed 2,176 B vs 8,192 B
  receipt in B only.
- `--arm df2-final-writes` for the final DFlash2 outputs. Require the
  pinned compatible five-layer Swift pack with five taps and convolution
  group 16, the selected cap, and selector reuse OFF in both arms. A must
  show both stores; B must show neither. Same draft/accept schedule, native
  GPU receipt, exact committed logits, all timed output IDs and zero
  unexpected expert disk I/O or swap remain enforced.

These arms include a dry-run, a separate bounded quality capture and timed
alternating launches. A pass is evidence about that matched workload, not
automatic promotion. No new device route is enabled by default.

## Long-context evidence and model loading

- Compare clean and traced workload receipts, not only decoded token IDs.
  Width, round/proposal/accept totals, acceptance shape and the native
  per-round validation must agree before the trace is used to explain speed.
- The API quality capture requires complete native token-byte/logprob
  evidence, matched greedy outputs and complete top-20 rows. This API KL is
  explicitly approximate; it is not the full-vocabulary offline KLD gate.
  Needle checks confirm the measured prompt length and exact standalone
  answer, not a substring hit. The offline report comparison checks
  Japanese and coding cases independently, so a gain in one cannot hide
  regressions in the other. These are stronger tests, not claimed model
  quality gains.
- The [Prefill evidence changes](SWIFT_PREFILL_OBSERVABILITY_R42_2026_12_17.md)
  route unsupported layer-major diagnostics to the walk that actually
  produces them, restore per-subchunk route observation, and fail explicitly
  on failed readbacks or incomplete output dumps.
- PLE rejects invalid row extent, alignment, overlap, and unusable scales.
  Linux direct/resident paths hold the already validated file identity.
  Strict zero-SSD mode reports lock or RAM failure instead of proceeding
  with an accidental pageable fallback; ordinary non-strict defaults
  remain available. The intentional Direct PLE policy is separate from
  unexpected expert spill or OS swap.
- `--pcie-report` on the mixed-config tool inspects the selected UUIDs'
  negotiated and maximum links and any reported upstream bridges. Missing
  mappings remain unknown; idle PCIe downshifts are not throughput evidence.
  The mixed startup check identifies an RTX 3060 8 GB as incompatible with
  this RTX 3060 12 GB profile before either engine is launched.

## Late decode quality and transport boundaries

- [Late quality capture](SWIFT_LATE_QUALITY_R43_2026_12_17.md) checks up to
  eight explicitly requested late committed positions in a separate
  bounded capture. It retains the existing first-eight check and matches
  actual full-output IDs and each side's verification/acceptance schedule
  against the timed runs before comparing finite aligned logits. For
  example, choose continuation length 8,192 and start at 8,184. This
  detects confidence changes that identical greedy text does not expose.
- Mixed stage socket framing uses one scatter/gather send for the header
  and payload while preserving frame bytes, fd handling and partial-write
  deadline. Local AF_UNIX evidence: two writes and polls reduced to one
  for the small T1 and complete prompt payload cases. A real fragmented
  1 MiB fixture still transfers the identical payload, with or without
  shared memory. No PCIe or decode speed was measured.
