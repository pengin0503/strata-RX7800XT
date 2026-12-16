# Swift Session 5: execution and verification follow-up

Base: `e68bcc44352a4dea5f73fba24b52ba62d6ccabf1`. The
[measured ledger](../RX7800XT_MEASURED_LEDGER.md) records Code 194.44 and JA
168.65 committed tok/s (three short runs each, Linux display, hardware);
neither figure is a measurement of this follow-up. The measured exact-Q8
mirror added 340 MiB and was slower in the Session 5 display setup. Preserve
the control rather than making it the default. The first target and quality
contract remain in the [architecture redesign](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md).

## Decode and prefill

- [Compact HC Up for MTP](SWIFT_MTP_COMPACT_HC_R28_2026_12_16.md):
  retain BF16 Down and place Up in a validated Q8_0 slab without the
  mirrored BF16 Up copy. The payload reduction is 150 MiB relative to the
  BF16 baseline, not a measured VRAM peak. The optional prefill view
  reconstructs one matrix at a time; its bandwidth cost must be included
  in the fresh-prompt comparison. If the persistent grid is unsuitable the
  exact split read remains available.
- [Screened Q6_K and DFlash2](SWIFT_SCREEN_DF2_R28_2026_12_16.md):
  correct packed-byte subtraction in the 2-bit route's Q6_K rescore, remove
  private scratch from the selector's shortlist, wire separate Wave32
  rescore/pick experiments, and reuse final-normalization Q8 for the DFlash2
  selector. The exact byte decoder fixes the rescore; it does not turn a fixed
  shortlist into an exact full-vocabulary search.
- [H11P prefill dispatch](SWIFT_PREFILL_DISPATCH_AUDIT_R27_2026_12_16.md):
  share the pair-table scans and consume the same prefix in the three
  short-B reader A/B cases. Alignment, schedule and full expert coverage
  are held fixed; static barrier sites are not measured latency.

- [Paged-QSA prefill](SWIFT_QSA_KV_RUNTIME_INVENTORY_2026_12_16.md):
  share rank endpoints and page IDs within a wave, and materialize the dense
  identity IDs only if the old kernel is needed. A matched 8,192-row mixed
  plan removes one launch and 8,392,704 logical ID-write bytes at each
  eligible layer; this is a count of avoided work, not a speedup measurement.

## Router plan ownership

`STRATA_FUSE_ROUTER_PLAN=1` remains opt-in. The multi-WGP route now takes
its arrival word from the verifier arena, one word per independently
executable group; no global table remains. Previously the word was selected by
six bits of the device plan address, so two otherwise independent plans 16 KiB
apart could share a counter. For example, three arrivals from two concurrent
T=3 plans could complete the wrong plan before its three rows were written.
The same-stream replay keeps the existing atomic arrival/reset protocol;
distinct plan owners cannot interfere via the counter. The mathematical
arrival-index lemma is not a proof of HIP memory ordering. The test captures
T=3 and T=8 on two streams with colliding old hashes and compares the IDs,
weights and complete plan to the unfused resident path.

## Needle validation without a second full LOGS file

The serving Needle verifier reads committed rows from a bounded view of the
original capture on the same open file. It still checks source sequence,
full-window extent (including rejected rows), committed position, acceptance
counters, finite logits and the actual greedy IDs. Exact hashing of a bounded
window retains the original headers and rejected bytes. A synthetic CPU fixture
with 64 committed rows, width 3, and a Swift-sized vocabulary avoided writing
188,724,736 bytes into a second tmpfs file. This reduces measurement memory and
copying, not inference traffic.

## PLE and native loading

- `STRATA_R21_PLE_WINDOW_DEDUP=1` reuses repeated raw Q8_0 Direct PLE rows
  across batches and incremental MTP prefetch, without changing their
  destination order. `STRATA_PLE_BATCH_PREFETCH=1` (optional) exercises
  the grouped adapter. A real-loader CPU fixture used 40 instead of 64
  logical row requests in both the grouped and incremental cases. The
  standalone `--arm ple-window-dedup` requires fixed native T=3 and
  verifies that the saved rows account for the measured request count
  difference, including the quality run. This does not establish fewer
  physical SSD bytes.
- `STRATA_PLE_RAM_DECODE=1` decodes eligible resident Q8_0 or explicitly
  selected CP2 straight into the final host buffer. It keeps the prior
  route for outstanding tickets, diagnostic modes and unsupported layouts.
  It does not change on-disk formats, GPU-upload bytes or output precision.
- The native Q8 weight loader avoids initializing scratch that conversion
  overwrites and includes the packed mirror in split pricing, residency
  and fit checks. This is memory accounting and loading work, not a claim
  of faster per-token decode.

## Serving

For unmonitored, non-streaming Chat and Messages replies, coalesce compatible
text, reasoning and same-call argument fragments before building API
envelopes. Live streams, monitoring and logprob paths keep their original
fragments. Incomplete Messages replies now report an error instead of an
apparently successful partial response. Reasoning-loop detection scans
only the history needed by its existing 30,000-word rule, and edited-prompt
cache checks avoid a second probe when the answer is already determined.
Host comparisons and synthetic timing are not RX 7800 XT generation numbers.

The Session 5 ledger's 8/8 result is its local quick suite. Hosted Actions
on the base commit separately failed on eight unaligned screen shared
arrays and one stale assertion about a router routine moved into a helper.
Those code and test issues are repaired here without weakening the
alignment audit or changing the hardware gates.

## Adoption gates

Compare opt-in paths one at a time on the real RX 7800 XT. Record actual route
coverage, peak residency and placement (including GTT), and separately compare
short Code/JA, fresh 8K and 32K + 2K/8K generation. Do not shorten the input,
output or reasoning budget or count offered drafts as emitted tokens.
Require matched quality (KLD ≤ 0.006), Needle 3/3, no unintended SSD/swap and both short- and
long-path checks before changing defaults. Native 1M context and 24-hour
stability are separate, still unproven gates.
