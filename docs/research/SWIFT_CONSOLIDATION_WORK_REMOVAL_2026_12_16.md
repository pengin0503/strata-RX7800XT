# Swift: R24 consolidation and work removal

Base: `238ba3458449a71c069b752466b1f8321d1c32d2` on `rx7800xt-opt`.
Target: native Swift GGUF, RX 7800 XT / gfx1101 Wave32, Linux ROCm.
This records changed execution sites, not a hardware speedup or achievement
of the repository's 260 / 1,000 / 12,000 tok/s, native 1M and 24h goals.
The sections below identify 63 production and benchmark execution sites.
CPU replay, logical bytes/calls, static GPU ISA and physical timings are
different kinds of evidence. Tests and document changes do not count as
work-removal sites. Alternative variants, since they share work, must not
have their saving estimates added across modes.

## What was consolidated

- R19/R20/R21/R22/R24 C++ contracts run in one Linux HOST CMake/CTest
  topology. Keep the existing script names as wrappers/selectors. Add the
  33 research contracts to ordinary host verification, with asserts enabled
  even in Release. The R24 navigation and verification instructions have
  one canonical location; distinct lane designs retain separate pages.
- R24 prototypes share existing gfx1101 geometry and one aligned16
  retained-packet layout. The aligned64 publication structure is a different
  contract and stays separate. Combined-header compilation checks actual
  coexistence, not just isolated translation units. Shared R20–R24 headers
  also compile together; QSA and SwiGLU execution enums are distinct. No GPU-MCU prototype
  was wired to live runtime as part of this consolidation.
- R22 imports the R21 baseline, prior lane data, audit, and identical
  Roofline snapshot calculation. R22-only data and the distinct historical
  CLIs stay intact. The prior R22 JSON is byte-for-byte unchanged. R19
  shell/catalog now use the shared test topology and the real A/B flags
  instead of carrying stale bare switches and screening mock observations.
- Serving merges the private Anthropic/OpenAI wire fragments under
  `chat_api.py`; end-token helpers live in `core.py`. Protocol-specific
  payloads remain distinct. PLE job ordering and native packed-weight
  transfers reuse common helpers where lifetimes and ownership match.
- Kept separate: measurement receipts vs models; QSA dense/sparse and
  resident/paged routes; public entrypoints and docs links; numerical
  kernels with different reduction or precision contracts.

## Work actually removed

### Native Prefill / GDN / MoE

1. Bundle GDN gate work into V CTAs, instead of a separate gate launch.
2. Emit GDN convolution history from the first eligible tile instead of
   launching a history kernel.
3. Use full-tile convolution without per-cell tail checks on full tiles;
   a separately guarded last tile handles 8,191/32,767 fresh rows.
4. Double-buffer Q/K partials: 8 to 4 barrier visits per Q/K CTA.
5. Replace the order-preserving Q/K lane exchanges with DPP: 80 static
   DS bpermute sites to zero in the measured specialization.
6. Separate rounded-probability warp maximum and tie-min choice in the
   MoE router instead of repeated paired branching.
7. Replace lane-varying selected-register writes with static masks.
8. Coalesce selected expert IDs into one Wave32 store operation.
9. H11P IQ3 gate/up: use both half-waves for live activation pairs,
   removing duplicate SiLU and half exchange work.
10. H11P IQ3 down: pack contiguous FP32 stores (64 scalar sites to 16
    vector sites), trading 32 lane permutations; test independently.

GDN bundle is opt-in with `STRATA_PF_GDN_CONV_BUNDLE=1`; at 30 eligible
layers the gate/conv/history launches go 90 to 30 and an 8,192-row
eligible case avoids 491,520 Q/K CTA barrier visits. Independent CPU tests
covered 69 lengths/all 63 nonzero tile residues; the gfx1101 full/partial
specializations compiled without spills (VGPR 96/73). Existing tile
scheduling and arguments remain necessary: the actual input length,
not the label "8K", determines eligibility. MoE Wave8 is separately
opt-in. Static ISA count 1,748 to 1,143, branch sites 45 to 3, store
sites 9 to 2, unchanged VGPR36/SGPR18 and zero spills. CPU oracle checked
2,048 rows ×8 ranks including ties, retaining rounded probabilities,
stable expert order and the original lane-owned denominator. H11P
adds `h11p-fold-gu` and `h11p-fold-down` with matched IQ3_XXS/IQ3_S
geometry, short-B staging and route receipts. The four compiled variants
have unchanged VGPR/LDS with no spills. Success is not inferred from ISA.

### QSA and KV

1. Reuse packed-prefix staging across two contiguous layer-major chunks
   of the same sequence, layer and stage; no extra allocation.
2. Emit one dense identity span per layer instead of one launch per
   scorer tile, using a shared selector across ordinary and layer-major.
3. Elide unconsumed index query projection for the fully dense
   layer-major case.
4. Elide the associated index query norm and RoPE in that case.
5. Write the same dense verifier identity IDs once per graph replay
   instead of per QSA layer/group.
6. Resolve just the last dense row's page union in strict streamed
   verification, keeping the same attention subdivisions.

Layer-major KV 32K matched case: 165 MiB and 40 logical H2D submissions
avoided, no cold/paged path or mixed sequences. CPU replay compared
3,735,963,264 live stage/host byte positions across 12 schedules.
Dense identity reuse can remove 80→10 launches in the affected first 2,048
rows of an 8K example; the layer-major path also bypasses 80 scorer calls.
Verifier case T3 ending at 2,051 reduces identity launches 10→1 and,
at 4,096 resident cells, strict resolve/copy pairs 3→1 per QSA layer.
The last row requests the union, but does not shorten context or skip
attention. These verifier changes require the existing default-off
dense opt-in. CPU address/layout/result tests and HIP-enabled
translation units pass; no real GPU parity is claimed.

### Ordinary Decode / MTP

1. Load raw full-logit Q6_K v1 QL/QH and signed scales once per owner
   subgroup; 544→208 logical lane bytes/block before the common d scale,
   not a GDDR traffic claim. No vocabulary pruning.
2. In its separate paired-row mode, reuse Q8_1 activation reads and
   conversions across both rows.
3. Read one typed host vocabulary instead of raw then converted copies.
4. Borrow the ready owner ID view in coupled bind instead of a D2H
   vocabulary readback and sync; retain a working top-2 diagnostic.
5. Under compact bind, size each draft logits buffer to actual
   vocabulary width (2,979,840→1,143,888 B at T3/95,324 IDs).
6. Under compact bind, borrow the immutable inverse from the ready
   owner instead of rebuilding and uploading it (993,280 B).
7. Reuse same-stream routed input Q8_1 in serial MTP on eligible rows.
8. Reuse it in separately dispatched batched slots on eligible rows.
9. Extend the existing shared gate/up+SwiGLU option to serial raw Q8_0
   MTP (three to two launches including product quantization).

New modes `STRATA_RDNA3_Q6K_HEAD_WIDE=1/2`,
`STRATA_MTP_COMPACT_BIND=1`, and `STRATA_MTP_SHARE_Q81=1` remain off
by default. Q6 oracle checked 262,144 lane layouts; actual gfx1101 code
compiled six new spill-free kernels and all 117 existing functions
matched after assembly normalization. MTP binding mocks checked absence
of stale views across shared/coupled/rebind paths. In the eligible
same-stream shared-expert path, each avoided quantization is 2,048
values and 10,496 B of logical traffic. Do not count the already-direct
or side-stream paths, or assume a link/build proved GPU parity. The three new
Decode/MTP toggles above are not registered Swift A/B arms in this round.
The runner strips inherited `STRATA_*` variables, so exporting them alongside
`--arm binary` would not exercise those paths. Start with the native
`q6_head_wide_parity` and shared-SwiGLU parity fixtures; add route-aware
receipts before using full-model timings for a decision.

### Storage / weight loading

1. Coalesce only adjacent per-file WILLNEED hints within the original
   128 KiB budget/granularity.
2. Planar exact-HC staging validates the private upload bytes directly,
   avoiding an intermediate 2.125 MiB raw buffer, up to 170 MiB host
   copy and extra initialization. H2D payload is unchanged.
3. Compact selected PLE lookahead keys in-place instead of allocating a
   second key list.
4. Avoid zeroing the up-to-8 MiB PLE lookahead payload before a complete
   validated read; unread/short data is not published.
5. Share radix staging/walks across general and compact jobs, skipping
   invariant digits instead of doing full passes.
6. Reuse hash slots for indexed job ordering, avoiding scratch and
   comparison-sort job moves in the qualifying path.
7. Stream REQ8 and promoted BF16 raw weights through one bounded tile
   reader instead of retaining entire sources in temporary arrays.
8. Drop the now-redundant REQ8 commit list.
9. Use private fully written REQ8 payload storage without pre-zeroing;
   preserve required padding and transactional output publication.
10. Share the synchronized packed/converted Q8 host staging slot in
    NativeDense. Register both packed backings before publishing weights;
    a failed second insertion rolls back without leaving dangling references.

Storage tests cover gaps, file boundaries, short transfers, dedup
keys, and fallbacks. Random cross-build comparison of 13,108,352
bytes of transformed REQ8/BF16 outputs matched. The hint and synthetic
job-count differences are not physical SSD throughput or write claims.

### Serving / tokenizer (22 local sites)

- Stream assembly: buffer current Responses fragments; join Anthropic
  fragments; join indexed Chat tool fragments; materialize content and
  reasoning once; omit empty channels; omit unused logprob accumulators.
- Logprobs: skip alignment for ≤1 entry; reuse an allowed-ID set; do not
  allocate a filtered alternatives list; reuse the chosen token bytes.
- Tokenizer: direct FIFO-head eviction; skip unmergeable heap links;
  avoid a temporary list concatenation; use an exact append probe with
  bounded slices; check secondary exact hits before prefix scans; prune
  unusable/tied resume marks.
- Process and slots: shared block LCP for pinning and RESUME; find the
  first disqualifying marker rather than copying/reversing an entire
  suffix; omit continuation IDs when not needed; omit forced-call tail
  when not needed; stop accumulating reason-coverage text after the
  single recovery; cap an oversized monitoring append without first
  making an oversized combined string.

Host examples, not runtime GPU throughput: the 16K-fragment Responses
case 102.93→32.26 ms; synthetic 1M-ID strict RESUME 46.32→9.31 ms
and 25,165,964→131,204 B traced peak with both mirrors. At the all-trial
200K cache worst case, the faster FIFO index uses about 10.1 MiB more;
reconsider if tight host memory outweighs cache churn. Differential
wire, tokenizer, slot and exact prefix tests matched the original.
Two separate mock-only byte-tokenizer changes do not count here.

### Measurement workflow

1. Audit lexer scans ordinary source spans in bulk.
2. Scan the cheap invariant anchor set before trying five full patterns.
3. Omit filesystem stat calls for irrelevant audit filename suffixes.
4. Parse source evidence from already-read benchmark stdout, not another
   read of every launch log (20→10 log reads in the short structural run).
5. Project GGUF metadata at parse time. Omitted strings still have
   checked lengths; unused scalar/array bytes are not unpacked. Synthetic
   248,320-value/token fixture, peak 17,211,134→8,304 B and median
   197.43→173.35 ms; tensor directory and selected metadata identical.
6. R22 reuses the same sampled indices for both bootstrap metrics rather
   than regenerating the same pseudorandom stream. Both interval outputs
   match the separate seeded loops. The generic adapter's statistical
   verdict is explicitly not promotion evidence.

Audit of the same 2,810 native sources returned the identical 301
historical findings, with CPU elapsed about 25–31→9 seconds in this
cloud environment. R19's figures remain hypotheses where the paths
aren't integrated. Unauthenticated ratios do not prune a candidate.

## Hosted compiler portability

Adding the research suites to the normal HOST build exposed a real
FP32 parity difference under the hosted compiler's contraction policy.
The R21 QSA and R22 MoE host models now explicitly round intermediate
products before addition, matching their separate-operation FP32
contract. This is confined to the two offline prototypes. Independent
cancellation and reference cases distinguish fused from separately
rounded results; no tolerances, test assertions, or project-wide
precision flags were relaxed.

## First physical contrasts

Use the established [Swift A/B guide](../SWIFT_Q4LITE_AB.md). Pin the
actual binary/trunk/PLE/MTP/profile/prompt identities, and fix
`--expert-cache-slots` before comparing. Use independent `--arm` runs;
do not stack promising flags. Good initial pairs:

- `gdn-conv-bundle`: fresh 8,192 IDs, matched H16 route and complete
  30-layer receipts, untraced; compare prefill and TTFT and keep exact IDs.
- `moe-route-wave8`: independently on the same 8K prompt and placement;
  all expected Swift 256-expert top-8 dispatches must be witnessed.
- `lm-kv-reuse`: fresh 32,768 IDs, `--kv-resident 8192 --max-context 40960`;
  16,384-row chunks and no paged/cold KV. Require opposite matching
  copied/reused-page totals in A/B (40,960 pages).
- Use the matched `hc-input-down-q8` control for an independent T1 board
  run; the compact Up+Down forecast is not a combined result.

Judge short JA/code, 8K prefill, gradual 32K+ decode bins and separate
quality/retrieval. Keep experimental defaults off until matched RX 7800 XT
output/quality/stability and throughput evidence; don't count a failed
dispatch, mock timing, or merely smaller static instruction count as a win.
