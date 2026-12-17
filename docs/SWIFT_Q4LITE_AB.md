# Swift Qwen4 q4_lite: Linux display A/B

This is a **new paired baseline** for the single-request `strata` generator on RX 7800 XT
(Linux / ROCm 10.2, stock auto, display attached, 15360 MiB cap). It does **not** replay
the Sprint 3 serving record. In particular, `STRATA_MTP_ROOM_MIN` requires `--serve` and
`--kv-grow` is inactive with `--resident-experts`. Neither is requested. No change is
made to historical benchmarks, model files, the server or launch defaults.

## Run

For the pinned in-place Swift T1/T3 **Q6_K, MTP and QSA replay arms**, use the
[new route-checked recipes](research/SWIFT_DECODE_WIRING_AND_REUSE_2026_12_16.md),
not the older packed-expert/Q4_0 command below.


Use the **Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS** split trunk GGUF,
not a mix-s model, not an unsplit 41-layer source and not a raw PLE shard as the target.
Pass the matching standalone `terminal/tools/iq_pack.py --experts-bin --compat-bf16` output, including
the original `conversions.json`, `native_experts.txt` and `experts.bin.src.json`. The native
path must contain “Swift”. A generic trunk basename inside a Swift folder works.
The PLE is the existing separate `Qwen4-35B-A3B-PLE-Q8_0.gguf`. The MTP is the
Q4_0/Q4_0 **directory**. Use the actual 95,324-ID JA+Code draft subset for the main test;
check `draft_tokens` in the plan. If testing a different subset, label it separately.
Use a compatible 40-layer/256-expert profile. No path is inferred from an older suite.
Build the native `strata` executable with `-DSTRATA_GEOMETRY=q4_lite` as shown in
[the runbook](NEXT_ACTION.md#pre-flight-verification-commands-linux-strata);
the engine's default build geometry is not the Swift configuration.

From the repository root, replace the sample paths with your own (Bash, Python 3.10+):

```bash
swift=/data/Swift-Heretic
common=(--binary "$PWD/build-swift-gfx1101/strata"
  --native "$swift/trunk40.gguf" --pack "$swift/pack-trunk40"
  --ple /data/Qwen4-35B-A3B-PLE-Q8_0.gguf
  --mtp "$swift/mtp-rt-q4" --vocab "$swift/draft_vocab_ja_code_95k.bin"
  --profile "$swift/expert-profile.bin")
case_args=(--tokens "$swift/ja.ids" --arm guard --out results/swift-guard-ja)
python3 tools/bench_swift_q4lite.py "${common[@]}" "${case_args[@]}" --dry-run
python3 tools/bench_swift_q4lite.py "${common[@]}" "${case_args[@]}"
```

**T3-1 (optional):** Add `--vram-profile auto` to both commands to probe Linux DRM and
the visible HIP device at ordinal 0. A 15872 MiB cap requires a single RX 7800 XT
confirmed by HIP name and matching PCI address, sufficient VRAM, non-boot VGA,
all of its ports disconnected and disabled, and an active Raphael iGPU display.
An unplugged cable alone, missing HIP runtime, ambiguous devices or incomplete
sysfs evidence leave the cap at 15360 MiB. Check `vram` in the plan. A and B always
use the same cap. Before each headless launch the probe repeats; a changed result
stops the run rather than comparing different caps. No monitor switching, GPU
visibility changes, BIOS, clocks, sysctl or persistent environment writes. The
default `display` never probes. The cap is not a guarantee against memory pressure.

The prompt is comma- or whitespace-separated integer IDs from the **Swift tokenizer**.
Supply a fresh output directory for each case; logs include prompt/output IDs. Dry-run
checks the assets and prints the plan without executing the binary. Both dry and live
runs require the current schema-2 expert sidecar. To upgrade, rerun the pack command
above with the original split trunk and output paths. Preflight reads the **entire**
trunk, dense and expert binaries plus both indexes once per invocation to compare
SHA-256 against the packer's sidecars. This can read tens of GiB and affect the OS
page cache; hashing is outside timed pairs and is not a cold-start benchmark.
Subsequent launches check file identity, size and timestamps, not a fresh hash.
The separate PLE check covers the 128-wide Q8_0 geometry and payload extent; it
does not hash the full table. Retain upstream checksums and the build revision.
Do not run concurrent benchmarks. Keep the same GPU, power profile, clock and display
state. Use separate JA and Code prompts, 16K prefill and 32,511-token Needle + 256;
check the decoded Japanese Needle answer independently for **AMBER-7419, Morimoto,
418.75** (3/3). Equal token IDs do not prove the baseline answered correctly.

## Repeat the measured-layout Swift Heretic comparison

The [Dec 15 Session 3 ledger](RX7800XT_MEASURED_LEDGER.md#2026-12-15-session-3--lean-4-formal-proofs-top-k-first-router_top10-low-vgpr-native_gu_lds_n1n2-mtp-heretic--vram-cap-headroom-recovery)
reports 156.06 Code / 127.67 JA committed tok/s at T=3, with a Swift-specific
profile and a 95K vocabulary, not the old packed-trunk / Q4_0 MTP baseline above.
For a matched follow-up, give the runner a reviewed receipt of the exact
assets being measured:

- `--inplace-receipt PATH --receipt-root /path/to/models`: the JSON contains an
  `inputs_sha256` object mapping each resolved asset's root-relative POSIX path
  to its full SHA-256. Pin the native GGUF, Q8_0 PLE, frequency profile, vocab,
  three native pack files (`index.txt`, `dense.bin`, `native_experts.txt`), and
  the four MTP pack files (`dense.txt`, `dense.bin`, `experts.txt`, `experts.bin`).
  The format is shown in [the earlier cap screen receipt](bench-results/swift-cap-20261215.json).
  **Do not reuse that receipt for a different drafter or profile.** Hashing the
  receipt inputs is read-only and happens before timing. No packed expert or
  Hadamard override is permitted. The runner checks each index role against its
  actual single-GGUF offset, type, shape and extent; a stable file name alone is
  not provenance.
- `--mtp /path/to/mtp-heretic --mtp-expert-layout q4-k`: both expert types
  must be 12 (native Q4_K). This does not quantize the *draft head*. The log must
  confirm that layout and the GGUF-in-place trunk, including in the KLD pair.
- `--session3-controls`: fixes both arms to T=3 with suffix drafting disabled,
  auto per-layer cache, `--pcie-frac 1`, a 64 MiB requested reserve, cap-aware
  fitting, HIP Graph and device-hit verification (GPU-only prefill for a
  matched routing control). The runner fails if the cap-aware path is absent,
  the cache falls back to a smaller allocation, or the reported width differs.
  This is not a full speed preset or a reproduction of every Session 3 option.
  Use the same measured power profile only by deliberate operator choice;
  this flag neither verifies nor changes the GPU power profile. When paired
  with the explicit `dense-t1-pair` contrast, both arms stay true T=1.

For a **new** physical run without a receipt, this read-only command pins the
local files. It records what was hashed; it is not external provenance or a
historical measurement. Keep the receipt next to the result, outside the packs.

```bash
python3 - "$model_root" "$trunk" "$pack" "$ple" "$profile" "$mtp" "$vocab" >swift-measurement-inputs.json <<'PYHASH'
import hashlib, json, sys
from pathlib import Path

root, trunk, pack, ple, profile, mtp, vocab = map(Path, sys.argv[1:])
root = root.resolve()
paths = [trunk, ple, profile, vocab,
         *(pack / n for n in ("index.txt", "dense.bin", "native_experts.txt")),
         *(mtp / n for n in ("dense.txt", "dense.bin", "experts.txt", "experts.bin"))]
receipt = {}
for path in paths:
    path = path.resolve()
    with path.open("rb") as stream:
        receipt[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
json.dump({"inputs_sha256": receipt}, sys.stdout, indent=2)
print()
PYHASH
```

This example uses Python 3.11+ for `file_digest`. After launch, record card-wide
VRAM peak separately (the cache-room banner is not a peak measurement).

Pass these options to `bench_swift_q4lite.py` for individual JA/code/Needle
cases or to `bench_swift_long.py` for a two-binary comparison
(`--candidate-binary`). Run `--dry-run` first and retain its fully pinned plan.
For `--plain-vs-spec` and fixed-layout A/B, use the receipt and MTP layout
options without `--session3-controls`, since the matched fixed cache is a
different experiment. Short JA and code are separate controls; the historical
T=3 record does not establish plain T=1 throughput or current-candidate speed.

### Isolate the next Swift hot paths

Reuse the current receipt, native Q4_K drafter (where used), and identical
physical power/display state. Pass one arm per run; do not stack flags.

- `--arm hc-up-pair`: true T=1, with no drafter/suffix/lookup. Both sides use
  the regular RDNA HC path with Q8 fusion and streamed/fine Up disabled. B
  must log the **T=1** UC32 launch. Use both short JA and code; repeat on a
  long prompt with an unchanged continuation budget.
- `--arm mtp-direct-rows --session3-controls`: native Q4_K/Q4_K, 95,324
  existing draft IDs, greedy T=3, no suffix/lookup. Match all accepted-depth
  and draft-source counters in addition to exact committed IDs and logits;
  B must show the direct-residual marker from a completed nonempty draft.
- `--arm gdn-register-l2`: use a fresh input containing **at least 4,097
  IDs** (4,096 batched prefill positions and the first decode anchor).
  Confirm the same eligible GDN geometry and chunk schedule on both sides.
  If specifically measuring 8,192 batched positions, supply 8,193 input IDs;
  this is not interchangeable with the standard 8,192-input TTFT case.

All are isolated candidates, not default switches or speed claims. The
standalone harness only checks the sampled exact-logit window; use the
[long-context suite](SWIFT_LONG_AB.md), held-out quality, Needle and the
[stability harness](SWIFT_NATIVE_STABILITY.md) for separate acceptance evidence.


See the [route inventory](research/SWIFT_ROUTE_INVENTORY.md) for the
R27 additions and their scope: `mtp-attn-live-chunks`, `qsa-wide-masks`,
`pf-shared-pfg`, `pf-shared-pfg-padded`, `h11p-iq3-scale-reuse`,
`mtp-q4-packed-ids`, `gdn-gram-gate`, and `gdn-conv-bundle-norm`.
Each is measured separately, with execution receipts rather than treating
an environment variable as evidence of dispatch.

## One arm at a time

A/B are explicit control → treatment, **not necessarily** stock → opt-in. Unrelated
`STRATA_*`, `GPU_MAX_HW_QUEUES` and `HSA_OVERRIDE_GFX_VERSION` are removed; the report records both commands and
controlled environment settings. Use the same binary containing the relevant port.

| Design | `--arm` | Contrast |
|---|---|---|
| Dec 16 dense T=1 | `dense-t1-pair` | No drafter/suffix in either arm; GDN QKV+Z fused dispatch vs existing independent rows. Keeping verifier allocation at five rows does not make the workload speculative. |
| Dec 16 packed MTP | `mtp-q4-ordered` | T=3, suffix off, Q4 packed *head* on both; fused projection/reduction vs ordered two-stage projection/reduction. The engine must report the intended 95,324-row path and real MTP proposals. |
| Dec 16 GDN prefill | `gdn-bundle-inline-gate`, `gdn-inline-gate-history` | Exact Linux gfx1101 H16. First fixes the convolution history bundle and moves gate+beta into packed Gram; second fixes inline Gram and moves standalone history into convolution. Both hold norm-once, Gram, factors and decay constant. Use ≥8,192 IDs and matched expert slots. |
| Dec 16 H11P grouping | `h11p-short-prefix`, `h11p-wide-prefix`, `h11p-scale-prefix` | Short-B on both sides with narrow, wide, or wide + scale reuse respectively. In each run vary only pair-prefix 0→1. Use ≥8,192 IDs, fixed expert slots, native IQ3, FP32 down, CTA-local grouping. See [dispatch details](research/SWIFT_PREFILL_DISPATCH_AUDIT_R27_2026_12_16.md#short-b-pair-prefix-follow-up). |
| Dec 16 H11P prefill | `h11p-iq3-wide` | Same B-short / GPU-only fused prefill, baseline vs wider IQ3_XXS/IQ3_S loads. Use at least 4,096 actual prefilled IDs, preferably 8K. Only a standalone A/B arm. |
| T1-1 | `commit-split`, `gdn-rolling`, `gdn-history` | Split 0→1 on per-layer commits; rolling 0→1 on grouped commits; fused history 0→1 with rolling on both |
| T1-2 | `guard` | fused nonfinite/argmax 0→1 with row argmax and guard enabled |
| T1-3 | `commit-batch`, `mtp-copy`, `wait`, `hits`, `one-token`, `early-ple` | one switch 0→1 each, except early PLE 1→2 |
| T1-4 | `shared`, `mixer`, `hc` | SH_STREAM 0→1, SIDE_MIXER 0→2, QFUSE_HC 0→1 |
| T1-5 | `resident-router` | Swift 256×8 rank 7/8 swaps with margin 0.125; both sides use `--pcie-frac 0`, and B must log the actual dispatch |
| T1-6 | [`nibble-layer`](research/STRATA_SWIFT_GFX1101_NIBBLE_MIRROR.md) | Pass `--nibble-layer 0..39` and use the optional gfx1101 build. B adds a single checked mirror; compare total throughput and reduced cache headroom. |
| T2 | `dense-fusion`, `autosam` | projection fusion or AutoSAM 0→1; suffix min 4 on both AutoSAM arms; use repeated code and inspect suffix drafts |
| T2 | `q4-head`, `q4-packed` | native → generic Q4_0 head; **separately** generic Q4_0 → packed Wave32 with `--mtp-q4 head` on both (requires MTP Q4 build) |
| T2-4 | `topk-mid`, `topk-mass` | Fixed K=6 or mass 0.92 on Swift middle layers, only on the partial-residency device-hit plan; both arms use `--pcie-frac 0` |
| T2-5 | `kv-hot`, `kv-cold-q4` | First compare INT8 CLOCK → 8192 recent + 16 sink cells; separately compare INT8 → Q4_64 cold prompt pages with the same hot policy. Use a longer prompt and an explicit streaming window, e.g. `--max-context 131072 --kv-resident 32768` |
| Shelf/RDNA3 | [`shelf-qsa-wave`](research/shelf_qsa_wave_2026_12_15.md) | Prefix selector on both sides; B alone aggregates three first-byte bins per wave on gfx1101 |
| Shelf/RDNA3 | [`shelf-qsa-dense`](research/shelf_rdna3_port_2026_12_15.md) | Keep IDs identical; skip scoring full all-visible prefill batches on gfx1101 |
| Shelf/RDNA3 | [`shelf-ngram`](research/shelf_rdna3_port_2026_12_15.md) | Standard trigram lookup → fixed 2/4-gram index; same verifier |
| Shelf/RDNA3 | [`shelf-periodic`](research/shelf_rdna3_port_2026_12_15.md) | One witnessed period → bounded repetition; same verifier capacity |
| T3-2 | [`lt-warm`](research/SWIFT_HIPBLASLT_WARM.md) | `--lt-tuning` calibrated on gfx1101, same file on both sides; lazy → pre-resolved Lt descriptors |
| T3-2 | `compute-profile` | Supply `--compute-card cardN` explicitly; only B temporarily applies the driver's COMPUTE mode and the runner verifies restoration |
| T4-1 | `q6k`, `q6k-v2`, `kquant-all` | Q6_K switch, V2 with Q6_K enabled, or KQ_ALL **unset**→1 with Q6_K enabled |
| T4-2/3 | `swiglu`, `dpp` | fused shared SwiGLU or attention DPP 0→1 |
| T4-4/5 | `ple-copy`, `swizzle` | generic PLE copy (Q8_0, not compact IQ4_NL; >16,385 prompt IDs) or WMMA swizzle |
| M01 | `ple-q8-transfer` | Keep the generic copy stream on. Transfer host-expanded FP32 → original Q8_0, then expand each subbatch on the GPU. Needs a ≥4,096-token prefill chunk. |
| M01 follow-up | `ple-q8-image` | Packed Q8_0 on **both** sides. Compare GPU expansion followed by casts against direct projection images on gfx1101. |
| R8 | `ple-q8-groups` | Fused Q8_0 on both sides. Deduplicate eight-head groups before the reader, then use the inverse map during image generation. |
| T4-6 | `mall-cold` | Compare baseline off against the **changed** cold-wait-only 128-byte path. B needs actual touched CTAs and zero invalid evidence. The earlier unrestricted mode is not retried. |
| T4-7 | `profile` | `--profile` → `--candidate-profile` with distinct contents; no training in measured runs |

Commit split, commit batch, MTP multi-copy and fused SwiGLU are **already on** in the
corresponding default code paths. A winning B here is not a new speedup over stock.
There is no speculative rerun of previously rejected unrestricted L2 prefetch, and
no CLI sampled-sampler flag in this greedy verify set. Top-K and resident routing
are behavior-changing: the tool requires their Swift dispatch banners, rejects
a different greedy token sequence, and is only a conservative short screen.
Timed resident routing B must report nonzero swaps and consistent decode counters.
Timed early PLE requires the reused-graph mode marker from both processes;
partial VRAM residency bypasses the contrast and is not a valid early PLE test.
Profile A/B checks the actual STRP rankings; adding an inverse table to the same
ordered pairs does not qualify as a different profile.

## Evidence and limits

For T3-2 power-profile comparisons, keep stock clocks and use
`--arm compute-profile --compute-card cardN`. Confirm the RX 7800 XT card number first.
The runner invokes the wrapper only for B and reads the original profile before and
after both arms. The wrapper
requires readable Navi32 profile controls, resolves the driver-advertised COMPUTE ID,
and restores the actual starting GPU/DPM settings. It does not change CPU EPP,
affinity, niceness or clocks; the control arm runs the same command without it.
Check the plan first with `--dry-run`. It does not permanently apply a power policy.

* First an untimed quality pair writes `STRATA_LOGITS_DUMP` for up to 8 generated tokens.
  The verifier's LOGS window positions exclude rejected draft rows. A capture warning
  or disagreement with the engine's round and draft counts stops the test, including
  when a missing final record appears to fit in a rejected suffix. Do not use
  `verify_kld_gate.py` on LOGS; it supports first-logit raw and `--dump-logits` files
  only, and directory comparisons require complete baseline coverage. Each committed
  position must have finite logits and KL(A || B) ≤ 0.006, with identical greedy IDs.
  The dump synchronizes the device and can change head dispatch, so it is **off** in
  the timed pairs. This is a short quality screen, not a full corpus KLD result.
* Then ≥3 timed pairs (default AB/BA/AB, `--repeats` to increase) require exact full
  output IDs and the same prefix as the quality run. `report.json` includes individual
  rates, medians and ranges. Every process must return zero, acknowledge the draft
  subset, report zero expert file reads (resident and decode tiers) and have unchanged
  system pswpin/pswpout. Nonzero logical `prefill expert file bytes` stops the run.
  Without that counter older binaries can still measure throughput but cannot pass
  `gates.zero_ssd`. The cumulative "prompt copies" field includes startup and is
  not a substitute. Swap usage at either endpoint also prevents a pass. The
  system-wide `pgmajfault_delta` per launch includes startup and unrelated processes;
  it is diagnostic, **not** a gate. None of this proves zero physical disk I/O.
  Deliberate PLE direct reads are not expert spill. Inspect stderr and OS GPU memory
  pressure independently for KFD evictions; these counters alone cannot exclude them.
* DPP and Q4 arms check engine diagnostics. Other switches may be bypassed by shape,
  graph or device dispatch. Verify the relevant kernel trace/counters separately before
  crediting a change. An old binary ignoring a flag can output identical IDs and speed.
  A completed report is **not** a pass for adoption; check long-context behavior,
  corpus KLD, correctness, variance and actual dispatch before changing any defaults.
* To examine sustained decode separately from TTFT, e.g. for a 32K prompt, add
  `--max-context 65536 --max-new 8192 --decode-bin-tokens 1024`. The CLI expands
  `--spec 3` to a five-row maximum with suffix lookup. The harness reads the four
  probability columns, charges whole rounds to actual token spans, and excludes
  token 1 from bins. Endpoint summaries require at least two whole bins and no
  partial remainder. Compare against a separate untraced run for absolute speed.

## M01: direct Q8_0 PLE transfer (off by default)

This targets the wait before layer 1 of a long prompt, **not decode speed**. Swift has
16 heads × 128 columns. A GGUF Q8_0 block stores one FP16 scale and 32 signed codes.
For 16,384 tokens the A/B H2D payloads are 128 MiB (8,192 B/token) and 34 MiB
(2,176 B/token). B writes the reader's rows directly into the existing host slot,
skipping a 34 MiB temporary and host expansion. **Pinned and device capacities
do not shrink.** Disk requests still use the same GGUF table, offsets and reader.

Both arms use preissued double buffering and the generic side stream. The upload waits
for the previous layer-1 release; the producer may refill a host slot only after its
copy completes. B keeps the packed chunk in `m.ple_emb`. It borrows the *current*
subbatch's value output for FP32 expansion on the compute stream. Both key paths
finish the FP16/BF16 conversions before the value GEMM overwrites that output;
the optional low term reads its own BF16 image. Postops and history order are unchanged.
This adds a device launch per subbatch. If host work was hidden already, B may lose.

Use the Swift build above, with `-DSTRATA_BUILD_TESTS=ON` for the parity targets.
From the repo root, with `common` as above and fresh output directories:

```bash
b=build-swift-gfx1101
cmake --build "$b" --target strata ple_reader_test ple_iq4nl_dequant_test
tmp=$(mktemp -d)
"$b/ple_reader_test" --selftest --dir "$tmp"
"$b/ple_reader_test" --make-table "$tmp/synthetic.gguf" Q8_0 --rows 2048
"$b/ple_reader_test" --q8-transfer-time "$tmp/synthetic.gguf"
"$b/ple_iq4nl_dequant_test"  # includes Q8_0; exit 77 is NOT a pass
for n in 16384 32768; do
  python3 tools/bench_swift_q4lite.py "${common[@]}" --arm ple-q8-transfer \
    --tokens "$swift/$n.ids" --max-context 40960 --max-new 256 --out "results/ple-q8-$n"
done
```

The last prompt ID belongs to decode. `--prefill 16384` is a cap; the planner can
choose smaller chunks. Inspect `ple_chunk_tokens` and `ple_transfer` in the report.
Every quality/timed launch must prove full contiguous coverage, identical chunk
shapes, direct Q8_0, batch projections, side copy and exact payload bytes. Only B
packs chunks of ≥4,096 tokens; shorter chunks on both sides remain FP32. No eligible
chunk, silent fallback, different greedy IDs or even a signed-zero change in a
sampled committed logit invalidates the comparison. `early` means the copy was
submitted before layer 0; `host_wait_us` measures the host future wait only, not DMA
or GPU stall. Neither is a substitute for paired TTFT and prefill timings.

`STRATA_PLE_Q8_TRANSFER=1` is limited to HIP, Swift width, single-stage/no peer
helper, chunk-major, batched, pinned direct Q8_0 with the generic stream. CP2,
`STRATA_PLE_CHECK=1`, mapped tables, pageable slots, layer-major and decode retain
their previous formats. `STRATA_PLE_TRANSFER_PROBE=1` enables the counters separately.
For short JA/code regression controls, compare the same engine commands with
the transfer flag off/on and verify no packing; do not call this a treatment in
`bench_swift_long.py`. Also check long decode, full quality, Needle, memory peaks,
evictions and swap before considering a default.

**Host-only screen:** the synthetic 2,048-row fixture above (q4_lite, GCC
`-O3 -march=native`, tmpfs, one warm-up pair then ten alternating pairs) took
60.49 ms → 8.81 ms median to prepare one 16K chunk on the test host. All 262,144
rows matched after host expansion. This deliberately hot working set excludes
hashing, H2D, projection and device execution. It is not SSD, RX 7800 XT or TTFT
evidence.

### Direct projection images: compare to the packed control

Use the same commands above with `--arm ple-q8-image` and fresh output directories.
Run `ple_iq4nl_dequant_test` first: on HIP it now compares the real packed GPU
expansion + cast kernels against the fused images for both key paths, BF16,
BF16 high/low and saturated FP16. It checks bit patterns, untouched planes and
the FP16 range maximum and overflow count. A missing GPU (exit 77) is not evidence.

* Both sides set `STRATA_PLE_Q8_TRANSFER=1`. Only B enables
  `STRATA_PLE_Q8_IMAGE=1` (default off). It needs the same eligible packed path
  **and** a gfx1101 device. An ineligible device or chunk keeps the old path;
  a failed enqueue aborts instead of replaying the subbatch.
* For a BF16 key one projection image feeds both GEMMs. A quantized native key
  needs a distinct saturated FP16 image. B borrows the start of `qn` for that
  image; the key GEMM consumes it on the compute stream before postops overwrite
  `qn`. The optional weight-dequantization side stream only touches its own GEMM
  scratch. Value and low images keep their old slots. No new arena, graph,
  transfer stream, event or weight format.
* The report checks every packed chunk on quality and timed launches. `ple_transfer`
  records `native`, `f16`, `low`, `expanded` and `fused`. A must actually expand;
  B must actually fuse. The input shape, projection modes, successful subbatch
  count and covered token count must agree. The same exact sampled-logit and
  full greedy-ID checks as the transfer arm apply. Short tails retain FP32.

At 16K **both arms transfer 34 MiB**. B drops one FP32 scratch write and one
read for BF16 keys (256 MiB), or one write and two reads for native keys
(384 MiB). Conversion launches per subbatch drop from 2 or 3 to 1. These are
logical operations, not measured DRAM traffic. Eight lanes share each 34-byte
block, each requesting its scale. Counting duplicate scale requests gives
48 rather than 34 MiB of source loads, leaving 242 or 370 MiB fewer requested
bytes before coalescing, excluding flags and unchanged GEMMs. Extra scale
conversions, register pressure and diagnostics can offset the benefit.

Hardware-free check: the four Wave32 variants compiled from `kernels.cu` for
gfx1101 (LLVM 19, HIP 7.1 headers and 6.3 device libraries) used 9–16 VGPR,
12–17 SGPR and no scratch or spills. The 92 existing text sections matched
the packed baseline byte for byte in the relocatable device objects. CPU replay
of the kernel arithmetic checked all 65,536 FP16 scale encodings × 256 signed
codes for the six projection modes, with range tracking off and on. Neither
that replay nor the compiled ISA establishes device parity or faster TTFT.

### Indexed Swift PLE: remove repeated rows before Direct, not after DMA

Use the same commands with `--arm ple-q8-groups` (standalone). Both sides
use the packed, fused gfx1101 path above. B alone sets `STRATA_PLE_Q8_GROUPS=1`
(default off). Run the q4_lite `ple_reader_test --selftest` and, on device,
`ple_iq4nl_dequant_test` first. The latter permutes and repeats groups across
uneven subbatches, checking all FP16 scale bit patterns and six image modes
against expansion and casting on the same device. Exit 77 is a skip.

* Each chunk has two 8-head groups per token (bigram, trigram). Reuse requires
  all eight table IDs in order, never just a matching hash. For T tokens and U
  distinct groups, submit 8U rows to the reader instead of 16T. The pinned
  buffer holds a 2T-entry uint32 map followed by U unmodified 1,088-byte Q8
  groups. A single transfer carries **8T + 1,088U** bytes instead of 2,176T.
  One CTA reads one mapped group and writes the usual dense projection images
  straight into the original slots. No additional GPU launch, allocation,
  scatter pass or change to GEMM dimensions, gates or history.
* No cross-chunk ownership. Snapshot the completed slot's layout before
  rotating slots; all subbatches index the same dictionary. No grouping for
  T outside 4,096–65,536, U > 7/8 of the original count, a 32-probe collision
  chain or allocation failure. The planner's ID and hash arrays need at most
  5 MiB at 65,536 (640 KiB at 8K), not another pinned image. Fallback keeps
  the original format; reader or enqueue errors remain fatal. Even dense
  fallback incurs some planning cost. Measure mixed workloads.
* Each B process must prove at least one reduced chunk and all its indexed
  subbatches; transfer bytes include the map. Other chunks may be ordinary
  packed images or short FP32 tails. Check the exact image schedule, chunk
  plan, committed IDs and sampled logits; do not promote from byte counts.

**Host replay, not device performance:** concatenating the five 1,000-ID
segments of `terminal/data/quant_quality/v1/set.ids.json` in file order,
using `ngram_rows` with `ple_artifact_consts()` and a one-to-one renumbering
of referenced rows into the synthetic Q8 fixture gave U=6,763 of 10,000.
All 80,000 output rows matched dense storage after indexing. The Direct
reader received 54,104 rows instead of 80,000; the planned transfer fell
from 10,880,000 to 7,398,144 bytes (−32.0%, including the 40,000-byte map).
With row cache disabled, read jobs did **not** fall within either pair:
1,797 each (default) and 1,690 each (forced pread + compact/lazy). This is
a tmpfs fixture, not real model placement or an SSD saving. The new ROCm
10.2 gfx1101 Wave32 kernels compiled with 9–12 VGPR, 14 SGPR, no private
scratch or spills. Recheck cold and warm TTFT, CPU planning, real copy and
I/O counters and quality on the actual device.

## T4-7: collect a Swift candidate before measuring

For an offline expert map, equal-domain ranking, and held-out coverage by slot
budget, see [Swift expert placement](SWIFT_EXPERT_PLACEMENT.md).

Use the validated Bash `common` array above. Provide at least one Japanese and one
code training prompt plus separate held-out cases. All three input flags are repeatable.
The output directory must be new. Example:

```bash
capture=(--train-ja "$swift/train-ja.ids" --train-code "$swift/train-code.ids"
         --holdout "$swift/test-ja.ids" --holdout "$swift/test-code.ids"
         --out results/swift-profile-01)
python3 tools/capture_swift_profile.py "${common[@]}" "${capture[@]}" --dry-run
python3 tools/capture_swift_profile.py "${common[@]}" "${capture[@]}"
```

Only the training inputs go to the serving engine. The tool compares hashes of
normalized ID sequences to reject duplicate prompts, including copies with different
separators. Choose genuinely independent material; this does not detect paraphrases
or overlapping excerpts. Choose continuations long enough to exercise the adaptive
tier: the collector requests 256 tokens and rejects fewer than 80.

The collector starts a private `--serve` session with the baseline as input, requires
partial residency, waits for READY, then waits for DONE after each GEN before sending
the next. Only this session uses `--expert-profile-save`, with periodic saves disabled
and a temporary destination. QUIT triggers the engine's exit save. Missing exit
confirmation, failed requests, expert file reads, system swap changes, a malformed
40×256 STRP ranking/inverse table or unchanged ranks prevent publication. Inspect
`serve.log` if the adaptive tier did not collect usable data. The whole protocol has
a 30-minute timeout. No existing directory or baseline profile is overwritten.

On success `swift.bin` is **a candidate only**. `capture.json` records input hashes,
request counters and commands for separate held-out `--arm profile` comparisons. Run
the printed commands from the same working directory with the same assets. They
do not enable learning. A changed ranking is not evidence of improved performance.

CPU-only tests: `python3 -m unittest tools.test_bench_swift_q4lite tools.test_capture_swift_profile`.
They exercise synthetic child processes and binary records, not a GPU or real model.

### PR #39 PLE experiments (Linux gfx1101, default off)

Enable one flag at a time in fresh engine runs. Keep the model, prompt,
Q8 transfer/image flags, decode width and other settings fixed.

* **Verify history:** Set STRATA_PLE_HISTORY_LOG=1 before creating the
  verifier. The single-slot path writes the evicted normalized row at each
  token after the first; commit reconstructs its accepted prefix using the
  actual window width. Ordinary multi-slot and deferred commits keep
  full per-row snapshots. The allocation remains large enough for those
  batch layouts; this experiment targets write traffic, not VRAM capacity.
  Test repeated windows at distinct widths and accepted lengths, including
  rejection, one-token commit, split groups and asynchronous commit.
* **Prefill:** Set STRATA_PLE_PREFILL_RECOMPUTE=1. Batched PLE on gfx1101
  computes value × gate again inside the residual epilogue rather than
  carving or storing its FP32 gated image. Both Q8 image choices still
  use the same supported packed input path. Test ordinary and long
  prefill on both key formats where available, comparing exact logits
  and output IDs; record actual batch width because the smaller scratch
  may change it. STRATA_PLE_BATCH=0 keeps the per-token fallback.

Unset flags retain the established snapshot and materialized-gated paths.
The host fixtures check both workspace/commit layouts and restoration
indices. Actual device numerical parity and speed need a physical GPU.
