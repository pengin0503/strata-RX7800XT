# Swift RX 7800 XT: phase, memory and validation reform (R7)

The [architecture objective](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)
remains 260 ordinary decode, 1,000 committed speculative decode, 12,000 fresh
8K prefill tokens/s, 1,048,576 native context, better task quality and 24-hour
stability. This batch changes execution paths and evidence collection, not
the target or the model. No new physical RX 7800 XT inference is claimed.

## Hot-path seams

| Seam | Isolated A/B | What changes, and what does not |
|---|---|---|
| Host-plan expert miss → decode | `fetch-rebase` | Fetch 8 KiB stripes and publish the resolved pointer in one kernel, reusing the retired resident-hit list and keeping the PCIe source pointers immutable. An example 1,204,224 B expert maps 480 fetch + 1 rebase CTAs to 147 CTAs. Two launches become one per eligible layer. PCIe payload is unchanged. This is the single-device host-plan route, not the GPU-only planner, remote copy, or every cache configuration. |
| BF16 matrix projection → ordinary/speculative decode | `mmvf-tile2-plain` (true T1) or `mmvf-tile2` (speculative) | Two output rows share activation reads in the same block. Keep each row's original four-pass arithmetic and rounding order. The T1 router case can remove 40 MiB of repeated *logical* activation accesses over 40 eligible layers; this is neither VRAM residency nor measured DRAM traffic. |
| QSA index projections → attention | `mmvf-index-kq` | Same-stream K128 and Q512 use one dispatch, with distinct output buffers, the original normalization/RoPE order and unchanged side-stream ordering. Ten eligible indexers can remove ten launches; only the dispatched sparse/index path counts. |
| Target prefill → E-9 draft cache | `pf-draft-rows` | Write the out-of-place hidden and embedding FP16 images in one producer instead of copying and re-normalizing a full hidden buffer. The same effective batch and draft GEMM shapes remain; 144 KiB of logical read/write requests are avoided per eligible row. Only a completed eligible chunk is evidence, and native partial `--prefill-until` requests now stop rather than reporting a full prefix they did not consume. |
| Late QSA radix selection → long decode | `qsa-wave-rank` | Pack two radix counters per LDS word and switch to exact Wave32 weighted ranking after a prefix has at most 128 weighted cells. Preserve chronological ties, the partial tail and the same emitted IDs. The packed layout also trims LDS in diffuse/tied rows when the single-wave finish is not eligible; compiled gfx1101 LDS 32,908→16,524 B with higher VGPR (62→77), not a speed measurement. This is a register-selector path, not a shortened attention window or a native 1M result. |

All five speed candidates are opt-in. Hardware-free tests verify structure,
ordering, arithmetic or failure handling as indicated. ROCm builds and
device-less test skips do not prove real-model output or device speed.

## Faster evidence without lighter checks

- Keep the same native Swift artifact receipt, power/display cap, timeline
  provenance and actual cache placement for each quality and timed pair.
  The Session 3 controls now reject silent reserve/placement or verifier-width
  fallback, and validate actual placement across quality and timed samples.
- Standalone and long A/B can explicitly request two concurrent SHA streams via
  `--parallel-input-hash` with `--inplace-receipt`. Serial remains the default;
  no file is hashed twice within a suite just because a case is toggled. Header metadata is
  reused only while its input identity is unchanged. Preflight hashes validate
  content, not cold storage behavior. These operations and separately
  measured synthetic host savings are not part of the inference timer.
- Hosted Python, geometry-specific CMake/CTest and sanitizer checks now run
  independently. The old required job still checks that each prerequisite
  succeeded before running its shell/LUT/ledger/Needle checks. A skipped,
  cancelled or failed prerequisite never certifies the revision. In one
  observed hosted comparison the old sequential job finished in **466 s**;
  from the first new lane starting to the final required check finishing was
  **248 s** with the same nine pre-existing commands (roughly 47% shorter;
  runner and queue variation is not controlled). Follow-up UBSan uses
  fail-on-first-undefined behavior, not a relaxed verification policy.

For the actual device, start with
[measured-layout A/B](../SWIFT_Q4LITE_AB.md#repeat-the-measured-layout-swift-heretic-comparison).
Run isolated contrasts, not a stack of candidate flags. Keep short JA/code,
fresh 8K wall-clock, the 32K prompt plus the same 2K/8K continuation, and
late per-bin decode. Check exact IDs and sampled logits, held-out task
quality, Needle, cache placement, no swap/unintended spill, and finally
the separate 24-hour soak. A positive marker or static traffic reduction
does not promote a candidate.
