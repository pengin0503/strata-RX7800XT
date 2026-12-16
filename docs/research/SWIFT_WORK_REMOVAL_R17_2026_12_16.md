# Swift R17: remove work at its source

The counts below describe affected operations or logical data movement,
not a measured change in RX 7800 XT throughput. Each GPU contrast has its
own control; keep all new GPU flags off by default. Arithmetic order,
model precision, candidate counts, context, and the reasoning budget are
not traded for speed.

## GDN and routed experts (Prefill)

| Independent change | Work removed | Contrast |
|---|---|---|
| Share output RMS across GDN scan waves | Per eligible 8K tiled run, 880,803,840 repeated reciprocal square roots and 6,165,626,880 FP32 adds in the affected path. Wave reduction order is retained. | `gdn-rms-share`; both sides use the R16 decay path. |
| Share causal-convolution Q/K L2 normalizers | 998,768,640 repeated reciprocal square roots and 3,995,074,560 additions including epsilon per eligible 8K tiled run. Existing barriers and FP32 operands retained. | `gdn-conv-norm-once`. |
| Keep GDN V in its input FP16 representation while in LDS | 3.75 GiB less **logical LDS** movement at eligible 8K; per-block LDS 32,896 → 28,800 B. V is converted back before the same FP32 arithmetic, not rounded a second time. | `gdn-v-half`; isolate from the decay/RMS paths. |
| Share MoE combine gates and route metadata | For 8,191 batched rows and 40 layers, logical sigmoid evaluations 167,751,680 → 327,640 (16 → 1 issued wave-exponent instructions per token/layer in the affected combine). Original routed FMA order retained. | `moe-combine-reuse`. |
| Write router IDs straight to the existing mapped buffer | At 8,191 batched rows, 40 intermediate copy launches and 20,968,960 bytes of logical intermediate GPU write/read. No reduction in the actual ID payload delivered to the host. | `moe-direct-ids`; both sides must use host grouping, not the fused GPU grouping route. |

GDN 8K counts include the padded row of the last 16-row tile. The GDN
runner checks valid geometry and each covered layer and chunk. Both MoE
arms check all 40 layers. The number of lane-level expressions is not the
number of issued GPU instructions.

## Verifier and draft metadata (Decode)

| Independent change | Work removed | Contrast |
|---|---|---|
| Pair staged HC Down CTAs on T1 | 136 → 72 CTAs per half, 20 MiB fewer logical shared-input reads per row if all 80 halves qualify. Same weights and output ordering. | `hc-input-down-pair`; stage and fold both sides. |
| Pack HC Up Q8 in the owning wave | For 80 complete verifier halves, 10,240 atomic updates and 5,120 resets avoided; also 5 MiB/row fewer logical repeated low-rank input reads. A counter-free caller can avoid its separate packing launch; do not credit that launch to the counter-using verifier. | `hc-input-local-q8` (T1) or `hc-input-local-q8-multi` (T3); one optimization, two contrasts. Both arms use fused Q8 production. |
| Reuse single-row draft step/RoPE metadata | 20 redundant host words per Swift draft round. On the legacy T1 path also 80 B of mapped traffic and two copy descriptors; direct mode had already avoided the copy. | Exact host execution path, no new flag. |
| Do not stage dead MTP Prefill groups | Keep the original boundaries for live projections. With 32K rows and only the final 4K usable, the fallback asynchronous path avoids 2,408,448 B of record staging/upload. | Exact host execution path, no new flag. |

## Long QSA (Prefill)

- **Share dynamic RoPE angles**: compute the same FP32 angle pairs once
  per supported absolute prompt row and reuse them for the 16 Q, 2 K and
  4 index-Q heads across 10 QSA layers. With 8,191 rows this eliminates
  57,402,528 repeated pair evaluations, using a chunk-bounded 256 B/row
  scratch (about 2 MiB at 8K). Existing angle-table, multimodal, and
  unsupported routes stay separate. Contrast: `qsa-rope-share`.
- **Fuse indexer-tail publication** into the CTA that owns the old tail.
  Removes one launch per eligible QSA layer/chunk. If a complete chunk
  is aligned, it can additionally reuse up to three 128-wide already
  rounded keys per layer; the wider schedule and candidate set are
  unchanged. Contrast: `qsa-index-tail`. A/B checks the exact owner and
  reuse coverage implied by the chunks, including an unaligned start.

## PLE (CPU/read path)

- **Skip the unnecessary payload mapping on warm Direct GGUF opens**.
  File layout validation is preserved; the measured warm open made one
  private mapping before and zero after. Cold parsing and Mmap keep
  their original behavior.
- **Do not zero fresh raw scratch before a complete read**. The Direct
  reader still supplies zeros for invalid rows and never decodes a
  failed ticket. In a 4,096-token Q8 fixture, initial writes went from
  8,912,896 B to zero in the full buffer and independently from
  1,114,112 B to zero in the streamed configuration.
- **Use the existing CLOCK byte while filling empty ways** instead of a
  second vector scan per insert. The same fixture eliminated 65,536
  eight-way empty-slot scans. Exact key lookups, replacement order,
  bytes returned and Direct read counts were unchanged.

## Serving (CPU only)

- Stop suffix holdback no longer slices and compares prefixes at places
  where the initial character could not start a match. One 1,027-character
  delimiter / 2,048-character no-match control needed 1,026 prefix slices
  before and zero after; short suffix windows keep their simple loop.
  Verified output, held text, match priority, Unicode chunks and flush
  events in 5,000 differential cases.
- Take one tool-history snapshot per generation instead of walking it for
  both parser setup and classification, and again on parser retry. A
  1,024-turn fixture preserves the actual completed historical-tool event
  while reducing the walks from two to one.

## Physical acceptance

Use `tools/bench_swift_q4lite.py`, the content-locked native Swift assets,
identical measured `--expert-cache-slots`, and `--decode-wall-receipt`.
Run matched pairs for fresh 8K and 32K prompts, short code/JA and long
continuations. Require the arm's real execution receipts in timing and
quality runs. Compare TTFT, Prefill, committed Decode wall time, exact
token IDs and verifier logits/KLD, acceptance and independent long-context
quality. Do not infer a speedup from counts, a compile, or a CPU replay.
