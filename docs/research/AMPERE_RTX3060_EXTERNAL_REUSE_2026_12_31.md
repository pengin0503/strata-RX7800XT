# Native sm_86 external reuse for the RX 7800 XT + RTX 3060

Sources inspected at Strata 1ef8842644e0a04e5299d493a04b485e156391a7:

| Source | Commit | License | Decision |
|---|---|---|---|
| [llamAmpere](https://github.com/JakeATX/llamAmpere/tree/5441bb79e50e897de6ece115d5dce69819080bca) | 5441bb79 | MIT (ggml authors) | Activation-sharing and fused gate/up/GLU concept applied to existing K-quants, not the external AI+/S4G64 encoding. |
| [ZeusLLM](https://github.com/Inex0rablePwz/zeusllm/tree/6e50a8dfaee70ffe4b30666e119c22161091c18f) | 6e50a8df | MIT | Mixed model execution, shared activation and `src/cuda/prefill_f16.cu` asynchronous double-buffer principle. |
| [basalt-ampere](https://github.com/Fabbbrrr/basalt-ampere/tree/8b0bd4bb3ed64b57819f2eb098a96b5103228902) | 8b0bd4bb | MIT | `src/kernels/cuda/dense_ops.cu`, `expert_tile.cuh` asynchronous staging principle. No TMA/FP8 native MMA transplanted. |
| [Marlin](https://github.com/IST-DASLab/marlin/tree/1f25790bdd49fba53106164a24666dade68d7c90) | 1f25790b | Apache-2.0 | Existing Strata external ports #14/#15 review already covers stripes/persistent tiling; GPTQ INT4 layout and accumulation cannot be silently substituted for GGUF K-quants. |
| [inference-cuda-kernels](https://github.com/Abhisheklearn12/inference-cuda-kernels/tree/e9b0194ade177d460a39dc1417e3251f6bfed75c) | e9b0194a | no license found | No source imported. |

All implementations are independent adaptations of the ideas to existing Strata
data layout and code; no external source lines were vendored.

Native CUDA FFN additions (both opt-in at engine init, including captured graphs):
* `STRATA_CUDA_SM86_FUSE_Q45_M1=1` extends the existing single-row Q4_K
  Gate/Up fusion to Q4_K/Q5_K, Q5_K/Q4_K and Q5_K/Q5_K. Retains each
  projection's own raw type, fifth-bit unpack and FMA order. Avoids the
  separate Gate and Up global FP32 writes/reads (16 * I_nv logical bytes per
  layer) and two launches per eligible layer. No approximation or new format.
* `STRATA_CUDA_SM86_CP_ASYNC_MT1=1` uses two 16-row FP16 activation buffers
  and 16-byte SM86 cp.async copies, including explicit zero-fill for invalid
  rows. A CTA barrier and async completion precede each buffer reuse. The
  Q4/Q5 gate/up paired MMA and Q4/Q5/Q6 down or separate projection keep
  their existing K ordering. Enabled only for MT=1. Shared memory grows
  8 to 16 KiB per CTA; register/occupancy pressure may outweigh latency gain.

These flags remain off by default; no hardware speed or bit parity is asserted.
Before promotion compare exact-token/KLD, raw projections and latency at
M=1, 2..16, 17, 32, 64; Q4/Q5 combinations plus IQ3 fallback; use actual
28-SM RTX 3060 and link speed, not 3090 throughput.

Other examined paths must not be imported unconditionally:
- llamAmpere's 12 GB RTX3060 Qwen4 3.5bpw result (101 tok/s decode and
  2262 tok/s prefill at ~100K, KLD .034) used a distinct weight codec,
  SJ-KVaRN 4-bit KV and specific speculation/preset. Strata's native KFD
  relay owns attention/KV on AMD and has RotG4/2-bit/FP16 paths. Their
  cached codes, rotary/scales and admission contract must not be aliased;
  an implementation of a new codec is separate, with long-context tests.
- ZeusLLM's graph reuse and small-row/weight reuse techniques overlap
  existing Strata CUDA graphs and MT=1/2/4; architecture-specific QSA,
  GDN and DFlash selector metadata are not generic FFN kernels.
- Native speculative head already has top-k and optional screened Q6K.
  Removing intermediate logits exactly is not achieved by taking only
  top-1 or fewer than 16 local scores: each Q6K CTA has 16 vocabulary rows
  and the selector consumes top-16. Larger exact tile reduction needs a
  distinct occupancy/scratch comparison before applying.
- CUDA peer APIs and RTX-specific unlocks do not establish a supported
  NVIDIA↔AMD path. Keep host-staged Gen3 x4 relay; no driver bypass,
  automatic SSD, or swap workaround.

## Tiered PLE follow-up: only transfer resident selections

llamAmpere's `docs/ple-ram-cache.md` describes a compact exact raw row cache.
Strata's tiered CUDA PLE already has the GPU table plus host tail; previously
it also sent IDs/returned zero placeholders for the locally served rows.
`STRATA_CUDA_SM86_PLE_COMPACT=1` now sends only CUDA-resident IDs and payload,
gathers local tail rows on the CPU, and scatters exact raw / FP32 results back
in stable order. An all-host chunk launches no CUDA work. Fully resident is
unchanged; large FP32 prefills retain the old double-buffer pipeline, and raw
chunks are bounded as before. If 32 of 96 rows of a 160-wide Q8_0 selection
are resident, D2H raw payload falls from 16,320 to 5,440 bytes; FP32 from
61,440 to 20,480 bytes. Duplicate rows retain their original multiplicity.
No new quant rounding or change to invalid-row zero encoding. Transfer
bytes are derived from shapes, not measured throughput.

Safety fixes independent of the opt-in: select only native SM86 for the SM86
binary; reject overflowing size and reservation requests; use the same
validated source descriptor, not reopening a mutable pathname; obey
STRATA_STRICT_ZERO_SSD by requiring a successful mlock for the CUDA host tail.
Old shared libraries can still work when strict is off; strict mode checks
the new optional lock-receipt symbol before accepting a nonempty host tier.
An anonymous pageable tail is no longer advertised as locked/0-SSD.

## DFlash relay packet (separate experiment)

The same transfer-minimization principle is applicable without adopting
llamAmpere's peer-to-peer transport or altering the selector. Set
`STRATA_CUDA_SM86_DF2_PACKET=1` at the native RTX drafter's open to put
metadata, anchor and live tap rows in one contiguous pinned/device workspace.
H2D submissions fall from three to one and D2H token/probability copies from
two to one per captured draft window; payload bytes are unchanged (for
H=2048, five taps, one row: 49,280 B H2D, 56 B D2H). Profile and graph paths
use the same copy helpers; Prefill context epoch upload uses the existing
metadata pointer. No pointer aliases are freed independently. This cannot
replace full draft head top-16 selection, context KV, or verifier quality
checks. CUDA13.2 sm_86 compilation and CPU byte-envelope tests succeeded;
GPU latency and output parity are unmeasured.
