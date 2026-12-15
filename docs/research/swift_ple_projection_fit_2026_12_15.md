# Swift PLE: guard precision recovery through K and V projections

**Opt-in encoder, same on-disk Q8_0 shape and bytes.** Not a speed, KLD, task
accuracy, or end-to-end quality result. The prior
[weight-only Q8_0 fit](swift_ple_q8_fit_2026_12_15.md) remains unchanged.

## Difference from fitting only the weights

Swift puts 16 n-gram rows next to one another to form the layer-1 PLE input.
Both the key projection (8192 × 2048) and value projection (2048 × 2048)
consume that input before normalization, gates and history. A smaller BF16
weight reconstruction error can still produce a larger projected error.
This was observed even with the same scale search and byte budget.

The packer now offers `--format q8_0-project-fit --target-gguf PATH`. Read
the matching checkpoint's BF16 K/V matrices in bounded chunks and derive
a Gram matrix `G_h = W_h.T @ W_h` separately for each projection and input
head, where `W_h` is the projection's slice for that head. The model GGUF
head offsets, vocab sizes, and hash multipliers must match the source
safetensors' arrays exactly. These are verified before writing. Do not
calibrate against an unrelated trunk, old FP8 table, or GGUF quantized K/V.

From an existing fitted row, try nearby representable scales one 32-value
block at a time. Accept a candidate only when it improves raw squared error
and increases neither whole-head projected squared error. The projected
difference from changing the block by `δ` is `2·(G_h e)·δ + δᵀ G_h δ`,
where `e` is the whole head's current reconstruction residual. Recheck the
finished serialized row in both the FP32 and BF16-RNE input images, falling
back to the previous fit if any of the six raw/K/V metrics increases.

For a token with selected row errors `e_h`, the source projection error
satisfies `||Σ W_h e_h||₂ ≤ Σ ||W_h e_h||₂`. The individual head guards
therefore tighten or preserve this **upper bound**, irrespective of which
other rows the hash selected. They do **not** guarantee that a particular
output coordinate improves or that cancellation across heads survives.
The runtime's quantized key, Q8_1/F16 or BF16x2 input images, nonlinear
post-processing, long-context reasoning and final logits are not covered
by the source-precision bound. Inference itself is unchanged.

With the matching Swift model geometry, both fits emit
**21,760,423,792 bytes** (136 bytes/row, same 4 KiB alignment). The additional
work is done once, offline: on one Dot CPU thread a repeated 1 MiB panel took
180 ms median (155–274) for the previous fit and 403 ms (367–424) for the
projection fit, excluding Gram construction and file I/O. This is not an
actual repack or inference timing. No giant test artifact was emitted.

## Held-out result

Inputs: fixed [Swift Heretic BF16 revision 957ef262b8…](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic/tree/957ef262b83d3512d6b193741c1046c667105d21).
Use only a subset of real K/V output channels as the Gram, and a **disjoint**
subset to assess how it generalizes. Export uses all source projection
channels; the sampled experiment does not run a full repack. Fit settings
were chosen on the prior small panels; the following 384 PLE rows in six
new shards were held out entirely. All fetched weights were small,
validated HTTP 206 slices. No task responses or test labels were used.

| Held-out 384 real rows | Previous fit SSE | Guarded fit SSE | Reduction |
|---|---:|---:|---:|
| FP32 decoded input | .07223578 | .07118981 | 1.45% |
| FP32 → calibration output K / V | .01229369 / .01627058 | .01182821 / .01569848 | 3.79% / 3.52% |
| FP32 → disjoint output K / V | .01284529 / .01635749 | .01257650 / .01612117 | 2.09% / 1.44% |
| BF16 input image | .07913161 | .07728014 | 2.34% |
| BF16 image → calibration K / V | .01344204 / .01777907 | .01285784 / .01700663 | 4.35% / 4.35% |
| BF16 image → disjoint K / V | .01403202 / .01784423 | .01363654 / .01742913 | 2.82% / 2.33% |

143 of these rows changed. No calibration row regressed for any of the six
guarded metrics. The wider search with *no projection guard* reduced raw
SSE by 3.20% but worsened the calibrated FP32 K or V on 94 and 87 rows,
respectively. Using single-code nudges with an allowed raw error increase
was worse under held-out projection channels (V aggregate up to +11%),
so that option was discarded. The chosen guard is tighter, but still had
44 / 54 individual K / V increases on the disjoint FP32 channels, and 39 /
39 through the BF16 image; aggregate improvements do not hide them.

### Reproduce the panel

Read 128 output rows (524,288 bytes) each from K or V of
`model-00032-of-00033.safetensors`. Tensor offsets are 2112292664 (K) and
2145863480 (V); each output row is 4096 bytes. Calibration row starts:
K 512,2560,4608,6656 and V 128,640,1152,1664. Disjoint starts:
K 1024,3072,5120,7168 and V 256,768,1280,1792. Use the same BF16 decoder
as for the embedding slices. Concatenate the four calibration ranges for
each Gram; use the four other ranges only for direct SSE comparison.

| BF16 safetensors suffix | n-gram shard | Byte offset (16,384 B) | Table row | Head |
|---|---:|---:|---:|---:|
| 00001-of-00033 | 11 | 1097169296 | 14286034 | 1 |
| 00002-of-00033 | 23 | 3657226656 | 29286370 | 2 |
| 00004-of-00033 | 44 | 2697205152 | 55536958 | 5 |
| 00006-of-00033 | 61 | 457154976 | 76787434 | 7 |
| 00009-of-00033 | 96 | 2697205160 | 120538414 | 12 |
| 00010-of-00033 | 115 | 2377197992 | 144288946 | 14 |

Call `terminal.tools.ple_q8_fit.projection_grams` and
`encode_projected_q8_0(raw, key_gram[head], value_gram[head])`.
Reference SHA-256 of fitted payloads in the table order:
`b9e31ef67934fb25217ee889a40513d3cada03e4740f630ad7e9e3c4d4f48f42`.
The source hash arrays are BF16 checkpoint's I64 tensors at 81472–81751
in `model-00033-of-00033.safetensors` (SHA-256
`30e297278d41eea21176007a145341867bce6a3aa41087e2eaeef905a58d406b`);
they agree with the pinned model GGUF's 160,003,086-row hash extent.

Run synthetic edge/CLI tests with
`python3 -m unittest terminal.tools.test_ple_q8_fit`, including cross-shard
head transition, FP32/BF16 guards, matching source/target hash tables, and
preservation of an existing artifact on failure. A test-only mutation zeroing
the key Gram was detected by the K-error assertion. On a 1024-row CPU
fixture the production q4_lite C++ Direct/Mmap readers decoded both arms
exactly (131,072 FP32 values each), including 384 real rows and zero padding
for the other heads. This verifies the binary artifact contract, not model
outputs.

## Adoption boundary

```sh
python3 terminal/tools/ple_fp8_pack.py --model /MATCHING/BF16-CHECKPOINT \
  --target-gguf /MATCHING/SWIFT-00001-of-00002.gguf \
  --format q8_0-project-fit --out /NEW/PATH/Swift-PLE-Q8_0-project-fit.gguf
```

Compare against the existing fitted and published sidecars, using the same
engine/model/PLE I/O, prompt/seed/reasoning settings and the user-approved
quality corpus. Use the [paired task report](../TASK_QUALITY_PAIRED.md) for
domain gains and losses, independent of KLD/needle/no-spill runtime fidelity
gates. No scores were produced here and none of those gates were modified.
