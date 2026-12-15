# Swift PLE: same-size Q8_0 precision recovery

Status: implemented **opt-in artifact build**; source fidelity and CPU reader
tested, not model quality or physical RX 7800 XT speed. All first targets and
runtime parity/KLD/needle/stability/no-spill gates remain unchanged.

## What changed

`terminal/tools/ple_fp8_pack.py --format q8_0-fit` converts an **unscaled BF16**
safetensors PLE table into ordinary GGUF Q8_0. It does not fit already-quantized
weights or change the runtime, hash routing, selected rows, SSD cache policy,
draft, LoRA or sampler. The original FP8 command remains the default;
`--format q8_0` is the paired conventional max/127 control.

For each independent 32-value block, keep the max/127 control as a candidate.
Try scale starts around max/127, round codes against the *stored* FP16 scale,
and alternate nearest saturated codes with the fixed-code least-squares
solution `d = Σ(x·q)/Σ(q²)`. Score FP16 scale + actual int8 codes in FP64,
retaining the control on exact ties. This bounds weight reconstruction SSE
by the control's SSE per block, not projected error or task performance.
No additional bytes, floating-point operations or branch are added to inference.

Compared with storing all 40.96 GB of BF16 values, it is possible to put back
some of the precision without doubling row size or bandwidth. A model-side
importance weighting or escape table could reduce other errors, but was not
accepted without real activations or a comparable fixed-byte reader. An
aggressively smaller single-start search recovered only 3.8% of PLE SSE on
the development panel, versus 15.7% with this fit. The fit is more expensive
**offline** (roughly 0.27 s vs 0.011 s for one 1 MiB source head sample, on
the Dot CPU); do not repack on launch or extrapolate this to a GPU result.

The pinned Swift GGUF hash extent is 160,003,086 rows at width 128; the
safetensors allocate 160,003,584 rows. When explicitly given the matching
`--target-gguf`, the packer validates the contiguous head ranges and removes
only the 498 rows beyond the hash extent (these allocated rows are **not**
zero). Interior rows are neither moved nor dropped. Without the option all
source rows are kept. With it the control and fit both have exactly the
published sidecar's size: 4 KiB aligned header + 160,003,086 × 136 bytes =
**21,760,423,792 bytes**. Compare only with the matching native model. The
output is streamed in at most 1 MiB raw chunks, written atomically once;
existing output is not reused as a scratch file.

## Source fidelity

Reference: [OS-Software Swift Heretic BF16, fixed revision
957ef262b83d3512d6b193741c1046c667105d21](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic/tree/957ef262b83d3512d6b193741c1046c667105d21).
Published comparator: [strata-engine PLE Q8_0, fixed revision
7075570aadec5c33168c9295521d032bc2b83c48](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/blob/7075570aadec5c33168c9295521d032bc2b83c48/Qwen4-35B-A3B-PLE-Q8_0.gguf).
Matching trunk hash metadata:
[Swift GSQ-RCO IQ3_XXS 6e756eda6a…](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/tree/6e756eda6afacf513878395e435ba72364288f1d).
All tensor shapes came from headers; only bounded HTTP 206 ranges and headers
were read, no full model or full sidecar written. The comparison is numeric,
not a claim of bit-identical upstream quantizer implementation.

| Panels (64 rows each) | Rows / blocks | Published SSE | Max/127 SSE | Fitted SSE | vs. published |
|---|---:|---:|---:|---:|---:|
| Development, shard 0 × 4 | 256 / 1,024 | 0.05705680 | 0.05715081 | 0.04820311 | −15.52% |
| Held-out shards 5, 63, 79, 127 | 256 / 1,024 | 0.05685143 | 0.05692598 | 0.04780433 | −15.91% |
| Combined | 512 / 2,048 | 0.11390823 | 0.11407678 | 0.09600744 | **−15.72%** |

1,874 blocks improved / 174 unchanged / 0 worsened versus the published
sidecar in these panels; all eight panels improved. BF16 RNE of the decoded
values retained a **15.68%** total input SSE reduction on the same rows.
On real BF16 head and HC weights used only as independent encoder checks,
sampled head SSE vs max/127 decreased 14.76%, HC up 11.05%.
Synthetic projected MSE also decreased for sampled PLE rows for Gaussian,
feature-weighted Laplace and correlated probes; an HC up projection argmax
agreement *fell* 42/43→41/43 in one probe despite better MSE. Do not infer
full-model KLD, Japanese/coding correctness, long-context recall, or
intelligence from these reconstruction numbers.

### Reproducible panel addresses

Read exactly 16,384 bytes (`64 × 128 × 2`) at each source file offset below.
From the pinned published Q8 GGUF read exactly 8,704 bytes at
`4096 + 136 × table_row`. Compute SSE after little-endian FP16 scale times
the int8 values; compare the actual serialized bytes of
`terminal.tools.ple_q8_fit.encode_bf16_q8_0(raw, fit=True/False)`.

| Source safetensors shard suffix | n-gram shard | Source byte offset | Published table row |
|---|---:|---:|---:|
| 00001-of-00033 | 0 | 1936 | 0 |
| 00001-of-00033 | 0 | 64003216 | 250005 |
| 00001-of-00033 | 0 | 160005520 | 625014 |
| 00001-of-00033 | 0 | 319992720 | 1249964 |
| 00001-of-00033 | 5 | 2346721168 | 6666816 |
| 00006-of-00033 | 63 | 1066692512 | 79168440 |
| 00007-of-00033 | 79 | 2346721184 | 99168888 |
| 00011-of-00033 | 127 | 2346720552 | 159170232 |

Expected SHA-256 of the concatenated fitted payload in table order:
`ad465c41b10e8499a310515ad3c4380df900eb51008dd24b42ed602ae10ebc3c`.
The existing q4_lite C++ `PleTable` opens the two 512-row test outputs as
Q8_0, and `gather_batch` in Direct and Mmap each returned 65,536 FP32 values
bit-exact with the decoded emitted payload per arm (no /dev/kfd on the host).
Use `python3 -m unittest terminal.tools.test_ple_q8_fit` for synthetic CLI
checks including fallback control, shape/order, original FP8 compatibility,
and refusal without replacing output when data is invalid.

## Run it without replacing the baseline

```sh
python3 terminal/tools/ple_fp8_pack.py \
  --model /PATH/TO/MATCHING-BF16-CHECKPOINT-DIR \
  --target-gguf /PATH/TO/SWIFT-00001-of-00002.gguf \
  --format q8_0-fit --out /NEW/PATH/Swift-PLE-Q8_0-fit.gguf
```

This is a separate, explicitly requested ~20.27 GiB artifact build; existing
sessions and PLE/CP2 bindings stay on the old table. Use the new file only via
the existing `--ple-gguf` option with `--ple-io direct`. Before adoption, use
the measured Swift configuration and paired source/ordinary Q8/fit controls;
evaluate held-out Japanese, code, and long-context tasks along with TTFT,
decode, KLD to the chosen high-precision target, peak memory and zero swap,
keeping the engine's separate numeric fidelity gates intact.
