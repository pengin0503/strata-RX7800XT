# Swift: read HC Up in its original compressed form

The [R8 inventory](SWIFT_ROOFLINE_R8_2026_12_16.md) puts ordinary Swift
decode at 2,540,904,448 B/token of logical projection work under a
one-pass-per-matrix assumption. With 624 GB/s nominal GDDR bandwidth,
260 tok/s has a budget of 2,400,000,000 B/token. These are not measured
DRAM bytes or end-to-end speed.

## An exact single-row consumer, not the previous HC int8 dot

The 40 native Swift layers have 80 HC Up matrices, each 8,192
output rows × 256 inputs. For each 32 inputs, the GGUF stores an FP16
scale and 32 signed codes. The trial lays out all signed bytes in row
order followed by one little-endian FP16 scale per block. The consumer
reconstructs the pack's BF16 rounded-to-nearest-even operand before
the original FP32 multiply-accumulate. It does not quantize the
activation, factor the scale outside the dot or change the reduction.
Those shortcuts would not preserve the old FP32 result.

For each candidate, the original GGUF source is checked against every
bit of the already loaded canonical BF16 matrix. This compares against
the **live pack**, not an asset name or a different pack on disk.
Unknown type/shape, a missing or duplicate layer role, a nonfinite
scale, a single wrong BF16 value or an allocation/upload failure leaves
the trial inactive. No exact pointer is published before the entire
80-matrix slab succeeds. Unsupported consumers keep their canonical
weights. The default path does not allocate the slab.

| Scoped T=1 model, 80 Up matrices | Baseline | Candidate |
|---|---:|---:|
| Logical weight payload once per Up | 4,194,304 B | 2,228,224 B |
| Up weight payload per pass | 335,544,320 B | 178,257,920 B |
| All projection payload, R8 model | 2,540,904,448 B | 2,383,618,048 B |

This **initial trial lowers the Up read payload by 46.875%, not VRAM**.
It adds a 170 MiB resident slab while preserving the 320 MiB BF16 set.
Startup reads back 320 MiB of canonical data once and uploads the exact
170 MiB slab; the trial reuses a bounded host buffer per matrix. No
global BF16 reconstruction is materialized during the selected decode
launch. Actual reuse, transactions, added instructions, occupancy, or
displaced hot experts can make a payload win a wall-time loss. Even the
new one-pass total requires about 619.74 GB/s at 260 tok/s, before other
traffic or work. This does not achieve 260 tok/s.

In the gfx1101 T1 object, the lane's Up weight loads are eight 64-bit
code loads plus one 32-bit scale load instead of eight 128-bit weight
loads. Four quad broadcasts distribute the scale pairs. The compiled
candidate uses 74 instead of 54 VGPRs, 33 SGPRs and 1,332 B LDS, with
no scratch or spills. This is evidence of a changed kernel and a real
resource tradeoff, not evidence of a speedup.

## How to challenge it

On the [Swift A/B](../SWIFT_Q4LITE_AB.md) pinned assets and gfx1101
ROCm build, use the standalone runner with
`--arm hc-up-exact-q8 --decode-wall-receipt --expert-cache-slots N`.
Choose one fixed per-layer slot count that fits **both** arms under the
same observed device cap. The commands use true T=1; reject missing or
duplicate compressed-slab and launch receipts, a change in expert
placement, different output IDs or sampled committed logits. This arm
is not on the speculative or automatic deployment path. Compare short
and 32K+long continuation separately. Include the actual bandwidth,
startup impact and process total, not only the native round metric.
There is no RX 7800 XT timing, GPU parity or quality result in this
change. No automatic promotion.

The host test independently checks all 16,252,928 finite scale/code
combinations against integer nearest-even, including signed zeros, and
rejects the 2,048 nonfinite scales. It checks alignment/shape metadata,
the planar order and a late mismatch without publishing a partial image.
The native synthetic parity fixture addresses the full activation and
mixed output with the two actual device kernels. Run it on gfx1101,
using `ctest -R hc_up_exact_q8_parity`,
then measure the original Swift model and gate quality at matched
context and budget. Do not combine this trial with the older lossy
HC Q8/REQ8 flags. The next storage change should reclaim the canonical
allocation only after all prefill, speculative and diagnostics
readers have a proven exact fallback lifetime.
