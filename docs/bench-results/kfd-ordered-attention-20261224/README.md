# Ordered attention on RX 7800 XT

## Scope

Stock gfx1101 headless, Linux 7.0.0-44-generic. Same machine, GGUF files and runner as the [corrected FP16 reference](../kfd-kv-budget-20261224/fp16.json). Base is 30e1e14e5 **plus** the uncommitted KV and Q6_K fixes. PF64 prefill, 49152 shortlist, greedy tree16, 4096 context except case 5 at 8192. No HIP or ROCr runtime. The runner uses chat EOS/EOT termination and excludes the first prediction from the Decode count. Timings exclude startup and model loading.

## Implementation

Process the committed K/V prefix separately from the masked suffix. Break the ring into contiguous segments. Compute eight independent QK scores and load the corresponding V vectors before applying the original online softmax recurrence in key order. Exactly one exponential is needed for two finite scores because subtracting their maximum makes one exponent zero. Preserve the original base conversion, underflow cutoffs, lane reduction and output packing. A nonfinite draft dot now skips its own physical slot and advances, avoiding a repeated read of the same invalid key.

The new scheduling hides latency. It does not reduce the number of committed K/V elements required per query or establish a bandwidth record. Compiler metadata shows 35 → 95 VGPR for tree attention and 27 → 60 for draft attention, both with 0 B private scratch and 0 B LDS. Check occupancy before increasing tile size. No prompt, token ID or model name selects the optimization.

## Measurements

[Individual runs, token IDs and hashes](runs.json) use case ID followed by repeat letter. Case 1 ends mid-line at 80 tokens and is only a timing test. Case 3 gives the same input a budget of 160 and correctly returns the four requested lines. Case 4 returns just the Python function with zero-denominator handling. Case 5 answers the final record number and branch correctly. The pre-existing failure on case 0 remains STONE-40 instead of STONE-4057. Case 2 is a truncated short generation control.

| Case | Prompt tokens | Decode tokens | Previous tok/s | Ordered tok/s | Split-K trial tok/s |
|---|---:|---:|---:|---:|---:|
| 3 Japanese transcription | 2060 | 88 | 88.73 | 141.51 | 179.34 |
| 4 Python edit | 1840 | 23 | 99.22 | 145.63 | 189.82 |
| 5 Record lookup | 4483 | 9 | 32.47 | 54.48 | 72.72 |

These single-case timings depend heavily on draft acceptance. Transcription averages 11.0 committed tokens per round. Its total prefill + decode time was 5379.58 → 5027.08 ms. Lookup was 10147.27 → 10044.40 ms. Compare [unified results](unified.json) for less copy-heavy traffic. The device-wide sampling interval was 50 ms. OS swap counters did not change. No block I/O trace was collected.

The 4K unified run matched all 14 output hashes. Fixed-length decode (512 tokens) went from 117.234 to 120.539 tok/s and chat (359 tokens) from 85.376 to 88.612 tok/s. Short Needle 3/3, peak VRAM 15247.21 MiB of 15872 MiB, no OS swap. The parity guard passed with KL from the separate full-vocabulary probe.

- **base** uses the previous one-key-at-a-time loop.
- **t8** is the 8-key ordered implementation with two exponentials. Cases 0–2 include reverse-order repeats versus base.
- **one** tests the single exponential. **final** also restores the general mask width guard and checks the tile size at compile time. All output IDs must match base.
- **s4** splits each prefix across four waves, merges partial maxima, denominators and weighted sums in LDS, then consumes the suffix. It uses the two-exponential implementation. It is a separate experiment because this changes the reduction order. Never mix the experimental 128-thread host launches with the normal 32-thread kernels.

[Full-vocabulary KL](kl.json) uses an instrumented model head, separate from timings. Cases 0–5 are six previous chat sequences. Cases 6–8 are timing cases 0–2. Case 6 includes forced post-EOT rows as a numerical stress test. Cases 7 and 8 use the first 16 actual baseline IDs. Each includes the prompt prediction plus 16 forced successors. All 153 rows are identical to base for final. Split-K matches 153 argmaxes but only nine exact rows, peak KL 0.003740972. No task-quality improvement is inferred from parity. These checks do not cover the experimental compressed global attention kernel.

## Reproduce

Use the ordered-attention source and existing build configuration. From the subsequent Split-K tree, first apply the [ordered reference patch](../kfd-split-attention-20261224/ref.patch) with `patch -d "$dir" -p1` to each temporary directory after copying the four source files and before applying the variant patch. Run GPU programs serially. This builds independent copies so rebuilding production is unnecessary. The patch files transform final sources to the indicated variant. For KL, add the instrumentation to each temporary copy before compilation. The probe assumes PF64 and tree16.

```bash
set -eu
e=docs/bench-results/kfd-ordered-attention-20261224
tmp=$(mktemp -d)
for variant in base final s4; do
  dir="$tmp/$variant"
  mkdir -p "$dir/engine/src/"{glimmer/hip,kfd_native}
  cp engine/src/glimmer/hip/{glimmer_dflash2_gfx1101.hip,glimmer_verify_w2_gfx1101.hpp} "$dir/engine/src/glimmer/hip/"
  cp engine/src/kfd_native/{strata_glimmer_kfd.cpp,kfd_df2_speculative.hpp} "$dir/engine/src/kfd_native/"
  if test "$variant" != final; then patch -d "$dir" -p1 < "$e/$variant.patch"; fi
  cp "$dir"/engine/src/glimmer/hip/glimmer_verify_w2_gfx1101.hpp "$dir/"
  cp "$dir"/engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip "$dir/df2.hip"
  cp "$dir"/engine/src/kfd_native/kfd_df2_speculative.hpp "$dir/"
  cp "$dir"/engine/src/kfd_native/strata_glimmer_kfd.cpp "$dir/runner.cpp"
  if test "${PROBE:-0}" = 1; then patch -d "$dir" -p0 < "$e/logits.patch"; fi
  cp build-kfd-native-hsaco/hsaco/*.hsaco "$dir/"
  inc=(-Iengine/src/glimmer -Iengine/src/glimmer/hip -Iengine/src -Iengine/include -Iengine/src/kfd_native)
  g++ -O3 -DNDEBUG -std=c++23 "${inc[@]}" "$dir/runner.cpp" -o "$dir/runner"
  amdclang++ -x hip --cuda-device-only --no-gpu-bundle-output --offload-arch=gfx1101 -mno-wavefrontsize64 -mcode-object-version=5 -fno-gpu-rdc -O3 -std=c++20 -DSTRATA_ENABLE_HIP=1 -DSTRATA_WMMA_GFX11=1 -DSTRATA_NATIVE_KFD_ONLY=1 -D__HIP_PLATFORM_AMD__=1 "${inc[@]}" -o "$dir/glimmer_dflash2_gfx1101.gfx1101.hsaco" "$dir/df2.hip"
done
if test "${PROBE:-0}" = 1; then
  python3 "$e/compare.py" "$tmp/final" --reference-probe "$tmp/base"
  python3 "$e/compare.py" "$tmp/s4" --reference-probe "$tmp/base"  # expected nonzero for inexact rows
else
  for variant in base final s4; do python3 "$e/compare.py" "$tmp/$variant"; done
fi
```
