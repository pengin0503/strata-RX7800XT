# KFD global KV sizing and PF64 on gfx1101

Base 30e1e14e5, Linux 7.0.0-44-generic, Ubuntu, stock headless RX 7800 XT, card1. Single runner, no HIP/ROCr runtime, tree16, shortlist 49152, PF64. The timing reports contain the exact model, draft, binary and GPU hashes. Device-wide VRAM and GTT are sampled every 50 ms and can miss transient peaks. Swap counters stayed at zero. No direct block I/O tracing was done.

## Reading the evidence

- [Previous binary](previous.json) and [grid trial](grid-trial.json) differ on r0, r2 and c3. [One-variable ablation](grid-ablation.json) changes only the row Q6_K Y grid back to 1. That reproduces all three old hashes. Plain FP16 on the corrected grid reproduces the three new hashes. The scalar control is a third result on these prompts. Never rank the binaries by the resulting change in acceptance. The new r0 repeats Japanese text and needs task evaluation.
- A separate 32-token input, raw `idle` followed by 30 copies of ` idle` plus implicit BOS, used tree, 262144, 2-bit mode, 6 outputs. The earlier wide terminal projection returned IDs 0 368 15 57522 57522 57522. The corrected final-row-only projection and scalar reference both returned 57522 six times.
- Compare [FP16 4096](fp16.json) to [adaptive 262144](adaptive.json) on **the same final binary**. These single samples test parity and memory. The adaptive runs select exact FP16. The global slab budget is 26 × (2112 × 512 + ceil(max(ctx − 2112, 0) / 64) × 4608) bytes. At 262144 this is 514894848 bytes, or 38679 exact FP16 rows. The single-shot planner counts prompt + generation budget − 1 and speculative write reserve. It can change mode when max-tokens changes. The final token does not require a cache entry.
- [Compressed runs](compressed.json) exercise real 2-bit storage on the same 256K capacity. Before used M16 with early compression and max-tokens 32. After used PF64 with max-tokens 40000 to force the full slab. EOS/EOT stopped all runs after the same four IDs. The 2111-token prompt crosses the boundary in decode. The 2132 and 2182 inputs evict one and two blocks during prefill. All answer STONE-40 instead of STONE-4057. Only the input processing times are compared. No full-length 256K prompt has been tested.
- [KL](kl.json) measures the prompt prediction and 16 forced rows across 202048 logits per row. Cases 0–5 use the six saved chat sequences. Cases 6–8 use 2060, 2110 and 2040 idle repetitions respectively. The repeated forced block includes EOT, so post-stop KL is a numerical stress test. Early compression used the pre-adaptive build. Its KL includes the change in attention arithmetic, including the cold tree output conversion. Even case 8, with no evicted group during the probe, differs. Adaptive uses the exact FP16 path for these requests. Neither result measures base-model fidelity. The three short Needle cases are separate. A null KL or hash gate in the timing JSON means unmeasured.
- The compressed stream is experimental and available only when explicitly requesting --kv-2bit. Long linear verification, tree32, --prefill16 and verify replay lack compressed stores or reads and fail before execution. The 1M layout remains covered by CPU tests.

## Reproduction

Run from the checkout root with the existing CMake builds. Keep the two GPU runs serial.

```bash
cmake --build build-kfd-native-hsaco --target glimmer_hsaco_offline
cmake --build build-kfd-native --target strata-glimmer-kfd test_kfd_wave_abcd_ports test_kfd_native_cxx23
build-kfd-native/test_kfd_wave_abcd_ports && build-kfd-native/test_kfd_native_cxx23
d=$(mktemp -d)
models="$HOME/muse-glimmer-1.5"
common=(--variant prefill64 --dflash2 tree --shortlist 49152 --include-wrap
        --model "$models/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf"
        --draft-model "$models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
python3 tools/kfd_unified_bench.py "${common[@]}" --output "$d/fp16.json"
python3 tools/kfd_unified_bench.py "${common[@]}" --ctx 262144 --kv-2bit --baseline-json "$d/fp16.json" --output "$d/adaptive.json"
```

For KL only, apply [the probe](logits.patch) to temporary copies. The probe uses the PF64 buffer size and tree16. Never use its timing. The optional forced-cold run is expected to fail the quality gate.

```bash
evidence=docs/bench-results/kfd-kv-budget-20261224
cp build-kfd-native-hsaco/hsaco/*.hsaco "$d/"
cp engine/src/kfd_native/strata_glimmer_kfd.cpp "$d/runner.cpp"
cp engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip "$d/df2.hip"
patch -d "$d" -p0 < "$evidence/logits.patch"
inc=(-Iengine/src/glimmer -Iengine/src/glimmer/hip -Iengine/src -Iengine/include -Iengine/src/kfd_native)
g++ -O3 -DNDEBUG -std=c++23 "${inc[@]}" "$d/runner.cpp" -o "$d/runner"
amdclang++ -x hip --cuda-device-only --no-gpu-bundle-output --offload-arch=gfx1101 -mno-wavefrontsize64 -mcode-object-version=5 -fno-gpu-rdc -O3 -std=c++20 -DSTRATA_ENABLE_HIP=1 -DSTRATA_WMMA_GFX11=1 -DSTRATA_NATIVE_KFD_ONLY=1 -D__HIP_PLATFORM_AMD__=1 "${inc[@]}" -o "$d/glimmer_dflash2_gfx1101.gfx1101.hsaco" "$d/df2.hip"
python3 "$evidence/replay.py" "$d"
python3 "$evidence/replay.py" "$d" --force-cold
```
