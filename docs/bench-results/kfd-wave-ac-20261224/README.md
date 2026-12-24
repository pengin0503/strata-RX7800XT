# KFD Wave A/C reproduction, gfx1101

Run from the repository root after building both native targets. Use the two default GGUFs identified by SHA-256 in results.json. Run one process at a time on the idle headless GPU.

```bash
r=docs/bench-results/kfd-wave-ac-20261224
grep pswp /proc/vmstat
for i in 0 1 2 3 4 5 6; do
    n=160
    if [ "$i" -ge 4 ]; then n=96; fi
    # Keep trailing newlines.
    prompt=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompts"][int(sys.argv[2])]+"@",end="")' "$r/results.json" "$i")
    for mode in on tree; do
        build-kfd-native/strata-glimmer-kfd --prefill1 --ctx 4096 --df2-shortlist 65536 --max-tokens "$n" --bench-verify16 --dflash2 "$mode" --prompt "${prompt%@}"
    done
done
grep pswp /proc/vmstat
```

The first four timings used a DFlash2 binary whose .text matched the final build (SHA-256 b8892ed95bda54508885e8093b1247175bcfb725675b092b5b0f004543d1fb45). The last three used the final binary. Each pair is a single observation. Decode excludes the first token. The 11 replays measure verification only. The pre_order fields are historical trials after isolating FFN scratch and before enforcing K order. The forced_verify trials predate the scratch fix and cannot establish a speedup. Independent checks are for replay diagnostics only.

## Separate logit probe

Apply the instrumentation to temporary copies only. Keep its extra VRAM allocation and readback out of timing runs.

```bash
d=$(mktemp -d)
cp engine/src/kfd_native/strata_glimmer_kfd.cpp "$d/runner.cpp"
cp engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip "$d/df2.hip"
patch -d "$d" -p0 < "$r/logits.patch"
g++ -O3 -DNDEBUG -std=c++23 -Iengine/src/kfd_native -Iengine/src/glimmer -Iengine/src -Iengine/include "$d/runner.cpp" -o "$d/runner"
cp build-kfd-native-hsaco/hsaco/glimmer_e2e*.hsaco "$d/"
amdclang++ -x hip --cuda-device-only --no-gpu-bundle-output --offload-arch=gfx1101 -mno-wavefrontsize64 -mcode-object-version=5 -fno-gpu-rdc -O3 -std=c++20 -DSTRATA_ENABLE_HIP=1 -DSTRATA_WMMA_GFX11=1 -DSTRATA_NATIVE_KFD_ONLY=1 -D__HIP_PLATFORM_AMD__=1 -Iengine/src/glimmer -Iengine/src/glimmer/hip -Iengine/src -Iengine/include -o "$d/glimmer_dflash2_gfx1101.gfx1101.hsaco" "$d/df2.hip"
for mode in on tree; do
    "$d/runner" --prefill1 --hsaco-dir "$d" --max-tokens 65 --dflash2 "$mode" --prompt "${prompt%@}" 2>"$d/$mode.f32"
done
```

Repeat for each prompt. Require exactly 64 × 202048 finite little-endian float32 logits per file. Compare committed rows with tools/verify_kld_gate.py compute_row_kl(linear, tree) through the first argmax disagreement inclusive. Subsequent prefixes differ. The probe excludes the first prefill prediction. This comparison measures execution drift against the same quantized model. It does not measure fidelity to an unquantized reference.
