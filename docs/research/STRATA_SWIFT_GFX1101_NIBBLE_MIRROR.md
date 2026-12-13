# T1-6: Swift gate/up mirror (experimental, off by default)

This is **not** Pascal's `STRATA_EXPERT_NIBBLE=1` cache format. That path expects
a 2560×640 model and every expert resident. Swift uses 2048×512 and can have
CPU or PCIe misses. Changing the raw slot format would make prefill, slot
loans and mixed-residency dispatch unsafe.

The HIP experiment mirrors **one** chosen layer's 256 gate/up projections as
64 groups of 32 codes per row. It leaves the raw cache, down projection,
non-resident execution and prompt path alone. The verify graph addresses
the mirror by the routed expert ID at the group's original destination,
not by cache slot number. A slot swap cannot redirect a projection.
The old 80-item P and prototype kernels are excluded. The ordinary build
and CUDA target do not opt in.

## Build and compare

Use a separate build directory. Keep the Swift IQ3_XXS pack, PLE Q8, MTP
and identical launch options for both arms.

```sh
cmake -S engine -B build-mirror -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_GFX1101_NIBBLE_MIRROR=ON -DSTRATA_GFX1101_NIBBLE_PARITY=ON
cmake --build build-mirror --target swift_nibble_mirror_test iq_nibble_parity strata
ctest --test-dir build-mirror -R 'swift_nibble_mirror|iq_nibble_parity' --output-on-failure
```

1. Baseline: leave `STRATA_HIP_NIBBLE_LAYER` unset.
2. Probe: set `STRATA_HIP_NIBBLE_LAYER` to one compatible **zero-based** layer
   (0–39; IQ3_XXS, IQ3_S or IQ2_S gate/up, no Hadamard or NVFP4 tail). Use a
   single gfx1101 wave32 device with an expert cache. Leave the Pascal
   switch unset. The program rejects an unsupported selection.
3. Each enabled start checks all 256 real experts. It re-decodes every item,
   reconstructs and compares the GGUF blob, then compares quantized SwiGLU
   and final grouped outputs for paired experts with permuted destinations.
   Startup fails on disagreement. These checks are necessary but **do not**
   establish full-model bit parity or throughput.
4. Verify greedy token hashes, quality/KLD, Needle, swap counters and memory
   under the actual 15360 MiB desktop cap. Measure prefill and decode on
   Japanese and code workloads separately. Keep the experiment off absent
   passing device checks and a measured benefit.

The mirror uses **276 MiB** independently of residency, plus a temporary
16 MiB workspace budget. It is allocated before measuring room for raw
cache slots; automatic sizing may admit fewer experts. The raw IQ3_XXS
gate/up bytes are **not freed**. A future in-place implementation would
add only 80 MiB per fully converted IQ3_XXS layer, but requires separate
proof for mixed-format residency. Synthetic tests skipped without hardware
are not a device pass.
