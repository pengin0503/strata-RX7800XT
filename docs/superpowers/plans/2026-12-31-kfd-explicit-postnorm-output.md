# Post-norm precision and liveness implementation

1. Add red host checks for all supported/mixed/unknown projection types;
   ensure a packed-only output plan never changes FP16 rounding when
   the output store is removed. Compare all non-NaN half patterns plus
   F32 values near half/quantization boundaries.
2. Factor the arithmetic of the existing post-norm kernels without changing
   their ABI or numeric policy. Add explicit half-round-to-I8-only symbols
   and keep legacy symbols available.
3. Bind the new route to known row projection consumers and the exact
   resolved symbols. Preserve all verify, prefill, output-head and fallback
   routes. Opt-in only.
4. Compile affected gfx1101 HSACO and compare prior vs current old symbols;
   check new symbol ABI, Wave32, LDS and spills. Build affected KFD
   executable and run host regression tests.
