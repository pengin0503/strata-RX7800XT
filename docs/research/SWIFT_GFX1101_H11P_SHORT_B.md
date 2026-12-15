# Swift prefill: keep activation staging out of private scratch

`STRATA_PF_H11P_B_SHORT=1` is an opt-in alternative to the gfx1101 h11p
WMMA gate/up and FP32 down kernels' activation staging. The old loop
keeps each lane's four 16-byte activation vectors live across the previous
WMMA stage. LLVM can put that prefetch into private memory and load it back
before the LDS write. The candidate loads the same vectors into the same
LDS columns just before consumers need them. The barriers, weight prefetch,
input half values, K-stage sequence, WMMA arithmetic and output stores do
not change. The tradeoff is less latency hiding for the B loads.

Only the existing h11p route on gfx1101 Wave32 with at least 32,768 routed
rows (4,096 Swift tokens), an FP32 down output and an eligible
IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S product may use it. Gate/up and down
dispatch separately, using their own formats. Short, unmatched, non-h11p
and FP16-down paths retain their old kernels. It does not force a chunk
size, switch quantization or choose fused MoE.

## Evidence, not GPU throughput

Native q4_lite build, Clang 19.1.7, gfx1101 Wave32 AMDGPU ELF. The
resource and instruction counters below matched at both `-O2` and `-O3`:

| Product | Type | VGPRs, A → B | Private bytes/thread, A → B | LDS bytes/CTA, A → B |
|---|---|---:|---:|---:|
| Gate/up | IQ2_XXS | 249 → 245 | 80 → 0 | 41,476 → 41,476 |
| Gate/up | IQ2_XS | 254 → 246 | 0 → 0 | 61,968 → 45,572 |
| Gate/up | IQ2_S | 252 → 246 | 48 → 0 | 61,968 → 53,764 |
| Gate/up | IQ3_XXS | 256 → 250 | 64 → 0 | 43,536 → 39,428 |
| Gate/up | IQ3_S | 256 → 251 | 80 → 0 | 41,476 → 41,476 |
| Down | IQ2_XXS | 246 → 242 | 80 → 0 | 41,476 → 41,476 |
| Down | IQ2_XS | 251 → 243 | 0 → 0 | 61,968 → 45,572 |
| Down | IQ2_S | 249 → 243 | 48 → 0 | 61,968 → 53,764 |
| Down | IQ3_XXS | 253 → 247 | 64 → 0 | 43,536 → 39,428 |
| Down | IQ3_S | 253 → 248 | 80 → 0 | 41,476 → 41,476 |

All ten candidate kernels have zero scratch instructions and zero
VGPR/SGPR spills. The old variants already report zero register spills;
their private stack access is visible in the actual code rather than the
spill counter. Each candidate keeps 56 static WMMA instructions and
has 8 instead of 12 static 128-bit global loads. This is not a count of
physical GPU transactions or a decrease in logical B bytes. All 130
original kernel function bodies in the TU byte-match commit `30e5bd8`
under this compiler. Offline-only: no RX 7800 XT execution, timing, native
logit parity, KLD, Needle, device memory peaks or OS spill were measured.

An alternative packed down-output store halved static global store
instructions (64 narrow → 32 wide) but added 64 lane exchanges and kept
private scratch. It is not included. The short-B variant was also not
extended to outside formats with raised VGPR pressure. Shared gate/up
dense GEMMs still materialize two FP32 buffers: at Swift 8K/512, their
writes plus the SwiGLU reads are 64 MiB logical traffic per layer.
Removing that would require shared gate/up with a compatible accumulation
order and fused SwiGLU; merely caching dequantized dense weights cannot
eliminate it on a first uncached piece.

## Reproduction

- Hardware-free: `ctest --test-dir <host-build> -R '^prefill_h11p_act_stage_test$' --output-on-failure`
  covers all 128 tail lengths, 512/2,048-wide input and contiguous/gathered
  sources, including untouched LDS padding and raw half bits.
- HIP fixture: `ctest --test-dir <hip-build> -R '^hip_prefill_h11p_act_stage_parity$' --output-on-failure`
  checks the production copy helper in LDS with the same 256-thread
  layout and partial waves. Exit 77 is a skip, not physical evidence.
- Actual h11p product A/B, same q4_lite HIP build. For example:

  ```bash
  set -e
  bench=build-hip/hip_prefill_fused_iq
  for mode in 0 1; do
    env STRATA_PF_FUSED=1 STRATA_PF_F16=2 STRATA_PF_DM16=0 STRATA_PF_P1A=0 \
        STRATA_PF_MOE_FUSED_DEQUANT=1 STRATA_PF_H11P_B_SHORT="$mode" \
        "$bench" --no-ref --chunks=8192 '--only=IQ3_S / IQ3_S' \
        >"short-b-$mode.log" 2>&1
    grep 'fused output bits hash' "short-b-$mode.log"
  done
  grep -F 'strata prefill: h11p short B staging (65536 routed rows' short-b-1.log
  if grep -q 'h11p short B staging' short-b-0.log; then exit 1; fi
  diff <(grep 'fused output bits hash' short-b-0.log) <(grep 'fused output bits hash' short-b-1.log)
  ```

  `--no-ref` omits the separate small-shape reference suite, not the
  timing part's sampled reference checks. Measure the other relevant
  `--only` pairs and alternate A/B and B/A repeats. A missing marker,
  missing hash, mismatch or nonzero result is not a pass. Then repeat
  same-binary, fresh uncached Swift GGUF inference with actual 8,192-token
  prefill pieces (at least 8,193 prompt IDs) and matched tuning and flags,
  varying only `STRATA_PF_H11P_B_SHORT`. Keep h11p on and P1A/FP16 down
  off in both arms; the rest of prefill may still use other paths. Keep
  chunk/ring/residency identical. Require a reached candidate marker,
  short JA/code controls, paired prefill and TTFT, output/logit parity
  and the original quality, resource and no-spill gates.
