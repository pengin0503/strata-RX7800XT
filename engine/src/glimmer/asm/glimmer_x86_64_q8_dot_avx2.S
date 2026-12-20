#if defined(__x86_64__) && !defined(_WIN32)

.intel_syntax noprefix
.text

// ============================================================================
// Constants (RIP-relative, PIC-safe)
// ============================================================================
.section .rodata
.align 16
.Lconst_abs_mask:
    .long 0x7FFFFFFF
.Lconst_exp_mask:
    .long 0x7F800000
.Lconst_neg127:
    .float -127.0
.Lconst_pos127:
    .float 127.0
.Lconst_one:
    .float 1.0
.Lconst_inv127:
    .float 0.007874015748031496  // 1.0f / 127.0f
.Lconst_fp16_max:
    .float 65504.0
.Lconst_fp16_neg_max:
    .float -65504.0

.text

// ============================================================================
// extern "C" float glimmer_asm_q8_0_q8_1_dot_avx2(
//     const void* w_q8_0,   // rdi: stride 34B (fp16 d @ +0, int8 qs[32] @ +2)
//     const void* x_q8_1,   // rsi: stride 36B (fp16 d @ +0, fp16 s @ +2, int8 qs[32] @ +4)
//     size_t      n_blocks  // rdx
// );
//
// Pure AVX2 + F16C + FMA signed x signed int8 dot product:
//   |w| via vpsignb(w, w), sign-adjusted x via vpsignb(x, w),
//   pairwise uint8*int8->int16 via vpmaddubsw,
//   horizontal pair int16->int32 via vpmaddwd with all-1s int16 vector.
// Works on both Intel Xeon and AMD Zen 4/5 without AVX-VNNI.
// Note: requires x.qs in [-127, 127] (guaranteed by Q8_1 quantizer).
// ============================================================================
.globl glimmer_asm_q8_0_q8_1_dot_avx2
.type  glimmer_asm_q8_0_q8_1_dot_avx2, @function
.align 16
glimmer_asm_q8_0_q8_1_dot_avx2:
    vxorps  ymm0, ymm0, ymm0          // acc0 = 0
    test    rdx, rdx
    jz      .Ldot_return_zero

    vxorps  ymm6, ymm6, ymm6          // acc1 = 0
    vpcmpeqw ymm7, ymm7, ymm7         // all 0xFFFF (-1 in int16)
    vpabsw  ymm7, ymm7                // all 0x0001 (+1 in int16)

    // Main loop unrolled 2x for lower FMA latency
    cmp     rdx, 2
    jb      .Ldot_tail

.align 16
.Ldot_loop2:
    // --- Block 0 ---
    movzx   eax, word ptr [rdi]       // w0.d (fp16)
    movzx   ecx, word ptr [rsi]       // x0.d (fp16)
    vmovdqu ymm1, ymmword ptr [rdi + 2]
    vmovdqu ymm2, ymmword ptr [rsi + 4]

    vmovd   xmm4, eax
    vpinsrw xmm4, xmm4, ecx, 1
    vcvtph2ps xmm4, xmm4              // [d_w0, d_x0, ...]
    vshufps xmm5, xmm4, xmm4, 0x55    // [d_x0, ...]
    vmulss  xmm4, xmm4, xmm5          // d_w0 * d_x0
    vbroadcastss ymm4, xmm4

    vpsignb ymm3, ymm1, ymm1          // |w0| (uint8 in [0..128])
    vpsignb ymm1, ymm2, ymm1          // sign(w0) * x0 (int8 in [-127..127])
    vpmaddubsw ymm3, ymm3, ymm1       // 16x int16
    vpmaddwd ymm3, ymm3, ymm7         // 8x int32
    vcvtdq2ps ymm3, ymm3              // 8x float32
    vfmadd231ps ymm0, ymm3, ymm4

    // --- Block 1 ---
    movzx   eax, word ptr [rdi + 34]  // w1.d (fp16)
    movzx   ecx, word ptr [rsi + 36]  // x1.d (fp16)
    vmovdqu ymm1, ymmword ptr [rdi + 36]
    vmovdqu ymm2, ymmword ptr [rsi + 40]

    vmovd   xmm4, eax
    vpinsrw xmm4, xmm4, ecx, 1
    vcvtph2ps xmm4, xmm4              // [d_w1, d_x1, ...]
    vshufps xmm5, xmm4, xmm4, 0x55    // [d_x1, ...]
    vmulss  xmm4, xmm4, xmm5          // d_w1 * d_x1
    vbroadcastss ymm4, xmm4

    vpsignb ymm3, ymm1, ymm1          // |w1|
    vpsignb ymm1, ymm2, ymm1          // sign(w1) * x1
    vpmaddubsw ymm3, ymm3, ymm1
    vpmaddwd ymm3, ymm3, ymm7
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm6, ymm3, ymm4

    add     rdi, 68                   // 2 * 34
    add     rsi, 72                   // 2 * 36
    sub     rdx, 2
    cmp     rdx, 2
    jae     .Ldot_loop2

    vaddps  ymm0, ymm0, ymm6

.Ldot_tail:
    test    rdx, rdx
    jz      .Ldot_hsum

    movzx   eax, word ptr [rdi]       // w.d (fp16)
    movzx   ecx, word ptr [rsi]       // x.d (fp16)
    vmovdqu ymm1, ymmword ptr [rdi + 2]
    vmovdqu ymm2, ymmword ptr [rsi + 4]

    vmovd   xmm4, eax
    vpinsrw xmm4, xmm4, ecx, 1
    vcvtph2ps xmm4, xmm4
    vshufps xmm5, xmm4, xmm4, 0x55
    vmulss  xmm4, xmm4, xmm5
    vbroadcastss ymm4, xmm4

    vpsignb ymm3, ymm1, ymm1
    vpsignb ymm1, ymm2, ymm1
    vpmaddubsw ymm3, ymm3, ymm1
    vpmaddwd ymm3, ymm3, ymm7
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm0, ymm3, ymm4

.Ldot_hsum:
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x55
    vaddss  xmm0, xmm0, xmm1
    vzeroupper
    ret

.Ldot_return_zero:
    vzeroupper
    ret
.size glimmer_asm_q8_0_q8_1_dot_avx2, .-glimmer_asm_q8_0_q8_1_dot_avx2

// ============================================================================
// extern "C" void glimmer_asm_quantize_q8_1_row_avx2(
//     const float* src,       // rdi: n_blocks * 32 floats
//     void*        dst_q8_1,  // rsi: stride 36B (fp16 d @ +0, fp16 s @ +2, int8 qs[32] @ +4)
//     size_t       n_blocks   // rdx
// );
//
// Quantizes float32 row into 36-byte BlockQ8_1 blocks matching
// strata::glimmer::q8_fast::BlockQ8_1:
//   - Branchless NaN/Inf -> 0.0f sanitization
//   - AVX2 absmax -> d_raw = min(amax / 127.0f, 65504.0f) -> fp16 d_bits
//   - Branchless inv_d = (d_q > 0) ? (1.0f / d_q) : 0.0f
//   - Clamped [-127, 127] RNE int8 quantization + order-preserving pack
//   - Block sum s = clamp(d_q * sum(qs), -65504, 65504) -> fp16 s_bits
// ============================================================================
.globl glimmer_asm_quantize_q8_1_row_avx2
.type  glimmer_asm_quantize_q8_1_row_avx2, @function
.align 16
glimmer_asm_quantize_q8_1_row_avx2:
    test    rdx, rdx
    jz      .Lquant_done

    vbroadcastss ymm8,  dword ptr [rip + .Lconst_abs_mask]
    vbroadcastss ymm9,  dword ptr [rip + .Lconst_exp_mask]
    vbroadcastss ymm10, dword ptr [rip + .Lconst_neg127]
    vbroadcastss ymm11, dword ptr [rip + .Lconst_pos127]
    vmovss       xmm12, dword ptr [rip + .Lconst_one]
    vmovss       xmm13, dword ptr [rip + .Lconst_inv127]
    vmovss       xmm14, dword ptr [rip + .Lconst_fp16_max]
    vmovss       xmm15, dword ptr [rip + .Lconst_fp16_neg_max]

.align 16
.Lquant_loop:
    // Load 32 floats
    vmovups ymm0, ymmword ptr [rdi + 0]
    vmovups ymm1, ymmword ptr [rdi + 32]
    vmovups ymm2, ymmword ptr [rdi + 64]
    vmovups ymm3, ymmword ptr [rdi + 96]

    // Sanitize NaN/Inf -> 0.0f and compute |v_i|
    vandps  ymm4, ymm0, ymm8          // |v0|
    vcmpps  ymm5, ymm4, ymm9, 17      // |v0| < Inf (_CMP_LT_OQ)
    vandps  ymm0, ymm0, ymm5
    vandps  ymm4, ymm4, ymm5          // sanitized |v0|

    vandps  ymm6, ymm1, ymm8          // |v1|
    vcmpps  ymm5, ymm6, ymm9, 17
    vandps  ymm1, ymm1, ymm5
    vandps  ymm6, ymm6, ymm5
    vmaxps  ymm4, ymm4, ymm6          // max(|v0|, |v1|)

    vandps  ymm6, ymm2, ymm8          // |v2|
    vcmpps  ymm5, ymm6, ymm9, 17
    vandps  ymm2, ymm2, ymm5
    vandps  ymm6, ymm6, ymm5
    vmaxps  ymm4, ymm4, ymm6

    vandps  ymm6, ymm3, ymm8          // |v3|
    vcmpps  ymm5, ymm6, ymm9, 17
    vandps  ymm3, ymm3, ymm5
    vandps  ymm6, ymm6, ymm5
    vmaxps  ymm4, ymm4, ymm6

    // Horizontal max -> xmm4[0]
    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vmovhlps xmm5, xmm4, xmm4
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x55
    vmaxss  xmm4, xmm4, xmm5          // amax

    // d_raw = min(amax * (1.0f / 127.0f), 65504.0f)
    vmulss  xmm4, xmm4, xmm13
    vminss  xmm4, xmm4, xmm14

    // Round d_raw -> fp16 (RNE) and store d_bits
    vcvtps2ph xmm5, xmm4, 0
    vpextrw word ptr [rsi], xmm5, 0

    // Reconstruct d_q = fp16_to_fp32(d_bits)
    vcvtph2ps xmm5, xmm5              // xmm5[0] = d_q

    // Branchless inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f
    vxorps  xmm6, xmm6, xmm6
    vcmpss  xmm7, xmm5, xmm6, 14      // _CMP_GT_OQ
    vdivss  xmm6, xmm12, xmm5
    vandps  xmm6, xmm6, xmm7
    vbroadcastss ymm6, xmm6

    // Scale, clamp to [-127, 127], round-to-nearest-even to int32
    vmulps  ymm0, ymm0, ymm6
    vmaxps  ymm0, ymm0, ymm10
    vminps  ymm0, ymm0, ymm11
    vcvtps2dq ymm0, ymm0

    vmulps  ymm1, ymm1, ymm6
    vmaxps  ymm1, ymm1, ymm10
    vminps  ymm1, ymm1, ymm11
    vcvtps2dq ymm1, ymm1

    vmulps  ymm2, ymm2, ymm6
    vmaxps  ymm2, ymm2, ymm10
    vminps  ymm2, ymm2, ymm11
    vcvtps2dq ymm2, ymm2

    vmulps  ymm3, ymm3, ymm6
    vmaxps  ymm3, ymm3, ymm10
    vminps  ymm3, ymm3, ymm11
    vcvtps2dq ymm3, ymm3

    // Horizontal int32 sum of all 32 quantized values
    vpaddd  ymm4, ymm0, ymm1
    vpaddd  ymm7, ymm2, ymm3
    vpaddd  ymm4, ymm4, ymm7
    vextracti128 xmm7, ymm4, 1
    vpaddd  xmm4, xmm4, xmm7
    vpshufd xmm7, xmm4, 0x4E          // (1,0,3,2)
    vpaddd  xmm4, xmm4, xmm7
    vpshufd xmm7, xmm4, 0xB1          // (2,3,0,1)
    vpaddd  xmm4, xmm4, xmm7
    vcvtdq2ps xmm4, xmm4              // float(sum_qs) in xmm4[0]

    // s = clamp(d_q * float(sum_qs), -65504.0f, 65504.0f) -> fp16 s_bits
    vmulss  xmm4, xmm5, xmm4
    vmaxss  xmm4, xmm4, xmm15
    vminss  xmm4, xmm4, xmm14
    vcvtps2ph xmm4, xmm4, 0
    vpextrw word ptr [rsi + 2], xmm4, 0

    // Order-preserving pack: 4x8 int32 -> 32 int8
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpermq  ymm0, ymm0, 0xD8          // _MM_SHUFFLE(3,1,2,0)
    vpermq  ymm2, ymm2, 0xD8
    vpacksswb ymm0, ymm0, ymm2
    vpermq  ymm0, ymm0, 0xD8

    vmovdqu ymmword ptr [rsi + 4], ymm0

    add     rdi, 128                  // 32 * sizeof(float)
    add     rsi, 36                   // sizeof(BlockQ8_1)
    dec     rdx
    jnz     .Lquant_loop

    vzeroupper
.Lquant_done:
    ret
.size glimmer_asm_quantize_q8_1_row_avx2, .-glimmer_asm_quantize_q8_1_row_avx2

.section .note.GNU-stack,"",@progbits

#endif // defined(__x86_64__) && !defined(_WIN32)
