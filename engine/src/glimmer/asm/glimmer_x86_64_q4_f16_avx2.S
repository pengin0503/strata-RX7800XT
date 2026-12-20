// ============================================================================
// Meta Muse Glimmer 1.5 30B — Hand-Written x86-64 AVX2+F16C+FMA GAS Assembly
//
// Routines (System V AMD64 ABI, .intel_syntax noprefix):
//   - glimmer_asm_q4_0_q8_1_dot_avx2(w_q4_0, x_q8_1, n_blocks)
//   - glimmer_asm_f16_to_f32_avx2(src_f16, dst_f32, n)
//   - glimmer_asm_f32_to_f16_avx2(src_f32, dst_f16, n)
// ============================================================================

#if defined(__x86_64__) && !defined(_WIN32)

.intel_syntax noprefix
.text

// ----------------------------------------------------------------------------
// extern "C" float glimmer_asm_q4_0_q8_1_dot_avx2(
//     const void* w_q4_0,   // rdi (18 bytes/block: u16 d @ +0, u8 qs[16] @ +2)
//     const void* x_q8_1,   // rsi (36 bytes/block: u16 d @ +0, u16 s @ +2, i8 qs[32] @ +4)
//     size_t n_blocks       // rdx
// );
// ----------------------------------------------------------------------------
.globl glimmer_asm_q4_0_q8_1_dot_avx2
.type glimmer_asm_q4_0_q8_1_dot_avx2, @function
.p2align 4
glimmer_asm_q4_0_q8_1_dot_avx2:
    test    rdx, rdx
    jz      .Lq4_zero

    // Initialize constants in YMM13..YMM15
    // YMM13 = 16x int16_t(1) for vpmaddwd horizontal pair-add
    vpcmpeqd ymm13, ymm13, ymm13
    vpsrlw  ymm13, ymm13, 15

    // YMM14 = 32x uint8_t(0x0F) nibble mask
    mov     eax, 0x0F0F0F0F
    vmovd   xmm14, eax
    vpbroadcastd ymm14, xmm14

    // YMM15 = 32x uint8_t(0x08) Q4_0 zero-point offset
    mov     eax, 0x08080808
    vmovd   xmm15, eax
    vpbroadcastd ymm15, xmm15

    // Two independent FP32 accumulators (8 lanes each)
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm8, ymm8, ymm8

    // 2-block unrolled main loop
    cmp     rdx, 2
    jb      .Lq4_tail

.p2align 4
.Lq4_loop2:
    // --- Block 0 ---
    vmovdqu xmm1, [rdi + 2]            // 16 packed Q4_0 bytes
    vpand   xmm2, xmm1, xmm14          // low nibbles (elems 0..15)
    vpsrlw  xmm3, xmm1, 4
    vpand   xmm3, xmm3, xmm14          // high nibbles (elems 16..31)
    vinserti128 ymm2, ymm2, xmm3, 1    // [lo 0..15 | hi 16..31]
    vpsubb  ymm2, ymm2, ymm15          // signed int8 w in [-8, 7]

    vmovdqu ymm3, [rsi + 4]            // signed int8 x in [-127, 127]
    vpsignb ymm1, ymm2, ymm2           // |w| in [0, 8] (non-negative)
    vpsignb ymm3, ymm3, ymm2           // x * sign(w) (0 where w == 0)
    vpmaddubsw ymm1, ymm1, ymm3        // 16x int16 pair sums (no overflow: max 2048)
    vpmaddwd ymm1, ymm1, ymm13         // 8x int32 quad sums
    vcvtdq2ps ymm1, ymm1               // 8x float

    movzx   eax, word ptr [rdi]        // dw (fp16)
    movzx   ecx, word ptr [rsi]        // dx (fp16)
    shl     ecx, 16
    or      eax, ecx
    vmovd   xmm4, eax
    vcvtph2ps xmm4, xmm4               // [dw, dx, 0, 0]
    vshufps xmm5, xmm4, xmm4, 0x55     // [dx, dx, dx, dx]
    vmulss  xmm4, xmm4, xmm5           // [dw*dx, ...]
    vbroadcastss ymm4, xmm4
    vfmadd231ps ymm0, ymm4, ymm1

    // --- Block 1 ---
    vmovdqu xmm6, [rdi + 20]           // block 1: offset 18 + 2
    vpand   xmm7, xmm6, xmm14
    vpsrlw  xmm9, xmm6, 4
    vpand   xmm9, xmm9, xmm14
    vinserti128 ymm7, ymm7, xmm9, 1
    vpsubb  ymm7, ymm7, ymm15

    vmovdqu ymm9, [rsi + 40]           // block 1: offset 36 + 4
    vpsignb ymm6, ymm7, ymm7
    vpsignb ymm9, ymm9, ymm7
    vpmaddubsw ymm6, ymm6, ymm9
    vpmaddwd ymm6, ymm6, ymm13
    vcvtdq2ps ymm6, ymm6

    movzx   eax, word ptr [rdi + 18]
    movzx   ecx, word ptr [rsi + 36]
    shl     ecx, 16
    or      eax, ecx
    vmovd   xmm10, eax
    vcvtph2ps xmm10, xmm10
    vshufps xmm11, xmm10, xmm10, 0x55
    vmulss  xmm10, xmm10, xmm11
    vbroadcastss ymm10, xmm10
    vfmadd231ps ymm8, ymm10, ymm6

    add     rdi, 36                    // 2 * 18
    add     rsi, 72                    // 2 * 36
    sub     rdx, 2
    cmp     rdx, 2
    jae     .Lq4_loop2

.Lq4_tail:
    test    rdx, rdx
    jz      .Lq4_reduce

    // Single remaining block
    vmovdqu xmm1, [rdi + 2]
    vpand   xmm2, xmm1, xmm14
    vpsrlw  xmm3, xmm1, 4
    vpand   xmm3, xmm3, xmm14
    vinserti128 ymm2, ymm2, xmm3, 1
    vpsubb  ymm2, ymm2, ymm15

    vmovdqu ymm3, [rsi + 4]
    vpsignb ymm1, ymm2, ymm2
    vpsignb ymm3, ymm3, ymm2
    vpmaddubsw ymm1, ymm1, ymm3
    vpmaddwd ymm1, ymm1, ymm13
    vcvtdq2ps ymm1, ymm1

    movzx   eax, word ptr [rdi]
    movzx   ecx, word ptr [rsi]
    shl     ecx, 16
    or      eax, ecx
    vmovd   xmm4, eax
    vcvtph2ps xmm4, xmm4
    vshufps xmm5, xmm4, xmm4, 0x55
    vmulss  xmm4, xmm4, xmm5
    vbroadcastss ymm4, xmm4
    vfmadd231ps ymm0, ymm4, ymm1

.Lq4_reduce:
    vaddps  ymm0, ymm0, ymm8
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 1
    vaddss  xmm0, xmm0, xmm1
    vzeroupper
    ret

.Lq4_zero:
    vxorps  xmm0, xmm0, xmm0
    ret
.size glimmer_asm_q4_0_q8_1_dot_avx2, .-glimmer_asm_q4_0_q8_1_dot_avx2

// ----------------------------------------------------------------------------
// extern "C" void glimmer_asm_f16_to_f32_avx2(
//     const uint16_t* src_f16,  // rdi
//     float* dst_f32,           // rsi
//     size_t n                  // rdx
// );
// 32-elem/iter unrolled F16C vcvtph2ps (4x YMM) + 8-elem + 1-elem tail.
// ----------------------------------------------------------------------------
.globl glimmer_asm_f16_to_f32_avx2
.type glimmer_asm_f16_to_f32_avx2, @function
.p2align 4
glimmer_asm_f16_to_f32_avx2:
    cmp     rdx, 32
    jb      .Lf16_to_f32_tail8

.p2align 4
.Lf16_to_f32_loop32:
    vcvtph2ps ymm0, [rdi]
    vcvtph2ps ymm1, [rdi + 16]
    vcvtph2ps ymm2, [rdi + 32]
    vcvtph2ps ymm3, [rdi + 48]
    vmovups [rsi], ymm0
    vmovups [rsi + 32], ymm1
    vmovups [rsi + 64], ymm2
    vmovups [rsi + 96], ymm3
    add     rdi, 64
    add     rsi, 128
    sub     rdx, 32
    cmp     rdx, 32
    jae     .Lf16_to_f32_loop32

.Lf16_to_f32_tail8:
    cmp     rdx, 8
    jb      .Lf16_to_f32_tail1

.p2align 4
.Lf16_to_f32_loop8:
    vcvtph2ps ymm0, [rdi]
    vmovups [rsi], ymm0
    add     rdi, 16
    add     rsi, 32
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lf16_to_f32_loop8

.Lf16_to_f32_tail1:
    test    rdx, rdx
    jz      .Lf16_to_f32_done

.p2align 4
.Lf16_to_f32_loop1:
    movzx   eax, word ptr [rdi]
    vmovd   xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmovss  [rsi], xmm0
    add     rdi, 2
    add     rsi, 4
    dec     rdx
    jnz     .Lf16_to_f32_loop1

.Lf16_to_f32_done:
    vzeroupper
    ret
.size glimmer_asm_f16_to_f32_avx2, .-glimmer_asm_f16_to_f32_avx2

// ----------------------------------------------------------------------------
// extern "C" void glimmer_asm_f32_to_f16_avx2(
//     const float* src_f32,     // rdi
//     uint16_t* dst_f16,        // rsi
//     size_t n                  // rdx
// );
// 32-elem/iter unrolled F16C vcvtps2ph (RNE mode 0x00, 4x YMM) + 8-elem + 1-elem tail.
// ----------------------------------------------------------------------------
.globl glimmer_asm_f32_to_f16_avx2
.type glimmer_asm_f32_to_f16_avx2, @function
.p2align 4
glimmer_asm_f32_to_f16_avx2:
    cmp     rdx, 32
    jb      .Lf32_to_f16_tail8

.p2align 4
.Lf32_to_f16_loop32:
    vmovups ymm0, [rdi]
    vmovups ymm1, [rdi + 32]
    vmovups ymm2, [rdi + 64]
    vmovups ymm3, [rdi + 96]
    vcvtps2ph [rsi], ymm0, 0x00
    vcvtps2ph [rsi + 16], ymm1, 0x00
    vcvtps2ph [rsi + 32], ymm2, 0x00
    vcvtps2ph [rsi + 48], ymm3, 0x00
    add     rdi, 128
    add     rsi, 64
    sub     rdx, 32
    cmp     rdx, 32
    jae     .Lf32_to_f16_loop32

.Lf32_to_f16_tail8:
    cmp     rdx, 8
    jb      .Lf32_to_f16_tail1

.p2align 4
.Lf32_to_f16_loop8:
    vmovups ymm0, [rdi]
    vcvtps2ph [rsi], ymm0, 0x00
    add     rdi, 32
    add     rsi, 16
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lf32_to_f16_loop8

.Lf32_to_f16_tail1:
    test    rdx, rdx
    jz      .Lf32_to_f16_done

.p2align 4
.Lf32_to_f16_loop1:
    vmovss  xmm0, [rdi]
    vcvtps2ph xmm0, xmm0, 0x00
    vmovd   eax, xmm0
    mov     word ptr [rsi], ax
    add     rdi, 4
    add     rsi, 2
    dec     rdx
    jnz     .Lf32_to_f16_loop1

.Lf32_to_f16_done:
    vzeroupper
    ret
.size glimmer_asm_f32_to_f16_avx2, .-glimmer_asm_f32_to_f16_avx2

#endif  // defined(__x86_64__) && !defined(_WIN32)

.section .note.GNU-stack,"",@progbits
