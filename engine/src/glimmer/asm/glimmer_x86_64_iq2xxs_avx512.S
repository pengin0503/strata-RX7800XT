// ============================================================================
// Model-agnostic x86-64 AVX-512F+BW+VNNI+F16C GAS assembly (AT&T syntax)
// for GGML 2-bit IQ2_XXS quantized dot product against Q8_1 activations.
//
// Function:
//   float glimmer_asm_iq2xxs_q8_dot_avx512(const void* w_iq2xxs,
//                                          const void* x_q8_1,
//                                          const uint8_t* grid_lut_256x8,
//                                          size_t n_superblocks);
//
// System V AMD64 ABI:
//   %rdi = w_iq2xxs       (66 bytes per 256-weight superblock:
//                            +0: uint16_t d_fp16
//                            +2: uint8_t  qs[64] -> 8 sub-blocks x 8 bytes:
//                                [0..3]: 4 grid indices in 0..255 (each -> 8 mags)
//                                [4..7]: uint32_t aux32:
//                                          bits [31:28]: scale_nib -> sc = 2*nib + 1
//                                          bits [27:0]:  signs for k in [0..27]
//                                          signs for k in [28..31] mirror bits [3:0])
//   %rsi = x_q8_1         (8 x 36 = 288 bytes per superblock;
//                          each Q8_1 block: +0 fp16 d, +2 fp16 s, +4 int8 qs[32])
//   %rdx = grid_lut_256x8 (256 * 8 = 2048 bytes, unsigned magnitudes in {1,3,5,7})
//   %rcx = n_superblocks
//   return %xmm0 = float dot product
//
// Zero hardcoded model dimensions. Handles n_superblocks == 0 cleanly.
// ============================================================================

.text
.p2align 5
.globl glimmer_asm_iq2xxs_q8_dot_avx512
.type glimmer_asm_iq2xxs_q8_dot_avx512, @function
glimmer_asm_iq2xxs_q8_dot_avx512:
    testq   %rcx, %rcx
    jz      .Liq2xxs_zero

    pushq   %rbp
    movq    %rsp, %rbp
    andq    $-64, %rsp
    subq    $64, %rsp                   // 64-byte aligned magnitude scratch buffer

    vxorps  %zmm0, %zmm0, %zmm0         // global FP32 accumulator
    vpxord  %zmm16, %zmm16, %zmm16      // zero vector for masked negate

    movl    $0x3E800000, %eax           // 0.25f (IEEE-754 binary32)
    vmovd   %eax, %xmm15

.p2align 4
.Liq2xxs_sb_loop:
    vxorps  %zmm18, %zmm18, %zmm18      // per-superblock FP32 accumulator

    leaq    2(%rdi), %r8                // qs pointer (+16 per pair of sub-blocks)
    movq    %rsi, %r9                   // x_q8_1 pointer (+72 per pair of sub-blocks)
    movl    $4, %r10d                   // 4 pairs x 2 sub-blocks = 8 sub-blocks

.p2align 4
.Liq2xxs_pair_loop:
    // 1. Expand 8 grid index bytes (sub-block 0: [0..3], sub-block 1: [8..11])
    //    into 64 unsigned magnitude bytes in [rsp .. rsp+63].
    movzbl  0(%r8), %eax
    movq    (%rdx,%rax,8), %rax
    movq    %rax, 0(%rsp)
    movzbl  1(%r8), %eax
    movq    (%rdx,%rax,8), %rax
    movq    %rax, 8(%rsp)
    movzbl  2(%r8), %eax
    movq    (%rdx,%rax,8), %rax
    movq    %rax, 16(%rsp)
    movzbl  3(%r8), %eax
    movq    (%rdx,%rax,8), %rax
    movq    %rax, 24(%rsp)

    movzbl  8(%r8), %eax
    movq    (%rdx,%rax,8), %rax
    movq    %rax, 32(%rsp)
    movzbl  9(%r8), %eax
    movq    (%rdx,%rax,8), %rax
    movq    %rax, 40(%rsp)
    movzbl  10(%r8), %eax
    movq    (%rdx,%rax,8), %rax
    movq    %rax, 48(%rsp)
    movzbl  11(%r8), %eax
    movq    (%rdx,%rax,8), %rax
    movq    %rax, 56(%rsp)

    vmovdqu8 (%rsp), %zmm1              // 64 unsigned magnitudes in {1,3,5,7}

    // 2. Load 64 signed int8 activations for the 2 Q8_1 blocks
    vmovdqu8 4(%r9), %ymm2              // block 0 qs[0..31]
    vmovdqu8 40(%r9), %ymm3             // block 1 qs[0..31]
    vinserti64x4 $1, %ymm3, %zmm2, %zmm2

    // 3. Unpack aux32[0] -> d_x0 * sc0 (lanes 0..7)
    movl    4(%r8), %r11d               // aux32_0
    movl    %r11d, %eax
    shrl    $28, %eax                   // scale_nib0 in [0..15]
    leal    1(%rax,%rax,1), %eax        // sc0 = 2 * scale_nib0 + 1 in [1..31]
    vcvtsi2ssl %eax, %xmm4, %xmm4       // (float)sc0
    movzwl  0(%r9), %eax                // d_x0 fp16
    vmovd   %eax, %xmm5
    vcvtph2ps %xmm5, %xmm5
    vmulss  %xmm5, %xmm4, %xmm4         // d_x0 * sc0
    vbroadcastss %xmm4, %ymm4           // lanes 0..7

    // Build 32-bit sign_mask0 into k1 (bits [27:0] verbatim, [31:28] mirror [3:0])
    movl    %r11d, %eax
    andl    $0x0FFFFFFF, %eax
    shll    $28, %r11d
    orl     %r11d, %eax
    kmovd   %eax, %k1

    // Unpack aux32[1] -> d_x1 * sc1 (lanes 8..15)
    movl    12(%r8), %r11d              // aux32_1
    movl    %r11d, %eax
    shrl    $28, %eax                   // scale_nib1 in [0..15]
    leal    1(%rax,%rax,1), %eax        // sc1 = 2 * scale_nib1 + 1 in [1..31]
    vcvtsi2ssl %eax, %xmm6, %xmm6       // (float)sc1
    movzwl  36(%r9), %eax               // d_x1 fp16
    vmovd   %eax, %xmm5
    vcvtph2ps %xmm5, %xmm5
    vmulss  %xmm5, %xmm6, %xmm6         // d_x1 * sc1
    vbroadcastss %xmm6, %ymm6           // lanes 8..15
    vinsertf64x4 $1, %ymm6, %zmm4, %zmm4

    // Build 32-bit sign_mask1 into k2 and pack [sign_mask1 | sign_mask0] -> k1
    movl    %r11d, %eax
    andl    $0x0FFFFFFF, %eax
    shll    $28, %r11d
    orl     %r11d, %eax
    kmovd   %eax, %k2
    kunpckdq %k1, %k2, %k1              // k1[63:32] = sign_mask1, k1[31:0] = sign_mask0

    // 4. Branchless negate of x_q8 bytes where sign bit == 1 & VNNI dot product
    vpsubb  %zmm2, %zmm16, %zmm2{%k1}
    vpxord  %zmm7, %zmm7, %zmm7
    vpdpbusd %zmm2, %zmm1, %zmm7        // zmm7 += dot_u8_s8(mag_u8, signed_x_i8)
    vcvtdq2ps %zmm7, %zmm7
    vfmadd231ps %zmm4, %zmm7, %zmm18    // zmm18 += zmm7 * (d_x * sc)

    addq    $16, %r8
    addq    $72, %r9
    decl    %r10d
    jnz     .Liq2xxs_pair_loop

    // Superblock finalize: zmm0 += (d_w * 0.25f) * zmm18
    movzwl  0(%rdi), %eax               // d_fp16
    vmovd   %eax, %xmm13
    vcvtph2ps %xmm13, %xmm13
    vmulss  %xmm15, %xmm13, %xmm13      // d_w * 0.25f
    vbroadcastss %xmm13, %zmm13
    vfmadd231ps %zmm13, %zmm18, %zmm0

    addq    $66, %rdi
    addq    $288, %rsi
    decq    %rcx
    jnz     .Liq2xxs_sb_loop

    // Horizontal sum of 16 FP32 lanes in zmm0 -> xmm0
    vextractf64x4 $1, %zmm0, %ymm1
    vaddps  %ymm1, %ymm0, %ymm0
    vextractf128 $1, %ymm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vshufps $0x4E, %xmm0, %xmm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vshufps $0xB1, %xmm0, %xmm0, %xmm1
    vaddss  %xmm1, %xmm0, %xmm0

    movq    %rbp, %rsp
    popq    %rbp
    vzeroupper
    ret

.p2align 4
.Liq2xxs_zero:
    vxorps  %xmm0, %xmm0, %xmm0
    vzeroupper
    ret

.size glimmer_asm_iq2xxs_q8_dot_avx512, .-glimmer_asm_iq2xxs_q8_dot_avx512

.section .note.GNU-stack,"",@progbits
