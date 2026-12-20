/* ============================================================================
 * Model-agnostic x86-64 AVX-512F+BW+VNNI+F16C GAS Assembly (AT&T syntax)
 * GGML IQ4_XS and Q5_0 quantized dot products against Q8_1 activations.
 *
 * System V AMD64 ABI:
 *   float glimmer_asm_iq4xs_q8_dot_avx512(
 *       const void* w_iq4xs,    // %rdi: BlockIQ4XS (136 B / 256 weights)
 *       const void* x_q8_1,     // %rsi: 8 x BlockQ8_1 (288 B / superblock)
 *       size_t n_superblocks);  // %rdx
 *
 *   float glimmer_asm_q5_0_q8_dot_avx512(
 *       const void* w_q5_0,     // %rdi: BlockQ5_0 (22 B / 32 weights)
 *       const void* x_q8_1,     // %rsi: BlockQ8_1 (36 B / block)
 *       size_t n_blocks);       // %rdx
 *
 * Zero hardcoded model dimensions.
 * Uses pure AVX-512F + AVX-512BW + AVX-512VNNI + F16C (512-bit ZMM, no VL).
 * ============================================================================ */

    .section .rodata
    .align 64

/* kvalues_iq4nl[16] + 128 = {1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241}
 * Replicated 4x across 64 bytes so vpshufb decodes 64 weights (2 sub-blocks) per instruction. */
.Lk_iq4nl_u8:
    .byte   1,  24,  45,  63,  79,  93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
    .byte   1,  24,  45,  63,  79,  93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
    .byte   1,  24,  45,  63,  79,  93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
    .byte   1,  24,  45,  63,  79,  93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241

.Lk_0f_bcast:
    .long 0x0F0F0F0F

.Lk_01_bcast:
    .long 0x01010101

.Lk_10_bcast:
    .long 0x10101010

/* ============================================================================
 * float glimmer_asm_iq4xs_q8_dot_avx512(w_iq4xs, x_q8_1, n_superblocks)
 * ============================================================================ */
    .text
    .align 16
    .globl glimmer_asm_iq4xs_q8_dot_avx512
    .type glimmer_asm_iq4xs_q8_dot_avx512, @function
glimmer_asm_iq4xs_q8_dot_avx512:
    vxorps  %xmm15, %xmm15, %xmm15          # total scalar accumulator (float)
    testq   %rdx, %rdx
    jz      .Liq4xs_done_no_pop

    pushq   %r12

    # Preload constant ZMM registers
    vmovdqa64 .Lk_iq4nl_u8(%rip), %zmm16    # LUT shifted by +128 (u8) in all 4 lanes
    vpbroadcastd .Lk_0f_bcast(%rip), %zmm17 # 0x0F nibble mask
    vpbroadcastd .Lk_01_bcast(%rip), %zmm18 # 0x01 byte vector for exact sum(x)

.Liq4xs_sb_loop:
    # Load superblock header: d_fp16 (+0), scales_h (+2), scales_l[4] (+4)
    movzwl  0(%rdi), %eax
    vmovd   %eax, %xmm0
    vcvtph2ps %xmm0, %xmm14                 # %xmm14[0] = d_w (float)

    movzwl  2(%rdi), %r8d                   # scales_h (16-bit, 2 bits per sub-block)
    movl    4(%rdi), %r9d                   # scales_l (32-bit, 4 bits per sub-block)

    leaq    8(%rdi), %r10                   # %r10 -> qs[0] (128 bytes = 4 pairs x 32 B)
    movq    %rsi, %r11                      # %r11 -> x_q8_1 sub-block 0 (288 bytes = 4 pairs x 72 B)

    vxorps  %zmm13, %zmm13, %zmm13          # sb_acc (16 float lanes)
    movl    $4, %ecx                        # 4 pairs of sub-blocks = 8 sub-blocks = 256 weights

.Liq4xs_pair_loop:
    # Decode 32 bytes of qs -> 64 unsigned weights [lo0, hi0, lo1, hi1]
    vmovdqu64 0(%r10), %ymm0                # sub-block pair qs: [qs0 (16B), qs1 (16B)]
    vpandd  %zmm17, %zmm0, %zmm1            # low nibbles:  [lo0, lo1, 0, 0]
    vpsrlw  $4, %zmm0, %zmm2
    vpandd  %zmm17, %zmm2, %zmm2            # high nibbles: [hi0, hi1, 0, 0]
    vinserti64x4 $1, %ymm2, %zmm1, %zmm1    # [lo0, lo1, hi0, hi1]
    vshufi64x2 $0xD8, %zmm1, %zmm1, %zmm1   # [lo0, hi0, lo1, hi1] (perm: 0,2,1,3)
    vpshufb %zmm1, %zmm16, %zmm3            # %zmm3 = 64 decoded u8 weights (w_i8 + 128)

    # Load 2 Q8_1 int8[32] blocks into %zmm4: [x0 (32B), x1 (32B)]
    vmovdqu64 4(%r11), %ymm4                # x0 qs[0..31] (upper 256b zeroed by VEX)
    vinserti64x4 $1, 40(%r11), %zmm4, %zmm4 # x1 qs[0..31] into upper 256b (36+4 = 40)

    # Exact int32 dot product: sum((w+128)*x) - 128*sum(x)
    vpxord  %zmm5, %zmm5, %zmm5
    vpxord  %zmm6, %zmm6, %zmm6
    vpdpbusd %zmm4, %zmm3, %zmm5            # dot_shifted = sum_u8_i8(w_u8, x_i8)
    vpdpbusd %zmm4, %zmm18, %zmm6           # sum_x       = sum_u8_i8(1,    x_i8)
    vpslld  $7, %zmm6, %zmm6                # 128 * sum_x
    vpsubd  %zmm6, %zmm5, %zmm5             # %zmm5 = exact int32 dot (8 lanes ib, 8 lanes ib+1)
    vcvtdq2ps %zmm5, %zmm5                  # float dot lanes

    # Unpack 6-bit scale (ls - 32) for sub-block ib (even) and ib+1 (odd)
    movl    %r9d, %eax
    andl    $0xF, %eax
    movl    %r8d, %r12d
    andl    $0x3, %r12d
    shll    $4, %r12d
    orl     %r12d, %eax
    subl    $32, %eax                       # ls0 - 32
    shrl    $4, %r9d
    shrl    $2, %r8d

    vcvtsi2ss %eax, %xmm7, %xmm7            # float(ls0 - 32)

    movl    %r9d, %eax
    andl    $0xF, %eax
    movl    %r8d, %r12d
    andl    $0x3, %r12d
    shll    $4, %r12d
    orl     %r12d, %eax
    subl    $32, %eax                       # ls1 - 32
    shrl    $4, %r9d
    shrl    $2, %r8d

    vcvtsi2ss %eax, %xmm8, %xmm8            # float(ls1 - 32)

    # Convert dx0 (offset 0) and dx1 (offset 36) from FP16 to FP32
    movzwl  0(%r11), %eax
    vmovd   %eax, %xmm9
    vpinsrw $1, 36(%r11), %xmm9, %xmm9
    vcvtph2ps %xmm9, %xmm9                  # xmm9[0] = dx0, xmm9[1] = dx1

    vmulss  %xmm9, %xmm7, %xmm7             # s0 = (ls0 - 32) * dx0
    vshufps $0x55, %xmm9, %xmm9, %xmm10     # dx1
    vmulss  %xmm10, %xmm8, %xmm8            # s1 = (ls1 - 32) * dx1

    vbroadcastss %xmm7, %ymm7               # [s0 x 8]
    vbroadcastss %xmm8, %ymm8               # [s1 x 8]
    vinsertf64x4 $1, %ymm8, %zmm7, %zmm7    # [s0 x 8, s1 x 8]

    vfmadd231ps %zmm7, %zmm5, %zmm13        # sb_acc += scale * dot_f

    addq    $32, %r10
    addq    $72, %r11
    decl    %ecx
    jnz     .Liq4xs_pair_loop

    # Horizontal sum of %zmm13 (16 floats -> 1 float)
    vextractf64x4 $1, %zmm13, %ymm0
    vaddps  %ymm0, %ymm13, %ymm13
    vextractf128 $1, %ymm13, %xmm0
    vaddps  %xmm0, %xmm13, %xmm13
    vmovhlps %xmm13, %xmm13, %xmm0
    vaddps  %xmm0, %xmm13, %xmm13
    vshufps $0x55, %xmm13, %xmm13, %xmm0
    vaddss  %xmm0, %xmm13, %xmm13

    # Multiply by superblock scale d_w and accumulate into total
    vfmadd231ss %xmm14, %xmm13, %xmm15

    addq    $136, %rdi
    addq    $288, %rsi
    decq    %rdx
    jnz     .Liq4xs_sb_loop

.Liq4xs_done:
    popq    %r12
.Liq4xs_done_no_pop:
    vmovaps %xmm15, %xmm0
    vzeroupper
    ret
    .size glimmer_asm_iq4xs_q8_dot_avx512, .-glimmer_asm_iq4xs_q8_dot_avx512


/* ============================================================================
 * float glimmer_asm_q5_0_q8_dot_avx512(w_q5_0, x_q8_1, n_blocks)
 * ============================================================================ */
    .align 16
    .globl glimmer_asm_q5_0_q8_dot_avx512
    .type glimmer_asm_q5_0_q8_dot_avx512, @function
glimmer_asm_q5_0_q8_dot_avx512:
    vxorps  %xmm15, %xmm15, %xmm15          # total scalar accumulator (float)
    testq   %rdx, %rdx
    jz      .Lq5_0_done

    # Preload constant ZMM registers
    vpbroadcastd .Lk_0f_bcast(%rip), %zmm17 # 0x0F nibble mask
    vpbroadcastd .Lk_01_bcast(%rip), %zmm18 # 0x01 byte vector for exact sum(x)
    vpbroadcastd .Lk_10_bcast(%rip), %zmm19 # 0x10 bit-4 value for qh expansion

    # Process 2 blocks (64 weights) per iteration
    movq    %rdx, %rcx
    shrq    $1, %rcx
    jz      .Lq5_0_tail_check

    vxorps  %zmm13, %zmm13, %zmm13          # vector accumulator (16 float lanes)

.Lq5_0_pair_loop:
    # Block 0 at (%rdi), Block 1 at 22(%rdi)
    # qs[0..15] at +6(%rdi) and +28(%rdi)
    vmovdqu 6(%rdi), %xmm0                  # qs0 (16B)
    vinserti32x4 $1, 28(%rdi), %ymm0, %ymm0 # [qs0, qs1] (32B)

    vpandd  %zmm17, %zmm0, %zmm1            # low nibbles:  [lo0, lo1, 0, 0]
    vpsrlw  $4, %zmm0, %zmm2
    vpandd  %zmm17, %zmm2, %zmm2            # high nibbles: [hi0, hi1, 0, 0]
    vinserti64x4 $1, %ymm2, %zmm1, %zmm1    # [lo0, lo1, hi0, hi1]
    vshufi64x2 $0xD8, %zmm1, %zmm1, %zmm1   # [lo0, hi0, lo1, hi1] (64 bytes, 4-bit unsigned)

    # Expand 2 x 32-bit qh masks via opmask into 64 bytes of 0x10 / 0x00
    kmovd   2(%rdi), %k1                    # qh0 (low 32 bits)
    kmovd   24(%rdi), %k2                   # qh1 (high 32 bits)
    kunpckdq %k1, %k2, %k1                  # %k1 = (qh1 << 32) | qh0
    vmovdqu8 %zmm19, %zmm3{%k1}{z}          # 0x10 where bit=1, 0x00 where bit=0
    vporq   %zmm3, %zmm1, %zmm3             # %zmm3 = 64 unsigned 5-bit weights in [0..31]

    # Load 2 Q8_1 int8[32] blocks into %zmm4
    vmovdqu64 4(%rsi), %ymm4
    vinserti64x4 $1, 40(%rsi), %zmm4, %zmm4

    # Exact int32 dot product: sum(q5 * x) - 16 * sum(x)
    vpxord  %zmm5, %zmm5, %zmm5
    vpxord  %zmm6, %zmm6, %zmm6
    vpdpbusd %zmm4, %zmm3, %zmm5            # sum(u5 * x)
    vpdpbusd %zmm4, %zmm18, %zmm6           # sum(1  * x)
    vpslld  $4, %zmm6, %zmm6                # 16 * sum(x)
    vpsubd  %zmm6, %zmm5, %zmm5             # %zmm5 = exact int32 dot (8 lanes b0, 8 lanes b1)
    vcvtdq2ps %zmm5, %zmm5

    # Load FP16 scales dw0, dw1, dx0, dx1 and compute dw*dx
    movzwl  0(%rdi), %eax
    vmovd   %eax, %xmm7
    vpinsrw $1, 22(%rdi), %xmm7, %xmm7      # [dw0_h, dw1_h]
    vcvtph2ps %xmm7, %xmm7                  # [dw0, dw1]

    movzwl  0(%rsi), %eax
    vmovd   %eax, %xmm8
    vpinsrw $1, 36(%rsi), %xmm8, %xmm8      # [dx0_h, dx1_h]
    vcvtph2ps %xmm8, %xmm8                  # [dx0, dx1]

    vmulps  %xmm8, %xmm7, %xmm7             # [dw0*dx0, dw1*dx1]
    vbroadcastss %xmm7, %ymm9               # [s0 x 8]
    vshufps $0x55, %xmm7, %xmm7, %xmm8
    vbroadcastss %xmm8, %ymm8               # [s1 x 8]
    vinsertf64x4 $1, %ymm8, %zmm9, %zmm9    # [s0 x 8, s1 x 8]

    vfmadd231ps %zmm9, %zmm5, %zmm13

    addq    $44, %rdi
    addq    $72, %rsi
    decq    %rcx
    jnz     .Lq5_0_pair_loop

    # Horizontal sum of %zmm13 -> %xmm15
    vextractf64x4 $1, %zmm13, %ymm0
    vaddps  %ymm0, %ymm13, %ymm13
    vextractf128 $1, %ymm13, %xmm0
    vaddps  %xmm0, %xmm13, %xmm13
    vmovhlps %xmm13, %xmm13, %xmm0
    vaddps  %xmm0, %xmm13, %xmm13
    vshufps $0x55, %xmm13, %xmm13, %xmm0
    vaddss  %xmm0, %xmm13, %xmm15

.Lq5_0_tail_check:
    testq   $1, %rdx
    jz      .Lq5_0_done

    # Single-block tail (32 weights)
    vmovdqu 6(%rdi), %xmm0
    vpandd  %xmm17, %xmm0, %xmm1            # lo0 (16B)
    vpsrlw  $4, %xmm0, %xmm2
    vpandd  %xmm17, %xmm2, %xmm2            # hi0 (16B)
    vinserti32x4 $1, %xmm2, %ymm1, %ymm1    # [lo0, hi0] (32B)

    kmovd   2(%rdi), %k1
    vmovdqu8 %zmm19, %zmm3{%k1}{z}          # lower 32B has 0x10 / 0x00 for qh0
    vporq   %zmm3, %zmm1, %zmm3             # lower 32B has u5 in [0..31] (upper 32B ignored via zeroed x)

    vmovdqu64 4(%rsi), %ymm4                # x0 (upper 256b zeroed by VEX)

    vpxord  %zmm5, %zmm5, %zmm5
    vpxord  %zmm6, %zmm6, %zmm6
    vpdpbusd %zmm4, %zmm3, %zmm5
    vpdpbusd %zmm4, %zmm18, %zmm6
    vpslld  $4, %zmm6, %zmm6
    vpsubd  %zmm6, %zmm5, %zmm5             # lower 8 dwords hold exact dot product

    # Horizontal sum of lower 8 int32 lanes
    vextracti128 $1, %ymm5, %xmm0
    vpaddd  %xmm0, %xmm5, %xmm5
    vpshufd $0xEE, %xmm5, %xmm0
    vpaddd  %xmm0, %xmm5, %xmm5
    vpshufd $0x55, %xmm5, %xmm0
    vpaddd  %xmm0, %xmm5, %xmm5
    vcvtdq2ps %xmm5, %xmm5                  # float(sumi) in lane 0

    movzwl  0(%rdi), %eax
    vmovd   %eax, %xmm7
    vpinsrw $1, 0(%rsi), %xmm7, %xmm7
    vcvtph2ps %xmm7, %xmm7                  # [dw, dx]
    vshufps $0x55, %xmm7, %xmm7, %xmm8
    vmulss  %xmm8, %xmm7, %xmm7             # dw * dx
    vfmadd231ss %xmm7, %xmm5, %xmm15

.Lq5_0_done:
    vmovaps %xmm15, %xmm0
    vzeroupper
    ret
    .size glimmer_asm_q5_0_q8_dot_avx512, .-glimmer_asm_q5_0_q8_dot_avx512

    .section .note.GNU-stack,"",@progbits
