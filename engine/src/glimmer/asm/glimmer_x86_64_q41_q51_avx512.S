/* ============================================================================
 * Model-agnostic x86-64 AVX-512F+BW+VNNI+F16C GAS Assembly (AT&T syntax)
 * GGML Q4_1 and Q5_1 quantized dot products against Q8_1 activations.
 *
 * System V AMD64 ABI:
 *   float glimmer_asm_q4_1_q8_dot_avx512(
 *       const void* w_q4_1,     // %rdi: BlockQ4_1 (20 B / 32 weights)
 *       const void* x_q8_1,     // %rsi: BlockQ8_1 (36 B / 32 weights)
 *       size_t n_blocks);       // %rdx
 *
 *   float glimmer_asm_q5_1_q8_dot_avx512(
 *       const void* w_q5_1,     // %rdi: BlockQ5_1 (24 B / 32 weights)
 *       const void* x_q8_1,     // %rsi: BlockQ8_1 (36 B / 32 weights)
 *       size_t n_blocks);       // %rdx
 *
 * Zero hardcoded model dimensions.
 * Pure 512-bit AVX-512F + AVX-512BW + AVX-512VNNI + F16C (no AVX-512VL required).
 * ============================================================================ */

    .section .rodata
    .align 64

.Lk_0f_bcast:
    .long 0x0F0F0F0F

.Lk_10_bcast:
    .long 0x10101010

    .align 64
.Lk_perm_d0_d1:
    .long 0, 0, 0, 0, 0, 0, 0, 0
    .long 2, 2, 2, 2, 2, 2, 2, 2

/* ============================================================================
 * float glimmer_asm_q4_1_q8_dot_avx512(w_q4_1, x_q8_1, n_blocks)
 *
 * BlockQ4_1 (20 B / 32 weights):
 *   +0:  uint16_t d_fp16
 *   +2:  uint16_t m_fp16
 *   +4:  uint8_t  qs[16]  (low nibbles: 0..15, high nibbles: 16..31)
 * BlockQ8_1 (36 B / 32 weights):
 *   +0:  uint16_t d_fp16
 *   +2:  uint16_t s_fp16  (d_x * sum(x_qs))
 *   +4:  int8_t   qs[32]
 * Formula per block:
 *   d_w * d_x * sum_{i=0..31}(q_i * x_i) + m_w * s_x
 * ============================================================================ */
    .text
    .align 16
    .globl glimmer_asm_q4_1_q8_dot_avx512
    .type glimmer_asm_q4_1_q8_dot_avx512, @function
glimmer_asm_q4_1_q8_dot_avx512:
    vxorps  %xmm0, %xmm0, %xmm0
    testq   %rdx, %rdx
    jz      .Lq41_ret_zero

    vxorps  %zmm13, %zmm13, %zmm13          # 16-lane float accumulator for d_w*d_x*dot
    vxorps  %xmm14, %xmm14, %xmm14          # 2-lane float accumulator for m_w*s_x
    vpbroadcastd .Lk_0f_bcast(%rip), %zmm17 # 0x0F nibble mask
    vmovdqa64 .Lk_perm_d0_d1(%rip), %zmm19  # broadcast lane 0 to [0..7], lane 2 to [8..15]

    movq    %rdx, %rcx
    shrq    $1, %rcx                        # %rcx = n_blocks / 2
    jz      .Lq41_tail_check

    .align 16
.Lq41_loop2:
    # Load 2 x 16 bytes of qs into ymm0 = [qs0, qs1]
    vmovdqu 4(%rdi), %xmm0
    vinserti128 $1, 24(%rdi), %ymm0, %ymm0

    # Unpack unsigned nibbles -> zmm1 = [lo0, hi0, lo1, hi1]
    vpandd  %zmm17, %zmm0, %zmm1            # [lo0, lo1, 0, 0]
    vpsrlw  $4, %zmm0, %zmm2
    vpandd  %zmm17, %zmm2, %zmm2            # [hi0, hi1, 0, 0]
    vinserti64x4 $1, %ymm2, %zmm1, %zmm1    # [lo0, lo1, hi0, hi1]
    vshufi64x2 $0xD8, %zmm1, %zmm1, %zmm1   # [lo0, hi0, lo1, hi1]

    # Load 2 x 32 bytes of Q8_1 qs -> zmm4 = [x0, x1]
    vmovdqu 4(%rsi), %ymm4
    vinserti64x4 $1, 40(%rsi), %zmm4, %zmm4

    # Unsigned q_i (zmm1) * Signed x_i (zmm4) -> 16 int32 lanes (zmm5)
    vpxord  %zmm5, %zmm5, %zmm5
    vpdpbusd %zmm4, %zmm1, %zmm5
    vcvtdq2ps %zmm5, %zmm5

    # Convert [d_w0, m_w0, d_w1, m_w1] and [d_x0, s_x0, d_x1, s_x1] FP16 -> FP32
    vmovd   0(%rdi), %xmm6
    vpinsrd $1, 20(%rdi), %xmm6, %xmm6
    vcvtph2ps %xmm6, %xmm6

    vmovd   0(%rsi), %xmm7
    vpinsrd $1, 36(%rsi), %xmm7, %xmm7
    vcvtph2ps %xmm7, %xmm7

    # xmm8 = [d_w0*d_x0, m_w0*s_x0, d_w1*d_x1, m_w1*s_x1]
    vmulps  %xmm7, %xmm6, %xmm8

    # Broadcast d_w0*d_x0 to lanes 0..7 and d_w1*d_x1 to lanes 8..15
    vpermps %zmm8, %zmm19, %zmm9
    vfmadd231ps %zmm9, %zmm5, %zmm13

    # Accumulate m_w0*s_x0 (lane 1) and m_w1*s_x1 (lane 3) into xmm14[0..1]
    vshufps $0xDD, %xmm8, %xmm8, %xmm10     # [m0*s0, m1*s1, m0*s0, m1*s1]
    vaddps  %xmm10, %xmm14, %xmm14

    addq    $40, %rdi                       # 2 * sizeof(BlockQ4_1)
    addq    $72, %rsi                       # 2 * sizeof(BlockQ8_1)
    decq    %rcx
    jnz     .Lq41_loop2

.Lq41_tail_check:
    testq   $1, %rdx
    jz      .Lq41_reduce

    # 1-block tail (upper 256b of zmm4 are zeroed by VEX load)
    vmovdqu 4(%rdi), %xmm0
    vpandd  %zmm17, %zmm0, %zmm1            # [lo0, 0, 0, 0]
    vpsrlw  $4, %zmm0, %zmm2
    vpandd  %zmm17, %zmm2, %zmm2            # [hi0, 0, 0, 0]
    vinserti128 $1, %xmm2, %ymm1, %ymm1     # [lo0, hi0, 0, 0]

    vmovdqu 4(%rsi), %ymm4                  # [x0, 0] (upper 256b zeroed)

    vpxord  %zmm5, %zmm5, %zmm5
    vpdpbusd %zmm4, %zmm1, %zmm5
    vcvtdq2ps %zmm5, %zmm5

    vmovd   0(%rdi), %xmm6
    vcvtph2ps %xmm6, %xmm6
    vmovd   0(%rsi), %xmm7
    vcvtph2ps %xmm7, %xmm7
    vmulps  %xmm7, %xmm6, %xmm8             # [d_w0*d_x0, m_w0*s_x0, ...]

    vbroadcastss %xmm8, %zmm9
    vfmadd231ps %zmm9, %zmm5, %zmm13

    vshufps $0x55, %xmm8, %xmm8, %xmm10     # [m0*s0, ...]
    vaddss  %xmm10, %xmm14, %xmm14

.Lq41_reduce:
    vextractf64x4 $1, %zmm13, %ymm0
    vaddps  %ymm0, %ymm13, %ymm0
    vextractf128 $1, %ymm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vmovshdup %xmm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vmovhlps %xmm0, %xmm0, %xmm1
    vaddss  %xmm1, %xmm0, %xmm0

    # Add m_w*s_x accumulator lanes 0 and 1
    vaddss  %xmm14, %xmm0, %xmm0
    vshufps $0x55, %xmm14, %xmm14, %xmm14
    vaddss  %xmm14, %xmm0, %xmm0

    vzeroupper
.Lq41_ret_zero:
    ret
    .size glimmer_asm_q4_1_q8_dot_avx512, .-glimmer_asm_q4_1_q8_dot_avx512

/* ============================================================================
 * float glimmer_asm_q5_1_q8_dot_avx512(w_q5_1, x_q8_1, n_blocks)
 *
 * BlockQ5_1 (24 B / 32 weights):
 *   +0:  uint16_t d_fp16
 *   +2:  uint16_t m_fp16
 *   +4:  uint8_t  qh[4]   (32 high bits)
 *   +8:  uint8_t  qs[16]  (low nibbles: 0..15, high nibbles: 16..31)
 * Weight j      (0..15)  = (qs[j] & 0xF) | (((qh_u32 >> j) & 1) << 4)
 * Weight j + 16 (16..31) = (qs[j] >> 4)  | (((qh_u32 >> (j+16)) & 1) << 4)
 * ============================================================================ */
    .text
    .align 16
    .globl glimmer_asm_q5_1_q8_dot_avx512
    .type glimmer_asm_q5_1_q8_dot_avx512, @function
glimmer_asm_q5_1_q8_dot_avx512:
    vxorps  %xmm0, %xmm0, %xmm0
    testq   %rdx, %rdx
    jz      .Lq51_ret_zero

    vxorps  %zmm13, %zmm13, %zmm13          # 16-lane float accumulator for d_w*d_x*dot
    vxorps  %xmm14, %xmm14, %xmm14          # 2-lane float accumulator for m_w*s_x
    vpbroadcastd .Lk_0f_bcast(%rip), %zmm17 # 0x0F nibble mask
    vpbroadcastd .Lk_10_bcast(%rip), %zmm18 # 0x10 high-bit byte value
    vmovdqa64 .Lk_perm_d0_d1(%rip), %zmm19  # broadcast lane 0 to [0..7], lane 2 to [8..15]

    movq    %rdx, %rcx
    shrq    $1, %rcx                        # %rcx = n_blocks / 2
    jz      .Lq51_tail_check

    .align 16
.Lq51_loop2:
    # Load 2 x 16 bytes of qs into ymm0 = [qs0, qs1]
    vmovdqu 8(%rdi), %xmm0
    vinserti128 $1, 32(%rdi), %ymm0, %ymm0

    # Unpack 4-bit nibbles -> zmm1 = [lo0, hi0, lo1, hi1]
    vpandd  %zmm17, %zmm0, %zmm1            # [lo0, lo1, 0, 0]
    vpsrlw  $4, %zmm0, %zmm2
    vpandd  %zmm17, %zmm2, %zmm2            # [hi0, hi1, 0, 0]
    vinserti64x4 $1, %ymm2, %zmm1, %zmm1    # [lo0, lo1, hi0, hi1]
    vshufi64x2 $0xD8, %zmm1, %zmm1, %zmm1   # [lo0, hi0, lo1, hi1]

    # Expand 64 high bits (qh0 | (qh1 << 32)) into 0x10 / 0x00 bytes via AVX-512BW k-mask
    movl    4(%rdi), %eax
    movl    28(%rdi), %r8d
    shlq    $32, %r8
    orq     %rax, %r8
    kmovq   %r8, %k1
    vmovdqu8 %zmm18, %zmm2{%k1}{z}
    vpord   %zmm2, %zmm1, %zmm1             # zmm1 = 64 unsigned 5-bit weights [0..31]

    # Load 2 x 32 bytes of Q8_1 qs -> zmm4 = [x0, x1]
    vmovdqu 4(%rsi), %ymm4
    vinserti64x4 $1, 40(%rsi), %zmm4, %zmm4

    # Unsigned q_i (zmm1) * Signed x_i (zmm4) -> 16 int32 lanes (zmm5)
    vpxord  %zmm5, %zmm5, %zmm5
    vpdpbusd %zmm4, %zmm1, %zmm5
    vcvtdq2ps %zmm5, %zmm5

    # Convert [d_w0, m_w0, d_w1, m_w1] and [d_x0, s_x0, d_x1, s_x1] FP16 -> FP32
    vmovd   0(%rdi), %xmm6
    vpinsrd $1, 24(%rdi), %xmm6, %xmm6
    vcvtph2ps %xmm6, %xmm6

    vmovd   0(%rsi), %xmm7
    vpinsrd $1, 36(%rsi), %xmm7, %xmm7
    vcvtph2ps %xmm7, %xmm7

    # xmm8 = [d_w0*d_x0, m_w0*s_x0, d_w1*d_x1, m_w1*s_x1]
    vmulps  %xmm7, %xmm6, %xmm8

    # Broadcast d_w0*d_x0 to lanes 0..7 and d_w1*d_x1 to lanes 8..15
    vpermps %zmm8, %zmm19, %zmm9
    vfmadd231ps %zmm9, %zmm5, %zmm13

    # Accumulate m_w0*s_x0 (lane 1) and m_w1*s_x1 (lane 3) into xmm14[0..1]
    vshufps $0xDD, %xmm8, %xmm8, %xmm10     # [m0*s0, m1*s1, m0*s0, m1*s1]
    vaddps  %xmm10, %xmm14, %xmm14

    addq    $48, %rdi                       # 2 * sizeof(BlockQ5_1)
    addq    $72, %rsi                       # 2 * sizeof(BlockQ8_1)
    decq    %rcx
    jnz     .Lq51_loop2

.Lq51_tail_check:
    testq   $1, %rdx
    jz      .Lq51_reduce

    # 1-block tail (upper 256b of zmm4 are zeroed by VEX load)
    vmovdqu 8(%rdi), %xmm0
    vpandd  %zmm17, %zmm0, %zmm1            # [lo0, 0, 0, 0]
    vpsrlw  $4, %zmm0, %zmm2
    vpandd  %zmm17, %zmm2, %zmm2            # [hi0, 0, 0, 0]
    vinserti128 $1, %xmm2, %ymm1, %ymm1     # [lo0, hi0, 0, 0]

    movl    4(%rdi), %eax
    kmovd   %eax, %k1
    vmovdqu8 %zmm18, %zmm2{%k1}{z}
    vpord   %zmm2, %zmm1, %zmm1

    vmovdqu 4(%rsi), %ymm4                  # [x0, 0] (upper 256b zeroed)

    vpxord  %zmm5, %zmm5, %zmm5
    vpdpbusd %zmm4, %zmm1, %zmm5
    vcvtdq2ps %zmm5, %zmm5

    vmovd   0(%rdi), %xmm6
    vcvtph2ps %xmm6, %xmm6
    vmovd   0(%rsi), %xmm7
    vcvtph2ps %xmm7, %xmm7
    vmulps  %xmm7, %xmm6, %xmm8             # [d_w0*d_x0, m_w0*s_x0, ...]

    vbroadcastss %xmm8, %zmm9
    vfmadd231ps %zmm9, %zmm5, %zmm13

    vshufps $0x55, %xmm8, %xmm8, %xmm10     # [m0*s0, ...]
    vaddss  %xmm10, %xmm14, %xmm14

.Lq51_reduce:
    vextractf64x4 $1, %zmm13, %ymm0
    vaddps  %ymm0, %ymm13, %ymm0
    vextractf128 $1, %ymm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vmovshdup %xmm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vmovhlps %xmm0, %xmm0, %xmm1
    vaddss  %xmm1, %xmm0, %xmm0

    # Add m_w*s_x accumulator lanes 0 and 1
    vaddss  %xmm14, %xmm0, %xmm0
    vshufps $0x55, %xmm14, %xmm14, %xmm14
    vaddss  %xmm14, %xmm0, %xmm0

    vzeroupper
.Lq51_ret_zero:
    ret
    .size glimmer_asm_q5_1_q8_dot_avx512, .-glimmer_asm_q5_1_q8_dot_avx512

    .section .note.GNU-stack,"",@progbits
