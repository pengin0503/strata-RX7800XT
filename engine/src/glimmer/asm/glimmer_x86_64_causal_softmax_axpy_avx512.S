# =============================================================================
# Model-Agnostic x86-64 AVX-512F Kernels (AT&T GAS Syntax, System V AMD64 ABI)
#   1. glimmer_asm_causal_mask_softmax_f32_avx512(float* scores, size_t seq_len,
#                                                 size_t valid_len, float scale)
#   2. glimmer_asm_axpy_f32_avx512(float* y, const float* x, float alpha, size_t n)
#   3. glimmer_asm_elemwise_mul_add_f32_avx512(const float* a, const float* b,
#                                              const float* c, float* out, size_t n)
# Zero hardcoded dimensions; strictly AVX-512F + baseline x86-64.
# =============================================================================

    .section .rodata
    .align 16
.Lc_neg_inf:
    .long 0xff800000   # -inf
.Lc_neg_87:
    .long 0xc2ae0000   # -87.0f
.Lc_log2e:
    .long 0x3fb8aa3b   # 1.44269502f
.Lc_ln2_hi:
    .long 0x3f317200   # 0.69314575f (12 trailing zero bits)
.Lc_ln2_lo:
    .long 0x35bfbe8e   # 1.42860677e-6f
.Lc_c0:
    .long 0x3f800000   # 1.0f (exact at x = 0)
.Lc_c1:
    .long 0x3f800000   # 1.0f
.Lc_c2:
    .long 0x3efffe85   # 0.49998870f
.Lc_c3:
    .long 0x3e2aaa3e   # 0.16666505f
.Lc_c4:
    .long 0x3d2bb1b1   # 0.04191751f
.Lc_c5:
    .long 0x3c091ec1   # 0.00836915f
.Lc_one:
    .long 0x3f800000   # 1.0f
.Lc_bias_127:
    .long 127

    .text

# -----------------------------------------------------------------------------
# void glimmer_asm_causal_mask_softmax_f32_avx512(
#     float* scores (%rdi),
#     size_t seq_len (%rsi),
#     size_t valid_len (%rdx),
#     float scale (%xmm0))
# -----------------------------------------------------------------------------
    .globl glimmer_asm_causal_mask_softmax_f32_avx512
    .type glimmer_asm_causal_mask_softmax_f32_avx512, @function
    .p2align 4
glimmer_asm_causal_mask_softmax_f32_avx512:
    testq   %rsi, %rsi
    je      .Lcms_ret

    # Clamp vlen = min(valid_len, seq_len) in %rdx
    cmpq    %rsi, %rdx
    cmovaq  %rsi, %rdx
    testq   %rdx, %rdx
    je      .Lcms_zero_all

    # -------------------------------------------------------------------------
    # Pass 1: scale scores[0..vlen-1] *= scale and track max_val
    # -------------------------------------------------------------------------
    vbroadcastss %xmm0, %zmm16
    vbroadcastss .Lc_neg_inf(%rip), %zmm0
    vmovaps %zmm0, %zmm1
    vmovaps %zmm0, %zmm2
    vmovaps %zmm0, %zmm3

    movq    %rdi, %r8          # ptr = scores
    movq    %rdx, %rcx         # rem = vlen

    cmpq    $64, %rcx
    jb      .Lcms_p1_16_check
    .p2align 4
.Lcms_p1_64_loop:
    vmovups 0(%r8), %zmm4
    vmovups 64(%r8), %zmm5
    vmovups 128(%r8), %zmm6
    vmovups 192(%r8), %zmm7

    vmulps  %zmm16, %zmm4, %zmm4
    vmulps  %zmm16, %zmm5, %zmm5
    vmulps  %zmm16, %zmm6, %zmm6
    vmulps  %zmm16, %zmm7, %zmm7

    vmovups %zmm4, 0(%r8)
    vmovups %zmm5, 64(%r8)
    vmovups %zmm6, 128(%r8)
    vmovups %zmm7, 192(%r8)

    vmaxps  %zmm4, %zmm0, %zmm0
    vmaxps  %zmm5, %zmm1, %zmm1
    vmaxps  %zmm6, %zmm2, %zmm2
    vmaxps  %zmm7, %zmm3, %zmm3

    addq    $256, %r8
    subq    $64, %rcx
    cmpq    $64, %rcx
    jae     .Lcms_p1_64_loop

.Lcms_p1_16_check:
    cmpq    $16, %rcx
    jb      .Lcms_p1_tail
    .p2align 4
.Lcms_p1_16_loop:
    vmovups 0(%r8), %zmm4
    vmulps  %zmm16, %zmm4, %zmm4
    vmovups %zmm4, 0(%r8)
    vmaxps  %zmm4, %zmm0, %zmm0
    addq    $64, %r8
    subq    $16, %rcx
    cmpq    $16, %rcx
    jae     .Lcms_p1_16_loop

.Lcms_p1_tail:
    testq   %rcx, %rcx
    je      .Lcms_p1_reduce
    movl    $1, %r9d
    shll    %cl, %r9d
    subl    $1, %r9d
    kmovw   %r9d, %k1
    vmovups 0(%r8), %zmm4{%k1}{z}
    vmulps  %zmm16, %zmm4, %zmm4{%k1}{z}
    vmovups %zmm4, 0(%r8){%k1}
    vmaxps  %zmm4, %zmm0, %zmm0{%k1}

.Lcms_p1_reduce:
    vmaxps  %zmm1, %zmm0, %zmm0
    vmaxps  %zmm3, %zmm2, %zmm2
    vmaxps  %zmm2, %zmm0, %zmm0
    vextractf64x4 $1, %zmm0, %ymm1
    vmaxps  %ymm1, %ymm0, %ymm0
    vextractf128 $1, %ymm0, %xmm1
    vmaxps  %xmm1, %xmm0, %xmm0
    vshufps $0x0e, %xmm0, %xmm0, %xmm1
    vmaxps  %xmm1, %xmm0, %xmm0
    vshufps $0x01, %xmm0, %xmm0, %xmm1
    vmaxps  %xmm1, %xmm0, %xmm0
    vbroadcastss %xmm0, %zmm16          # zmm16 = max_val

    # -------------------------------------------------------------------------
    # Pass 2: exp(scores[j] - max_val) via Cody-Waite + degree-5 polynomial
    #         max abs error < 2e-7 on [-87, 0]; store in-place, accumulate sum
    # -------------------------------------------------------------------------
    vbroadcastss .Lc_neg_87(%rip), %zmm17
    vbroadcastss .Lc_log2e(%rip), %zmm18
    vbroadcastss .Lc_ln2_hi(%rip), %zmm19
    vbroadcastss .Lc_ln2_lo(%rip), %zmm20
    vbroadcastss .Lc_c0(%rip), %zmm21
    vbroadcastss .Lc_c1(%rip), %zmm22
    vbroadcastss .Lc_c2(%rip), %zmm23
    vbroadcastss .Lc_c3(%rip), %zmm24
    vbroadcastss .Lc_c4(%rip), %zmm25
    vbroadcastss .Lc_c5(%rip), %zmm26
    vpbroadcastd .Lc_bias_127(%rip), %zmm27

    vxorps  %zmm0, %zmm0, %zmm0         # sum0
    vxorps  %zmm1, %zmm1, %zmm1         # sum1
    vxorps  %zmm2, %zmm2, %zmm2         # sum2
    vxorps  %zmm3, %zmm3, %zmm3         # sum3

    movq    %rdi, %r8                   # ptr = scores
    movq    %rdx, %rcx                  # rem = vlen

    cmpq    $16, %rcx
    jb      .Lcms_p2_tail
    cmpq    $32, %rcx
    jb      .Lcms_p2_16_loop

    # 2x ZMM unroll (32 floats/iter) keeps all temporaries in registers cleanly
    .p2align 4
.Lcms_p2_32_loop:
    vmovups 0(%r8), %zmm4
    vmovups 64(%r8), %zmm5
    vsubps  %zmm16, %zmm4, %zmm4        # x0 = s0 - max_val
    vsubps  %zmm16, %zmm5, %zmm5        # x1 = s1 - max_val
    vmaxps  %zmm17, %zmm4, %zmm4        # clamp >= -87.0f
    vmaxps  %zmm17, %zmm5, %zmm5

    vmulps  %zmm18, %zmm4, %zmm6        # y0 = x0 * log2e
    vmulps  %zmm18, %zmm5, %zmm7        # y1 = x1 * log2e
    vrndscaleps $0x08, %zmm6, %zmm6     # k0 = rint(y0)
    vrndscaleps $0x08, %zmm7, %zmm7     # k1 = rint(y1)

    vfnmadd231ps %zmm6, %zmm19, %zmm4   # r0 = x0 - k0 * ln2_hi
    vfnmadd231ps %zmm7, %zmm19, %zmm5   # r1 = x1 - k1 * ln2_hi
    vfnmadd231ps %zmm6, %zmm20, %zmm4   # r0 -= k0 * ln2_lo
    vfnmadd231ps %zmm7, %zmm20, %zmm5   # r1 -= k1 * ln2_lo

    vmovaps %zmm26, %zmm8               # p0 = c5
    vmovaps %zmm26, %zmm9               # p1 = c5
    vfmadd213ps %zmm25, %zmm4, %zmm8
    vfmadd213ps %zmm25, %zmm5, %zmm9
    vfmadd213ps %zmm24, %zmm4, %zmm8
    vfmadd213ps %zmm24, %zmm5, %zmm9
    vfmadd213ps %zmm23, %zmm4, %zmm8
    vfmadd213ps %zmm23, %zmm5, %zmm9
    vfmadd213ps %zmm22, %zmm4, %zmm8
    vfmadd213ps %zmm22, %zmm5, %zmm9
    vfmadd213ps %zmm21, %zmm4, %zmm8
    vfmadd213ps %zmm21, %zmm5, %zmm9

    vcvtps2dq %zmm6, %zmm6
    vcvtps2dq %zmm7, %zmm7
    vpaddd  %zmm27, %zmm6, %zmm6
    vpaddd  %zmm27, %zmm7, %zmm7
    vpslld  $23, %zmm6, %zmm6
    vpslld  $23, %zmm7, %zmm7
    vmulps  %zmm6, %zmm8, %zmm8         # exp(x0)
    vmulps  %zmm7, %zmm9, %zmm9         # exp(x1)

    vmovups %zmm8, 0(%r8)
    vmovups %zmm9, 64(%r8)
    vaddps  %zmm8, %zmm0, %zmm0
    vaddps  %zmm9, %zmm1, %zmm1

    addq    $128, %r8
    subq    $32, %rcx
    cmpq    $32, %rcx
    jae     .Lcms_p2_32_loop

    cmpq    $16, %rcx
    jb      .Lcms_p2_tail
    .p2align 4
.Lcms_p2_16_loop:
    vmovups 0(%r8), %zmm4
    vsubps  %zmm16, %zmm4, %zmm4
    vmaxps  %zmm17, %zmm4, %zmm4
    vmulps  %zmm18, %zmm4, %zmm6
    vrndscaleps $0x08, %zmm6, %zmm6
    vfnmadd231ps %zmm6, %zmm19, %zmm4
    vfnmadd231ps %zmm6, %zmm20, %zmm4
    vmovaps %zmm26, %zmm8
    vfmadd213ps %zmm25, %zmm4, %zmm8
    vfmadd213ps %zmm24, %zmm4, %zmm8
    vfmadd213ps %zmm23, %zmm4, %zmm8
    vfmadd213ps %zmm22, %zmm4, %zmm8
    vfmadd213ps %zmm21, %zmm4, %zmm8
    vcvtps2dq %zmm6, %zmm6
    vpaddd  %zmm27, %zmm6, %zmm6
    vpslld  $23, %zmm6, %zmm6
    vmulps  %zmm6, %zmm8, %zmm8
    vmovups %zmm8, 0(%r8)
    vaddps  %zmm8, %zmm0, %zmm0
    addq    $64, %r8
    subq    $16, %rcx
    cmpq    $16, %rcx
    jae     .Lcms_p2_16_loop

.Lcms_p2_tail:
    testq   %rcx, %rcx
    je      .Lcms_p2_reduce
    movl    $1, %r9d
    shll    %cl, %r9d
    subl    $1, %r9d
    kmovw   %r9d, %k1
    vmovups 0(%r8), %zmm4{%k1}{z}
    vsubps  %zmm16, %zmm4, %zmm4
    vmaxps  %zmm17, %zmm4, %zmm4
    vmulps  %zmm18, %zmm4, %zmm6
    vrndscaleps $0x08, %zmm6, %zmm6
    vfnmadd231ps %zmm6, %zmm19, %zmm4
    vfnmadd231ps %zmm6, %zmm20, %zmm4
    vmovaps %zmm26, %zmm8
    vfmadd213ps %zmm25, %zmm4, %zmm8
    vfmadd213ps %zmm24, %zmm4, %zmm8
    vfmadd213ps %zmm23, %zmm4, %zmm8
    vfmadd213ps %zmm22, %zmm4, %zmm8
    vfmadd213ps %zmm21, %zmm4, %zmm8
    vcvtps2dq %zmm6, %zmm6
    vpaddd  %zmm27, %zmm6, %zmm6
    vpslld  $23, %zmm6, %zmm6
    vmulps  %zmm6, %zmm8, %zmm8
    vmovups %zmm8, 0(%r8){%k1}
    vaddps  %zmm8, %zmm0, %zmm0{%k1}

.Lcms_p2_reduce:
    vaddps  %zmm1, %zmm0, %zmm0
    vextractf64x4 $1, %zmm0, %ymm1
    vaddps  %ymm1, %ymm0, %ymm0
    vextractf128 $1, %ymm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vshufps $0x0e, %xmm0, %xmm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vshufps $0x01, %xmm0, %xmm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0

    # inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f
    vxorps  %xmm2, %xmm2, %xmm2
    vucomiss %xmm2, %xmm0
    jbe     .Lcms_inv_zero
    jp      .Lcms_inv_zero
    vmovss  .Lc_one(%rip), %xmm1
    vdivss  %xmm0, %xmm1, %xmm0
    jmp     .Lcms_inv_bcast
.Lcms_inv_zero:
    vxorps  %xmm0, %xmm0, %xmm0
.Lcms_inv_bcast:
    vbroadcastss %xmm0, %zmm16          # zmm16 = inv_sum

    # -------------------------------------------------------------------------
    # Pass 3a: multiply scores[0..vlen-1] *= inv_sum (4-ZMM unroll + k-mask tail)
    # -------------------------------------------------------------------------
    movq    %rdi, %r8
    movq    %rdx, %rcx
    cmpq    $64, %rcx
    jb      .Lcms_p3_16_check
    .p2align 4
.Lcms_p3_64_loop:
    vmovups 0(%r8), %zmm4
    vmovups 64(%r8), %zmm5
    vmovups 128(%r8), %zmm6
    vmovups 192(%r8), %zmm7
    vmulps  %zmm16, %zmm4, %zmm4
    vmulps  %zmm16, %zmm5, %zmm5
    vmulps  %zmm16, %zmm6, %zmm6
    vmulps  %zmm16, %zmm7, %zmm7
    vmovups %zmm4, 0(%r8)
    vmovups %zmm5, 64(%r8)
    vmovups %zmm6, 128(%r8)
    vmovups %zmm7, 192(%r8)
    addq    $256, %r8
    subq    $64, %rcx
    cmpq    $64, %rcx
    jae     .Lcms_p3_64_loop

.Lcms_p3_16_check:
    cmpq    $16, %rcx
    jb      .Lcms_p3_tail
    .p2align 4
.Lcms_p3_16_loop:
    vmovups 0(%r8), %zmm4
    vmulps  %zmm16, %zmm4, %zmm4
    vmovups %zmm4, 0(%r8)
    addq    $64, %r8
    subq    $16, %rcx
    cmpq    $16, %rcx
    jae     .Lcms_p3_16_loop

.Lcms_p3_tail:
    testq   %rcx, %rcx
    je      .Lcms_zero_setup
    movl    $1, %r9d
    shll    %cl, %r9d
    subl    $1, %r9d
    kmovw   %r9d, %k1
    vmovups 0(%r8), %zmm4{%k1}{z}
    vmulps  %zmm16, %zmm4, %zmm4{%k1}{z}
    vmovups %zmm4, 0(%r8){%k1}

    # -------------------------------------------------------------------------
    # Pass 3b: zero-fill scores[vlen..seq_len-1] = 0.0f (exact causal mask)
    # -------------------------------------------------------------------------
.Lcms_zero_setup:
    subq    %rdx, %rsi                  # zrem = seq_len - vlen
    je      .Lcms_done
    leaq    (%rdi, %rdx, 4), %r8        # ptr = scores + vlen
    movq    %rsi, %rcx
    jmp     .Lcms_zero_begin

.Lcms_zero_all:
    movq    %rdi, %r8
    movq    %rsi, %rcx

.Lcms_zero_begin:
    vxorps  %zmm0, %zmm0, %zmm0
    cmpq    $64, %rcx
    jb      .Lcms_zero_16_check
    .p2align 4
.Lcms_zero_64_loop:
    vmovups %zmm0, 0(%r8)
    vmovups %zmm0, 64(%r8)
    vmovups %zmm0, 128(%r8)
    vmovups %zmm0, 192(%r8)
    addq    $256, %r8
    subq    $64, %rcx
    cmpq    $64, %rcx
    jae     .Lcms_zero_64_loop

.Lcms_zero_16_check:
    cmpq    $16, %rcx
    jb      .Lcms_zero_tail
    .p2align 4
.Lcms_zero_16_loop:
    vmovups %zmm0, 0(%r8)
    addq    $64, %r8
    subq    $16, %rcx
    cmpq    $16, %rcx
    jae     .Lcms_zero_16_loop

.Lcms_zero_tail:
    testq   %rcx, %rcx
    je      .Lcms_done
    movl    $1, %r9d
    shll    %cl, %r9d
    subl    $1, %r9d
    kmovw   %r9d, %k1
    vmovups %zmm0, 0(%r8){%k1}

.Lcms_done:
    vzeroupper
.Lcms_ret:
    ret
    .size glimmer_asm_causal_mask_softmax_f32_avx512, .-glimmer_asm_causal_mask_softmax_f32_avx512


# -----------------------------------------------------------------------------
# void glimmer_asm_axpy_f32_avx512(
#     float* y (%rdi),
#     const float* x (%rsi),
#     float alpha (%xmm0),
#     size_t n (%rdx))
#   y[i] += alpha * x[i]
# -----------------------------------------------------------------------------
    .globl glimmer_asm_axpy_f32_avx512
    .type glimmer_asm_axpy_f32_avx512, @function
    .p2align 4
glimmer_asm_axpy_f32_avx512:
    testq   %rdx, %rdx
    je      .Laxpy_ret

    vbroadcastss %xmm0, %zmm16

    cmpq    $64, %rdx
    jb      .Laxpy_16_check
    .p2align 4
.Laxpy_64_loop:
    vmovups 0(%rdi), %zmm0
    vmovups 64(%rdi), %zmm1
    vmovups 128(%rdi), %zmm2
    vmovups 192(%rdi), %zmm3

    vfmadd231ps 0(%rsi), %zmm16, %zmm0
    vfmadd231ps 64(%rsi), %zmm16, %zmm1
    vfmadd231ps 128(%rsi), %zmm16, %zmm2
    vfmadd231ps 192(%rsi), %zmm16, %zmm3

    vmovups %zmm0, 0(%rdi)
    vmovups %zmm1, 64(%rdi)
    vmovups %zmm2, 128(%rdi)
    vmovups %zmm3, 192(%rdi)

    addq    $256, %rdi
    addq    $256, %rsi
    subq    $64, %rdx
    cmpq    $64, %rdx
    jae     .Laxpy_64_loop

.Laxpy_16_check:
    cmpq    $16, %rdx
    jb      .Laxpy_tail
    .p2align 4
.Laxpy_16_loop:
    vmovups 0(%rdi), %zmm0
    vfmadd231ps 0(%rsi), %zmm16, %zmm0
    vmovups %zmm0, 0(%rdi)
    addq    $64, %rdi
    addq    $64, %rsi
    subq    $16, %rdx
    cmpq    $16, %rdx
    jae     .Laxpy_16_loop

.Laxpy_tail:
    testq   %rdx, %rdx
    je      .Laxpy_done
    movl    %edx, %ecx
    movl    $1, %eax
    shll    %cl, %eax
    subl    $1, %eax
    kmovw   %eax, %k1
    vmovups 0(%rdi), %zmm0{%k1}{z}
    vmovups 0(%rsi), %zmm1{%k1}{z}
    vfmadd231ps %zmm1, %zmm16, %zmm0
    vmovups %zmm0, 0(%rdi){%k1}

.Laxpy_done:
    vzeroupper
.Laxpy_ret:
    ret
    .size glimmer_asm_axpy_f32_avx512, .-glimmer_asm_axpy_f32_avx512


# -----------------------------------------------------------------------------
# void glimmer_asm_elemwise_mul_add_f32_avx512(
#     const float* a (%rdi),
#     const float* b (%rsi),
#     const float* c (%rdx),
#     float* out (%rcx),
#     size_t n (%r8))
#   out[i] = a[i] * b[i] + c[i]  (supports aliasing out == c)
# -----------------------------------------------------------------------------
    .globl glimmer_asm_elemwise_mul_add_f32_avx512
    .type glimmer_asm_elemwise_mul_add_f32_avx512, @function
    .p2align 4
glimmer_asm_elemwise_mul_add_f32_avx512:
    testq   %r8, %r8
    je      .Lema_ret

    cmpq    $64, %r8
    jb      .Lema_16_check
    .p2align 4
.Lema_64_loop:
    vmovups 0(%rdi), %zmm0
    vmovups 64(%rdi), %zmm1
    vmovups 128(%rdi), %zmm2
    vmovups 192(%rdi), %zmm3

    vmovups 0(%rsi), %zmm4
    vmovups 64(%rsi), %zmm5
    vmovups 128(%rsi), %zmm6
    vmovups 192(%rsi), %zmm7

    vfmadd213ps 0(%rdx), %zmm4, %zmm0
    vfmadd213ps 64(%rdx), %zmm5, %zmm1
    vfmadd213ps 128(%rdx), %zmm6, %zmm2
    vfmadd213ps 192(%rdx), %zmm7, %zmm3

    vmovups %zmm0, 0(%rcx)
    vmovups %zmm1, 64(%rcx)
    vmovups %zmm2, 128(%rcx)
    vmovups %zmm3, 192(%rcx)

    addq    $256, %rdi
    addq    $256, %rsi
    addq    $256, %rdx
    addq    $256, %rcx
    subq    $64, %r8
    cmpq    $64, %r8
    jae     .Lema_64_loop

.Lema_16_check:
    cmpq    $16, %r8
    jb      .Lema_tail
    .p2align 4
.Lema_16_loop:
    vmovups 0(%rdi), %zmm0
    vmovups 0(%rsi), %zmm4
    vfmadd213ps 0(%rdx), %zmm4, %zmm0
    vmovups %zmm0, 0(%rcx)
    addq    $64, %rdi
    addq    $64, %rsi
    addq    $64, %rdx
    addq    $64, %rcx
    subq    $16, %r8
    cmpq    $16, %r8
    jae     .Lema_16_loop

.Lema_tail:
    testq   %r8, %r8
    je      .Lema_done
    movq    %rcx, %r10          # preserve out pointer
    movl    %r8d, %ecx
    movl    $1, %eax
    shll    %cl, %eax
    subl    $1, %eax
    kmovw   %eax, %k1
    vmovups 0(%rdi), %zmm0{%k1}{z}
    vmovups 0(%rsi), %zmm1{%k1}{z}
    vmovups 0(%rdx), %zmm2{%k1}{z}
    vfmadd213ps %zmm2, %zmm1, %zmm0
    vmovups %zmm0, 0(%r10){%k1}

.Lema_done:
    vzeroupper
.Lema_ret:
    ret
    .size glimmer_asm_elemwise_mul_add_f32_avx512, .-glimmer_asm_elemwise_mul_add_f32_avx512

    .section .note.GNU-stack,"",@progbits
