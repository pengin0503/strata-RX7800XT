#if defined(__x86_64__) && !defined(_WIN32)

    .section .rodata
    .align 64
.L_one_f32:
    .long 0x3f800000          # 1.0f
.L_two_f32:
    .long 0x40000000          # 2.0f
.L_inv128_f32:
    .long 0x3c000000          # 1.0f / 128.0f
.L_clamp_hi_f32:
    .long 0x42ae0000          # +87.0f
.L_clamp_lo_f32:
    .long 0xc2ae0000          # -87.0f
.L_log2e_f32:
    .long 0x3fb8aa3b          # 1.4426950408889634f
.L_ln2_hi_f32:
    .long 0x3f317200          # 0.693145751953125f
.L_ln2_lo_f32:
    .long 0x35bfbe8e          # 1.428606765330187e-6f
.L_exp_c5_f32:
    .long 0x3c088889          # 1/120
.L_exp_c4_f32:
    .long 0x3d2aaaab          # 1/24
.L_exp_c3_f32:
    .long 0x3e2aaaab          # 1/6
.L_exp_c2_f32:
    .long 0x3f000000          # 1/2
.L_bias127_i32:
    .long 127

    .text

/*
 * void glimmer_asm_qknorm_heads_f32_avx512(
 *     float* qk,            // %rdi
 *     const float* weight,  // %rsi
 *     size_t n_heads,       // %rdx
 *     size_t head_dim,      // %rcx
 *     float eps);           // %xmm0
 */
    .globl glimmer_asm_qknorm_heads_f32_avx512
    .type glimmer_asm_qknorm_heads_f32_avx512, @function
    .align 16
glimmer_asm_qknorm_heads_f32_avx512:
    testq %rdx, %rdx
    jz .Lqknorm_ret
    testq %rcx, %rcx
    jz .Lqknorm_ret

    vmovss %xmm0, %xmm0, %xmm16          # eps in xmm16
    vmovss .L_one_f32(%rip), %xmm18      # 1.0f in xmm18

    cmpq $128, %rcx
    je .Lqknorm_hd128

    /* General AVX-512F path for arbitrary head_dim */
    vcvtusi2ssq %rcx, %xmm17, %xmm17     # (float)head_dim
    vdivss %xmm17, %xmm18, %xmm17        # inv_head_dim = 1.0f / head_dim

    movq %rcx, %r10
    shrq $4, %r10                        # full 16-float vectors
    movq %rcx, %r9
    andq $15, %r9                        # tail elements (0..15)
    movl $1, %eax
    shlxl %r9d, %eax, %eax
    decl %eax
    kmovw %eax, %k1                      # k1 = tail mask

.Lqknorm_gen_head_loop:
    /* Pass 1: sum of squares */
    vxorps %zmm8, %zmm8, %zmm8
    movq %rdi, %r8
    movq %r10, %rax
    testq %rax, %rax
    jz .Lqknorm_gen_sum_tail
.Lqknorm_gen_sum_vec:
    vmovups (%r8), %zmm0
    vfmadd231ps %zmm0, %zmm0, %zmm8
    addq $64, %r8
    decq %rax
    jnz .Lqknorm_gen_sum_vec
.Lqknorm_gen_sum_tail:
    testq %r9, %r9
    jz .Lqknorm_gen_reduce
    vmovups (%r8), %zmm0{%k1}{z}
    vfmadd231ps %zmm0, %zmm0, %zmm8

.Lqknorm_gen_reduce:
    vextractf64x4 $1, %zmm8, %ymm9
    vaddps %ymm9, %ymm8, %ymm8
    vextractf128 $1, %ymm8, %xmm9
    vaddps %xmm9, %xmm8, %xmm8
    vmovshdup %xmm8, %xmm9
    vaddps %xmm9, %xmm8, %xmm8
    vmovhlps %xmm8, %xmm8, %xmm9
    vaddss %xmm9, %xmm8, %xmm8

    vfmadd213ss %xmm16, %xmm17, %xmm8    # mean_sq + eps
    vsqrtss %xmm8, %xmm8, %xmm8          # sqrt(mean_sq + eps)
    vdivss %xmm8, %xmm18, %xmm8          # inv_rms = 1.0f / sqrt(...)
    vbroadcastss %xmm8, %zmm8

    /* Pass 2: normalize in-place and multiply by weight */
    movq %rdi, %r8
    movq %rsi, %r11
    movq %r10, %rax
    testq %rax, %rax
    jz .Lqknorm_gen_norm_tail
.Lqknorm_gen_norm_vec:
    vmovups (%r8), %zmm0
    vmulps %zmm8, %zmm0, %zmm0
    vmulps (%r11), %zmm0, %zmm0
    vmovups %zmm0, (%r8)
    addq $64, %r8
    addq $64, %r11
    decq %rax
    jnz .Lqknorm_gen_norm_vec
.Lqknorm_gen_norm_tail:
    testq %r9, %r9
    jz .Lqknorm_gen_next_head
    vmovups (%r8), %zmm0{%k1}{z}
    vmulps %zmm8, %zmm0, %zmm0
    vmulps (%r11), %zmm0, %zmm0{%k1}{z}
    vmovups %zmm0, (%r8){%k1}

.Lqknorm_gen_next_head:
    leaq (%rdi, %rcx, 4), %rdi
    decq %rdx
    jnz .Lqknorm_gen_head_loop
    vzeroupper
    ret

    /* Fast path: head_dim == 128 (all 128 floats kept in zmm0..zmm7, single load) */
    .align 16
.Lqknorm_hd128:
    vmovss .L_inv128_f32(%rip), %xmm17
    /* Preload weights once across all heads into zmm20..zmm27 */
    vmovups   0(%rsi), %zmm20
    vmovups  64(%rsi), %zmm21
    vmovups 128(%rsi), %zmm22
    vmovups 192(%rsi), %zmm23
    vmovups 256(%rsi), %zmm24
    vmovups 320(%rsi), %zmm25
    vmovups 384(%rsi), %zmm26
    vmovups 448(%rsi), %zmm27

.Lqknorm_hd128_loop:
    vmovups   0(%rdi), %zmm0
    vmovups  64(%rdi), %zmm1
    vmovups 128(%rdi), %zmm2
    vmovups 192(%rdi), %zmm3
    vmovups 256(%rdi), %zmm4
    vmovups 320(%rdi), %zmm5
    vmovups 384(%rdi), %zmm6
    vmovups 448(%rdi), %zmm7

    vmulps %zmm0, %zmm0, %zmm8
    vmulps %zmm1, %zmm1, %zmm9
    vmulps %zmm2, %zmm2, %zmm10
    vmulps %zmm3, %zmm3, %zmm11
    vfmadd231ps %zmm4, %zmm4, %zmm8
    vfmadd231ps %zmm5, %zmm5, %zmm9
    vfmadd231ps %zmm6, %zmm6, %zmm10
    vfmadd231ps %zmm7, %zmm7, %zmm11

    /* Overlap weight multiply with horizontal sum & sqrt/div */
    vmulps %zmm20, %zmm0, %zmm0
    vmulps %zmm21, %zmm1, %zmm1
    vmulps %zmm22, %zmm2, %zmm2
    vmulps %zmm23, %zmm3, %zmm3
    vmulps %zmm24, %zmm4, %zmm4
    vmulps %zmm25, %zmm5, %zmm5
    vmulps %zmm26, %zmm6, %zmm6
    vmulps %zmm27, %zmm7, %zmm7

    vaddps %zmm9, %zmm8, %zmm8
    vaddps %zmm11, %zmm10, %zmm10
    vaddps %zmm10, %zmm8, %zmm8

    vextractf64x4 $1, %zmm8, %ymm9
    vaddps %ymm9, %ymm8, %ymm8
    vextractf128 $1, %ymm8, %xmm9
    vaddps %xmm9, %xmm8, %xmm8
    vmovshdup %xmm8, %xmm9
    vaddps %xmm9, %xmm8, %xmm8
    vmovhlps %xmm8, %xmm8, %xmm9
    vaddss %xmm9, %xmm8, %xmm8

    vfmadd213ss %xmm16, %xmm17, %xmm8    # mean_sq + eps
    vsqrtss %xmm8, %xmm8, %xmm8
    vdivss %xmm8, %xmm18, %xmm8
    vbroadcastss %xmm8, %zmm8

    vmulps %zmm8, %zmm0, %zmm0
    vmulps %zmm8, %zmm1, %zmm1
    vmulps %zmm8, %zmm2, %zmm2
    vmulps %zmm8, %zmm3, %zmm3
    vmulps %zmm8, %zmm4, %zmm4
    vmulps %zmm8, %zmm5, %zmm5
    vmulps %zmm8, %zmm6, %zmm6
    vmulps %zmm8, %zmm7, %zmm7

    vmovups %zmm0,   0(%rdi)
    vmovups %zmm1,  64(%rdi)
    vmovups %zmm2, 128(%rdi)
    vmovups %zmm3, 192(%rdi)
    vmovups %zmm4, 256(%rdi)
    vmovups %zmm5, 320(%rdi)
    vmovups %zmm6, 384(%rdi)
    vmovups %zmm7, 448(%rdi)

    addq $512, %rdi
    decq %rdx
    jnz .Lqknorm_hd128_loop

.Lqknorm_ret:
    vzeroupper
    ret
    .size glimmer_asm_qknorm_heads_f32_avx512, .-glimmer_asm_qknorm_heads_f32_avx512


/*
 * void glimmer_asm_gated_attn_sigmoid_mul_f32_avx512(
 *     const float* attn,  // %rdi
 *     const float* gate,  // %rsi
 *     float* out,         // %rdx
 *     size_t n);          // %rcx
 *
 * Computes out[i] = attn[i] / (1.0f + expf(-gate[i]))
 * using Cody-Waite range-reduced degree-5 exp polynomial + vrcp14ps + 1 NR step.
 * 4-ZMM unrolled (64 floats/iter) + 1-ZMM loop + k-mask tail.
 */
    .globl glimmer_asm_gated_attn_sigmoid_mul_f32_avx512
    .type glimmer_asm_gated_attn_sigmoid_mul_f32_avx512, @function
    .align 16
glimmer_asm_gated_attn_sigmoid_mul_f32_avx512:
    testq %rcx, %rcx
    jz .Lsig_ret

    /* Broadcast constants to zmm16..zmm27 */
    vbroadcastss .L_clamp_hi_f32(%rip), %zmm16
    vbroadcastss .L_clamp_lo_f32(%rip), %zmm17
    vbroadcastss .L_log2e_f32(%rip),    %zmm18
    vbroadcastss .L_ln2_hi_f32(%rip),   %zmm19
    vbroadcastss .L_ln2_lo_f32(%rip),   %zmm20
    vbroadcastss .L_exp_c5_f32(%rip),   %zmm21
    vbroadcastss .L_exp_c4_f32(%rip),   %zmm22
    vbroadcastss .L_exp_c3_f32(%rip),   %zmm23
    vbroadcastss .L_exp_c2_f32(%rip),   %zmm24
    vbroadcastss .L_one_f32(%rip),      %zmm25
    vbroadcastss .L_two_f32(%rip),      %zmm26
    vpbroadcastd .L_bias127_i32(%rip),  %zmm27

    cmpq $64, %rcx
    jb .Lsig_loop16_check

    .align 16
.Lsig_loop64:
    /* y = clamp(-gate, -87.0f, +87.0f) */
    vxorps %zmm0, %zmm0, %zmm0
    vsubps   0(%rsi), %zmm0, %zmm4
    vsubps  64(%rsi), %zmm0, %zmm5
    vsubps 128(%rsi), %zmm0, %zmm6
    vsubps 192(%rsi), %zmm0, %zmm7

    vminps %zmm16, %zmm4, %zmm4
    vminps %zmm16, %zmm5, %zmm5
    vminps %zmm16, %zmm6, %zmm6
    vminps %zmm16, %zmm7, %zmm7

    vmaxps %zmm17, %zmm4, %zmm4
    vmaxps %zmm17, %zmm5, %zmm5
    vmaxps %zmm17, %zmm6, %zmm6
    vmaxps %zmm17, %zmm7, %zmm7

    /* n = round(y * log2(e)) */
    vmulps %zmm18, %zmm4, %zmm8
    vmulps %zmm18, %zmm5, %zmm9
    vmulps %zmm18, %zmm6, %zmm10
    vmulps %zmm18, %zmm7, %zmm11

    vrndscaleps $0, %zmm8,  %zmm8
    vrndscaleps $0, %zmm9,  %zmm9
    vrndscaleps $0, %zmm10, %zmm10
    vrndscaleps $0, %zmm11, %zmm11

    /* r = y - n * LN2_HI - n * LN2_LO (Cody-Waite) */
    vfnmadd231ps %zmm19, %zmm8,  %zmm4
    vfnmadd231ps %zmm19, %zmm9,  %zmm5
    vfnmadd231ps %zmm19, %zmm10, %zmm6
    vfnmadd231ps %zmm19, %zmm11, %zmm7

    vfnmadd231ps %zmm20, %zmm8,  %zmm4
    vfnmadd231ps %zmm20, %zmm9,  %zmm5
    vfnmadd231ps %zmm20, %zmm10, %zmm6
    vfnmadd231ps %zmm20, %zmm11, %zmm7

    /* 2^n in zmm8..zmm11 */
    vcvtps2dq %zmm8,  %zmm8
    vcvtps2dq %zmm9,  %zmm9
    vcvtps2dq %zmm10, %zmm10
    vcvtps2dq %zmm11, %zmm11

    vpaddd %zmm27, %zmm8,  %zmm8
    vpaddd %zmm27, %zmm9,  %zmm9
    vpaddd %zmm27, %zmm10, %zmm10
    vpaddd %zmm27, %zmm11, %zmm11

    vpslld $23, %zmm8,  %zmm8
    vpslld $23, %zmm9,  %zmm9
    vpslld $23, %zmm10, %zmm10
    vpslld $23, %zmm11, %zmm11

    /* Horner degree-5 polynomial for exp(r) */
    vmovaps %zmm21, %zmm0
    vmovaps %zmm21, %zmm1
    vmovaps %zmm21, %zmm2
    vmovaps %zmm21, %zmm3

    vfmadd213ps %zmm22, %zmm4, %zmm0
    vfmadd213ps %zmm22, %zmm5, %zmm1
    vfmadd213ps %zmm22, %zmm6, %zmm2
    vfmadd213ps %zmm22, %zmm7, %zmm3

    vfmadd213ps %zmm23, %zmm4, %zmm0
    vfmadd213ps %zmm23, %zmm5, %zmm1
    vfmadd213ps %zmm23, %zmm6, %zmm2
    vfmadd213ps %zmm23, %zmm7, %zmm3

    vfmadd213ps %zmm24, %zmm4, %zmm0
    vfmadd213ps %zmm24, %zmm5, %zmm1
    vfmadd213ps %zmm24, %zmm6, %zmm2
    vfmadd213ps %zmm24, %zmm7, %zmm3

    vfmadd213ps %zmm25, %zmm4, %zmm0
    vfmadd213ps %zmm25, %zmm5, %zmm1
    vfmadd213ps %zmm25, %zmm6, %zmm2
    vfmadd213ps %zmm25, %zmm7, %zmm3

    vfmadd213ps %zmm25, %zmm4, %zmm0
    vfmadd213ps %zmm25, %zmm5, %zmm1
    vfmadd213ps %zmm25, %zmm6, %zmm2
    vfmadd213ps %zmm25, %zmm7, %zmm3

    /* denom = 1.0f + exp(r) * 2^n */
    vfmadd213ps %zmm25, %zmm8,  %zmm0
    vfmadd213ps %zmm25, %zmm9,  %zmm1
    vfmadd213ps %zmm25, %zmm10, %zmm2
    vfmadd213ps %zmm25, %zmm11, %zmm3

    /* inv = rcp14(denom), 1 NR step: inv = inv * (2.0 - denom * inv) */
    vrcp14ps %zmm0, %zmm4
    vrcp14ps %zmm1, %zmm5
    vrcp14ps %zmm2, %zmm6
    vrcp14ps %zmm3, %zmm7

    vmovaps %zmm26, %zmm8
    vmovaps %zmm26, %zmm9
    vmovaps %zmm26, %zmm10
    vmovaps %zmm26, %zmm11

    vfnmadd231ps %zmm0, %zmm4, %zmm8
    vfnmadd231ps %zmm1, %zmm5, %zmm9
    vfnmadd231ps %zmm2, %zmm6, %zmm10
    vfnmadd231ps %zmm3, %zmm7, %zmm11

    vmulps %zmm8,  %zmm4, %zmm4
    vmulps %zmm9,  %zmm5, %zmm5
    vmulps %zmm10, %zmm6, %zmm6
    vmulps %zmm11, %zmm7, %zmm7

    /* out = attn * sigmoid */
    vmulps   0(%rdi), %zmm4, %zmm4
    vmulps  64(%rdi), %zmm5, %zmm5
    vmulps 128(%rdi), %zmm6, %zmm6
    vmulps 192(%rdi), %zmm7, %zmm7

    vmovups %zmm4,   0(%rdx)
    vmovups %zmm5,  64(%rdx)
    vmovups %zmm6, 128(%rdx)
    vmovups %zmm7, 192(%rdx)

    addq $256, %rdi
    addq $256, %rsi
    addq $256, %rdx
    subq $64, %rcx
    cmpq $64, %rcx
    jae .Lsig_loop64

.Lsig_loop16_check:
    cmpq $16, %rcx
    jb .Lsig_tail_check

    .align 16
.Lsig_loop16:
    vxorps %zmm0, %zmm0, %zmm0
    vsubps (%rsi), %zmm0, %zmm4
    vminps %zmm16, %zmm4, %zmm4
    vmaxps %zmm17, %zmm4, %zmm4

    vmulps %zmm18, %zmm4, %zmm8
    vrndscaleps $0, %zmm8, %zmm8
    vfnmadd231ps %zmm19, %zmm8, %zmm4
    vfnmadd231ps %zmm20, %zmm8, %zmm4

    vcvtps2dq %zmm8, %zmm8
    vpaddd %zmm27, %zmm8, %zmm8
    vpslld $23, %zmm8, %zmm8

    vmovaps %zmm21, %zmm0
    vfmadd213ps %zmm22, %zmm4, %zmm0
    vfmadd213ps %zmm23, %zmm4, %zmm0
    vfmadd213ps %zmm24, %zmm4, %zmm0
    vfmadd213ps %zmm25, %zmm4, %zmm0
    vfmadd213ps %zmm25, %zmm4, %zmm0

    vfmadd213ps %zmm25, %zmm8, %zmm0

    vrcp14ps %zmm0, %zmm4
    vmovaps %zmm26, %zmm8
    vfnmadd231ps %zmm0, %zmm4, %zmm8
    vmulps %zmm8, %zmm4, %zmm4

    vmulps (%rdi), %zmm4, %zmm4
    vmovups %zmm4, (%rdx)

    addq $64, %rdi
    addq $64, %rsi
    addq $64, %rdx
    subq $16, %rcx
    cmpq $16, %rcx
    jae .Lsig_loop16

.Lsig_tail_check:
    testq %rcx, %rcx
    jz .Lsig_ret

    movl $1, %eax
    shlxl %ecx, %eax, %eax
    decl %eax
    kmovw %eax, %k1

    vxorps %zmm0, %zmm0, %zmm0
    vmovups (%rsi), %zmm5{%k1}{z}
    vsubps %zmm5, %zmm0, %zmm4
    vminps %zmm16, %zmm4, %zmm4
    vmaxps %zmm17, %zmm4, %zmm4

    vmulps %zmm18, %zmm4, %zmm8
    vrndscaleps $0, %zmm8, %zmm8
    vfnmadd231ps %zmm19, %zmm8, %zmm4
    vfnmadd231ps %zmm20, %zmm8, %zmm4

    vcvtps2dq %zmm8, %zmm8
    vpaddd %zmm27, %zmm8, %zmm8
    vpslld $23, %zmm8, %zmm8

    vmovaps %zmm21, %zmm0
    vfmadd213ps %zmm22, %zmm4, %zmm0
    vfmadd213ps %zmm23, %zmm4, %zmm0
    vfmadd213ps %zmm24, %zmm4, %zmm0
    vfmadd213ps %zmm25, %zmm4, %zmm0
    vfmadd213ps %zmm25, %zmm4, %zmm0

    vfmadd213ps %zmm25, %zmm8, %zmm0

    vrcp14ps %zmm0, %zmm4
    vmovaps %zmm26, %zmm8
    vfnmadd231ps %zmm0, %zmm4, %zmm8
    vmulps %zmm8, %zmm4, %zmm4

    vmovups (%rdi), %zmm5{%k1}{z}
    vmulps %zmm5, %zmm4, %zmm4
    vmovups %zmm4, (%rdx){%k1}

.Lsig_ret:
    vzeroupper
    ret
    .size glimmer_asm_gated_attn_sigmoid_mul_f32_avx512, .-glimmer_asm_gated_attn_sigmoid_mul_f32_avx512


/*
 * void glimmer_asm_swa_ring_kv_copy_f16_avx512(
 *     const uint16_t* src_kv,  // %rdi
 *     uint16_t* ring_buf,      // %rsi
 *     size_t slot_idx,         // %rdx
 *     size_t kv_dim);          // %rcx
 *
 * Copies kv_dim uint16_t elements (kv_dim * 2 bytes) from src_kv to
 * ring_buf + slot_idx * kv_dim using 512-bit ZMM loads/stores + tail.
 */
    .globl glimmer_asm_swa_ring_kv_copy_f16_avx512
    .type glimmer_asm_swa_ring_kv_copy_f16_avx512, @function
    .align 16
glimmer_asm_swa_ring_kv_copy_f16_avx512:
    testq %rcx, %rcx
    jz .Lcopy_ret

    movq %rdx, %r8
    imulq %rcx, %r8
    leaq (%rsi, %r8, 2), %rsi            # dst = ring_buf + slot_idx * kv_dim
    leaq (%rcx, %rcx), %rcx              # nbytes = kv_dim * 2

    cmpq $256, %rcx
    jb .Lcopy_loop64_check

    .align 16
.Lcopy_loop256:
    vmovups   0(%rdi), %zmm0
    vmovups  64(%rdi), %zmm1
    vmovups 128(%rdi), %zmm2
    vmovups 192(%rdi), %zmm3
    vmovups %zmm0,   0(%rsi)
    vmovups %zmm1,  64(%rsi)
    vmovups %zmm2, 128(%rsi)
    vmovups %zmm3, 192(%rsi)
    addq $256, %rdi
    addq $256, %rsi
    subq $256, %rcx
    cmpq $256, %rcx
    jae .Lcopy_loop256

.Lcopy_loop64_check:
    cmpq $64, %rcx
    jb .Lcopy_tail32

    .align 16
.Lcopy_loop64:
    vmovups (%rdi), %zmm0
    vmovups %zmm0, (%rsi)
    addq $64, %rdi
    addq $64, %rsi
    subq $64, %rcx
    cmpq $64, %rcx
    jae .Lcopy_loop64

.Lcopy_tail32:
    cmpq $32, %rcx
    jb .Lcopy_tail16
    vmovups (%rdi), %ymm0
    vmovups %ymm0, (%rsi)
    addq $32, %rdi
    addq $32, %rsi
    subq $32, %rcx

.Lcopy_tail16:
    cmpq $16, %rcx
    jb .Lcopy_tail8
    vmovups (%rdi), %xmm0
    vmovups %xmm0, (%rsi)
    addq $16, %rdi
    addq $16, %rsi
    subq $16, %rcx

.Lcopy_tail8:
    cmpq $8, %rcx
    jb .Lcopy_tail4
    movq (%rdi), %rax
    movq %rax, (%rsi)
    addq $8, %rdi
    addq $8, %rsi
    subq $8, %rcx

.Lcopy_tail4:
    cmpq $4, %rcx
    jb .Lcopy_tail2
    movl (%rdi), %eax
    movl %eax, (%rsi)
    addq $4, %rdi
    addq $4, %rsi
    subq $4, %rcx

.Lcopy_tail2:
    cmpq $2, %rcx
    jb .Lcopy_tail1
    movw (%rdi), %ax
    movw %ax, (%rsi)
    addq $2, %rdi
    addq $2, %rsi
    subq $2, %rcx

.Lcopy_tail1:
    testq %rcx, %rcx
    jz .Lcopy_ret
    movb (%rdi), %al
    movb %al, (%rsi)

.Lcopy_ret:
    vzeroupper
    ret
    .size glimmer_asm_swa_ring_kv_copy_f16_avx512, .-glimmer_asm_swa_ring_kv_copy_f16_avx512

#endif /* defined(__x86_64__) && !defined(_WIN32) */

    .section .note.GNU-stack,"",@progbits
