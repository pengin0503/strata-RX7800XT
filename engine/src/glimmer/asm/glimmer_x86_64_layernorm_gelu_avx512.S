// ============================================================================
// Model-Agnostic x86-64 AVX-512F GAS Assembly (AT&T syntax)
// Universal Transformer Ops: LayerNorm, GELU-tanh, GeGLU
//
// Strictly uses AVX-512F + AVX/SSE2 (no AVX-512DQ/BW/VL required).
// System V AMD64 ABI, PIE-safe RIP-relative constant pool.
// Zero hardcoded model dimensions.
// ============================================================================

#if defined(__x86_64__) && !defined(_WIN32)
.att_syntax

.section .rodata
.align 4
.LC_zero:
    .float 0.0
.LC_one:
    .float 1.0
.LC_ten:
    .float 10.0
.LC_min_t:
    .float -126.0
.LC_sqrt_2_pi:
    .float 0.7978845608028654
.LC_gelu_coeff:
    // sqrt(2/pi) * 0.044715
    .float 0.035677408136300125
.LC_neg2_log2e:
    // -2.0 * log2(e)
    .float -2.8853900817779268
.LC_abs_mask:
    .long 0x7fffffff
.LC_exp_c1:
    // ln(2)
    .float 0.6931471805599453
.LC_exp_c2:
    // ln(2)^2 / 2!
    .float 0.2402265069591007
.LC_exp_c3:
    // ln(2)^3 / 3!
    .float 0.05550410866482158
.LC_exp_c4:
    // ln(2)^4 / 4!
    .float 0.009618129107628477
.LC_exp_c5:
    // ln(2)^5 / 5!
    .float 0.0013333558146428443

.text

// ============================================================================
// void glimmer_asm_layernorm_f32_avx512(
//     const float* x,       // %rdi
//     const float* weight,  // %rsi
//     const float* bias,    // %rdx (nullable)
//     float*       y,       // %rcx (may equal x for in-place)
//     size_t       n,       // %r8
//     float        eps      // %xmm0
// );
//
// Pass 1: mu = sum(x) / n
// Pass 2: var = sum((x - mu)^2) / n; inv_std = 1 / sqrt(var + eps)
// Pass 3: y[i] = (x[i] - mu) * inv_std * weight[i] + (bias ? bias[i] : 0.0f)
//
// Uses 4-ZMM unroll (64 floats/iter) + 16-float loop + k-mask tail.
// ============================================================================
.globl glimmer_asm_layernorm_f32_avx512
.type glimmer_asm_layernorm_f32_avx512, @function
.align 32
glimmer_asm_layernorm_f32_avx512:
    testq   %r8, %r8
    jz      .Lln_ret

    // ------------------------------------------------------------------------
    // Pass 1: sum(x)
    // ------------------------------------------------------------------------
    vpxord  %zmm16, %zmm16, %zmm16
    vpxord  %zmm17, %zmm17, %zmm17
    vpxord  %zmm18, %zmm18, %zmm18
    vpxord  %zmm19, %zmm19, %zmm19

    movq    %rdi, %rax          // ptr = x
    movq    %r8, %r9            // rem = n
    movq    %r9, %r10
    shrq    $6, %r10            // n / 64
    jz      .Lln_p1_16_chk

.align 16
.Lln_p1_64:
    vaddps  (%rax), %zmm16, %zmm16
    vaddps  64(%rax), %zmm17, %zmm17
    vaddps  128(%rax), %zmm18, %zmm18
    vaddps  192(%rax), %zmm19, %zmm19
    addq    $256, %rax
    decq    %r10
    jnz     .Lln_p1_64

.Lln_p1_16_chk:
    andq    $63, %r9
    movq    %r9, %r10
    shrq    $4, %r10            // (n % 64) / 16
    jz      .Lln_p1_tail_chk

.Lln_p1_16:
    vaddps  (%rax), %zmm16, %zmm16
    addq    $64, %rax
    decq    %r10
    jnz     .Lln_p1_16

.Lln_p1_tail_chk:
    andq    $15, %r9
    jz      .Lln_p1_reduce
    movl    $1, %r10d
    movl    %r9d, %r11d
    xchgq   %rcx, %r11          // use %cl for variable shift
    shll    %cl, %r10d
    xchgq   %rcx, %r11
    decl    %r10d
    kmovw   %r10d, %k1
    vmovups (%rax), %zmm20{%k1}{z}
    vaddps  %zmm20, %zmm16, %zmm16

.Lln_p1_reduce:
    vaddps  %zmm17, %zmm16, %zmm16
    vaddps  %zmm19, %zmm18, %zmm18
    vaddps  %zmm18, %zmm16, %zmm3

    // Horizontal sum of %zmm3 -> %xmm3 (AVX-512F + AVX/SSE)
    vextractf64x4 $1, %zmm3, %ymm4
    vaddps  %ymm4, %ymm3, %ymm3
    vextractf128 $1, %ymm3, %xmm4
    vaddps  %xmm4, %xmm3, %xmm3
    vshufps $0xEE, %xmm3, %xmm3, %xmm4
    vaddps  %xmm4, %xmm3, %xmm3
    vshufps $0x55, %xmm3, %xmm3, %xmm4
    vaddss  %xmm4, %xmm3, %xmm3

    // inv_n = 1.0f / float(n)
    vcvtsi2ssq %r8, %xmm21, %xmm21
    vmovss  .LC_one(%rip), %xmm22
    vdivss  %xmm21, %xmm22, %xmm6    // %xmm6  = inv_n
    vmulss  %xmm6, %xmm3, %xmm1      // %xmm1  = mu
    vbroadcastss %xmm1, %zmm1        // %zmm1  = mu

    // ------------------------------------------------------------------------
    // Pass 2: sum((x - mu)^2)
    // ------------------------------------------------------------------------
    vpxord  %zmm16, %zmm16, %zmm16
    vpxord  %zmm17, %zmm17, %zmm17
    vpxord  %zmm18, %zmm18, %zmm18
    vpxord  %zmm19, %zmm19, %zmm19

    movq    %rdi, %rax
    movq    %r8, %r9
    movq    %r9, %r10
    shrq    $6, %r10
    jz      .Lln_p2_16_chk

.align 16
.Lln_p2_64:
    vmovups     (%rax), %zmm20
    vmovups     64(%rax), %zmm21
    vmovups     128(%rax), %zmm22
    vmovups     192(%rax), %zmm23
    vsubps      %zmm1, %zmm20, %zmm20
    vsubps      %zmm1, %zmm21, %zmm21
    vsubps      %zmm1, %zmm22, %zmm22
    vsubps      %zmm1, %zmm23, %zmm23
    vfmadd231ps %zmm20, %zmm20, %zmm16
    vfmadd231ps %zmm21, %zmm21, %zmm17
    vfmadd231ps %zmm22, %zmm22, %zmm18
    vfmadd231ps %zmm23, %zmm23, %zmm19
    addq    $256, %rax
    decq    %r10
    jnz     .Lln_p2_64

.Lln_p2_16_chk:
    andq    $63, %r9
    movq    %r9, %r10
    shrq    $4, %r10
    jz      .Lln_p2_tail_chk

.Lln_p2_16:
    vmovups     (%rax), %zmm20
    vsubps      %zmm1, %zmm20, %zmm20
    vfmadd231ps %zmm20, %zmm20, %zmm16
    addq    $64, %rax
    decq    %r10
    jnz     .Lln_p2_16

.Lln_p2_tail_chk:
    andq    $15, %r9
    jz      .Lln_p2_reduce
    movl    $1, %r10d
    movl    %r9d, %r11d
    xchgq   %rcx, %r11
    shll    %cl, %r10d
    xchgq   %rcx, %r11
    decl    %r10d
    kmovw   %r10d, %k1
    vmovups (%rax), %zmm20{%k1}{z}
    vsubps  %zmm1, %zmm20, %zmm20{%k1}{z}
    vfmadd231ps %zmm20, %zmm20, %zmm16

.Lln_p2_reduce:
    vaddps  %zmm17, %zmm16, %zmm16
    vaddps  %zmm19, %zmm18, %zmm18
    vaddps  %zmm18, %zmm16, %zmm3

    vextractf64x4 $1, %zmm3, %ymm4
    vaddps  %ymm4, %ymm3, %ymm3
    vextractf128 $1, %ymm3, %xmm4
    vaddps  %xmm4, %xmm3, %xmm3
    vshufps $0xEE, %xmm3, %xmm3, %xmm4
    vaddps  %xmm4, %xmm3, %xmm3
    vshufps $0x55, %xmm3, %xmm3, %xmm4
    vaddss  %xmm4, %xmm3, %xmm3

    // var = sum_sq * inv_n; inv_std = 1.0f / sqrt(var + eps)
    vmulss  %xmm6, %xmm3, %xmm3      // %xmm6 holds inv_n
    vaddss  %xmm0, %xmm3, %xmm3      // var + eps
    vsqrtss %xmm3, %xmm3, %xmm3      // sqrt(var + eps)
    vmovss  .LC_one(%rip), %xmm2
    vdivss  %xmm3, %xmm2, %xmm2      // inv_std
    vbroadcastss %xmm2, %zmm2        // %zmm2 = inv_std

    // ------------------------------------------------------------------------
    // Pass 3: normalize + scale (+ optional bias)
    // Safe for in-place y == x (x is fully consumed before each store).
    // ------------------------------------------------------------------------
    testq   %rdx, %rdx
    jz      .Lln_p3_nobias

    // --- With bias ---
    movq    %r8, %r9
    movq    %r9, %r10
    shrq    $6, %r10
    jz      .Lln_p3b_16_chk

.align 16
.Lln_p3b_64:
    vmovups     (%rdi), %zmm16
    vmovups     64(%rdi), %zmm17
    vmovups     128(%rdi), %zmm18
    vmovups     192(%rdi), %zmm19
    vsubps      %zmm1, %zmm16, %zmm16
    vsubps      %zmm1, %zmm17, %zmm17
    vsubps      %zmm1, %zmm18, %zmm18
    vsubps      %zmm1, %zmm19, %zmm19
    vmulps      %zmm2, %zmm16, %zmm16
    vmulps      %zmm2, %zmm17, %zmm17
    vmulps      %zmm2, %zmm18, %zmm18
    vmulps      %zmm2, %zmm19, %zmm19
    vmovups     (%rsi), %zmm20
    vmovups     64(%rsi), %zmm21
    vmovups     128(%rsi), %zmm22
    vmovups     192(%rsi), %zmm23
    vfmadd213ps (%rdx), %zmm20, %zmm16
    vfmadd213ps 64(%rdx), %zmm21, %zmm17
    vfmadd213ps 128(%rdx), %zmm22, %zmm18
    vfmadd213ps 192(%rdx), %zmm23, %zmm19
    vmovups     %zmm16, (%rcx)
    vmovups     %zmm17, 64(%rcx)
    vmovups     %zmm18, 128(%rcx)
    vmovups     %zmm19, 192(%rcx)
    addq    $256, %rdi
    addq    $256, %rsi
    addq    $256, %rdx
    addq    $256, %rcx
    decq    %r10
    jnz     .Lln_p3b_64

.Lln_p3b_16_chk:
    andq    $63, %r9
    movq    %r9, %r10
    shrq    $4, %r10
    jz      .Lln_p3b_tail_chk

.Lln_p3b_16:
    vmovups     (%rdi), %zmm16
    vsubps      %zmm1, %zmm16, %zmm16
    vmulps      %zmm2, %zmm16, %zmm16
    vmovups     (%rsi), %zmm20
    vfmadd213ps (%rdx), %zmm20, %zmm16
    vmovups     %zmm16, (%rcx)
    addq    $64, %rdi
    addq    $64, %rsi
    addq    $64, %rdx
    addq    $64, %rcx
    decq    %r10
    jnz     .Lln_p3b_16

.Lln_p3b_tail_chk:
    andq    $15, %r9
    jz      .Lln_done
    movl    $1, %r10d
    movl    %r9d, %r11d
    xchgq   %rcx, %r11
    shll    %cl, %r10d
    xchgq   %rcx, %r11
    decl    %r10d
    kmovw   %r10d, %k1
    vmovups (%rdi), %zmm16{%k1}{z}
    vmovups (%rsi), %zmm17{%k1}{z}
    vmovups (%rdx), %zmm18{%k1}{z}
    vsubps  %zmm1, %zmm16, %zmm16
    vmulps  %zmm2, %zmm16, %zmm16
    vfmadd213ps %zmm18, %zmm17, %zmm16
    vmovups %zmm16, (%rcx){%k1}
    jmp     .Lln_done

.align 16
.Lln_p3_nobias:
    // --- Without bias ---
    movq    %r8, %r9
    movq    %r9, %r10
    shrq    $6, %r10
    jz      .Lln_p3n_16_chk

.align 16
.Lln_p3n_64:
    vmovups (%rdi), %zmm16
    vmovups 64(%rdi), %zmm17
    vmovups 128(%rdi), %zmm18
    vmovups 192(%rdi), %zmm19
    vsubps  %zmm1, %zmm16, %zmm16
    vsubps  %zmm1, %zmm17, %zmm17
    vsubps  %zmm1, %zmm18, %zmm18
    vsubps  %zmm1, %zmm19, %zmm19
    vmulps  %zmm2, %zmm16, %zmm16
    vmulps  %zmm2, %zmm17, %zmm17
    vmulps  %zmm2, %zmm18, %zmm18
    vmulps  %zmm2, %zmm19, %zmm19
    vmulps  (%rsi), %zmm16, %zmm16
    vmulps  64(%rsi), %zmm17, %zmm17
    vmulps  128(%rsi), %zmm18, %zmm18
    vmulps  192(%rsi), %zmm19, %zmm19
    vmovups %zmm16, (%rcx)
    vmovups %zmm17, 64(%rcx)
    vmovups %zmm18, 128(%rcx)
    vmovups %zmm19, 192(%rcx)
    addq    $256, %rdi
    addq    $256, %rsi
    addq    $256, %rcx
    decq    %r10
    jnz     .Lln_p3n_64

.Lln_p3n_16_chk:
    andq    $63, %r9
    movq    %r9, %r10
    shrq    $4, %r10
    jz      .Lln_p3n_tail_chk

.Lln_p3n_16:
    vmovups (%rdi), %zmm16
    vsubps  %zmm1, %zmm16, %zmm16
    vmulps  %zmm2, %zmm16, %zmm16
    vmulps  (%rsi), %zmm16, %zmm16
    vmovups %zmm16, (%rcx)
    addq    $64, %rdi
    addq    $64, %rsi
    addq    $64, %rcx
    decq    %r10
    jnz     .Lln_p3n_16

.Lln_p3n_tail_chk:
    andq    $15, %r9
    jz      .Lln_done
    movl    $1, %r10d
    movl    %r9d, %r11d
    xchgq   %rcx, %r11
    shll    %cl, %r10d
    xchgq   %rcx, %r11
    decl    %r10d
    kmovw   %r10d, %k1
    vmovups (%rdi), %zmm16{%k1}{z}
    vmovups (%rsi), %zmm17{%k1}{z}
    vsubps  %zmm1, %zmm16, %zmm16
    vmulps  %zmm2, %zmm16, %zmm16
    vmulps  %zmm17, %zmm16, %zmm16
    vmovups %zmm16, (%rcx){%k1}

.Lln_done:
    vzeroupper
.Lln_ret:
    ret
.size glimmer_asm_layernorm_f32_avx512, .-glimmer_asm_layernorm_f32_avx512


// ============================================================================
// Internal helper macro: GELU-tanh on 1 ZMM register
// Assumes constants loaded in %zmm16..%zmm28:
//   %zmm16 = sqrt(2/pi)
//   %zmm17 = sqrt(2/pi) * 0.044715
//   %zmm18 = -2.0 * log2(e)
//   %zmm19 = -126.0
//   %zmm20 = 1.0
//   %zmm21 = 0.0
//   %zmm22 = 10.0
//   %zmm23 = 0x7fffffff (abs mask)
//   %zmm24..%zmm28 = exp2 Taylor coeffs c1..c5
//
// Inputs:  \x (input vector), \t1..\t5 (5 scratch ZMMs), \k_sat, \k_pos
// Outputs: \t1 holds GELU_tanh(\x)
// ============================================================================
.macro GELU_TANH_ZMM x, t1, t2, t3, t4, t5, k_sat, k_pos
    vpandd      %zmm23, \x, \t2                 // abs_x
    vcmpps      $14, %zmm22, \t2, \k_sat        // k_sat = (abs_x > 10.0f)
    vcmpps      $13, %zmm21, \x, \k_pos         // k_pos = (x >= 0.0f)

    vmulps      \t2, \t2, \t3                   // x^2
    vmovaps     %zmm16, \t4                     // sqrt(2/pi)
    vfmadd231ps %zmm17, \t3, \t4                // sqrt(2/pi) * (1 + 0.044715*x^2)
    vmulps      \t4, \t2, \t3                   // |u|

    vmulps      %zmm18, \t3, \t3                // t_l2 = -2|u| * log2(e)
    vmaxps      %zmm19, \t3, \t3                // clamp to -126.0f
    vrndscaleps $0x08, \t3, \t4                 // n = round(t_l2)
    vsubps      \t4, \t3, \t5                   // f = t_l2 - n

    vmovaps     %zmm28, \t3                     // c5
    vfmadd213ps %zmm27, \t5, \t3                // c5*f + c4
    vfmadd213ps %zmm26, \t5, \t3                // ... + c3
    vfmadd213ps %zmm25, \t5, \t3                // ... + c2
    vfmadd213ps %zmm24, \t5, \t3                // ... + c1
    vfmadd213ps %zmm20, \t5, \t3                // ... + 1.0f

    vscalefps   \t4, \t3, \t3                   // e = 2^f * 2^n = exp(-2|u|)
    vaddps      %zmm20, \t3, \t4                // denom = 1.0f + e
    vblendmps   %zmm20, \t3, \t5{\k_pos}        // num = (x >= 0) ? 1.0f : e
    vdivps      \t4, \t5, \t5                   // gate_mult = num / denom
    vmulps      \x, \t5, \t1                    // y = x * gate_mult

    // Exact saturation for |x| > 10.0f: x if x > 10, else +0.0f if x < -10
    vblendmps   \x, %zmm21, \t2{\k_pos}
    vmovaps     \t2, \t1{\k_sat}
.endm

.macro LOAD_GELU_CONSTS
    vbroadcastss .LC_sqrt_2_pi(%rip), %zmm16
    vbroadcastss .LC_gelu_coeff(%rip), %zmm17
    vbroadcastss .LC_neg2_log2e(%rip), %zmm18
    vbroadcastss .LC_min_t(%rip), %zmm19
    vbroadcastss .LC_one(%rip), %zmm20
    vbroadcastss .LC_zero(%rip), %zmm21
    vbroadcastss .LC_ten(%rip), %zmm22
    vbroadcastss .LC_abs_mask(%rip), %zmm23
    vbroadcastss .LC_exp_c1(%rip), %zmm24
    vbroadcastss .LC_exp_c2(%rip), %zmm25
    vbroadcastss .LC_exp_c3(%rip), %zmm26
    vbroadcastss .LC_exp_c4(%rip), %zmm27
    vbroadcastss .LC_exp_c5(%rip), %zmm28
.endm


// ============================================================================
// void glimmer_asm_gelu_tanh_f32_avx512(
//     const float* x,  // %rdi
//     float*       y,  // %rsi (may equal x for in-place)
//     size_t       n   // %rdx
// );
// ============================================================================
.globl glimmer_asm_gelu_tanh_f32_avx512
.type glimmer_asm_gelu_tanh_f32_avx512, @function
.align 32
glimmer_asm_gelu_tanh_f32_avx512:
    testq   %rdx, %rdx
    jz      .Lgelu_ret

    LOAD_GELU_CONSTS

    movq    %rdx, %r8
    movq    %r8, %r9
    shrq    $5, %r9             // n / 32 (2x ZMM unroll)
    jz      .Lgelu_16_chk

.align 16
.Lgelu_32:
    vmovups (%rdi), %zmm0
    vmovups 64(%rdi), %zmm8

    // Interleaved 2-ZMM computation
    vpandd      %zmm23, %zmm0, %zmm2
    vpandd      %zmm23, %zmm8, %zmm10
    vcmpps      $14, %zmm22, %zmm2, %k1
    vcmpps      $14, %zmm22, %zmm10, %k3
    vcmpps      $13, %zmm21, %zmm0, %k2
    vcmpps      $13, %zmm21, %zmm8, %k4

    vmulps      %zmm2, %zmm2, %zmm3
    vmulps      %zmm10, %zmm10, %zmm11
    vmovaps     %zmm16, %zmm4
    vmovaps     %zmm16, %zmm12
    vfmadd231ps %zmm17, %zmm3, %zmm4
    vfmadd231ps %zmm17, %zmm11, %zmm12
    vmulps      %zmm4, %zmm2, %zmm3
    vmulps      %zmm12, %zmm10, %zmm11

    vmulps      %zmm18, %zmm3, %zmm3
    vmulps      %zmm18, %zmm11, %zmm11
    vmaxps      %zmm19, %zmm3, %zmm3
    vmaxps      %zmm19, %zmm11, %zmm11
    vrndscaleps $0x08, %zmm3, %zmm4
    vrndscaleps $0x08, %zmm11, %zmm12
    vsubps      %zmm4, %zmm3, %zmm5
    vsubps      %zmm12, %zmm11, %zmm13

    vmovaps     %zmm28, %zmm3
    vmovaps     %zmm28, %zmm11
    vfmadd213ps %zmm27, %zmm5, %zmm3
    vfmadd213ps %zmm27, %zmm13, %zmm11
    vfmadd213ps %zmm26, %zmm5, %zmm3
    vfmadd213ps %zmm26, %zmm13, %zmm11
    vfmadd213ps %zmm25, %zmm5, %zmm3
    vfmadd213ps %zmm25, %zmm13, %zmm11
    vfmadd213ps %zmm24, %zmm5, %zmm3
    vfmadd213ps %zmm24, %zmm13, %zmm11
    vfmadd213ps %zmm20, %zmm5, %zmm3
    vfmadd213ps %zmm20, %zmm13, %zmm11

    vscalefps   %zmm4, %zmm3, %zmm3
    vscalefps   %zmm12, %zmm11, %zmm11
    vaddps      %zmm20, %zmm3, %zmm4
    vaddps      %zmm20, %zmm11, %zmm12
    vblendmps   %zmm20, %zmm3, %zmm5{%k2}
    vblendmps   %zmm20, %zmm11, %zmm13{%k4}
    vdivps      %zmm4, %zmm5, %zmm5
    vdivps      %zmm12, %zmm13, %zmm13
    vmulps      %zmm0, %zmm5, %zmm1
    vmulps      %zmm8, %zmm13, %zmm9

    vblendmps   %zmm0, %zmm21, %zmm2{%k2}
    vblendmps   %zmm8, %zmm21, %zmm10{%k4}
    vmovaps     %zmm2, %zmm1{%k1}
    vmovaps     %zmm10, %zmm9{%k3}

    vmovups %zmm1, (%rsi)
    vmovups %zmm9, 64(%rsi)

    addq    $128, %rdi
    addq    $128, %rsi
    decq    %r9
    jnz     .Lgelu_32

.Lgelu_16_chk:
    andq    $31, %r8
    movq    %r8, %r9
    shrq    $4, %r9
    jz      .Lgelu_tail_chk

    vmovups (%rdi), %zmm0
    GELU_TANH_ZMM %zmm0, %zmm1, %zmm2, %zmm3, %zmm4, %zmm5, %k1, %k2
    vmovups %zmm1, (%rsi)
    addq    $64, %rdi
    addq    $64, %rsi

.Lgelu_tail_chk:
    andq    $15, %r8
    jz      .Lgelu_done
    movl    $1, %r10d
    movl    %r8d, %ecx
    shll    %cl, %r10d
    decl    %r10d
    kmovw   %r10d, %k5
    vmovups (%rdi), %zmm0{%k5}{z}
    GELU_TANH_ZMM %zmm0, %zmm1, %zmm2, %zmm3, %zmm4, %zmm5, %k1, %k2
    vmovups %zmm1, (%rsi){%k5}

.Lgelu_done:
    vzeroupper
.Lgelu_ret:
    ret
.size glimmer_asm_gelu_tanh_f32_avx512, .-glimmer_asm_gelu_tanh_f32_avx512


// ============================================================================
// void glimmer_asm_geglu_mul_f32_avx512(
//     const float* gate,  // %rdi
//     const float* up,    // %rsi
//     float*       out,   // %rdx
//     size_t       n      // %rcx
// );
//
// Fused out[i] = GELU_tanh(gate[i]) * up[i] for arbitrary n.
// ============================================================================
.globl glimmer_asm_geglu_mul_f32_avx512
.type glimmer_asm_geglu_mul_f32_avx512, @function
.align 32
glimmer_asm_geglu_mul_f32_avx512:
    testq   %rcx, %rcx
    jz      .Lgeglu_ret

    LOAD_GELU_CONSTS

    movq    %rcx, %r8
    movq    %r8, %r9
    shrq    $5, %r9             // n / 32 (2x ZMM unroll)
    jz      .Lgeglu_16_chk

.align 16
.Lgeglu_32:
    vmovups (%rdi), %zmm0
    vmovups 64(%rdi), %zmm8

    vpandd      %zmm23, %zmm0, %zmm2
    vpandd      %zmm23, %zmm8, %zmm10
    vcmpps      $14, %zmm22, %zmm2, %k1
    vcmpps      $14, %zmm22, %zmm10, %k3
    vcmpps      $13, %zmm21, %zmm0, %k2
    vcmpps      $13, %zmm21, %zmm8, %k4

    vmulps      %zmm2, %zmm2, %zmm3
    vmulps      %zmm10, %zmm10, %zmm11
    vmovaps     %zmm16, %zmm4
    vmovaps     %zmm16, %zmm12
    vfmadd231ps %zmm17, %zmm3, %zmm4
    vfmadd231ps %zmm17, %zmm11, %zmm12
    vmulps      %zmm4, %zmm2, %zmm3
    vmulps      %zmm12, %zmm10, %zmm11

    vmulps      %zmm18, %zmm3, %zmm3
    vmulps      %zmm18, %zmm11, %zmm11
    vmaxps      %zmm19, %zmm3, %zmm3
    vmaxps      %zmm19, %zmm11, %zmm11
    vrndscaleps $0x08, %zmm3, %zmm4
    vrndscaleps $0x08, %zmm11, %zmm12
    vsubps      %zmm4, %zmm3, %zmm5
    vsubps      %zmm12, %zmm11, %zmm13

    vmovaps     %zmm28, %zmm3
    vmovaps     %zmm28, %zmm11
    vfmadd213ps %zmm27, %zmm5, %zmm3
    vfmadd213ps %zmm27, %zmm13, %zmm11
    vfmadd213ps %zmm26, %zmm5, %zmm3
    vfmadd213ps %zmm26, %zmm13, %zmm11
    vfmadd213ps %zmm25, %zmm5, %zmm3
    vfmadd213ps %zmm25, %zmm13, %zmm11
    vfmadd213ps %zmm24, %zmm5, %zmm3
    vfmadd213ps %zmm24, %zmm13, %zmm11
    vfmadd213ps %zmm20, %zmm5, %zmm3
    vfmadd213ps %zmm20, %zmm13, %zmm11

    vscalefps   %zmm4, %zmm3, %zmm3
    vscalefps   %zmm12, %zmm11, %zmm11
    vaddps      %zmm20, %zmm3, %zmm4
    vaddps      %zmm20, %zmm11, %zmm12
    vblendmps   %zmm20, %zmm3, %zmm5{%k2}
    vblendmps   %zmm20, %zmm11, %zmm13{%k4}
    vdivps      %zmm4, %zmm5, %zmm5
    vdivps      %zmm12, %zmm13, %zmm13
    vmulps      %zmm0, %zmm5, %zmm1
    vmulps      %zmm8, %zmm13, %zmm9

    vblendmps   %zmm0, %zmm21, %zmm2{%k2}
    vblendmps   %zmm8, %zmm21, %zmm10{%k4}
    vmovaps     %zmm2, %zmm1{%k1}
    vmovaps     %zmm10, %zmm9{%k3}

    vmulps      (%rsi), %zmm1, %zmm1
    vmulps      64(%rsi), %zmm9, %zmm9
    vmovups     %zmm1, (%rdx)
    vmovups     %zmm9, 64(%rdx)

    addq    $128, %rdi
    addq    $128, %rsi
    addq    $128, %rdx
    decq    %r9
    jnz     .Lgeglu_32

.Lgeglu_16_chk:
    andq    $31, %r8
    movq    %r8, %r9
    shrq    $4, %r9
    jz      .Lgeglu_tail_chk

    vmovups (%rdi), %zmm0
    GELU_TANH_ZMM %zmm0, %zmm1, %zmm2, %zmm3, %zmm4, %zmm5, %k1, %k2
    vmulps  (%rsi), %zmm1, %zmm1
    vmovups %zmm1, (%rdx)
    addq    $64, %rdi
    addq    $64, %rsi
    addq    $64, %rdx

.Lgeglu_tail_chk:
    andq    $15, %r8
    jz      .Lgeglu_done
    movl    $1, %r10d
    movl    %r8d, %ecx
    shll    %cl, %r10d
    decl    %r10d
    kmovw   %r10d, %k5
    vmovups (%rdi), %zmm0{%k5}{z}
    GELU_TANH_ZMM %zmm0, %zmm1, %zmm2, %zmm3, %zmm4, %zmm5, %k1, %k2
    vmovups (%rsi), %zmm2{%k5}{z}
    vmulps  %zmm2, %zmm1, %zmm1
    vmovups %zmm1, (%rdx){%k5}

.Lgeglu_done:
    vzeroupper
.Lgeglu_ret:
    ret
.size glimmer_asm_geglu_mul_f32_avx512, .-glimmer_asm_geglu_mul_f32_avx512

.section .note.GNU-stack,"",@progbits
#endif
