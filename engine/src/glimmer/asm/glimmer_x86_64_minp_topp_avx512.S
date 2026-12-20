#if defined(__x86_64__) && !defined(_WIN32)

    .section .rodata
    .p2align 6
.Lminp_idx_init:
    .long 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
.Lminp_idx_stride:
    .long 16

    .p2align 4
.Lexp_log2e:
    .float 1.4426950408889634
.Lexp_ln2_hi:
    .float 0.693145751953125
.Lexp_ln2_lo:
    .float 1.428606765330187045e-6
.Lexp_c5:
    .float 0.008333333767950535
.Lexp_c4:
    .float 0.0416666679084301
.Lexp_c3:
    .float 0.1666666716337204
.Lexp_c2:
    .float 0.5
.Lexp_one:
    .float 1.0
.Lexp_neg87:
    .float -87.0
.Lexp_bias127:
    .long 127

    .text

// ============================================================================
// size_t glimmer_asm_minp_filter_f32_avx512(
//     const float* logits,    // rdi
//     size_t vocab_size,      // rsi
//     float max_logit,        // xmm0
//     float log_min_p,        // xmm1
//     uint32_t* out_indices,  // rdx
//     float* out_values);     // rcx
// ============================================================================
    .globl glimmer_asm_minp_filter_f32_avx512
    .type glimmer_asm_minp_filter_f32_avx512, @function
    .p2align 4
glimmer_asm_minp_filter_f32_avx512:
    xor     %eax, %eax
    test    %rdi, %rdi
    jz      .Lminp_ret
    test    %rsi, %rsi
    jz      .Lminp_ret
    test    %rdx, %rdx
    jz      .Lminp_ret
    test    %rcx, %rcx
    jz      .Lminp_ret

    // threshold = max_logit + log_min_p
    vaddss      %xmm1, %xmm0, %xmm0
    vbroadcastss %xmm0, %zmm1

    vmovdqa32   .Lminp_idx_init(%rip), %zmm2
    vpbroadcastd .Lminp_idx_stride(%rip), %zmm3

    xor     %r8d, %r8d              // i = 0
    mov     %rsi, %r10
    and     $-16, %r10              // vec_end = vocab_size & ~15
    test    %r10, %r10
    jz      .Lminp_tail

    .p2align 4
.Lminp_loop:
    vmovups     (%rdi, %r8, 4), %zmm0
    vcmpps      $13, %zmm1, %zmm0, %k1   // CMP_GE_OQ: zmm0 >= zmm1
    kmovw       %k1, %r9d
    test        %r9d, %r9d
    jz          .Lminp_next
    vcompressps %zmm0, (%rcx, %rax, 4){%k1}
    vpcompressd %zmm2, (%rdx, %rax, 4){%k1}
    popcnt      %r9d, %r9d
    add         %r9, %rax

.Lminp_next:
    vpaddd      %zmm3, %zmm2, %zmm2
    add         $16, %r8
    cmp         %r10, %r8
    jb          .Lminp_loop

.Lminp_tail:
    mov     %rsi, %r11
    sub     %r8, %r11               // rem = vocab_size - i
    test    %r11, %r11
    jz      .Lminp_done

    // Build k2 = (1 << rem) - 1 without clobbering rcx (out_values)
    mov     %rcx, %r10
    mov     %r11d, %ecx
    mov     $1, %r11d
    shl     %cl, %r11d
    dec     %r11d
    mov     %r10, %rcx
    kmovw   %r11d, %k2

    vmovups     (%rdi, %r8, 4), %zmm0{%k2}{z}
    vcmpps      $13, %zmm1, %zmm0, %k1{%k2}
    kmovw       %k1, %r9d
    test        %r9d, %r9d
    jz          .Lminp_done
    vcompressps %zmm0, (%rcx, %rax, 4){%k1}
    vpcompressd %zmm2, (%rdx, %rax, 4){%k1}
    popcnt      %r9d, %r9d
    add         %r9, %rax

.Lminp_done:
    vzeroupper
.Lminp_ret:
    ret
    .size glimmer_asm_minp_filter_f32_avx512, .-glimmer_asm_minp_filter_f32_avx512


// ============================================================================
// float glimmer_asm_logits_lse_f32_avx512(
//     const float* logits,    // rdi
//     size_t vocab_size,      // rsi
//     float* out_max);        // rdx
//
// Pass 1: finds m = max(logits[0..vocab_size-1]) and stores *out_max = m (if non-null).
// Pass 2: computes sum_exp = sum(exp(logits[i] - m)) with 4-ZMM unrolled
//         range-reduced degree-5 polynomial + k-mask tail.
// Returns sum_exp in xmm0 (caller computes m + logf(sum_exp) for LSE).
// ============================================================================
    .globl glimmer_asm_logits_lse_f32_avx512
    .type glimmer_asm_logits_lse_f32_avx512, @function
    .p2align 4
glimmer_asm_logits_lse_f32_avx512:
    test    %rdi, %rdi
    jz      .Llse_empty
    test    %rsi, %rsi
    jz      .Llse_empty

    // ------------------------------------------------------------------------
    // Pass 1: max reduction
    // ------------------------------------------------------------------------
    vbroadcastss (%rdi), %zmm0
    vmovaps     %zmm0, %zmm1
    vmovaps     %zmm0, %zmm2
    vmovaps     %zmm0, %zmm3

    xor     %r8d, %r8d              // i = 0
    mov     %rsi, %r9
    and     $-64, %r9               // end64 = vocab_size & ~63
    test    %r9, %r9
    jz      .Llse_max_16

    .p2align 4
.Llse_max_64_loop:
    vmaxps  (%rdi, %r8, 4), %zmm0, %zmm0
    vmaxps  64(%rdi, %r8, 4), %zmm1, %zmm1
    vmaxps  128(%rdi, %r8, 4), %zmm2, %zmm2
    vmaxps  192(%rdi, %r8, 4), %zmm3, %zmm3
    add     $64, %r8
    cmp     %r9, %r8
    jb      .Llse_max_64_loop

    vmaxps  %zmm1, %zmm0, %zmm0
    vmaxps  %zmm3, %zmm2, %zmm2
    vmaxps  %zmm2, %zmm0, %zmm0

.Llse_max_16:
    mov     %rsi, %r9
    and     $-16, %r9               // end16 = vocab_size & ~15
    cmp     %r9, %r8
    jae     .Llse_max_tail

    .p2align 4
.Llse_max_16_loop:
    vmaxps  (%rdi, %r8, 4), %zmm0, %zmm0
    add     $16, %r8
    cmp     %r9, %r8
    jb      .Llse_max_16_loop

.Llse_max_tail:
    mov     %rsi, %r11
    sub     %r8, %r11
    test    %r11, %r11
    jz      .Llse_max_hred

    mov     %r11d, %ecx
    mov     $1, %r10d
    shl     %cl, %r10d
    dec     %r10d
    kmovw   %r10d, %k1
    vmaxps  (%rdi, %r8, 4), %zmm0, %zmm0{%k1}

.Llse_max_hred:
    vextractf32x8 $1, %zmm0, %ymm1
    vmaxps  %ymm1, %ymm0, %ymm0
    vextractf128  $1, %ymm0, %xmm1
    vmaxps  %xmm1, %xmm0, %xmm0
    vshufps $0x0e, %xmm0, %xmm0, %xmm1
    vmaxps  %xmm1, %xmm0, %xmm0
    vshufps $0x01, %xmm0, %xmm0, %xmm1
    vmaxps  %xmm1, %xmm0, %xmm0

    // Store max_logit if out_max != nullptr
    test    %rdx, %rdx
    jz      .Llse_pass2_init
    vmovss  %xmm0, (%rdx)

    // ------------------------------------------------------------------------
    // Pass 2: sum_exp = sum(exp(logits[i] - m)), 4-ZMM unrolled
    // ------------------------------------------------------------------------
.Llse_pass2_init:
    vbroadcastss %xmm0, %zmm8                // m
    vxorps       %zmm9, %zmm9, %zmm9         // sum0
    vxorps       %zmm10, %zmm10, %zmm10      // sum1
    vxorps       %zmm11, %zmm11, %zmm11      // sum2
    vxorps       %zmm12, %zmm12, %zmm12      // sum3

    vbroadcastss .Lexp_log2e(%rip), %zmm13
    vbroadcastss .Lexp_ln2_hi(%rip), %zmm14
    vbroadcastss .Lexp_ln2_lo(%rip), %zmm15
    vbroadcastss .Lexp_c5(%rip), %zmm16
    vbroadcastss .Lexp_c4(%rip), %zmm17
    vbroadcastss .Lexp_c3(%rip), %zmm18
    vbroadcastss .Lexp_c2(%rip), %zmm19
    vbroadcastss .Lexp_one(%rip), %zmm20
    vbroadcastss .Lexp_neg87(%rip), %zmm21
    vpbroadcastd .Lexp_bias127(%rip), %zmm22

    xor     %r8d, %r8d
    mov     %rsi, %r9
    and     $-64, %r9
    test    %r9, %r9
    jz      .Llse_exp_16

    .p2align 4
.Llse_exp_64_loop:
    // Load & subtract max & clamp to [-87.0, 0.0]
    vmovups     (%rdi, %r8, 4), %zmm0
    vmovups     64(%rdi, %r8, 4), %zmm1
    vmovups     128(%rdi, %r8, 4), %zmm2
    vmovups     192(%rdi, %r8, 4), %zmm3

    vsubps      %zmm8, %zmm0, %zmm0
    vsubps      %zmm8, %zmm1, %zmm1
    vsubps      %zmm8, %zmm2, %zmm2
    vsubps      %zmm8, %zmm3, %zmm3

    vmaxps      %zmm21, %zmm0, %zmm0
    vmaxps      %zmm21, %zmm1, %zmm1
    vmaxps      %zmm21, %zmm2, %zmm2
    vmaxps      %zmm21, %zmm3, %zmm3

    // n = round(x * log2(e))
    vmulps      %zmm13, %zmm0, %zmm4
    vmulps      %zmm13, %zmm1, %zmm5
    vmulps      %zmm13, %zmm2, %zmm6
    vmulps      %zmm13, %zmm3, %zmm7

    vrndscaleps $0x00, %zmm4, %zmm4
    vrndscaleps $0x00, %zmm5, %zmm5
    vrndscaleps $0x00, %zmm6, %zmm6
    vrndscaleps $0x00, %zmm7, %zmm7

    // n_i = (int32(n) + 127) << 23
    vcvtps2dq   %zmm4, %zmm24
    vcvtps2dq   %zmm5, %zmm25
    vcvtps2dq   %zmm6, %zmm26
    vcvtps2dq   %zmm7, %zmm27

    // Cody-Waite range reduction: r = x - n*ln2_hi - n*ln2_lo
    vfnmadd231ps %zmm14, %zmm4, %zmm0
    vfnmadd231ps %zmm14, %zmm5, %zmm1
    vfnmadd231ps %zmm14, %zmm6, %zmm2
    vfnmadd231ps %zmm14, %zmm7, %zmm3

    vfnmadd231ps %zmm15, %zmm4, %zmm0
    vfnmadd231ps %zmm15, %zmm5, %zmm1
    vfnmadd231ps %zmm15, %zmm6, %zmm2
    vfnmadd231ps %zmm15, %zmm7, %zmm3

    // Compute 2^n bit pattern
    vpaddd      %zmm22, %zmm24, %zmm24
    vpaddd      %zmm22, %zmm25, %zmm25
    vpaddd      %zmm22, %zmm26, %zmm26
    vpaddd      %zmm22, %zmm27, %zmm27

    vpslld      $23, %zmm24, %zmm24
    vpslld      $23, %zmm25, %zmm25
    vpslld      $23, %zmm26, %zmm26
    vpslld      $23, %zmm27, %zmm27

    // Horner degree-5 polynomial: p = (((((c5*r + c4)*r + c3)*r + c2)*r + 1)*r + 1)
    vmovaps     %zmm16, %zmm4
    vmovaps     %zmm16, %zmm5
    vmovaps     %zmm16, %zmm6
    vmovaps     %zmm16, %zmm7

    vfmadd213ps %zmm17, %zmm0, %zmm4
    vfmadd213ps %zmm17, %zmm1, %zmm5
    vfmadd213ps %zmm17, %zmm2, %zmm6
    vfmadd213ps %zmm17, %zmm3, %zmm7

    vfmadd213ps %zmm18, %zmm0, %zmm4
    vfmadd213ps %zmm18, %zmm1, %zmm5
    vfmadd213ps %zmm18, %zmm2, %zmm6
    vfmadd213ps %zmm18, %zmm3, %zmm7

    vfmadd213ps %zmm19, %zmm0, %zmm4
    vfmadd213ps %zmm19, %zmm1, %zmm5
    vfmadd213ps %zmm19, %zmm2, %zmm6
    vfmadd213ps %zmm19, %zmm3, %zmm7

    vfmadd213ps %zmm20, %zmm0, %zmm4
    vfmadd213ps %zmm20, %zmm1, %zmm5
    vfmadd213ps %zmm20, %zmm2, %zmm6
    vfmadd213ps %zmm20, %zmm3, %zmm7

    vfmadd213ps %zmm20, %zmm0, %zmm4
    vfmadd213ps %zmm20, %zmm1, %zmm5
    vfmadd213ps %zmm20, %zmm2, %zmm6
    vfmadd213ps %zmm20, %zmm3, %zmm7

    // sum += p * pow2n
    vfmadd231ps %zmm24, %zmm4, %zmm9
    vfmadd231ps %zmm25, %zmm5, %zmm10
    vfmadd231ps %zmm26, %zmm6, %zmm11
    vfmadd231ps %zmm27, %zmm7, %zmm12

    add     $64, %r8
    cmp     %r9, %r8
    jb      .Llse_exp_64_loop

.Llse_exp_16:
    vaddps  %zmm10, %zmm9, %zmm9
    vaddps  %zmm12, %zmm11, %zmm11
    vaddps  %zmm11, %zmm9, %zmm9

    mov     %rsi, %r9
    and     $-16, %r9
    cmp     %r9, %r8
    jae     .Llse_exp_tail

    .p2align 4
.Llse_exp_16_loop:
    vmovups     (%rdi, %r8, 4), %zmm0
    vsubps      %zmm8, %zmm0, %zmm0
    vmaxps      %zmm21, %zmm0, %zmm0
    vmulps      %zmm13, %zmm0, %zmm4
    vrndscaleps $0x00, %zmm4, %zmm4
    vcvtps2dq   %zmm4, %zmm24
    vfnmadd231ps %zmm14, %zmm4, %zmm0
    vfnmadd231ps %zmm15, %zmm4, %zmm0
    vpaddd      %zmm22, %zmm24, %zmm24
    vpslld      $23, %zmm24, %zmm24
    vmovaps     %zmm16, %zmm4
    vfmadd213ps %zmm17, %zmm0, %zmm4
    vfmadd213ps %zmm18, %zmm0, %zmm4
    vfmadd213ps %zmm19, %zmm0, %zmm4
    vfmadd213ps %zmm20, %zmm0, %zmm4
    vfmadd213ps %zmm20, %zmm0, %zmm4
    vfmadd231ps %zmm24, %zmm4, %zmm9

    add     $16, %r8
    cmp     %r9, %r8
    jb      .Llse_exp_16_loop

.Llse_exp_tail:
    mov     %rsi, %r11
    sub     %r8, %r11
    test    %r11, %r11
    jz      .Llse_exp_hred

    mov     %r11d, %ecx
    mov     $1, %r10d
    shl     %cl, %r10d
    dec     %r10d
    kmovw   %r10d, %k1

    vmovups     (%rdi, %r8, 4), %zmm0{%k1}{z}
    vsubps      %zmm8, %zmm0, %zmm0
    vmaxps      %zmm21, %zmm0, %zmm0
    vmulps      %zmm13, %zmm0, %zmm4
    vrndscaleps $0x00, %zmm4, %zmm4
    vcvtps2dq   %zmm4, %zmm24
    vfnmadd231ps %zmm14, %zmm4, %zmm0
    vfnmadd231ps %zmm15, %zmm4, %zmm0
    vpaddd      %zmm22, %zmm24, %zmm24
    vpslld      $23, %zmm24, %zmm24
    vmovaps     %zmm16, %zmm4
    vfmadd213ps %zmm17, %zmm0, %zmm4
    vfmadd213ps %zmm18, %zmm0, %zmm4
    vfmadd213ps %zmm19, %zmm0, %zmm4
    vfmadd213ps %zmm20, %zmm0, %zmm4
    vfmadd213ps %zmm20, %zmm0, %zmm4
    vfmadd231ps %zmm24, %zmm4, %zmm9{%k1}

.Llse_exp_hred:
    vextractf32x8 $1, %zmm9, %ymm1
    vaddps  %ymm1, %ymm9, %ymm0
    vextractf128  $1, %ymm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vshufps $0x0e, %xmm0, %xmm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vshufps $0x01, %xmm0, %xmm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vzeroupper
    ret

.Llse_empty:
    test    %rdx, %rdx
    jz      .Llse_empty_ret
    movl    $0xff800000, (%rdx)     // -infinity
.Llse_empty_ret:
    vxorps  %xmm0, %xmm0, %xmm0
    ret
    .size glimmer_asm_logits_lse_f32_avx512, .-glimmer_asm_logits_lse_f32_avx512

    .section .note.GNU-stack,"",@progbits
#endif
