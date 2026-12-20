# ============================================================================
# Model-agnostic x86-64 AVX-512F GAS Assembly for LLM Decoding/Sampling
#
# Syntax: AT&T (GNU Assembler), System V AMD64 ABI, zero hardcoded vocab sizes
# Functions:
#   1. glimmer_asm_logits_temp_scale_avx512(float* logits, size_t vocab_size, float inv_temp)
#   2. glimmer_asm_logits_threshold_filter_avx512(const float* logits, size_t vocab_size,
#                                                 float threshold, uint32_t* out_indices,
#                                                 float* out_values) -> size_t
#   3. glimmer_asm_apply_rep_penalty_avx512(float* logits, const uint32_t* token_ids,
#                                           size_t n_tokens, float penalty, float inv_penalty)
# ============================================================================

    .section .rodata
    .align 64
.Lidx_ramp_16:
    .long 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15

    .text

# ----------------------------------------------------------------------------
# void glimmer_asm_logits_temp_scale_avx512(float* logits, size_t vocab_size,
#                                           float inv_temp)
#   %rdi = logits
#   %rsi = vocab_size
#   %xmm0 = inv_temp
# ----------------------------------------------------------------------------
    .globl glimmer_asm_logits_temp_scale_avx512
    .type glimmer_asm_logits_temp_scale_avx512, @function
    .p2align 4
glimmer_asm_logits_temp_scale_avx512:
    testq   %rsi, %rsi
    jz      .Lts_done

    vbroadcastss %xmm0, %zmm4

    cmpq    $64, %rsi
    jb      .Lts_vec16_check

    .p2align 4
.Lts_loop64:
    vmulps  (%rdi), %zmm4, %zmm0
    vmulps  64(%rdi), %zmm4, %zmm1
    vmulps  128(%rdi), %zmm4, %zmm2
    vmulps  192(%rdi), %zmm4, %zmm3
    vmovups %zmm0, (%rdi)
    vmovups %zmm1, 64(%rdi)
    vmovups %zmm2, 128(%rdi)
    vmovups %zmm3, 192(%rdi)
    addq    $256, %rdi
    subq    $64, %rsi
    cmpq    $64, %rsi
    jae     .Lts_loop64

.Lts_vec16_check:
    cmpq    $16, %rsi
    jb      .Lts_tail_check

    .p2align 4
.Lts_loop16:
    vmulps  (%rdi), %zmm4, %zmm0
    vmovups %zmm0, (%rdi)
    addq    $64, %rdi
    subq    $16, %rsi
    cmpq    $16, %rsi
    jae     .Lts_loop16

.Lts_tail_check:
    testq   %rsi, %rsi
    jz      .Lts_zeroupper

    # Build k-mask for 1 <= %rsi < 16: (1 << %rsi) - 1
    movl    $1, %eax
    movl    %esi, %ecx
    shll    %cl, %eax
    subl    $1, %eax
    kmovw   %eax, %k1

    vmovups (%rdi), %zmm0{%k1}{z}
    vmulps  %zmm4, %zmm0, %zmm0{%k1}{z}
    vmovups %zmm0, (%rdi){%k1}

.Lts_zeroupper:
    vzeroupper
.Lts_done:
    ret
    .size glimmer_asm_logits_temp_scale_avx512, .-glimmer_asm_logits_temp_scale_avx512


# ----------------------------------------------------------------------------
# size_t glimmer_asm_logits_threshold_filter_avx512(const float* logits,
#                                                   size_t vocab_size,
#                                                   float threshold,
#                                                   uint32_t* out_indices,
#                                                   float* out_values)
#   %rdi = logits
#   %rsi = vocab_size
#   %xmm0 = threshold
#   %rdx = out_indices
#   %rcx = out_values
#   return %rax = total match count
# ----------------------------------------------------------------------------
    .globl glimmer_asm_logits_threshold_filter_avx512
    .type glimmer_asm_logits_threshold_filter_avx512, @function
    .p2align 4
glimmer_asm_logits_threshold_filter_avx512:
    xorq    %rax, %rax
    testq   %rsi, %rsi
    jz      .Ltf_done

    vbroadcastss %xmm0, %zmm4
    vmovdqa32 .Lidx_ramp_16(%rip), %zmm5
    movl    $16, %r10d
    vpbroadcastd %r10d, %zmm6

    cmpq    $16, %rsi
    jb      .Ltf_tail_check

    .p2align 4
.Ltf_loop16:
    vmovups (%rdi), %zmm0
    # 0x1D = _CMP_GE_OQ (>=, ordered, non-signaling)
    vcmpps  $0x1d, %zmm4, %zmm0, %k1
    kmovw   %k1, %r8d
    testl   %r8d, %r8d
    jz      .Ltf_next16

    vpcompressd %zmm5, (%rdx){%k1}
    vcompressps %zmm0, (%rcx){%k1}
    popcntl %r8d, %r9d
    addq    %r9, %rax
    leaq    (%rdx,%r9,4), %rdx
    leaq    (%rcx,%r9,4), %rcx

.Ltf_next16:
    vpaddd  %zmm6, %zmm5, %zmm5
    addq    $64, %rdi
    subq    $16, %rsi
    cmpq    $16, %rsi
    jae     .Ltf_loop16

.Ltf_tail_check:
    testq   %rsi, %rsi
    jz      .Ltf_zeroupper

    # Build tail k-mask for 1 <= %rsi < 16: (1 << %rsi) - 1
    movl    $1, %r10d
    movq    %rcx, %r11
    movl    %esi, %ecx
    shll    %cl, %r10d
    subl    $1, %r10d
    movq    %r11, %rcx
    kmovw   %r10d, %k2

    vmovups (%rdi), %zmm0{%k2}{z}
    vcmpps  $0x1d, %zmm4, %zmm0, %k1{%k2}
    kmovw   %k1, %r8d
    testl   %r8d, %r8d
    jz      .Ltf_zeroupper

    vpcompressd %zmm5, (%rdx){%k1}
    vcompressps %zmm0, (%rcx){%k1}
    popcntl %r8d, %r9d
    addq    %r9, %rax

.Ltf_zeroupper:
    vzeroupper
.Ltf_done:
    ret
    .size glimmer_asm_logits_threshold_filter_avx512, .-glimmer_asm_logits_threshold_filter_avx512


# ----------------------------------------------------------------------------
# void glimmer_asm_apply_rep_penalty_avx512(float* logits,
#                                           const uint32_t* token_ids,
#                                           size_t n_tokens,
#                                           float penalty,
#                                           float inv_penalty)
#   %rdi = logits
#   %rsi = token_ids
#   %rdx = n_tokens
#   %xmm0 = penalty
#   %xmm1 = inv_penalty
# ----------------------------------------------------------------------------
    .globl glimmer_asm_apply_rep_penalty_avx512
    .type glimmer_asm_apply_rep_penalty_avx512, @function
    .p2align 4
glimmer_asm_apply_rep_penalty_avx512:
    testq   %rdx, %rdx
    jz      .Lrp_done

    vxorps  %xmm2, %xmm2, %xmm2         # xmm2 = 0.0f

    .p2align 4
.Lrp_loop:
    movl    (%rsi), %eax                # zero-extended uint32_t token_id
    vmovss  (%rdi,%rax,4), %xmm3        # v = logits[token_id]
    # 0x1E = _CMP_GT_OQ (>, ordered, non-signaling): matches (v > 0.0f)
    vcmpss  $0x1e, %xmm2, %xmm3, %k1
    vmulss  %xmm0, %xmm3, %xmm4         # v * penalty
    vmulss  %xmm1, %xmm3, %xmm4{%k1}    # if (v > 0.0f) v * inv_penalty
    vmovss  %xmm4, (%rdi,%rax,4)
    addq    $4, %rsi
    decq    %rdx
    jnz     .Lrp_loop

.Lrp_done:
    ret
    .size glimmer_asm_apply_rep_penalty_avx512, .-glimmer_asm_apply_rep_penalty_avx512

    .section .note.GNU-stack,"",@progbits
