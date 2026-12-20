// ============================================================================
// Model-Agnostic x86-64 AVX-512F + F16C GAS Assembly Kernels (Phase 16)
// Syntax: AT&T, System V AMD64 ABI, zero hardcoded model dimensions.
//
// Exports:
//   float glimmer_asm_f16_f32_dot_avx512(
//       const uint16_t* a_f16, const float* b_f32, size_t n);
//   float glimmer_asm_bf16_f32_dot_avx512(
//       const uint16_t* a_bf16, const float* b_f32, size_t n);
//   void glimmer_asm_embed_gather_f16_to_f32_avx512(
//       const uint16_t* table_f16, uint32_t token_id,
//       float* out_f32, size_t hidden_dim);
// ============================================================================

    .text

// ============================================================================
// glimmer_asm_f16_f32_dot_avx512
//   %rdi = const uint16_t* a_f16
//   %rsi = const float*    b_f32
//   %rdx = size_t          n
//   ret  = %xmm0 (float)
// ============================================================================
    .p2align 4
    .globl glimmer_asm_f16_f32_dot_avx512
    .type  glimmer_asm_f16_f32_dot_avx512, @function
glimmer_asm_f16_f32_dot_avx512:
    vxorps  %zmm0, %zmm0, %zmm0
    testq   %rdx, %rdx
    jz      .Lf16_ret

    vxorps  %zmm1, %zmm1, %zmm1
    vxorps  %zmm2, %zmm2, %zmm2
    vxorps  %zmm3, %zmm3, %zmm3

    cmpq    $64, %rdx
    jb      .Lf16_loop16_check

    .p2align 4
.Lf16_loop64:
    vcvtph2ps   (%rdi), %zmm4
    vfmadd231ps (%rsi), %zmm4, %zmm0
    vcvtph2ps   32(%rdi), %zmm5
    vfmadd231ps 64(%rsi), %zmm5, %zmm1
    vcvtph2ps   64(%rdi), %zmm6
    vfmadd231ps 128(%rsi), %zmm6, %zmm2
    vcvtph2ps   96(%rdi), %zmm7
    vfmadd231ps 192(%rsi), %zmm7, %zmm3
    addq        $128, %rdi
    addq        $256, %rsi
    subq        $64, %rdx
    cmpq        $64, %rdx
    jae         .Lf16_loop64

.Lf16_loop16_check:
    cmpq    $16, %rdx
    jb      .Lf16_tail

    .p2align 4
.Lf16_loop16:
    vcvtph2ps   (%rdi), %zmm4
    vfmadd231ps (%rsi), %zmm4, %zmm0
    addq        $32, %rdi
    addq        $64, %rsi
    subq        $16, %rdx
    cmpq        $16, %rdx
    jae         .Lf16_loop16

.Lf16_tail:
    testq   %rdx, %rdx
    jz      .Lf16_hsum

    movl    $1, %eax
    movl    %edx, %ecx
    shll    %cl, %eax
    subl    $1, %eax
    kmovw   %eax, %k1

    vcvtph2ps   (%rdi), %zmm4{%k1}{z}
    vmovups     (%rsi), %zmm5{%k1}{z}
    vfmadd231ps %zmm5, %zmm4, %zmm0

.Lf16_hsum:
    vaddps          %zmm1, %zmm0, %zmm0
    vaddps          %zmm3, %zmm2, %zmm2
    vaddps          %zmm2, %zmm0, %zmm0
    vextractf64x4   $1, %zmm0, %ymm1
    vaddps          %ymm1, %ymm0, %ymm0
    vextractf128    $1, %ymm0, %xmm1
    vaddps          %xmm1, %xmm0, %xmm0
    vmovhlps        %xmm0, %xmm0, %xmm1
    vaddps          %xmm1, %xmm0, %xmm0
    vshufps         $1, %xmm0, %xmm0, %xmm1
    vaddss          %xmm1, %xmm0, %xmm0
    vzeroupper
.Lf16_ret:
    ret
    .size glimmer_asm_f16_f32_dot_avx512, .-glimmer_asm_f16_f32_dot_avx512


// ============================================================================
// glimmer_asm_bf16_f32_dot_avx512
//   %rdi = const uint16_t* a_bf16
//   %rsi = const float*    b_f32
//   %rdx = size_t          n
//   ret  = %xmm0 (float)
// ============================================================================
    .p2align 4
    .globl glimmer_asm_bf16_f32_dot_avx512
    .type  glimmer_asm_bf16_f32_dot_avx512, @function
glimmer_asm_bf16_f32_dot_avx512:
    vxorps  %zmm0, %zmm0, %zmm0
    testq   %rdx, %rdx
    jz      .Lbf16_ret

    vxorps  %zmm1, %zmm1, %zmm1
    vxorps  %zmm2, %zmm2, %zmm2
    vxorps  %zmm3, %zmm3, %zmm3

    cmpq    $64, %rdx
    jb      .Lbf16_loop16_check

    .p2align 4
.Lbf16_loop64:
    vpmovzxwd   (%rdi), %zmm4
    vpslld      $16, %zmm4, %zmm4
    vfmadd231ps (%rsi), %zmm4, %zmm0

    vpmovzxwd   32(%rdi), %zmm5
    vpslld      $16, %zmm5, %zmm5
    vfmadd231ps 64(%rsi), %zmm5, %zmm1

    vpmovzxwd   64(%rdi), %zmm6
    vpslld      $16, %zmm6, %zmm6
    vfmadd231ps 128(%rsi), %zmm6, %zmm2

    vpmovzxwd   96(%rdi), %zmm7
    vpslld      $16, %zmm7, %zmm7
    vfmadd231ps 192(%rsi), %zmm7, %zmm3

    addq        $128, %rdi
    addq        $256, %rsi
    subq        $64, %rdx
    cmpq        $64, %rdx
    jae         .Lbf16_loop64

.Lbf16_loop16_check:
    cmpq    $16, %rdx
    jb      .Lbf16_tail

    .p2align 4
.Lbf16_loop16:
    vpmovzxwd   (%rdi), %zmm4
    vpslld      $16, %zmm4, %zmm4
    vfmadd231ps (%rsi), %zmm4, %zmm0
    addq        $32, %rdi
    addq        $64, %rsi
    subq        $16, %rdx
    cmpq        $16, %rdx
    jae         .Lbf16_loop16

.Lbf16_tail:
    testq   %rdx, %rdx
    jz      .Lbf16_hsum

    movl    $1, %eax
    movl    %edx, %ecx
    shll    %cl, %eax
    subl    $1, %eax
    kmovw   %eax, %k1

    vpmovzxwd   (%rdi), %zmm4{%k1}{z}
    vpslld      $16, %zmm4, %zmm4
    vmovups     (%rsi), %zmm5{%k1}{z}
    vfmadd231ps %zmm5, %zmm4, %zmm0

.Lbf16_hsum:
    vaddps          %zmm1, %zmm0, %zmm0
    vaddps          %zmm3, %zmm2, %zmm2
    vaddps          %zmm2, %zmm0, %zmm0
    vextractf64x4   $1, %zmm0, %ymm1
    vaddps          %ymm1, %ymm0, %ymm0
    vextractf128    $1, %ymm0, %xmm1
    vaddps          %xmm1, %xmm0, %xmm0
    vmovhlps        %xmm0, %xmm0, %xmm1
    vaddps          %xmm1, %xmm0, %xmm0
    vshufps         $1, %xmm0, %xmm0, %xmm1
    vaddss          %xmm1, %xmm0, %xmm0
    vzeroupper
.Lbf16_ret:
    ret
    .size glimmer_asm_bf16_f32_dot_avx512, .-glimmer_asm_bf16_f32_dot_avx512


// ============================================================================
// glimmer_asm_embed_gather_f16_to_f32_avx512
//   %rdi = const uint16_t* table_f16
//   %esi = uint32_t        token_id
//   %rdx = float*          out_f32
//   %rcx = size_t          hidden_dim
// ============================================================================
    .p2align 4
    .globl glimmer_asm_embed_gather_f16_to_f32_avx512
    .type  glimmer_asm_embed_gather_f16_to_f32_avx512, @function
glimmer_asm_embed_gather_f16_to_f32_avx512:
    testq   %rcx, %rcx
    jz      .Lemb_ret

    movl    %esi, %eax              // zero-extend uint32_t token_id to 64-bit
    imulq   %rcx, %rax              // (size_t)token_id * hidden_dim
    leaq    (%rdi, %rax, 2), %rdi   // row = table_f16 + offset

    cmpq    $64, %rcx
    jb      .Lemb_loop16_check

    .p2align 4
.Lemb_loop64:
    vcvtph2ps   (%rdi), %zmm0
    vcvtph2ps   32(%rdi), %zmm1
    vcvtph2ps   64(%rdi), %zmm2
    vcvtph2ps   96(%rdi), %zmm3
    vmovups     %zmm0, (%rdx)
    vmovups     %zmm1, 64(%rdx)
    vmovups     %zmm2, 128(%rdx)
    vmovups     %zmm3, 192(%rdx)
    addq        $128, %rdi
    addq        $256, %rdx
    subq        $64, %rcx
    cmpq        $64, %rcx
    jae         .Lemb_loop64

.Lemb_loop16_check:
    cmpq    $16, %rcx
    jb      .Lemb_tail

    .p2align 4
.Lemb_loop16:
    vcvtph2ps   (%rdi), %zmm0
    vmovups     %zmm0, (%rdx)
    addq        $32, %rdi
    addq        $64, %rdx
    subq        $16, %rcx
    cmpq        $16, %rcx
    jae         .Lemb_loop16

.Lemb_tail:
    testq   %rcx, %rcx
    jz      .Lemb_done

    movl    $1, %eax
    shll    %cl, %eax
    subl    $1, %eax
    kmovw   %eax, %k1

    vcvtph2ps   (%rdi), %zmm0{%k1}{z}
    vmovups     %zmm0, (%rdx){%k1}

.Lemb_done:
    vzeroupper
.Lemb_ret:
    ret
    .size glimmer_asm_embed_gather_f16_to_f32_avx512, .-glimmer_asm_embed_gather_f16_to_f32_avx512

    .section .note.GNU-stack,"",@progbits
