/*
 * glimmer_x86_64_gqa16_decode_avx512.S
 *
 * Hand-written x86-64 AVX-512F GAS assembly kernels for Muse Glimmer 1.5
 * GQA-16:1 decode attention (4 query heads sharing 1 KV vector, head_dim=128).
 *
 * System V AMD64 ABI:
 *   void glimmer_asm_gqa4_scores_d128_avx512(
 *       const float* q4,      // %rdi : [4][128] floats
 *       const float* k_cache, // %rsi : [seq_len][128] floats
 *       float* scores4,       // %rdx : [4][seq_len] floats
 *       size_t seq_len,       // %rcx
 *       float scale           // %xmm0
 *   );
 *
 *   void glimmer_asm_gqa4_weighted_v_d128_avx512(
 *       const float* probs4,  // %rdi : [4][seq_len] floats
 *       const float* v_cache, // %rsi : [seq_len][128] floats
 *       float* out4,          // %rdx : [4][128] floats
 *       size_t seq_len        // %rcx
 *   );
 */

#if defined(__x86_64__) && !defined(_WIN32)

    .text

/* ============================================================================
 * glimmer_asm_gqa4_scores_d128_avx512
 *
 * Register allocation (zero spills, K loaded ONCE per token t):
 *   %zmm0..%zmm7   : q4[0][0..127] (preloaded once before loop)
 *   %zmm8..%zmm15  : q4[1][0..127] (preloaded once before loop)
 *   %zmm16..%zmm19 : partial dot-product accumulators for heads 0..3
 *   %xmm20         : scalar scale
 *   %zmm21..%zmm23 : horizontal-reduction temporaries
 *   %zmm24..%zmm31 : k_cache[t][0..127] (loaded once per t)
 *   q4[2] & q4[3]  : streamed from L1D via memory source operands
 *
 * Note: uses vextractf64x4 (AVX-512F) rather than vextractf32x8 (AVX-512DQ).
 * ============================================================================ */
    .p2align 4
    .globl glimmer_asm_gqa4_scores_d128_avx512
    .type  glimmer_asm_gqa4_scores_d128_avx512, @function
glimmer_asm_gqa4_scores_d128_avx512:
    testq   %rcx, %rcx
    jz      .Lscores_done

    /* Save scalar scale in %xmm20 (must happen before clobbering %zmm0). */
    vmovss  %xmm0, %xmm20, %xmm20

    /* Preload q4[0] (bytes 0..511) into %zmm0..%zmm7. */
    vmovups   0(%rdi), %zmm0
    vmovups  64(%rdi), %zmm1
    vmovups 128(%rdi), %zmm2
    vmovups 192(%rdi), %zmm3
    vmovups 256(%rdi), %zmm4
    vmovups 320(%rdi), %zmm5
    vmovups 384(%rdi), %zmm6
    vmovups 448(%rdi), %zmm7

    /* Preload q4[1] (bytes 512..1023) into %zmm8..%zmm15. */
    vmovups 512(%rdi), %zmm8
    vmovups 576(%rdi), %zmm9
    vmovups 640(%rdi), %zmm10
    vmovups 704(%rdi), %zmm11
    vmovups 768(%rdi), %zmm12
    vmovups 832(%rdi), %zmm13
    vmovups 896(%rdi), %zmm14
    vmovups 960(%rdi), %zmm15

    /* Output row pointers for scores4[h * seq_len + t]. */
    leaq    (,%rcx,4), %rax     /* row stride in bytes */
    movq    %rdx, %r8           /* scores4 row 0 */
    leaq    (%r8,%rax), %r9     /* scores4 row 1 */
    leaq    (%r9,%rax), %r10    /* scores4 row 2 */
    leaq    (%r10,%rax), %r11   /* scores4 row 3 */

    movq    %rcx, %rax          /* loop counter = seq_len */

    .p2align 4
.Lscores_loop:
    /* Load k_cache[t][0..127] ONCE into %zmm24..%zmm31. */
    vmovups   0(%rsi), %zmm24
    vmovups  64(%rsi), %zmm25
    vmovups 128(%rsi), %zmm26
    vmovups 192(%rsi), %zmm27
    vmovups 256(%rsi), %zmm28
    vmovups 320(%rsi), %zmm29
    vmovups 384(%rsi), %zmm30
    vmovups 448(%rsi), %zmm31

    /* Chunk 0: initialize accumulators with vmulps. */
    vmulps  %zmm24, %zmm0, %zmm16
    vmulps  %zmm24, %zmm8, %zmm17
    vmulps  1024(%rdi), %zmm24, %zmm18
    vmulps  1536(%rdi), %zmm24, %zmm19

    /* Chunk 1. */
    vfmadd231ps %zmm25, %zmm1, %zmm16
    vfmadd231ps %zmm25, %zmm9, %zmm17
    vfmadd231ps 1088(%rdi), %zmm25, %zmm18
    vfmadd231ps 1600(%rdi), %zmm25, %zmm19

    /* Chunk 2. */
    vfmadd231ps %zmm26, %zmm2, %zmm16
    vfmadd231ps %zmm26, %zmm10, %zmm17
    vfmadd231ps 1152(%rdi), %zmm26, %zmm18
    vfmadd231ps 1664(%rdi), %zmm26, %zmm19

    /* Chunk 3. */
    vfmadd231ps %zmm27, %zmm3, %zmm16
    vfmadd231ps %zmm27, %zmm11, %zmm17
    vfmadd231ps 1216(%rdi), %zmm27, %zmm18
    vfmadd231ps 1728(%rdi), %zmm27, %zmm19

    /* Chunk 4. */
    vfmadd231ps %zmm28, %zmm4, %zmm16
    vfmadd231ps %zmm28, %zmm12, %zmm17
    vfmadd231ps 1280(%rdi), %zmm28, %zmm18
    vfmadd231ps 1792(%rdi), %zmm28, %zmm19

    /* Chunk 5. */
    vfmadd231ps %zmm29, %zmm5, %zmm16
    vfmadd231ps %zmm29, %zmm13, %zmm17
    vfmadd231ps 1344(%rdi), %zmm29, %zmm18
    vfmadd231ps 1856(%rdi), %zmm29, %zmm19

    /* Chunk 6. */
    vfmadd231ps %zmm30, %zmm6, %zmm16
    vfmadd231ps %zmm30, %zmm14, %zmm17
    vfmadd231ps 1408(%rdi), %zmm30, %zmm18
    vfmadd231ps 1920(%rdi), %zmm30, %zmm19

    /* Chunk 7. */
    vfmadd231ps %zmm31, %zmm7, %zmm16
    vfmadd231ps %zmm31, %zmm15, %zmm17
    vfmadd231ps 1472(%rdi), %zmm31, %zmm18
    vfmadd231ps 1984(%rdi), %zmm31, %zmm19

    /* Horizontal reduction (AVX-512F): 16 -> 8 lanes. */
    vextractf64x4 $1, %zmm16, %ymm21
    vextractf64x4 $1, %zmm17, %ymm22
    vextractf64x4 $1, %zmm18, %ymm23
    vextractf64x4 $1, %zmm19, %ymm24
    vaddps  %ymm21, %ymm16, %ymm16
    vaddps  %ymm22, %ymm17, %ymm17
    vaddps  %ymm23, %ymm18, %ymm18
    vaddps  %ymm24, %ymm19, %ymm19

    /* 8 -> 4 lanes (AVX-512F: lane 1 of zmm is bits 128..255 of ymm sum). */
    vextractf32x4 $1, %zmm16, %xmm21
    vextractf32x4 $1, %zmm17, %xmm22
    vextractf32x4 $1, %zmm18, %xmm23
    vextractf32x4 $1, %zmm19, %xmm24
    vaddps  %xmm21, %xmm16, %xmm16
    vaddps  %xmm22, %xmm17, %xmm17
    vaddps  %xmm23, %xmm18, %xmm18
    vaddps  %xmm24, %xmm19, %xmm19

    /* 4 -> 2 lanes. */
    vmovshdup %xmm16, %xmm21
    vmovshdup %xmm17, %xmm22
    vmovshdup %xmm18, %xmm23
    vmovshdup %xmm19, %xmm24
    vaddps  %xmm21, %xmm16, %xmm16
    vaddps  %xmm22, %xmm17, %xmm17
    vaddps  %xmm23, %xmm18, %xmm18
    vaddps  %xmm24, %xmm19, %xmm19

    /* 2 -> 1 lane. */
    vmovhlps %xmm16, %xmm16, %xmm21
    vmovhlps %xmm17, %xmm17, %xmm22
    vmovhlps %xmm18, %xmm18, %xmm23
    vmovhlps %xmm19, %xmm19, %xmm24
    vaddss  %xmm21, %xmm16, %xmm16
    vaddss  %xmm22, %xmm17, %xmm17
    vaddss  %xmm23, %xmm18, %xmm18
    vaddss  %xmm24, %xmm19, %xmm19

    /* Scale and store scores4[h * seq_len + t]. */
    vmulss  %xmm20, %xmm16, %xmm16
    vmulss  %xmm20, %xmm17, %xmm17
    vmulss  %xmm20, %xmm18, %xmm18
    vmulss  %xmm20, %xmm19, %xmm19
    vmovss  %xmm16, (%r8)
    vmovss  %xmm17, (%r9)
    vmovss  %xmm18, (%r10)
    vmovss  %xmm19, (%r11)

    addq    $512, %rsi
    addq    $4, %r8
    addq    $4, %r9
    addq    $4, %r10
    addq    $4, %r11
    decq    %rax
    jnz     .Lscores_loop

    vzeroupper
.Lscores_done:
    ret
    .size   glimmer_asm_gqa4_scores_d128_avx512, .-glimmer_asm_gqa4_scores_d128_avx512


/* ============================================================================
 * glimmer_asm_gqa4_weighted_v_d128_avx512
 *
 * Processes d=128 in 2x64-float strips (24 ZMMs, zero spills):
 *   %zmm0..%zmm3   : out4[0][strip]
 *   %zmm4..%zmm7   : out4[1][strip]
 *   %zmm8..%zmm11  : out4[2][strip]
 *   %zmm12..%zmm15 : out4[3][strip]
 *   %zmm16..%zmm19 : v_cache[t][strip]
 *   %zmm20..%zmm23 : broadcast probs4[0..3][t]
 *
 * Pointer layout (caller-saved GPRs only, zero stack frame):
 *   %rdi : probs4 base
 *   %rsi : v_cache base
 *   %rdx : out4 base
 *   %rcx : seq_len
 *   %r8  : prob row stride in bytes (seq_len * 4)
 *   %r9  : current probs4[0] ptr
 *   %r10 : current probs4[2] ptr
 *   %r11 : current v_cache ptr
 *   %rax : loop counter
 * ============================================================================ */
    .p2align 4
    .globl glimmer_asm_gqa4_weighted_v_d128_avx512
    .type  glimmer_asm_gqa4_weighted_v_d128_avx512, @function
glimmer_asm_gqa4_weighted_v_d128_avx512:
    leaq    (,%rcx,4), %r8      /* prob row stride in bytes */

    /* ---- Strip 0: d = 0..63 (byte offset +0) ---- */
    vxorps  %zmm0,  %zmm0,  %zmm0
    vxorps  %zmm1,  %zmm1,  %zmm1
    vxorps  %zmm2,  %zmm2,  %zmm2
    vxorps  %zmm3,  %zmm3,  %zmm3
    vxorps  %zmm4,  %zmm4,  %zmm4
    vxorps  %zmm5,  %zmm5,  %zmm5
    vxorps  %zmm6,  %zmm6,  %zmm6
    vxorps  %zmm7,  %zmm7,  %zmm7
    vxorps  %zmm8,  %zmm8,  %zmm8
    vxorps  %zmm9,  %zmm9,  %zmm9
    vxorps  %zmm10, %zmm10, %zmm10
    vxorps  %zmm11, %zmm11, %zmm11
    vxorps  %zmm12, %zmm12, %zmm12
    vxorps  %zmm13, %zmm13, %zmm13
    vxorps  %zmm14, %zmm14, %zmm14
    vxorps  %zmm15, %zmm15, %zmm15

    testq   %rcx, %rcx
    jz      .Lwv_zero_out

    movq    %rdi, %r9
    leaq    (%rdi,%r8,2), %r10
    movq    %rsi, %r11
    movq    %rcx, %rax

    .p2align 4
.Lwv_loop0:
    vmovups   0(%r11), %zmm16
    vmovups  64(%r11), %zmm17
    vmovups 128(%r11), %zmm18
    vmovups 192(%r11), %zmm19

    vbroadcastss (%r9), %zmm20
    vbroadcastss (%r9,%r8,1), %zmm21
    vbroadcastss (%r10), %zmm22
    vbroadcastss (%r10,%r8,1), %zmm23

    vfmadd231ps %zmm16, %zmm20, %zmm0
    vfmadd231ps %zmm17, %zmm20, %zmm1
    vfmadd231ps %zmm18, %zmm20, %zmm2
    vfmadd231ps %zmm19, %zmm20, %zmm3

    vfmadd231ps %zmm16, %zmm21, %zmm4
    vfmadd231ps %zmm17, %zmm21, %zmm5
    vfmadd231ps %zmm18, %zmm21, %zmm6
    vfmadd231ps %zmm19, %zmm21, %zmm7

    vfmadd231ps %zmm16, %zmm22, %zmm8
    vfmadd231ps %zmm17, %zmm22, %zmm9
    vfmadd231ps %zmm18, %zmm22, %zmm10
    vfmadd231ps %zmm19, %zmm22, %zmm11

    vfmadd231ps %zmm16, %zmm23, %zmm12
    vfmadd231ps %zmm17, %zmm23, %zmm13
    vfmadd231ps %zmm18, %zmm23, %zmm14
    vfmadd231ps %zmm19, %zmm23, %zmm15

    addq    $4, %r9
    addq    $4, %r10
    addq    $512, %r11
    decq    %rax
    jnz     .Lwv_loop0

    /* Store strip 0 (d=0..63) for all 4 heads. */
    vmovups %zmm0,     0(%rdx)
    vmovups %zmm1,    64(%rdx)
    vmovups %zmm2,   128(%rdx)
    vmovups %zmm3,   192(%rdx)
    vmovups %zmm4,   512(%rdx)
    vmovups %zmm5,   576(%rdx)
    vmovups %zmm6,   640(%rdx)
    vmovups %zmm7,   704(%rdx)
    vmovups %zmm8,  1024(%rdx)
    vmovups %zmm9,  1088(%rdx)
    vmovups %zmm10, 1152(%rdx)
    vmovups %zmm11, 1216(%rdx)
    vmovups %zmm12, 1536(%rdx)
    vmovups %zmm13, 1600(%rdx)
    vmovups %zmm14, 1664(%rdx)
    vmovups %zmm15, 1728(%rdx)

    /* ---- Strip 1: d = 64..127 (byte offset +256) ---- */
    vxorps  %zmm0,  %zmm0,  %zmm0
    vxorps  %zmm1,  %zmm1,  %zmm1
    vxorps  %zmm2,  %zmm2,  %zmm2
    vxorps  %zmm3,  %zmm3,  %zmm3
    vxorps  %zmm4,  %zmm4,  %zmm4
    vxorps  %zmm5,  %zmm5,  %zmm5
    vxorps  %zmm6,  %zmm6,  %zmm6
    vxorps  %zmm7,  %zmm7,  %zmm7
    vxorps  %zmm8,  %zmm8,  %zmm8
    vxorps  %zmm9,  %zmm9,  %zmm9
    vxorps  %zmm10, %zmm10, %zmm10
    vxorps  %zmm11, %zmm11, %zmm11
    vxorps  %zmm12, %zmm12, %zmm12
    vxorps  %zmm13, %zmm13, %zmm13
    vxorps  %zmm14, %zmm14, %zmm14
    vxorps  %zmm15, %zmm15, %zmm15

    movq    %rdi, %r9
    leaq    (%rdi,%r8,2), %r10
    leaq    256(%rsi), %r11
    movq    %rcx, %rax

    .p2align 4
.Lwv_loop1:
    vmovups   0(%r11), %zmm16
    vmovups  64(%r11), %zmm17
    vmovups 128(%r11), %zmm18
    vmovups 192(%r11), %zmm19

    vbroadcastss (%r9), %zmm20
    vbroadcastss (%r9,%r8,1), %zmm21
    vbroadcastss (%r10), %zmm22
    vbroadcastss (%r10,%r8,1), %zmm23

    vfmadd231ps %zmm16, %zmm20, %zmm0
    vfmadd231ps %zmm17, %zmm20, %zmm1
    vfmadd231ps %zmm18, %zmm20, %zmm2
    vfmadd231ps %zmm19, %zmm20, %zmm3

    vfmadd231ps %zmm16, %zmm21, %zmm4
    vfmadd231ps %zmm17, %zmm21, %zmm5
    vfmadd231ps %zmm18, %zmm21, %zmm6
    vfmadd231ps %zmm19, %zmm21, %zmm7

    vfmadd231ps %zmm16, %zmm22, %zmm8
    vfmadd231ps %zmm17, %zmm22, %zmm9
    vfmadd231ps %zmm18, %zmm22, %zmm10
    vfmadd231ps %zmm19, %zmm22, %zmm11

    vfmadd231ps %zmm16, %zmm23, %zmm12
    vfmadd231ps %zmm17, %zmm23, %zmm13
    vfmadd231ps %zmm18, %zmm23, %zmm14
    vfmadd231ps %zmm19, %zmm23, %zmm15

    addq    $4, %r9
    addq    $4, %r10
    addq    $512, %r11
    decq    %rax
    jnz     .Lwv_loop1

    /* Store strip 1 (d=64..127) for all 4 heads. */
    vmovups %zmm0,   256(%rdx)
    vmovups %zmm1,   320(%rdx)
    vmovups %zmm2,   384(%rdx)
    vmovups %zmm3,   448(%rdx)
    vmovups %zmm4,   768(%rdx)
    vmovups %zmm5,   832(%rdx)
    vmovups %zmm6,   896(%rdx)
    vmovups %zmm7,   960(%rdx)
    vmovups %zmm8,  1280(%rdx)
    vmovups %zmm9,  1344(%rdx)
    vmovups %zmm10, 1408(%rdx)
    vmovups %zmm11, 1472(%rdx)
    vmovups %zmm12, 1792(%rdx)
    vmovups %zmm13, 1856(%rdx)
    vmovups %zmm14, 1920(%rdx)
    vmovups %zmm15, 1984(%rdx)

    vzeroupper
    ret

.Lwv_zero_out:
    /* seq_len == 0: zero out4[0..3][0..127] using already-zero %zmm0..%zmm15. */
    vmovups %zmm0,     0(%rdx)
    vmovups %zmm1,    64(%rdx)
    vmovups %zmm2,   128(%rdx)
    vmovups %zmm3,   192(%rdx)
    vmovups %zmm4,   256(%rdx)
    vmovups %zmm5,   320(%rdx)
    vmovups %zmm6,   384(%rdx)
    vmovups %zmm7,   448(%rdx)
    vmovups %zmm8,   512(%rdx)
    vmovups %zmm9,   576(%rdx)
    vmovups %zmm10,  640(%rdx)
    vmovups %zmm11,  704(%rdx)
    vmovups %zmm12,  768(%rdx)
    vmovups %zmm13,  832(%rdx)
    vmovups %zmm14,  896(%rdx)
    vmovups %zmm15,  960(%rdx)
    vmovups %zmm0,  1024(%rdx)
    vmovups %zmm1,  1088(%rdx)
    vmovups %zmm2,  1152(%rdx)
    vmovups %zmm3,  1216(%rdx)
    vmovups %zmm4,  1280(%rdx)
    vmovups %zmm5,  1344(%rdx)
    vmovups %zmm6,  1408(%rdx)
    vmovups %zmm7,  1472(%rdx)
    vmovups %zmm8,  1536(%rdx)
    vmovups %zmm9,  1600(%rdx)
    vmovups %zmm10, 1664(%rdx)
    vmovups %zmm11, 1728(%rdx)
    vmovups %zmm12, 1792(%rdx)
    vmovups %zmm13, 1856(%rdx)
    vmovups %zmm14, 1920(%rdx)
    vmovups %zmm15, 1984(%rdx)
    vzeroupper
    ret
    .size   glimmer_asm_gqa4_weighted_v_d128_avx512, .-glimmer_asm_gqa4_weighted_v_d128_avx512

#endif /* defined(__x86_64__) && !defined(_WIN32) */

    .section .note.GNU-stack,"",@progbits
