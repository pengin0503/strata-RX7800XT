#if defined(__x86_64__) && !defined(_WIN32)
.intel_syntax noprefix

.text

// -----------------------------------------------------------------------------
// void glimmer_asm_apply_grammar_bitmask_avx512(
//     float*          logits,     // rdi
//     const uint64_t* bitmask,    // rsi
//     size_t          vocab_size  // rdx
// );
//
// Branchless 512-bit AVX-512 mask-register logit masker.
// For each token i in [0, vocab_size):
//   if ((bitmask[i >> 6] >> (i & 63)) & 1) == 0 -> logits[i] = -INFINITY
//   else                                        -> logits[i] unchanged
// -----------------------------------------------------------------------------
.globl glimmer_asm_apply_grammar_bitmask_avx512
.type glimmer_asm_apply_grammar_bitmask_avx512, @function
.align 32
glimmer_asm_apply_grammar_bitmask_avx512:
    test    rdx, rdx
    jz      .Lmask_done

    // Broadcast -INFINITY (0xFF800000) into zmm0
    mov     eax, 0xFF800000
    vpbroadcastd zmm0, eax

    // Process full 64-token blocks (4x16 = 1 uint64_t bitmask word per iteration)
    mov     rcx, rdx
    shr     rcx, 6
    jz      .Lmask_vec16_check

.align 16
.Lmask_loop64:
    kmovw   k1, word ptr [rsi]
    knotw   k1, k1
    vmovups [rdi]{k1}, zmm0

    kmovw   k2, word ptr [rsi + 2]
    knotw   k2, k2
    vmovups [rdi + 64]{k2}, zmm0

    kmovw   k3, word ptr [rsi + 4]
    knotw   k3, k3
    vmovups [rdi + 128]{k3}, zmm0

    kmovw   k4, word ptr [rsi + 6]
    knotw   k4, k4
    vmovups [rdi + 192]{k4}, zmm0

    add     rdi, 256
    add     rsi, 8
    dec     rcx
    jnz     .Lmask_loop64

.Lmask_vec16_check:
    and     rdx, 63
    mov     rcx, rdx
    shr     rcx, 4
    jz      .Lmask_tail_check

.align 16
.Lmask_loop16:
    kmovw   k1, word ptr [rsi]
    knotw   k1, k1
    vmovups [rdi]{k1}, zmm0

    add     rdi, 64
    add     rsi, 2
    dec     rcx
    jnz     .Lmask_loop16

.Lmask_tail_check:
    and     rdx, 15
    jz      .Lmask_epilogue

    // Tail: 1..15 remaining logits.
    // Mask off lanes >= rdx so out-of-bounds memory is never touched.
    mov     ecx, edx
    mov     eax, 1
    shl     eax, cl
    sub     eax, 1
    kmovw   k2, eax
    kmovw   k1, word ptr [rsi]
    knotw   k1, k1
    kandw   k1, k1, k2
    vmovups [rdi]{k1}, zmm0

.Lmask_epilogue:
    vzeroupper
.Lmask_done:
    ret
.size glimmer_asm_apply_grammar_bitmask_avx512, .-glimmer_asm_apply_grammar_bitmask_avx512


// -----------------------------------------------------------------------------
// int32_t glimmer_asm_argmax_f32_avx512(
//     const float* logits, // rdi
//     size_t       n       // rsi
// );
//
// 512-bit ZMM vectorized argmax tracking max values (zmm0) and lane indices
// (zmm1). Tie-breaking is lowest-index-first (strict >). Returns -1 if n == 0.
// -----------------------------------------------------------------------------
.globl glimmer_asm_argmax_f32_avx512
.type glimmer_asm_argmax_f32_avx512, @function
.align 32
glimmer_asm_argmax_f32_avx512:
    test    rsi, rsi
    jz      .Largmax_empty

    // For small arrays (n < 16), use a direct scalar loop.
    cmp     rsi, 16
    jb      .Largmax_small

    // Initialize zmm0 = logits[0..15], zmm1 = [0..15]
    vmovups  zmm0, [rdi]
    vmovdqu32 zmm1, [rip + .Llane_indices]

    // zmm3 = running indices [16..31], zmm4 = broadcast(16)
    mov      eax, 16
    vpbroadcastd zmm4, eax
    vpaddd   zmm3, zmm1, zmm4

    add      rdi, 64
    sub      rsi, 16

    mov      rcx, rsi
    shr      rcx, 4
    jz       .Largmax_tail_check

.align 16
.Largmax_loop16:
    vmovups  zmm2, [rdi]
    vcmpps   k1, zmm2, zmm0, 14       // _CMP_GT_OS: cur > best
    vmovaps  zmm0{k1}, zmm2
    vmovdqa32 zmm1{k1}, zmm3

    vpaddd   zmm3, zmm3, zmm4
    add      rdi, 64
    dec      rcx
    jnz      .Largmax_loop16

.Largmax_tail_check:
    and      rsi, 15
    jz       .Largmax_reduce

    // Safe masked load for 1..15 remaining floats.
    mov      ecx, esi
    mov      eax, 1
    shl      eax, cl
    sub      eax, 1
    kmovw    k2, eax
    vmovups  zmm2{k2}{z}, [rdi]
    vcmpps   k1{k2}, zmm2, zmm0, 14   // only compare active lanes
    vmovaps  zmm0{k1}, zmm2
    vmovdqa32 zmm1{k1}, zmm3

.Largmax_reduce:
    // Spill 16 winning (val, idx) pairs to stack and reduce with exact
    // lowest-index tie-breaking.
    sub      rsp, 128
    vmovups  [rsp], zmm0
    vmovdqu32 [rsp + 64], zmm1

    vmovss   xmm0, [rsp]              // best_val = lane[0]
    mov      eax, dword ptr [rsp + 64] // best_idx = idx[0]
    mov      ecx, 1

.align 16
.Largmax_reduce_loop:
    vmovss   xmm1, [rsp + rcx*4]      // val = lane[rcx]
    mov      edx, dword ptr [rsp + 64 + rcx*4] // idx = idx[rcx]
    vucomiss xmm1, xmm0
    ja       .Largmax_take_lane       // val > best_val (ordered)
    jne      .Largmax_next_lane       // val < best_val or unordered (NaN)
    cmp      edx, eax
    jae      .Largmax_next_lane       // val == best_val, keep smaller idx
.Largmax_take_lane:
    vmovaps  xmm0, xmm1
    mov      eax, edx
.Largmax_next_lane:
    inc      ecx
    cmp      ecx, 16
    jb       .Largmax_reduce_loop

    add      rsp, 128
    vzeroupper
    ret

.Largmax_small:
    vmovss   xmm0, [rdi]              // best_val = logits[0]
    xor      eax, eax                 // best_idx = 0
    mov      rcx, 1
    cmp      rsi, 1
    je       .Largmax_done
.Largmax_small_loop:
    vmovss   xmm1, [rdi + rcx*4]
    vucomiss xmm1, xmm0
    jbe      .Largmax_small_next
    vmovaps  xmm0, xmm1
    mov      eax, ecx
.Largmax_small_next:
    inc      rcx
    cmp      rcx, rsi
    jb       .Largmax_small_loop
.Largmax_done:
    ret

.Largmax_empty:
    mov      eax, -1
    ret
.size glimmer_asm_argmax_f32_avx512, .-glimmer_asm_argmax_f32_avx512


// -----------------------------------------------------------------------------
// void glimmer_asm_silu_mul_f32_avx512(
//     const float* gate, // rdi
//     const float* up,   // rsi
//     float*       out,  // rdx
//     size_t       n     // rcx
// );
//
// 512-bit ZMM fused SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
// Uses Cody-Waite range-reduced degree-5 polynomial exp(-x) on [-86, 86],
// clamped cleanly to prevent overflow/NaN/Inf.
// -----------------------------------------------------------------------------
.globl glimmer_asm_silu_mul_f32_avx512
.type glimmer_asm_silu_mul_f32_avx512, @function
.align 32
glimmer_asm_silu_mul_f32_avx512:
    test     rcx, rcx
    jz       .Lsilu_done

    // Load scalar constants broadcast into ZMM registers (zmm16..zmm27)
    vbroadcastss zmm16, [rip + .Lconst_neg_86]
    vbroadcastss zmm17, [rip + .Lconst_pos_86]
    vbroadcastss zmm18, [rip + .Lconst_log2e]
    vbroadcastss zmm19, [rip + .Lconst_ln2_hi]
    vbroadcastss zmm20, [rip + .Lconst_ln2_lo]
    vbroadcastss zmm21, [rip + .Lconst_c5]
    vbroadcastss zmm22, [rip + .Lconst_c4]
    vbroadcastss zmm23, [rip + .Lconst_c3]
    vbroadcastss zmm24, [rip + .Lconst_c2]
    vbroadcastss zmm25, [rip + .Lconst_1]
    vbroadcastss zmm26, [rip + .Lconst_2]
    vpbroadcastd zmm27, [rip + .Lconst_127i]
    vbroadcastss zmm28, [rip + .Lconst_sign_mask]

    mov      r8, rcx
    shr      r8, 4
    jz       .Lsilu_tail_check

.align 16
.Lsilu_loop16:
    // Load gate[i..i+15]
    vmovups  zmm0, [rdi]

    // y = clamp(-gate, -86.0f, 86.0f)
    vxorps   zmm1, zmm0, zmm28         // y = -gate
    vmaxps   zmm1, zmm1, zmm16
    vminps   zmm1, zmm1, zmm17

    // k = round_nearest_even(y * log2(e))
    vmulps   zmm2, zmm1, zmm18
    vrndscaleps zmm2, zmm2, 0          // k (float)

    // r = (y - k * ln2_hi) - k * ln2_lo  (Cody-Waite range reduction)
    vfnmadd231ps zmm1, zmm2, zmm19     // zmm1 = y - k * ln2_hi
    vfnmadd231ps zmm1, zmm2, zmm20     // zmm1 = r

    // Degree-5 polynomial for exp(r) via Horner's method:
    // p = ((((c5 * r + c4) * r + c3) * r + c2) * r + 1) * r + 1
    vmovaps  zmm3, zmm21               // c5
    vfmadd213ps zmm3, zmm1, zmm22      // c5*r + c4
    vfmadd213ps zmm3, zmm1, zmm23      // ((c5*r + c4)*r + c3)
    vfmadd213ps zmm3, zmm1, zmm24      // ...*r + c2
    vfmadd213ps zmm3, zmm1, zmm25      // ...*r + 1.0 (c1)
    vfmadd213ps zmm3, zmm1, zmm25      // ...*r + 1.0 (c0)

    // Scale by 2^k: bitcast ((int32)k + 127) << 23
    vcvtps2dq zmm4, zmm2
    vpaddd    zmm4, zmm4, zmm27
    vpslld    zmm4, zmm4, 23
    vmulps    zmm3, zmm3, zmm4         // exp(-gate)

    // denom = 1.0f + exp(-gate)
    vaddps    zmm3, zmm3, zmm25

    // rcp = 1 / denom via vrcp14ps + 1 Newton-Raphson step (~28-bit accuracy)
    vrcp14ps  zmm4, zmm3
    vfnmadd213ps zmm3, zmm4, zmm26     // 2.0f - denom * rcp
    vmulps    zmm4, zmm4, zmm3         // 1 / denom

    // out = (gate * (1 / denom)) * up
    vmovups   zmm5, [rsi]
    vmulps    zmm0, zmm0, zmm4
    vmulps    zmm0, zmm0, zmm5
    vmovups   [rdx], zmm0

    add       rdi, 64
    add       rsi, 64
    add       rdx, 64
    dec       r8
    jnz       .Lsilu_loop16

.Lsilu_tail_check:
    and       rcx, 15
    jz        .Lsilu_epilogue

    // Safe masked load/store for tail 1..15
    mov       eax, 1
    shl       eax, cl
    sub       eax, 1
    kmovw     k1, eax

    vmovups   zmm0{k1}{z}, [rdi]
    vxorps    zmm1, zmm0, zmm28
    vmaxps    zmm1, zmm1, zmm16
    vminps    zmm1, zmm1, zmm17

    vmulps    zmm2, zmm1, zmm18
    vrndscaleps zmm2, zmm2, 0
    vfnmadd231ps zmm1, zmm2, zmm19
    vfnmadd231ps zmm1, zmm2, zmm20

    vmovaps   zmm3, zmm21
    vfmadd213ps zmm3, zmm1, zmm22
    vfmadd213ps zmm3, zmm1, zmm23
    vfmadd213ps zmm3, zmm1, zmm24
    vfmadd213ps zmm3, zmm1, zmm25
    vfmadd213ps zmm3, zmm1, zmm25

    vcvtps2dq zmm4, zmm2
    vpaddd    zmm4, zmm4, zmm27
    vpslld    zmm4, zmm4, 23
    vmulps    zmm3, zmm3, zmm4

    vaddps    zmm3, zmm3, zmm25
    vrcp14ps  zmm4, zmm3
    vfnmadd213ps zmm3, zmm4, zmm26
    vmulps    zmm4, zmm4, zmm3

    vmovups   zmm5{k1}{z}, [rsi]
    vmulps    zmm0, zmm0, zmm4
    vmulps    zmm0, zmm0, zmm5
    vmovups   [rdx]{k1}, zmm0

.Lsilu_epilogue:
    vzeroupper
.Lsilu_done:
    ret
.size glimmer_asm_silu_mul_f32_avx512, .-glimmer_asm_silu_mul_f32_avx512


.section .rodata
.align 64
.Llane_indices:
    .long 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15

.align 4
.Lconst_neg_86:    .long 0xC2AC0000   // -86.0f
.Lconst_pos_86:    .long 0x42AC0000   // +86.0f
.Lconst_log2e:     .long 0x3FB8AA3B   // 1.4426950408889634f
.Lconst_ln2_hi:    .long 0x3F317200   // 0.693145751953125f
.Lconst_ln2_lo:    .long 0x35BFBE8E   // 1.428606765330187e-6f
.Lconst_c5:        .long 0x3C088889   // 1/120
.Lconst_c4:        .long 0x3D2AAAAB   // 1/24
.Lconst_c3:        .long 0x3E2AAAAB   // 1/6
.Lconst_c2:        .long 0x3F000000   // 1/2
.Lconst_1:         .long 0x3F800000   // 1.0f
.Lconst_2:         .long 0x40000000   // 2.0f
.Lconst_127i:      .long 127          // float exponent bias
.Lconst_sign_mask: .long 0x80000000   // sign bit mask for negation

.section .note.GNU-stack,"",@progbits
#endif
