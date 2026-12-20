#if defined(__x86_64__) && !defined(_WIN32)

.intel_syntax noprefix
.text

// -----------------------------------------------------------------------------
// extern "C" float glimmer_asm_vec_dot_f32_avx2(
//     const float* a,     // rdi
//     const float* b,     // rsi
//     size_t n            // rdx
// );
//
// 4-accumulator unrolled AVX2+FMA dot product (32 floats/iter using ymm0..ymm3)
// with 8-float AVX2 and 1-float scalar tail loops.
// -----------------------------------------------------------------------------
.globl glimmer_asm_vec_dot_f32_avx2
.type glimmer_asm_vec_dot_f32_avx2, @function
.p2align 4
glimmer_asm_vec_dot_f32_avx2:
    vxorps ymm0, ymm0, ymm0
    test rdx, rdx
    jz .Ldot_done

    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3

    cmp rdx, 32
    jb .Ldot_reduce4

.p2align 4
.Ldot_loop32:
    vmovups ymm4, YMMWORD PTR [rdi]
    vmovups ymm5, YMMWORD PTR [rdi + 32]
    vmovups ymm6, YMMWORD PTR [rdi + 64]
    vmovups ymm7, YMMWORD PTR [rdi + 96]

    vfmadd231ps ymm0, ymm4, YMMWORD PTR [rsi]
    vfmadd231ps ymm1, ymm5, YMMWORD PTR [rsi + 32]
    vfmadd231ps ymm2, ymm6, YMMWORD PTR [rsi + 64]
    vfmadd231ps ymm3, ymm7, YMMWORD PTR [rsi + 96]

    add rdi, 128
    add rsi, 128
    sub rdx, 32
    cmp rdx, 32
    jae .Ldot_loop32

.Ldot_reduce4:
    vaddps ymm0, ymm0, ymm1
    vaddps ymm2, ymm2, ymm3
    vaddps ymm0, ymm0, ymm2

    cmp rdx, 8
    jb .Ldot_hsum

.p2align 4
.Ldot_loop8:
    vmovups ymm4, YMMWORD PTR [rdi]
    vfmadd231ps ymm0, ymm4, YMMWORD PTR [rsi]
    add rdi, 32
    add rsi, 32
    sub rdx, 8
    cmp rdx, 8
    jae .Ldot_loop8

.Ldot_hsum:
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddss xmm0, xmm0, xmm1

    test rdx, rdx
    jz .Ldot_done

.p2align 4
.Ldot_tail1:
    vmovss xmm4, DWORD PTR [rdi]
    vfmadd231ss xmm0, xmm4, DWORD PTR [rsi]
    add rdi, 4
    add rsi, 4
    dec rdx
    jnz .Ldot_tail1

.Ldot_done:
    vzeroupper
    ret
.size glimmer_asm_vec_dot_f32_avx2, .-glimmer_asm_vec_dot_f32_avx2

// -----------------------------------------------------------------------------
// extern "C" void glimmer_asm_rope_apply_f32_avx2(
//     float* qk,              // rdi
//     const float* cos_tbl,   // rsi
//     const float* sin_tbl,   // rdx
//     size_t half_dim         // rcx
// );
//
// In-place NeoX / half-split RoPE rotation:
//   x0 = qk[i], x1 = qk[i + half_dim]
//   qk[i]            = x0 * cos[i] - x1 * sin[i]   (vfmsub231ps)
//   qk[i + half_dim] = x0 * sin[i] + x1 * cos[i]   (vfmadd231ps)
// 8 pairs/iter using AVX2+FMA with 1-pair scalar tail loop.
// -----------------------------------------------------------------------------
.globl glimmer_asm_rope_apply_f32_avx2
.type glimmer_asm_rope_apply_f32_avx2, @function
.p2align 4
glimmer_asm_rope_apply_f32_avx2:
    test rcx, rcx
    jz .Lrope_ret

    lea r8, [rdi + rcx * 4]         // r8 = &qk[half_dim]

    cmp rcx, 8
    jb .Lrope_tail_check

.p2align 4
.Lrope_loop8:
    vmovups ymm0, YMMWORD PTR [rdi] // x0
    vmovups ymm1, YMMWORD PTR [r8]  // x1
    vmovups ymm2, YMMWORD PTR [rsi] // cos
    vmovups ymm3, YMMWORD PTR [rdx] // sin

    vmulps ymm4, ymm1, ymm3         // x1 * sin
    vfmsub231ps ymm4, ymm0, ymm2    // x0 * cos - x1 * sin

    vmulps ymm5, ymm1, ymm2         // x1 * cos
    vfmadd231ps ymm5, ymm0, ymm3    // x0 * sin + x1 * cos

    vmovups YMMWORD PTR [rdi], ymm4
    vmovups YMMWORD PTR [r8], ymm5

    add rdi, 32
    add r8, 32
    add rsi, 32
    add rdx, 32
    sub rcx, 8
    cmp rcx, 8
    jae .Lrope_loop8

.Lrope_tail_check:
    test rcx, rcx
    jz .Lrope_done

.p2align 4
.Lrope_tail1:
    vmovss xmm0, DWORD PTR [rdi]    // x0
    vmovss xmm1, DWORD PTR [r8]     // x1
    vmovss xmm2, DWORD PTR [rsi]    // cos
    vmovss xmm3, DWORD PTR [rdx]    // sin

    vmulss xmm4, xmm1, xmm3         // x1 * sin
    vfmsub231ss xmm4, xmm0, xmm2    // x0 * cos - x1 * sin

    vmulss xmm5, xmm1, xmm2         // x1 * cos
    vfmadd231ss xmm5, xmm0, xmm3    // x0 * sin + x1 * cos

    vmovss DWORD PTR [rdi], xmm4
    vmovss DWORD PTR [r8], xmm5

    add rdi, 4
    add r8, 4
    add rsi, 4
    add rdx, 4
    dec rcx
    jnz .Lrope_tail1

.Lrope_done:
    vzeroupper
.Lrope_ret:
    ret
.size glimmer_asm_rope_apply_f32_avx2, .-glimmer_asm_rope_apply_f32_avx2

// -----------------------------------------------------------------------------
// extern "C" void glimmer_asm_ffn_block_absmax_avx2(
//     const float* gate,      // rdi
//     float* block_max_out,   // rsi
//     size_t num_blocks       // rdx
// );
//
// Computes per-256-float-block absmax using 4-way AVX2 vandps + vmaxps.
// For Glimmer's 19968 intermediate dim, num_blocks = 78.
// -----------------------------------------------------------------------------
.globl glimmer_asm_ffn_block_absmax_avx2
.type glimmer_asm_ffn_block_absmax_avx2, @function
.p2align 4
glimmer_asm_ffn_block_absmax_avx2:
    test rdx, rdx
    jz .Labsmax_ret

    mov eax, 0x7FFFFFFF
    vmovd xmm7, eax
    vbroadcastss ymm7, xmm7         // ymm7 = abs mask (clear sign bit)

.p2align 4
.Labsmax_outer:
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3

    mov ecx, 8                      // 8 * 32 floats = 256 floats/block

.p2align 4
.Labsmax_inner:
    vandps ymm4, ymm7, YMMWORD PTR [rdi]
    vandps ymm5, ymm7, YMMWORD PTR [rdi + 32]
    vandps ymm6, ymm7, YMMWORD PTR [rdi + 64]

    vmaxps ymm0, ymm0, ymm4
    vmaxps ymm1, ymm1, ymm5
    vmaxps ymm2, ymm2, ymm6

    vandps ymm4, ymm7, YMMWORD PTR [rdi + 96]
    vmaxps ymm3, ymm3, ymm4

    add rdi, 128
    dec ecx
    jnz .Labsmax_inner

    // Reduce 4 accumulators into ymm0
    vmaxps ymm0, ymm0, ymm1
    vmaxps ymm2, ymm2, ymm3
    vmaxps ymm0, ymm0, ymm2

    // Horizontal max of ymm0 -> xmm0[0]
    vextractf128 xmm1, ymm0, 1
    vmaxps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vmaxps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vmaxss xmm0, xmm0, xmm1

    vmovss DWORD PTR [rsi], xmm0
    add rsi, 4
    dec rdx
    jnz .Labsmax_outer

    vzeroupper
.Labsmax_ret:
    ret
.size glimmer_asm_ffn_block_absmax_avx2, .-glimmer_asm_ffn_block_absmax_avx2

.section .note.GNU-stack,"",@progbits

#endif // defined(__x86_64__) && !defined(_WIN32)
