#if defined(__x86_64__) && !defined(_WIN32)
.intel_syntax noprefix
.text

// -----------------------------------------------------------------------------
// extern "C" void glimmer_asm_attn_score_d128_avx512(
//     const float* q,       // rdi
//     const float* k_cache, // rsi
//     float* scores,        // rdx
//     size_t seq_len,       // rcx
//     float scale);         // xmm0
//
// Pins all 128 floats of q into zmm8..zmm15 once before the loop.
// Streams 4 K vectors (4 * 128 floats = 2048 bytes) per iteration using
// 4-way ZMM FMA (zmm0..zmm3), reduces horizontally, multiplies by scale,
// writes scores[t..t+3], and handles the remaining 1-token tail.
// -----------------------------------------------------------------------------
.globl glimmer_asm_attn_score_d128_avx512
.type glimmer_asm_attn_score_d128_avx512, @function
.p2align 4
glimmer_asm_attn_score_d128_avx512:
    test rcx, rcx
    jz .Lscore_done

    vbroadcastss zmm16, xmm0

    // Pin q[0..127] in zmm8..zmm15
    vmovups zmm8,  [rdi + 0]
    vmovups zmm9,  [rdi + 64]
    vmovups zmm10, [rdi + 128]
    vmovups zmm11, [rdi + 192]
    vmovups zmm12, [rdi + 256]
    vmovups zmm13, [rdi + 320]
    vmovups zmm14, [rdi + 384]
    vmovups zmm15, [rdi + 448]

    cmp rcx, 4
    jb .Lscore_tail_check

.p2align 4
.Lscore_loop4:
    // Chunk 0 (initialize accumulators zmm0..zmm3)
    vmulps zmm0, zmm8, [rsi + 0]
    vmulps zmm1, zmm8, [rsi + 512]
    vmulps zmm2, zmm8, [rsi + 1024]
    vmulps zmm3, zmm8, [rsi + 1536]

    // Chunk 1
    vfmadd231ps zmm0, zmm9, [rsi + 64]
    vfmadd231ps zmm1, zmm9, [rsi + 576]
    vfmadd231ps zmm2, zmm9, [rsi + 1088]
    vfmadd231ps zmm3, zmm9, [rsi + 1600]

    // Chunk 2
    vfmadd231ps zmm0, zmm10, [rsi + 128]
    vfmadd231ps zmm1, zmm10, [rsi + 640]
    vfmadd231ps zmm2, zmm10, [rsi + 1152]
    vfmadd231ps zmm3, zmm10, [rsi + 1664]

    // Chunk 3
    vfmadd231ps zmm0, zmm11, [rsi + 192]
    vfmadd231ps zmm1, zmm11, [rsi + 704]
    vfmadd231ps zmm2, zmm11, [rsi + 1216]
    vfmadd231ps zmm3, zmm11, [rsi + 1728]

    // Chunk 4
    vfmadd231ps zmm0, zmm12, [rsi + 256]
    vfmadd231ps zmm1, zmm12, [rsi + 768]
    vfmadd231ps zmm2, zmm12, [rsi + 1280]
    vfmadd231ps zmm3, zmm12, [rsi + 1792]

    // Chunk 5
    vfmadd231ps zmm0, zmm13, [rsi + 320]
    vfmadd231ps zmm1, zmm13, [rsi + 832]
    vfmadd231ps zmm2, zmm13, [rsi + 1344]
    vfmadd231ps zmm3, zmm13, [rsi + 1856]

    // Chunk 6
    vfmadd231ps zmm0, zmm14, [rsi + 384]
    vfmadd231ps zmm1, zmm14, [rsi + 896]
    vfmadd231ps zmm2, zmm14, [rsi + 1408]
    vfmadd231ps zmm3, zmm14, [rsi + 1920]

    // Chunk 7
    vfmadd231ps zmm0, zmm15, [rsi + 448]
    vfmadd231ps zmm1, zmm15, [rsi + 960]
    vfmadd231ps zmm2, zmm15, [rsi + 1472]
    vfmadd231ps zmm3, zmm15, [rsi + 1984]

    // Reduce 512 -> 256
    vextractf64x4 ymm4, zmm0, 1
    vaddps ymm0, ymm0, ymm4
    vextractf64x4 ymm5, zmm1, 1
    vaddps ymm1, ymm1, ymm5
    vextractf64x4 ymm6, zmm2, 1
    vaddps ymm2, ymm2, ymm6
    vextractf64x4 ymm7, zmm3, 1
    vaddps ymm3, ymm3, ymm7

    // Reduce 256 -> 128
    vextractf128 xmm4, ymm0, 1
    vaddps xmm0, xmm0, xmm4
    vextractf128 xmm5, ymm1, 1
    vaddps xmm1, xmm1, xmm5
    vextractf128 xmm6, ymm2, 1
    vaddps xmm2, xmm2, xmm6
    vextractf128 xmm7, ymm3, 1
    vaddps xmm3, xmm3, xmm7

    // 4-way horizontal sum into xmm0 = [sum0, sum1, sum2, sum3]
    vunpcklps xmm4, xmm0, xmm1
    vunpckhps xmm5, xmm0, xmm1
    vaddps xmm4, xmm4, xmm5
    vunpcklps xmm6, xmm2, xmm3
    vunpckhps xmm7, xmm2, xmm3
    vaddps xmm6, xmm6, xmm7
    vunpcklpd xmm0, xmm4, xmm6
    vunpckhpd xmm1, xmm4, xmm6
    vaddps xmm0, xmm0, xmm1

    vmulps xmm0, xmm0, xmm16
    vmovups [rdx], xmm0

    add rsi, 2048
    add rdx, 16
    sub rcx, 4
    cmp rcx, 4
    jae .Lscore_loop4

.Lscore_tail_check:
    test rcx, rcx
    jz .Lscore_done

.p2align 4
.Lscore_tail:
    vmulps zmm0, zmm8, [rsi + 0]
    vfmadd231ps zmm0, zmm9,  [rsi + 64]
    vfmadd231ps zmm0, zmm10, [rsi + 128]
    vfmadd231ps zmm0, zmm11, [rsi + 192]
    vfmadd231ps zmm0, zmm12, [rsi + 256]
    vfmadd231ps zmm0, zmm13, [rsi + 320]
    vfmadd231ps zmm0, zmm14, [rsi + 384]
    vfmadd231ps zmm0, zmm15, [rsi + 448]

    vextractf64x4 ymm4, zmm0, 1
    vaddps ymm0, ymm0, ymm4
    vextractf128 xmm4, ymm0, 1
    vaddps xmm0, xmm0, xmm4
    vmovhlps xmm4, xmm0, xmm0
    vaddps xmm0, xmm0, xmm4
    vshufps xmm4, xmm0, xmm0, 1
    vaddss xmm0, xmm0, xmm4

    vmulss xmm0, xmm0, xmm16
    vmovss [rdx], xmm0

    add rsi, 512
    add rdx, 4
    dec rcx
    jnz .Lscore_tail

.Lscore_done:
    vzeroupper
    ret
.size glimmer_asm_attn_score_d128_avx512, .-glimmer_asm_attn_score_d128_avx512

// -----------------------------------------------------------------------------
// extern "C" void glimmer_asm_attn_weighted_v_d128_avx512(
//     const float* probs,   // rdi
//     const float* v_cache, // rsi
//     float* out,           // rdx
//     size_t seq_len);      // rcx
//
// Pins all 128 output accumulators in zmm0..zmm7 (zero-initialized).
// Loops over t = 0..seq_len-1 broadcasting probs[t] into zmm8 and running
// 8 vfmadd231ps against v_cache[t*128 .. t*128+127]. Stores once to out.
// -----------------------------------------------------------------------------
.globl glimmer_asm_attn_weighted_v_d128_avx512
.type glimmer_asm_attn_weighted_v_d128_avx512, @function
.p2align 4
glimmer_asm_attn_weighted_v_d128_avx512:
    vxorps zmm0, zmm0, zmm0
    vxorps zmm1, zmm1, zmm1
    vxorps zmm2, zmm2, zmm2
    vxorps zmm3, zmm3, zmm3
    vxorps zmm4, zmm4, zmm4
    vxorps zmm5, zmm5, zmm5
    vxorps zmm6, zmm6, zmm6
    vxorps zmm7, zmm7, zmm7

    test rcx, rcx
    jz .Lwv_store

.p2align 4
.Lwv_loop:
    vbroadcastss zmm8, dword ptr [rdi]
    vfmadd231ps zmm0, zmm8, [rsi + 0]
    vfmadd231ps zmm1, zmm8, [rsi + 64]
    vfmadd231ps zmm2, zmm8, [rsi + 128]
    vfmadd231ps zmm3, zmm8, [rsi + 192]
    vfmadd231ps zmm4, zmm8, [rsi + 256]
    vfmadd231ps zmm5, zmm8, [rsi + 320]
    vfmadd231ps zmm6, zmm8, [rsi + 384]
    vfmadd231ps zmm7, zmm8, [rsi + 448]

    add rdi, 4
    add rsi, 512
    dec rcx
    jnz .Lwv_loop

.Lwv_store:
    vmovups [rdx + 0],   zmm0
    vmovups [rdx + 64],  zmm1
    vmovups [rdx + 128], zmm2
    vmovups [rdx + 192], zmm3
    vmovups [rdx + 256], zmm4
    vmovups [rdx + 320], zmm5
    vmovups [rdx + 384], zmm6
    vmovups [rdx + 448], zmm7

    vzeroupper
    ret
.size glimmer_asm_attn_weighted_v_d128_avx512, .-glimmer_asm_attn_weighted_v_d128_avx512

// -----------------------------------------------------------------------------
// extern "C" void glimmer_asm_kv_quant_q8_d128_avx512(
//     const float* src_f32, // rdi
//     int8_t* dst_q8,       // rsi
//     float* out_scale);    // rdx
//
// Single-pass ZMM-resident 128-float KV-cache symmetric int8 quantization:
// loads src_f32[0..127] into zmm0..zmm7, computes exact absmax across all 8
// ZMMs, scale = absmax / 127.0f, inv_scale = (absmax > 0) ? 127.0f / absmax : 0,
// scales + rounds (vcvtps2dq) + packs 16xint32 -> 16xint8 (vpmovsdb).
// -----------------------------------------------------------------------------
.globl glimmer_asm_kv_quant_q8_d128_avx512
.type glimmer_asm_kv_quant_q8_d128_avx512, @function
.p2align 4
glimmer_asm_kv_quant_q8_d128_avx512:
    // Load all 128 floats into zmm0..zmm7
    vmovups zmm0, [rdi + 0]
    vmovups zmm1, [rdi + 64]
    vmovups zmm2, [rdi + 128]
    vmovups zmm3, [rdi + 192]
    vmovups zmm4, [rdi + 256]
    vmovups zmm5, [rdi + 320]
    vmovups zmm6, [rdi + 384]
    vmovups zmm7, [rdi + 448]

    // Abs mask 0x7fffffff
    mov eax, 0x7fffffff
    vpbroadcastd zmm16, eax

    // Absolute values in zmm8..zmm15
    vandps zmm8,  zmm0, zmm16
    vandps zmm9,  zmm1, zmm16
    vandps zmm10, zmm2, zmm16
    vandps zmm11, zmm3, zmm16
    vandps zmm12, zmm4, zmm16
    vandps zmm13, zmm5, zmm16
    vandps zmm14, zmm6, zmm16
    vandps zmm15, zmm7, zmm16

    // Tree-reduce max into zmm8
    vmaxps zmm8,  zmm8,  zmm9
    vmaxps zmm10, zmm10, zmm11
    vmaxps zmm12, zmm12, zmm13
    vmaxps zmm14, zmm14, zmm15
    vmaxps zmm8,  zmm8,  zmm10
    vmaxps zmm12, zmm12, zmm14
    vmaxps zmm8,  zmm8,  zmm12

    // Horizontal max of zmm8 -> xmm8[0]
    vextractf64x4 ymm9, zmm8, 1
    vmaxps ymm8, ymm8, ymm9
    vextractf128 xmm9, ymm8, 1
    vmaxps xmm8, xmm8, xmm9
    vmovhlps xmm9, xmm8, xmm8
    vmaxps xmm8, xmm8, xmm9
    vshufps xmm9, xmm8, xmm8, 1
    vmaxss xmm8, xmm8, xmm9

    // 127.0f = 0x42fe0000
    mov eax, 0x42fe0000
    vmovd xmm9, eax

    // scale = absmax / 127.0f
    vdivss xmm10, xmm8, xmm9
    vmovss [rdx], xmm10

    // inv_scale = (absmax > 0.0f) ? (127.0f / absmax) : 0.0f
    vxorps xmm11, xmm11, xmm11
    vcomiss xmm8, xmm11
    ja .Lquant_nonzero
    vxorps xmm10, xmm10, xmm10
    jmp .Lquant_pack
.Lquant_nonzero:
    vdivss xmm10, xmm9, xmm8
.Lquant_pack:
    vbroadcastss zmm16, xmm10

    vmulps zmm0, zmm0, zmm16
    vcvtps2dq zmm0, zmm0
    vpmovsdb [rsi + 0], zmm0

    vmulps zmm1, zmm1, zmm16
    vcvtps2dq zmm1, zmm1
    vpmovsdb [rsi + 16], zmm1

    vmulps zmm2, zmm2, zmm16
    vcvtps2dq zmm2, zmm2
    vpmovsdb [rsi + 32], zmm2

    vmulps zmm3, zmm3, zmm16
    vcvtps2dq zmm3, zmm3
    vpmovsdb [rsi + 48], zmm3

    vmulps zmm4, zmm4, zmm16
    vcvtps2dq zmm4, zmm4
    vpmovsdb [rsi + 64], zmm4

    vmulps zmm5, zmm5, zmm16
    vcvtps2dq zmm5, zmm5
    vpmovsdb [rsi + 80], zmm5

    vmulps zmm6, zmm6, zmm16
    vcvtps2dq zmm6, zmm6
    vpmovsdb [rsi + 96], zmm6

    vmulps zmm7, zmm7, zmm16
    vcvtps2dq zmm7, zmm7
    vpmovsdb [rsi + 112], zmm7

    vzeroupper
    ret
.size glimmer_asm_kv_quant_q8_d128_avx512, .-glimmer_asm_kv_quant_q8_d128_avx512

.section .note.GNU-stack,"",@progbits
#endif
