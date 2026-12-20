// glimmer_x86_64_turboquant_kv_avx512.S
// Hand-written x86-64 AVX-512F/BW GAS assembly kernels for TurboQuant 2-bit
// KV-cache packing/dot product and Q8 KV-cache dequant dot product (head_dim=128).
// System V AMD64 ABI, Intel syntax, ZMM-resident single-pass kernels.

#if defined(__x86_64__) && !defined(_WIN32)

.intel_syntax noprefix

.section .rodata
.align 64
.Lshift_2bit_d16:
    .long 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30

.align 4
.Labs_mask_f32:
    .long 0x7FFFFFFF
.Lconst_three_f32:
    .float 3.0
.Lconst_two_f32:
    .float 2.0
.Lconst_neg_two_f32:
    .float -2.0
.Lconst_neg_three_f32:
    .float -3.0

.text

// -----------------------------------------------------------------------------
// void glimmer_asm_turboquant_2bit_pack_d128_avx512(
//     const float* src_f32,   // rdi
//     uint8_t*     dst_32b,   // rsi
//     float*       out_scale  // rdx
// )
//
// Single-pass ZMM-resident 2-bit symmetric Lloyd-Max quantizer (head_dim=128):
//   - Loads 128 floats into zmm0..zmm7
//   - Computes absmax across all 128 elements
//   - scale = absmax / 3.0f (0.0f if absmax == 0.0f)
//   - Maps v = x / scale to 2-bit code {0: v < -2, 1: v < 0, 2: v < 2, 3: else}
//     using exact power-of-2 threshold compares: x >= -2*scale, x >= 0, x >= 2*scale
//   - Packs 4 codes per byte (elem 4k+0 in bits 1:0 .. 4k+3 in bits 7:6)
//   - Writes 32 bytes to dst_32b and scale to *out_scale
// -----------------------------------------------------------------------------
.globl glimmer_asm_turboquant_2bit_pack_d128_avx512
.type glimmer_asm_turboquant_2bit_pack_d128_avx512, @function
.align 32
glimmer_asm_turboquant_2bit_pack_d128_avx512:
    // Load 128 floats into zmm0..zmm7
    vmovups zmm0, [rdi +   0]
    vmovups zmm1, [rdi +  64]
    vmovups zmm2, [rdi + 128]
    vmovups zmm3, [rdi + 192]
    vmovups zmm4, [rdi + 256]
    vmovups zmm5, [rdi + 320]
    vmovups zmm6, [rdi + 384]
    vmovups zmm7, [rdi + 448]

    // Broadcast sign-clear mask (0x7FFFFFFF)
    vbroadcastss zmm8, dword ptr [rip + .Labs_mask_f32]

    // Compute absmax across zmm0..zmm7 using tree reduction
    vandps zmm9,  zmm0, zmm8
    vandps zmm10, zmm1, zmm8
    vandps zmm11, zmm2, zmm8
    vandps zmm12, zmm3, zmm8
    vmaxps zmm9,  zmm9,  zmm10
    vmaxps zmm11, zmm11, zmm12

    vandps zmm13, zmm4, zmm8
    vandps zmm14, zmm5, zmm8
    vandps zmm15, zmm6, zmm8
    vandps zmm8,  zmm7, zmm8
    vmaxps zmm13, zmm13, zmm14
    vmaxps zmm15, zmm15, zmm8

    vmaxps zmm9,  zmm9,  zmm11
    vmaxps zmm13, zmm13, zmm15
    vmaxps zmm9,  zmm9,  zmm13

    // Horizontal max of 16 floats in zmm9 -> xmm9[0]
    vextractf32x8 ymm10, zmm9, 1
    vmaxps ymm9, ymm9, ymm10
    vextractf128 xmm10, ymm9, 1
    vmaxps xmm9, xmm9, xmm10
    vpermilps xmm10, xmm9, 0x4E
    vmaxps xmm9, xmm9, xmm10
    vpermilps xmm10, xmm9, 0xB1
    vmaxps xmm9, xmm9, xmm10

    // Check if absmax == 0.0f
    vxorps xmm10, xmm10, xmm10
    vucomiss xmm9, xmm10
    jbe .Lpack_all_zero

    // scale = absmax / 3.0f; store *out_scale
    vdivss xmm9, xmm9, dword ptr [rip + .Lconst_three_f32]
    vmovss dword ptr [rdx], xmm9

    // Broadcast exact thresholds: -2*scale, 0.0f, +2*scale
    vbroadcastss zmm8,  xmm9
    vmulps zmm9,  zmm8, dword ptr [rip + .Lconst_neg_two_f32]{1to16}
    vmulps zmm10, zmm8, dword ptr [rip + .Lconst_two_f32]{1to16}
    vxorps zmm11, zmm11, zmm11

    // Broadcast integer 1 for code accumulation
    mov eax, 1
    vpbroadcastd zmm12, eax

    // Map each ZMM to 2-bit code in {0,1,2,3}:
    // code = (x >= -2*scale) + (x >= 0) + (x >= 2*scale)
    // Using _CMP_GE_OQ = 13 (non-signaling >=)

    // zmm0
    vcmpps k1, zmm0, zmm9, 13
    vcmpps k2, zmm0, zmm11, 13
    vcmpps k3, zmm0, zmm10, 13
    vmovdqa32 zmm0 {k1}{z}, zmm12
    vpaddd zmm0 {k2}, zmm0, zmm12
    vpaddd zmm0 {k3}, zmm0, zmm12

    // zmm1
    vcmpps k1, zmm1, zmm9, 13
    vcmpps k2, zmm1, zmm11, 13
    vcmpps k3, zmm1, zmm10, 13
    vmovdqa32 zmm1 {k1}{z}, zmm12
    vpaddd zmm1 {k2}, zmm1, zmm12
    vpaddd zmm1 {k3}, zmm1, zmm12

    // zmm2
    vcmpps k1, zmm2, zmm9, 13
    vcmpps k2, zmm2, zmm11, 13
    vcmpps k3, zmm2, zmm10, 13
    vmovdqa32 zmm2 {k1}{z}, zmm12
    vpaddd zmm2 {k2}, zmm2, zmm12
    vpaddd zmm2 {k3}, zmm2, zmm12

    // zmm3
    vcmpps k1, zmm3, zmm9, 13
    vcmpps k2, zmm3, zmm11, 13
    vcmpps k3, zmm3, zmm10, 13
    vmovdqa32 zmm3 {k1}{z}, zmm12
    vpaddd zmm3 {k2}, zmm3, zmm12
    vpaddd zmm3 {k3}, zmm3, zmm12

    // zmm4
    vcmpps k1, zmm4, zmm9, 13
    vcmpps k2, zmm4, zmm11, 13
    vcmpps k3, zmm4, zmm10, 13
    vmovdqa32 zmm4 {k1}{z}, zmm12
    vpaddd zmm4 {k2}, zmm4, zmm12
    vpaddd zmm4 {k3}, zmm4, zmm12

    // zmm5
    vcmpps k1, zmm5, zmm9, 13
    vcmpps k2, zmm5, zmm11, 13
    vcmpps k3, zmm5, zmm10, 13
    vmovdqa32 zmm5 {k1}{z}, zmm12
    vpaddd zmm5 {k2}, zmm5, zmm12
    vpaddd zmm5 {k3}, zmm5, zmm12

    // zmm6
    vcmpps k1, zmm6, zmm9, 13
    vcmpps k2, zmm6, zmm11, 13
    vcmpps k3, zmm6, zmm10, 13
    vmovdqa32 zmm6 {k1}{z}, zmm12
    vpaddd zmm6 {k2}, zmm6, zmm12
    vpaddd zmm6 {k3}, zmm6, zmm12

    // zmm7
    vcmpps k1, zmm7, zmm9, 13
    vcmpps k2, zmm7, zmm11, 13
    vcmpps k3, zmm7, zmm10, 13
    vmovdqa32 zmm7 {k1}{z}, zmm12
    vpaddd zmm7 {k2}, zmm7, zmm12
    vpaddd zmm7 {k3}, zmm7, zmm12

    // Pack 4 codes per byte using vpmaddubsw + vpmaddwd + vpmovdb (AVX-512F/BW)
    // weights: byte [1, 4] -> (c0 + 4*c1); word [1, 16] -> (c0 + 4*c1 + 16*c2 + 64*c3)
    mov eax, 0x04010401
    vpbroadcastd zmm14, eax
    mov eax, 0x00100001
    vpbroadcastd zmm15, eax

    // First half: elements 0..63 -> 16 bytes at [rsi + 0]
    vpmovdb xmm0, zmm0
    vpmovdb xmm1, zmm1
    vpmovdb xmm2, zmm2
    vpmovdb xmm3, zmm3
    vinserti128 ymm0, ymm0, xmm1, 1
    vinserti128 ymm2, ymm2, xmm3, 1
    vinserti64x4 zmm0, zmm0, ymm2, 1
    vpmaddubsw zmm0, zmm0, zmm14
    vpmaddwd zmm0, zmm0, zmm15
    vpmovdb [rsi + 0], zmm0

    // Second half: elements 64..127 -> 16 bytes at [rsi + 16]
    vpmovdb xmm4, zmm4
    vpmovdb xmm5, zmm5
    vpmovdb xmm6, zmm6
    vpmovdb xmm7, zmm7
    vinserti128 ymm4, ymm4, xmm5, 1
    vinserti128 ymm6, ymm6, xmm7, 1
    vinserti64x4 zmm4, zmm4, ymm6, 1
    vpmaddubsw zmm4, zmm4, zmm14
    vpmaddwd zmm4, zmm4, zmm15
    vpmovdb [rsi + 16], zmm4

    vzeroupper
    ret

.Lpack_all_zero:
    vmovss dword ptr [rdx], xmm10
    vmovdqu ymmword ptr [rsi], ymm10
    vzeroupper
    ret
.size glimmer_asm_turboquant_2bit_pack_d128_avx512, .-glimmer_asm_turboquant_2bit_pack_d128_avx512


// -----------------------------------------------------------------------------
// float glimmer_asm_turboquant_2bit_dot_d128_avx512(
//     const float*   q_f32,        // rdi
//     const uint8_t* k_packed_32b, // rsi
//     float          k_scale       // xmm0
// )
//
// Direct ZMM fused 2-bit unpack + dot product (head_dim=128):
//   - Unpacks 32 bytes -> 8 ZMMs of {0,1,2,3} via vpbroadcastd + vpsrlvd + vpandd
//   - Converts to {-3.0f, -1.0f, +1.0f, +3.0f} via vcvtdq2ps + vfmadd213ps (2*idx - 3)
//   - Dots with q_f32[0..127] using 4 independent ZMM accumulators
//   - Multiplies final scalar sum by k_scale
// -----------------------------------------------------------------------------
.globl glimmer_asm_turboquant_2bit_dot_d128_avx512
.type glimmer_asm_turboquant_2bit_dot_d128_avx512, @function
.align 32
glimmer_asm_turboquant_2bit_dot_d128_avx512:
    // Save k_scale in xmm12 (xmm0 is free after we reuse it)
    vmovaps xmm12, xmm0

    // Load shift vector [0, 2, 4, ..., 30] and mask 3
    vmovdqa32 zmm8, [rip + .Lshift_2bit_d16]
    mov eax, 3
    vpbroadcastd zmm9, eax

    // Broadcast 2.0f and -3.0f for vfmadd213ps (2.0f * idx - 3.0f)
    vbroadcastss zmm10, dword ptr [rip + .Lconst_two_f32]
    vbroadcastss zmm11, dword ptr [rip + .Lconst_neg_three_f32]

    // Clear 4 accumulators
    vxorps zmm0, zmm0, zmm0
    vxorps zmm1, zmm1, zmm1
    vxorps zmm2, zmm2, zmm2
    vxorps zmm3, zmm3, zmm3

    // Block 0 (elems 0..15)
    vpbroadcastd zmm4, dword ptr [rsi + 0]
    vpsrlvd zmm4, zmm4, zmm8
    vpandd zmm4, zmm4, zmm9
    vcvtdq2ps zmm4, zmm4
    vfmadd213ps zmm4, zmm10, zmm11
    vfmadd231ps zmm0, zmm4, [rdi + 0]

    // Block 1 (elems 16..31)
    vpbroadcastd zmm5, dword ptr [rsi + 4]
    vpsrlvd zmm5, zmm5, zmm8
    vpandd zmm5, zmm5, zmm9
    vcvtdq2ps zmm5, zmm5
    vfmadd213ps zmm5, zmm10, zmm11
    vfmadd231ps zmm1, zmm5, [rdi + 64]

    // Block 2 (elems 32..47)
    vpbroadcastd zmm6, dword ptr [rsi + 8]
    vpsrlvd zmm6, zmm6, zmm8
    vpandd zmm6, zmm6, zmm9
    vcvtdq2ps zmm6, zmm6
    vfmadd213ps zmm6, zmm10, zmm11
    vfmadd231ps zmm2, zmm6, [rdi + 128]

    // Block 3 (elems 48..63)
    vpbroadcastd zmm7, dword ptr [rsi + 12]
    vpsrlvd zmm7, zmm7, zmm8
    vpandd zmm7, zmm7, zmm9
    vcvtdq2ps zmm7, zmm7
    vfmadd213ps zmm7, zmm10, zmm11
    vfmadd231ps zmm3, zmm7, [rdi + 192]

    // Block 4 (elems 64..79)
    vpbroadcastd zmm4, dword ptr [rsi + 16]
    vpsrlvd zmm4, zmm4, zmm8
    vpandd zmm4, zmm4, zmm9
    vcvtdq2ps zmm4, zmm4
    vfmadd213ps zmm4, zmm10, zmm11
    vfmadd231ps zmm0, zmm4, [rdi + 256]

    // Block 5 (elems 80..95)
    vpbroadcastd zmm5, dword ptr [rsi + 20]
    vpsrlvd zmm5, zmm5, zmm8
    vpandd zmm5, zmm5, zmm9
    vcvtdq2ps zmm5, zmm5
    vfmadd213ps zmm5, zmm10, zmm11
    vfmadd231ps zmm1, zmm5, [rdi + 320]

    // Block 6 (elems 96..111)
    vpbroadcastd zmm6, dword ptr [rsi + 24]
    vpsrlvd zmm6, zmm6, zmm8
    vpandd zmm6, zmm6, zmm9
    vcvtdq2ps zmm6, zmm6
    vfmadd213ps zmm6, zmm10, zmm11
    vfmadd231ps zmm2, zmm6, [rdi + 384]

    // Block 7 (elems 112..127)
    vpbroadcastd zmm7, dword ptr [rsi + 28]
    vpsrlvd zmm7, zmm7, zmm8
    vpandd zmm7, zmm7, zmm9
    vcvtdq2ps zmm7, zmm7
    vfmadd213ps zmm7, zmm10, zmm11
    vfmadd231ps zmm3, zmm7, [rdi + 448]

    // Reduce 4 accumulators -> zmm0
    vaddps zmm0, zmm0, zmm1
    vaddps zmm2, zmm2, zmm3
    vaddps zmm0, zmm0, zmm2

    // Horizontal sum of 16 floats in zmm0 -> xmm0[0]
    vextractf32x8 ymm1, zmm0, 1
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps xmm0, xmm0, xmm1

    // Multiply by k_scale
    vmulss xmm0, xmm0, xmm12
    vzeroupper
    ret
.size glimmer_asm_turboquant_2bit_dot_d128_avx512, .-glimmer_asm_turboquant_2bit_dot_d128_avx512


// -----------------------------------------------------------------------------
// float glimmer_asm_kv_dequant_q8_dot_d128_avx512(
//     const float*  q_f32,  // rdi
//     const int8_t* k_q8,   // rsi
//     float         k_scale // xmm0
// )
//
// Single-pass ZMM Q8 KV-cache dequant dot product (head_dim=128):
//   - vpmovsxbd + vcvtdq2ps + 4-ZMM vfmadd231ps
//   - Multiplies final scalar sum by k_scale
// -----------------------------------------------------------------------------
.globl glimmer_asm_kv_dequant_q8_dot_d128_avx512
.type glimmer_asm_kv_dequant_q8_dot_d128_avx512, @function
.align 32
glimmer_asm_kv_dequant_q8_dot_d128_avx512:
    vmovaps xmm12, xmm0

    vxorps zmm0, zmm0, zmm0
    vxorps zmm1, zmm1, zmm1
    vxorps zmm2, zmm2, zmm2
    vxorps zmm3, zmm3, zmm3

    // First 64 elements
    vpmovsxbd zmm4, xmmword ptr [rsi +   0]
    vpmovsxbd zmm5, xmmword ptr [rsi +  16]
    vpmovsxbd zmm6, xmmword ptr [rsi +  32]
    vpmovsxbd zmm7, xmmword ptr [rsi +  48]
    vcvtdq2ps zmm4, zmm4
    vcvtdq2ps zmm5, zmm5
    vcvtdq2ps zmm6, zmm6
    vcvtdq2ps zmm7, zmm7
    vfmadd231ps zmm0, zmm4, [rdi +   0]
    vfmadd231ps zmm1, zmm5, [rdi +  64]
    vfmadd231ps zmm2, zmm6, [rdi + 128]
    vfmadd231ps zmm3, zmm7, [rdi + 192]

    // Second 64 elements
    vpmovsxbd zmm4, xmmword ptr [rsi +  64]
    vpmovsxbd zmm5, xmmword ptr [rsi +  80]
    vpmovsxbd zmm6, xmmword ptr [rsi +  96]
    vpmovsxbd zmm7, xmmword ptr [rsi + 112]
    vcvtdq2ps zmm4, zmm4
    vcvtdq2ps zmm5, zmm5
    vcvtdq2ps zmm6, zmm6
    vcvtdq2ps zmm7, zmm7
    vfmadd231ps zmm0, zmm4, [rdi + 256]
    vfmadd231ps zmm1, zmm5, [rdi + 320]
    vfmadd231ps zmm2, zmm6, [rdi + 384]
    vfmadd231ps zmm3, zmm7, [rdi + 448]

    // Reduce 4 accumulators -> zmm0
    vaddps zmm0, zmm0, zmm1
    vaddps zmm2, zmm2, zmm3
    vaddps zmm0, zmm0, zmm2

    // Horizontal sum of 16 floats in zmm0 -> xmm0[0]
    vextractf32x8 ymm1, zmm0, 1
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps xmm0, xmm0, xmm1

    vmulss xmm0, xmm0, xmm12
    vzeroupper
    ret
.size glimmer_asm_kv_dequant_q8_dot_d128_avx512, .-glimmer_asm_kv_dequant_q8_dot_d128_avx512

#endif // defined(__x86_64__) && !defined(_WIN32)

.section .note.GNU-stack,"",@progbits
