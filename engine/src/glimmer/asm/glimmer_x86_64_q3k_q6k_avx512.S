#if defined(__x86_64__) && !defined(_WIN32)

.intel_syntax noprefix
.text

// ============================================================================
// Constants (64-byte aligned read-only data)
// ============================================================================
.section .rodata
.p2align 6
.Lsc_bcast_idx:
    .long 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3

.text

// ============================================================================
// float glimmer_asm_q3k_q8_dot_avx512(const void* w_q3k,
//                                     const void* x_q8_blocks,
//                                     size_t n_superblocks)
//
// System V AMD64 ABI:
//   rdi = w_q3k        (110 bytes per 256-weight superblock)
//   rsi = x_q8_blocks  (8 x 36 = 288 bytes per superblock)
//   rdx = n_superblocks
//   returns xmm0 = float dot product
//
// Algorithm:
//   Uses unsigned 3-bit quants q3_u in [0..7] directly with AVX-512 VNNI
//   vpdpbusd against signed int8 x_q8, subtracting 4 * sum(x_q8) computed via
//   vpdpbusd(1, x_q8) << 2. Exact for q3_s = q3_u - 4 with zero overflow risk.
//   Processes 2 Q8_1 blocks (64 weights, 4 sub-block scales) per ZMM step.
// ============================================================================
.p2align 5
.globl glimmer_asm_q3k_q8_dot_avx512
.type glimmer_asm_q3k_q8_dot_avx512, @function
glimmer_asm_q3k_q8_dot_avx512:
    test    rdx, rdx
    jz      .Lq3k_zero

    // Global FP32 vector accumulator
    vxorps  zmm0, zmm0, zmm0

    // Constant vectors kept in ZMM registers across entire loop
    mov     eax, 0x01010101
    vpbroadcastd zmm16, eax         // ones (uint8) for sum(x_q8)
    mov     eax, 0x03030303
    vpbroadcastd zmm17, eax         // mask 0x03 for low 2 bits
    mov     eax, 0x04040404
    vpbroadcastd zmm18, eax         // +4 offset when hmask bit is set
    mov     eax, 0x20202020
    vpbroadcastd ymm19, eax         // 32 bias to subtract from 6-bit scale
    vmovdqu32 zmm20, [rip + .Lsc_bcast_idx]

.p2align 4
.Lq3k_loop:
    // ------------------------------------------------------------------
    // Unpack 12-byte scales @ [rdi+96..107] -> 16 signed bytes in xmm15
    // ------------------------------------------------------------------
    mov     eax, [rdi + 96]         // aux0
    mov     ecx, [rdi + 100]        // aux1
    mov     r8d, [rdi + 104]        // tmp = aux2

    // u0 = (aux0 & 0x0F0F0F0F) | (((tmp >> 0) & 0x03030303) << 4)
    mov     r9d, eax
    and     r9d, 0x0F0F0F0F
    mov     r10d, r8d
    and     r10d, 0x03030303
    shl     r10d, 4
    or      r9d, r10d               // r9d = u0

    // u1 = (aux1 & 0x0F0F0F0F) | (((tmp >> 2) & 0x03030303) << 4)
    mov     r10d, ecx
    and     r10d, 0x0F0F0F0F
    mov     r11d, r8d
    shr     r11d, 2
    and     r11d, 0x03030303
    shl     r11d, 4
    or      r10d, r11d              // r10d = u1

    vmovd   xmm15, r9d
    vpinsrd xmm15, xmm15, r10d, 1

    // u2 = ((aux0 >> 4) & 0x0F0F0F0F) | (((tmp >> 4) & 0x03030303) << 4)
    shr     eax, 4
    and     eax, 0x0F0F0F0F
    mov     r11d, r8d
    shr     r11d, 4
    and     r11d, 0x03030303
    shl     r11d, 4
    or      eax, r11d               // eax = u2

    // u3 = ((aux1 >> 4) & 0x0F0F0F0F) | (((tmp >> 6) & 0x03030303) << 4)
    shr     ecx, 4
    and     ecx, 0x0F0F0F0F
    shr     r8d, 6
    and     r8d, 0x03030303
    shl     r8d, 4
    or      ecx, r8d                // ecx = u3

    vpinsrd xmm15, xmm15, eax, 2
    vpinsrd xmm15, xmm15, ecx, 3
    vpsubb  xmm15, xmm15, xmm19     // signed scales: (sc - 32) in int8[16]

    // Load hmask[0..31] into ymm21 and broadcast to zmm21 (64B)
    vmovdqu64 ymm21, [rdi]
    vinserti64x4 zmm21, zmm21, ymm21, 1

    // Per-superblock FP32 accumulator
    vxorps  zmm1, zmm1, zmm1

    // ==================================================================
    // First half (n128 = 0): qs[0..31] @ [rdi+32], hmask bits 0..3
    // ==================================================================
    vmovdqu64 ymm22, [rdi + 32]
    vinserti64x4 zmm22, zmm22, ymm22, 1   // zmm22 = [qs0, qs0]

    // --- Blocks 0 & 1 (shifts 0, 2; hmask bits 0, 1) ---
    // Low lane: shift 0; High lane: shift 2
    vpandd  zmm2, zmm22, zmm17            // low 32B: (qs0 >> 0) & 3
    vpsrlw  zmm3, zmm22, 2
    vpandd  zmm3, zmm3, zmm17             // high 32B: (qs0 >> 2) & 3
    vinserti64x4 zmm2, zmm2, ymm3, 1      // zmm2 = [b0_lo, b1_lo]

    mov     eax, 0x01
    vpbroadcastb ymm4, eax
    mov     eax, 0x02
    vpbroadcastb ymm5, eax
    vinserti64x4 zmm4, zmm4, ymm5, 1      // zmm4 = [0x01*32, 0x02*32]
    vptestmb k1, zmm21, zmm4
    vpaddb  zmm2{k1}, zmm2, zmm18         // zmm2 = q3_u for blocks 0 & 1

    // Load x_q8[0] @ [rsi+4] and x_q8[1] @ [rsi+40]
    vmovdqu ymm3, [rsi + 4]
    vinserti64x4 zmm3, zmm3, [rsi + 40], 1

    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpdpbusd zmm4, zmm2, zmm3             // sum(q3_u * x)
    vpdpbusd zmm5, zmm16, zmm3            // sum(1 * x)
    vpslld  zmm5, zmm5, 2                 // 4 * sum(x)
    vpsubd  zmm4, zmm4, zmm5              // sum((q3_u - 4) * x)

    // Multiply by 4 sub-block scales (bytes 0..3 of xmm15)
    vpmovsxbd xmm6, xmm15
    vpermd  zmm6, zmm20, zmm6
    vpmulld zmm4, zmm4, zmm6
    vcvtdq2ps zmm4, zmm4

    // Load d_x[0] @ [rsi+0] and d_x[1] @ [rsi+36]
    movzx  eax, word ptr [rsi]
    vmovd   xmm7, eax
    vcvtph2ps xmm7, xmm7
    vbroadcastss ymm7, xmm7
    movzx  eax, word ptr [rsi + 36]
    vmovd   xmm8, eax
    vcvtph2ps xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vinsertf32x8 zmm7, zmm7, ymm8, 1
    vfmadd231ps zmm1, zmm4, zmm7

    // --- Blocks 2 & 3 (shifts 4, 6; hmask bits 2, 3) ---
    vpsrlw  zmm2, zmm22, 4
    vpandd  zmm2, zmm2, zmm17             // low 32B: (qs0 >> 4) & 3
    vpsrlw  zmm3, zmm22, 6
    vpandd  zmm3, zmm3, zmm17             // high 32B: (qs0 >> 6) & 3
    vinserti64x4 zmm2, zmm2, ymm3, 1

    mov     eax, 0x04
    vpbroadcastb ymm4, eax
    mov     eax, 0x08
    vpbroadcastb ymm5, eax
    vinserti64x4 zmm4, zmm4, ymm5, 1
    vptestmb k1, zmm21, zmm4
    vpaddb  zmm2{k1}, zmm2, zmm18

    vmovdqu ymm3, [rsi + 76]
    vinserti64x4 zmm3, zmm3, [rsi + 112], 1

    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpdpbusd zmm4, zmm2, zmm3
    vpdpbusd zmm5, zmm16, zmm3
    vpslld  zmm5, zmm5, 2
    vpsubd  zmm4, zmm4, zmm5

    // Scales bytes 4..7
    vpsrldq xmm6, xmm15, 4
    vpmovsxbd xmm6, xmm6
    vpermd  zmm6, zmm20, zmm6
    vpmulld zmm4, zmm4, zmm6
    vcvtdq2ps zmm4, zmm4

    movzx  eax, word ptr [rsi + 72]
    vmovd   xmm7, eax
    vcvtph2ps xmm7, xmm7
    vbroadcastss ymm7, xmm7
    movzx  eax, word ptr [rsi + 108]
    vmovd   xmm8, eax
    vcvtph2ps xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vinsertf32x8 zmm7, zmm7, ymm8, 1
    vfmadd231ps zmm1, zmm4, zmm7

    // ==================================================================
    // Second half (n128 = 128): qs[32..63] @ [rdi+64], hmask bits 4..7
    // ==================================================================
    vmovdqu64 ymm22, [rdi + 64]
    vinserti64x4 zmm22, zmm22, ymm22, 1

    // --- Blocks 4 & 5 (shifts 0, 2; hmask bits 4, 5) ---
    vpandd  zmm2, zmm22, zmm17
    vpsrlw  zmm3, zmm22, 2
    vpandd  zmm3, zmm3, zmm17
    vinserti64x4 zmm2, zmm2, ymm3, 1

    mov     eax, 0x10
    vpbroadcastb ymm4, eax
    mov     eax, 0x20
    vpbroadcastb ymm5, eax
    vinserti64x4 zmm4, zmm4, ymm5, 1
    vptestmb k1, zmm21, zmm4
    vpaddb  zmm2{k1}, zmm2, zmm18

    vmovdqu ymm3, [rsi + 148]
    vinserti64x4 zmm3, zmm3, [rsi + 184], 1

    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpdpbusd zmm4, zmm2, zmm3
    vpdpbusd zmm5, zmm16, zmm3
    vpslld  zmm5, zmm5, 2
    vpsubd  zmm4, zmm4, zmm5

    // Scales bytes 8..11
    vpsrldq xmm6, xmm15, 8
    vpmovsxbd xmm6, xmm6
    vpermd  zmm6, zmm20, zmm6
    vpmulld zmm4, zmm4, zmm6
    vcvtdq2ps zmm4, zmm4

    movzx  eax, word ptr [rsi + 144]
    vmovd   xmm7, eax
    vcvtph2ps xmm7, xmm7
    vbroadcastss ymm7, xmm7
    movzx  eax, word ptr [rsi + 180]
    vmovd   xmm8, eax
    vcvtph2ps xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vinsertf32x8 zmm7, zmm7, ymm8, 1
    vfmadd231ps zmm1, zmm4, zmm7

    // --- Blocks 6 & 7 (shifts 4, 6; hmask bits 6, 7) ---
    vpsrlw  zmm2, zmm22, 4
    vpandd  zmm2, zmm2, zmm17
    vpsrlw  zmm3, zmm22, 6
    vpandd  zmm3, zmm3, zmm17
    vinserti64x4 zmm2, zmm2, ymm3, 1

    mov     eax, 0x40
    vpbroadcastb ymm4, eax
    mov     eax, 0x80
    vpbroadcastb ymm5, eax
    vinserti64x4 zmm4, zmm4, ymm5, 1
    vptestmb k1, zmm21, zmm4
    vpaddb  zmm2{k1}, zmm2, zmm18

    vmovdqu ymm3, [rsi + 220]
    vinserti64x4 zmm3, zmm3, [rsi + 256], 1

    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpdpbusd zmm4, zmm2, zmm3
    vpdpbusd zmm5, zmm16, zmm3
    vpslld  zmm5, zmm5, 2
    vpsubd  zmm4, zmm4, zmm5

    // Scales bytes 12..15
    vpsrldq xmm6, xmm15, 12
    vpmovsxbd xmm6, xmm6
    vpermd  zmm6, zmm20, zmm6
    vpmulld zmm4, zmm4, zmm6
    vcvtdq2ps zmm4, zmm4

    movzx  eax, word ptr [rsi + 216]
    vmovd   xmm7, eax
    vcvtph2ps xmm7, xmm7
    vbroadcastss ymm7, xmm7
    movzx  eax, word ptr [rsi + 252]
    vmovd   xmm8, eax
    vcvtph2ps xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vinsertf32x8 zmm7, zmm7, ymm8, 1
    vfmadd231ps zmm1, zmm4, zmm7

    // Multiply per-superblock sum by d_w @ [rdi+108] and accumulate into zmm0
    movzx  eax, word ptr [rdi + 108]
    vmovd   xmm9, eax
    vcvtph2ps xmm9, xmm9
    vbroadcastss zmm9, xmm9
    vfmadd231ps zmm0, zmm1, zmm9

    add     rdi, 110
    add     rsi, 288
    dec     rdx
    jnz     .Lq3k_loop

    // Horizontal sum of zmm0 -> xmm0
    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0xEE
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x55
    vaddss  xmm0, xmm0, xmm1
    vzeroupper
    ret

.Lq3k_zero:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    ret
.size glimmer_asm_q3k_q8_dot_avx512, .-glimmer_asm_q3k_q8_dot_avx512


// ============================================================================
// float glimmer_asm_q6k_q8_dot_avx512(const void* w_q6k,
//                                     const void* x_q8_blocks,
//                                     size_t n_superblocks)
//
// System V AMD64 ABI:
//   rdi = w_q6k        (210 bytes per 256-weight superblock)
//   rsi = x_q8_blocks  (8 x 36 = 288 bytes per superblock)
//   rdx = n_superblocks
//   returns xmm0 = float dot product
//
// Algorithm:
//   Unpacks unsigned 6-bit quants q6_u in [0..63] directly into ZMM (64B =
//   2 consecutive Q8_1 blocks). Computes vpdpbusd(q6_u, x_q8) - 32 * sum(x_q8)
//   using vpdpbusd(1, x_q8) << 5, scales by int8 scales[sub] and d_w * d_x.
// ============================================================================
.p2align 5
.globl glimmer_asm_q6k_q8_dot_avx512
.type glimmer_asm_q6k_q8_dot_avx512, @function
glimmer_asm_q6k_q8_dot_avx512:
    test    rdx, rdx
    jz      .Lq6k_zero

    vxorps  zmm0, zmm0, zmm0

    mov     eax, 0x01010101
    vpbroadcastd zmm16, eax         // ones (uint8) for sum(x_q8)
    mov     eax, 0x0F0F0F0F
    vpbroadcastd zmm17, eax         // low nibble mask 0x0F
    mov     eax, 0x30303030
    vpbroadcastd ymm18, eax         // high 2-bit mask 0x30
    vmovdqu32 zmm20, [rip + .Lsc_bcast_idx]

.p2align 4
.Lq6k_loop:
    // Load all 16 signed int8 scales @ [rdi+192]
    vmovdqu xmm15, [rdi + 192]

    vxorps  zmm1, zmm1, zmm1

    // ==================================================================
    // First half (n128 = 0): ql[0..63] @ [rdi+0], qh[0..31] @ [rdi+128]
    // ==================================================================
    vmovdqu64 zmm21, [rdi]          // ql[0..63]
    vmovdqu64 ymm22, [rdi + 128]    // qh[0..31]

    // --- q1, q2 (blocks 0 & 1) ---
    vpandd  zmm2, zmm21, zmm17      // ql & 0x0F
    vpsllw  ymm3, ymm22, 4
    vpandd  ymm3, ymm3, ymm18       // ((qh >> 0) & 3) << 4
    vpsllw  ymm4, ymm22, 2
    vpandd  ymm4, ymm4, ymm18       // ((qh >> 2) & 3) << 4
    vinserti64x4 zmm3, zmm3, ymm4, 1
    vpord   zmm2, zmm2, zmm3        // zmm2 = q6_u for blocks 0 & 1

    vmovdqu ymm3, [rsi + 4]
    vinserti64x4 zmm3, zmm3, [rsi + 40], 1

    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpdpbusd zmm4, zmm2, zmm3
    vpdpbusd zmm5, zmm16, zmm3
    vpslld  zmm5, zmm5, 5           // 32 * sum(x)
    vpsubd  zmm4, zmm4, zmm5

    vpmovsxbd xmm6, xmm15           // scales[0..3]
    vpermd  zmm6, zmm20, zmm6
    vpmulld zmm4, zmm4, zmm6
    vcvtdq2ps zmm4, zmm4

    movzx  eax, word ptr [rsi]
    vmovd   xmm7, eax
    vcvtph2ps xmm7, xmm7
    vbroadcastss ymm7, xmm7
    movzx  eax, word ptr [rsi + 36]
    vmovd   xmm8, eax
    vcvtph2ps xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vinsertf32x8 zmm7, zmm7, ymm8, 1
    vfmadd231ps zmm1, zmm4, zmm7

    // --- q3, q4 (blocks 2 & 3) ---
    vpsrlw  zmm2, zmm21, 4
    vpandd  zmm2, zmm2, zmm17       // ql >> 4
    vpandd  ymm3, ymm22, ymm18      // ((qh >> 4) & 3) << 4
    vpsrlw  ymm4, ymm22, 2
    vpandd  ymm4, ymm4, ymm18       // ((qh >> 6) & 3) << 4
    vinserti64x4 zmm3, zmm3, ymm4, 1
    vpord   zmm2, zmm2, zmm3        // zmm2 = q6_u for blocks 2 & 3

    vmovdqu ymm3, [rsi + 76]
    vinserti64x4 zmm3, zmm3, [rsi + 112], 1

    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpdpbusd zmm4, zmm2, zmm3
    vpdpbusd zmm5, zmm16, zmm3
    vpslld  zmm5, zmm5, 5
    vpsubd  zmm4, zmm4, zmm5

    vpsrldq xmm6, xmm15, 4          // scales[4..7]
    vpmovsxbd xmm6, xmm6
    vpermd  zmm6, zmm20, zmm6
    vpmulld zmm4, zmm4, zmm6
    vcvtdq2ps zmm4, zmm4

    movzx  eax, word ptr [rsi + 72]
    vmovd   xmm7, eax
    vcvtph2ps xmm7, xmm7
    vbroadcastss ymm7, xmm7
    movzx  eax, word ptr [rsi + 108]
    vmovd   xmm8, eax
    vcvtph2ps xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vinsertf32x8 zmm7, zmm7, ymm8, 1
    vfmadd231ps zmm1, zmm4, zmm7

    // ==================================================================
    // Second half (n128 = 128): ql[64..127] @ [rdi+64], qh[32..63] @ [rdi+160]
    // ==================================================================
    vmovdqu64 zmm21, [rdi + 64]     // ql[64..127]
    vmovdqu64 ymm22, [rdi + 160]    // qh[32..63]

    // --- q1, q2 (blocks 4 & 5) ---
    vpandd  zmm2, zmm21, zmm17
    vpsllw  ymm3, ymm22, 4
    vpandd  ymm3, ymm3, ymm18
    vpsllw  ymm4, ymm22, 2
    vpandd  ymm4, ymm4, ymm18
    vinserti64x4 zmm3, zmm3, ymm4, 1
    vpord   zmm2, zmm2, zmm3

    vmovdqu ymm3, [rsi + 148]
    vinserti64x4 zmm3, zmm3, [rsi + 184], 1

    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpdpbusd zmm4, zmm2, zmm3
    vpdpbusd zmm5, zmm16, zmm3
    vpslld  zmm5, zmm5, 5
    vpsubd  zmm4, zmm4, zmm5

    vpsrldq xmm6, xmm15, 8          // scales[8..11]
    vpmovsxbd xmm6, xmm6
    vpermd  zmm6, zmm20, zmm6
    vpmulld zmm4, zmm4, zmm6
    vcvtdq2ps zmm4, zmm4

    movzx  eax, word ptr [rsi + 144]
    vmovd   xmm7, eax
    vcvtph2ps xmm7, xmm7
    vbroadcastss ymm7, xmm7
    movzx  eax, word ptr [rsi + 180]
    vmovd   xmm8, eax
    vcvtph2ps xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vinsertf32x8 zmm7, zmm7, ymm8, 1
    vfmadd231ps zmm1, zmm4, zmm7

    // --- q3, q4 (blocks 6 & 7) ---
    vpsrlw  zmm2, zmm21, 4
    vpandd  zmm2, zmm2, zmm17
    vpandd  ymm3, ymm22, ymm18
    vpsrlw  ymm4, ymm22, 2
    vpandd  ymm4, ymm4, ymm18
    vinserti64x4 zmm3, zmm3, ymm4, 1
    vpord   zmm2, zmm2, zmm3

    vmovdqu ymm3, [rsi + 220]
    vinserti64x4 zmm3, zmm3, [rsi + 256], 1

    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpdpbusd zmm4, zmm2, zmm3
    vpdpbusd zmm5, zmm16, zmm3
    vpslld  zmm5, zmm5, 5
    vpsubd  zmm4, zmm4, zmm5

    vpsrldq xmm6, xmm15, 12         // scales[12..15]
    vpmovsxbd xmm6, xmm6
    vpermd  zmm6, zmm20, zmm6
    vpmulld zmm4, zmm4, zmm6
    vcvtdq2ps zmm4, zmm4

    movzx  eax, word ptr [rsi + 216]
    vmovd   xmm7, eax
    vcvtph2ps xmm7, xmm7
    vbroadcastss ymm7, xmm7
    movzx  eax, word ptr [rsi + 252]
    vmovd   xmm8, eax
    vcvtph2ps xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vinsertf32x8 zmm7, zmm7, ymm8, 1
    vfmadd231ps zmm1, zmm4, zmm7

    // Multiply per-superblock sum by d_w @ [rdi+208] and accumulate into zmm0
    movzx  eax, word ptr [rdi + 208]
    vmovd   xmm9, eax
    vcvtph2ps xmm9, xmm9
    vbroadcastss zmm9, xmm9
    vfmadd231ps zmm0, zmm1, zmm9

    add     rdi, 210
    add     rsi, 288
    dec     rdx
    jnz     .Lq6k_loop

    // Horizontal sum of zmm0 -> xmm0
    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0xEE
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x55
    vaddss  xmm0, xmm0, xmm1
    vzeroupper
    ret

.Lq6k_zero:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    ret
.size glimmer_asm_q6k_q8_dot_avx512, .-glimmer_asm_q6k_q8_dot_avx512

#endif

.section .note.GNU-stack,"",@progbits
