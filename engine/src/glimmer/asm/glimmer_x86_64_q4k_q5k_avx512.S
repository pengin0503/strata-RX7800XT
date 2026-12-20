#if defined(__x86_64__) && !defined(_WIN32)

.intel_syntax noprefix
.text

// ============================================================================
// Constants (64-byte aligned read-only data)
// ============================================================================
.section .rodata
.p2align 6
.Lpair_bcast_idx:
    .long 0, 0, 0, 0, 0, 0, 0, 0
    .long 1, 1, 1, 1, 1, 1, 1, 1

.text

// ============================================================================
// float glimmer_asm_q4k_q8_dot_avx512(const void* w_q4k,
//                                     const void* x_q8_blocks,
//                                     size_t n_superblocks)
//
// System V AMD64 ABI:
//   rdi = w_q4k        (144 bytes per 256-weight superblock)
//   rsi = x_q8_blocks  (8 x 36 = 288 bytes per superblock)
//   rdx = n_superblocks
//   returns xmm0 = float dot product
//
// BlockQ4K layout (144 bytes):
//   +0   uint16_t d_fp16
//   +2   uint16_t dmin_fp16
//   +4   uint8_t  scales[12]
//   +16  uint8_t  qs[128]
//
// BlockQ8_1 layout (36 bytes):
//   +0   uint16_t d_fp16
//   +2   uint16_t s_fp16
//   +4   int8_t   qs[32]
//
// Algorithm:
//   Unpacks 8 x 6-bit (sc, m) pairs via GGML get_scale_min_k4.
//   Processes 2 Q8_1 blocks (64 weights: low nibble in lanes 0..7, high nibble
//   in lanes 8..15) per ZMM step using AVX-512 VNNI vpdpbusd:
//     dot_j   = vpdpbusd(q4, x_q8)
//     sum_x_j = vpdpbusd(1,  x_q8)
//   Accumulates d_w * sum_j(d_x[j] * sc[j] * dot_j)
//             - dmin_w * sum_j(d_x[j] * m[j] * sum_x_j) in FP32.
// ============================================================================
.p2align 5
.globl glimmer_asm_q4k_q8_dot_avx512
.type glimmer_asm_q4k_q8_dot_avx512, @function
glimmer_asm_q4k_q8_dot_avx512:
    test    rdx, rdx
    jz      .Lq4k_zero

    vxorps  zmm0, zmm0, zmm0            // global FP32 accumulator

    mov     eax, 0x01010101
    vpbroadcastd zmm16, eax             // uint8 ones for sum(x_q8)
    mov     eax, 0x0F0F0F0F
    vpbroadcastd ymm17, eax             // nibble mask 0x0F
    vmovdqu32 zmm20, [rip + .Lpair_bcast_idx]

.p2align 4
.Lq4k_loop:
    // ------------------------------------------------------------------
    // Unpack 12-byte scales @ [rdi+4..15] -> 8 x int32 sc (ymm13), m (ymm14)
    // ------------------------------------------------------------------
    mov     r8d,  [rdi + 4]             // q[0..3]
    mov     r9d,  [rdi + 8]             // q[4..7]
    mov     r10d, [rdi + 12]            // q[8..11]

    mov     eax, r8d
    and     eax, 0x3F3F3F3F             // sc[0..3]
    mov     ecx, r9d
    and     ecx, 0x3F3F3F3F             // m[0..3]

    mov     r11d, r10d
    and     r11d, 0x0F0F0F0F
    shr     r8d, 2
    and     r8d, 0x30303030
    or      r11d, r8d                   // sc[4..7]

    shr     r10d, 4
    and     r10d, 0x0F0F0F0F
    shr     r9d, 2
    and     r9d, 0x30303030
    or      r10d, r9d                   // m[4..7]

    vmovd   xmm13, eax
    vpinsrd xmm13, xmm13, r11d, 1
    vpmovzxbd ymm13, xmm13              // ymm13 = sc[0..7] (int32)

    vmovd   xmm14, ecx
    vpinsrd xmm14, xmm14, r10d, 1
    vpmovzxbd ymm14, xmm14              // ymm14 = m[0..7] (int32)

    // Per-superblock FP32 accumulators (unscaled by d_w / dmin_w)
    vxorps  zmm1, zmm1, zmm1            // sum(d_x * sc * dot)
    vxorps  zmm2, zmm2, zmm2            // sum(d_x * m  * sum_x)

    // ------------------------------------------------------------------
    // 4 pairs of 32-weight sub-blocks (p = 0..3)
    // ------------------------------------------------------------------
    .set q4_off, 16
    .set x4_off, 0
    .rept 4
        // Load qs[32*p .. 32*p+31] and unpack low/high nibbles into zmm3
        vmovdqu64 ymm3, [rdi + q4_off]
        vpandd    ymm4, ymm3, ymm17     // low nibble  (sub-block 2p)
        vpsrlw    ymm3, ymm3, 4
        vpandd    ymm3, ymm3, ymm17     // high nibble (sub-block 2p+1)
        vinserti64x4 zmm3, zmm4, ymm3, 1

        // Load x_q8[2p] and x_q8[2p+1] (32 bytes each at +4) into zmm5
        vmovdqu64 ymm5, [rsi + x4_off + 4]
        vinserti64x4 zmm5, zmm5, [rsi + x4_off + 40], 1

        // Load d_x[2p] and d_x[2p+1] (FP16) -> zmm6 (lanes 0..7 = d0, 8..15 = d1)
        movzx   eax, word ptr [rsi + x4_off]
        movzx   ecx, word ptr [rsi + x4_off + 36]
        vmovd   xmm6, eax
        vpinsrw xmm6, xmm6, ecx, 1
        vcvtph2ps xmm6, xmm6
        vpermps zmm6, zmm20, zmm6

        // VNNI dot products: dot_j = vpdpbusd(q4, x), sum_x_j = vpdpbusd(1, x)
        vpxord   zmm7, zmm7, zmm7
        vpdpbusd zmm7, zmm3, zmm5
        vpxord   zmm8, zmm8, zmm8
        vpdpbusd zmm8, zmm16, zmm5

        // Broadcast sc[2p], sc[2p+1] and m[2p], m[2p+1] to ZMM
        vpermd  zmm9,  zmm20, zmm13
        vpermd  zmm10, zmm20, zmm14
        vpmulld zmm7,  zmm7,  zmm9      // sc * dot (int32)
        vpmulld zmm8,  zmm8,  zmm10     // m  * sum_x (int32)

        // Convert to FP32 and accumulate with d_x
        vcvtdq2ps zmm7, zmm7
        vcvtdq2ps zmm8, zmm8
        vfmadd231ps zmm1, zmm7, zmm6
        vfmadd231ps zmm2, zmm8, zmm6

        // Rotate next (sc, m) pair into dwords 0..1 of ymm13/ymm14
        vpermq  ymm13, ymm13, 0x39
        vpermq  ymm14, ymm14, 0x39

        .set q4_off, q4_off + 32
        .set x4_off, x4_off + 72
    .endr

    // Load d_fp16 (+0) and dmin_fp16 (+2) -> broadcast to zmm11, zmm12
    vmovd   xmm11, [rdi]
    vcvtph2ps xmm11, xmm11
    vshufps xmm12, xmm11, xmm11, 0x55
    vbroadcastss zmm11, xmm11           // d_w
    vbroadcastss zmm12, xmm12           // dmin_w

    // zmm0 += d_w * zmm1 - dmin_w * zmm2
    vfmadd231ps  zmm0, zmm1, zmm11
    vfnmadd231ps zmm0, zmm2, zmm12

    add     rdi, 144
    add     rsi, 288
    dec     rdx
    jnz     .Lq4k_loop

    // Horizontal sum of zmm0 (16 FP32 lanes) -> xmm0
    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x55
    vaddss  xmm0, xmm0, xmm1

    vzeroupper
    ret

.Lq4k_zero:
    vxorps  xmm0, xmm0, xmm0
    ret
.size glimmer_asm_q4k_q8_dot_avx512, .-glimmer_asm_q4k_q8_dot_avx512


// ============================================================================
// float glimmer_asm_q5k_q8_dot_avx512(const void* w_q5k,
//                                     const void* x_q8_blocks,
//                                     size_t n_superblocks)
//
// System V AMD64 ABI:
//   rdi = w_q5k        (176 bytes per 256-weight superblock)
//   rsi = x_q8_blocks  (8 x 36 = 288 bytes per superblock)
//   rdx = n_superblocks
//   returns xmm0 = float dot product
//
// BlockQ5K layout (176 bytes):
//   +0   uint16_t d_fp16
//   +2   uint16_t dmin_fp16
//   +4   uint8_t  scales[12]
//   +16  uint8_t  qh[32]
//   +48  uint8_t  qs[128]
//
// Algorithm:
//   Same GGML get_scale_min_k4 unpack as Q4_K.
//   Reconstructs 5-bit unsigned q5 = q4 + ((qh_bit) ? 16 : 0) in [0..31]
//   via AVX-512BW vptestmb + merge-masked vpaddb.
//   Computes dot_j = vpdpbusd(q5, x_q8) and sum_x_j = vpdpbusd(1, x_q8).
// ============================================================================
.p2align 5
.globl glimmer_asm_q5k_q8_dot_avx512
.type glimmer_asm_q5k_q8_dot_avx512, @function
glimmer_asm_q5k_q8_dot_avx512:
    test    rdx, rdx
    jz      .Lq5k_zero

    vxorps  zmm0, zmm0, zmm0            // global FP32 accumulator

    mov     eax, 0x01010101
    vpbroadcastd zmm16, eax             // uint8 ones for sum(x_q8)
    mov     eax, 0x0F0F0F0F
    vpbroadcastd ymm17, eax             // nibble mask 0x0F
    mov     eax, 0x10101010
    vpbroadcastd zmm18, eax             // +16 high-bit addend for Q5_K
    vmovdqu32 zmm20, [rip + .Lpair_bcast_idx]

    // Base qh bitmask vector: low 32B = 0x01, high 32B = 0x02
    mov     eax, 0x01010101
    vpbroadcastd ymm23, eax
    mov     eax, 0x02020202
    vpbroadcastd ymm24, eax
    vinserti64x4 zmm23, zmm23, ymm24, 1

.p2align 4
.Lq5k_loop:
    // ------------------------------------------------------------------
    // Unpack 12-byte scales @ [rdi+4..15] -> 8 x int32 sc (ymm13), m (ymm14)
    // ------------------------------------------------------------------
    mov     r8d,  [rdi + 4]             // q[0..3]
    mov     r9d,  [rdi + 8]             // q[4..7]
    mov     r10d, [rdi + 12]            // q[8..11]

    mov     eax, r8d
    and     eax, 0x3F3F3F3F             // sc[0..3]
    mov     ecx, r9d
    and     ecx, 0x3F3F3F3F             // m[0..3]

    mov     r11d, r10d
    and     r11d, 0x0F0F0F0F
    shr     r8d, 2
    and     r8d, 0x30303030
    or      r11d, r8d                   // sc[4..7]

    shr     r10d, 4
    and     r10d, 0x0F0F0F0F
    shr     r9d, 2
    and     r9d, 0x30303030
    or      r10d, r9d                   // m[4..7]

    vmovd   xmm13, eax
    vpinsrd xmm13, xmm13, r11d, 1
    vpmovzxbd ymm13, xmm13              // ymm13 = sc[0..7] (int32)

    vmovd   xmm14, ecx
    vpinsrd xmm14, xmm14, r10d, 1
    vpmovzxbd ymm14, xmm14              // ymm14 = m[0..7] (int32)

    // Load qh[0..31] @ [rdi+16] and broadcast to both 32B halves of zmm21
    vmovdqu64 ymm21, [rdi + 16]
    vinserti64x4 zmm21, zmm21, ymm21, 1

    // Working qh bitmask vector for pair 0 (0x01 / 0x02)
    vmovdqa64 zmm22, zmm23

    // Per-superblock FP32 accumulators (unscaled by d_w / dmin_w)
    vxorps  zmm1, zmm1, zmm1            // sum(d_x * sc * dot)
    vxorps  zmm2, zmm2, zmm2            // sum(d_x * m  * sum_x)

    // ------------------------------------------------------------------
    // 4 pairs of 32-weight sub-blocks (p = 0..3)
    // ------------------------------------------------------------------
    .set q5_off, 48
    .set x5_off, 0
    .set p_idx, 0
    .rept 4
        // Load qs[32*p .. 32*p+31] and unpack low/high nibbles into zmm3
        vmovdqu64 ymm3, [rdi + q5_off]
        vpandd    ymm4, ymm3, ymm17     // low nibble  (sub-block 2p)
        vpsrlw    ymm3, ymm3, 4
        vpandd    ymm3, ymm3, ymm17     // high nibble (sub-block 2p+1)
        vinserti64x4 zmm3, zmm4, ymm3, 1

        // Reconstruct 5-bit unsigned quants: q5 = q4 + ((qh & bit) ? 16 : 0)
        vptestmb k1, zmm21, zmm22
        vpaddb   zmm3{k1}, zmm3, zmm18

        // Load x_q8[2p] and x_q8[2p+1] (32 bytes each at +4) into zmm5
        vmovdqu64 ymm5, [rsi + x5_off + 4]
        vinserti64x4 zmm5, zmm5, [rsi + x5_off + 40], 1

        // Load d_x[2p] and d_x[2p+1] (FP16) -> zmm6
        movzx   eax, word ptr [rsi + x5_off]
        movzx   ecx, word ptr [rsi + x5_off + 36]
        vmovd   xmm6, eax
        vpinsrw xmm6, xmm6, ecx, 1
        vcvtph2ps xmm6, xmm6
        vpermps zmm6, zmm20, zmm6

        // VNNI dot products: dot_j = vpdpbusd(q5, x), sum_x_j = vpdpbusd(1, x)
        vpxord   zmm7, zmm7, zmm7
        vpdpbusd zmm7, zmm3, zmm5
        vpxord   zmm8, zmm8, zmm8
        vpdpbusd zmm8, zmm16, zmm5

        // Broadcast sc[2p], sc[2p+1] and m[2p], m[2p+1] to ZMM
        vpermd  zmm9,  zmm20, zmm13
        vpermd  zmm10, zmm20, zmm14
        vpmulld zmm7,  zmm7,  zmm9      // sc * dot (int32)
        vpmulld zmm8,  zmm8,  zmm10     // m  * sum_x (int32)

        // Convert to FP32 and accumulate with d_x
        vcvtdq2ps zmm7, zmm7
        vcvtdq2ps zmm8, zmm8
        vfmadd231ps zmm1, zmm7, zmm6
        vfmadd231ps zmm2, zmm8, zmm6

        .if p_idx < 3
            vpsllw  zmm22, zmm22, 2     // advance qh bitmasks (0x01/02 -> 0x04/08 -> 0x10/20 -> 0x40/80)
            vpermq  ymm13, ymm13, 0x39
            vpermq  ymm14, ymm14, 0x39
        .endif

        .set q5_off, q5_off + 32
        .set x5_off, x5_off + 72
        .set p_idx, p_idx + 1
    .endr

    // Load d_fp16 (+0) and dmin_fp16 (+2) -> broadcast to zmm11, zmm12
    vmovd   xmm11, [rdi]
    vcvtph2ps xmm11, xmm11
    vshufps xmm12, xmm11, xmm11, 0x55
    vbroadcastss zmm11, xmm11           // d_w
    vbroadcastss zmm12, xmm12           // dmin_w

    // zmm0 += d_w * zmm1 - dmin_w * zmm2
    vfmadd231ps  zmm0, zmm1, zmm11
    vfnmadd231ps zmm0, zmm2, zmm12

    add     rdi, 176
    add     rsi, 288
    dec     rdx
    jnz     .Lq5k_loop

    // Horizontal sum of zmm0 (16 FP32 lanes) -> xmm0
    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x55
    vaddss  xmm0, xmm0, xmm1

    vzeroupper
    ret

.Lq5k_zero:
    vxorps  xmm0, xmm0, xmm0
    ret
.size glimmer_asm_q5k_q8_dot_avx512, .-glimmer_asm_q5k_q8_dot_avx512

.section .note.GNU-stack,"",@progbits
#endif
