#if defined(__x86_64__) && !defined(_WIN32)

.intel_syntax noprefix
.text

// ============================================================================
// float glimmer_asm_q2k_q8_dot_avx512(const void* w_q2k,
//                                     const void* x_q8_blocks,
//                                     size_t n_superblocks)
//
// System V AMD64 ABI:
//   rdi = w_q2k        (84 bytes per 256-weight superblock:
//                         +0:  uint8_t scales[16] (lo=sc, hi=m)
//                         +16: uint8_t qs[64]
//                         +80: uint16_t d_fp16
//                         +82: uint16_t dmin_fp16)
//   rsi = x_q8_blocks  (8 x 36 = 288 bytes per superblock)
//   rdx = n_superblocks
//   returns xmm0 = float dot product
//
// Strategy:
//   Processes 2 Q8_1 blocks (64 weights = 4 sub-blocks of 16 weights) per ZMM
//   iteration using AVX-512F/BW/VNNI vpdpbusd:
//     - vpdpbusd(q2, x_q8) -> 16 int32 partial dot products
//     - vpdpbusd(1,  x_q8) -> 16 int32 partial sums of x_q8
//   Multiplies each group of 4 lanes by its sub-block sc (or m) and d_x,
//   accumulating into zmm_sum_d / zmm_sum_m; at superblock end applies
//   d_w * sum_d - dmin_w * sum_m into global zmm0.
// ============================================================================
.p2align 5
.globl glimmer_asm_q2k_q8_dot_avx512
.type glimmer_asm_q2k_q8_dot_avx512, @function
glimmer_asm_q2k_q8_dot_avx512:
    test    rdx, rdx
    jz      .Lq2k_zero

    vxorps  zmm0, zmm0, zmm0            // global FP32 accumulator

    mov     eax, 0x01010101
    vpbroadcastd zmm16, eax             // ones (uint8) for sum(x_q8)
    mov     eax, 0x03030303
    vpbroadcastd ymm17, eax             // 2-bit mask 0x03
    vmovdqu32 zmm11, [rip + .Lsc4_idx]  // [0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3]

.p2align 4
.Lq2k_loop:
    vxorps  zmm18, zmm18, zmm18         // sb sum_d accumulator (16 x fp32)
    vxorps  zmm19, zmm19, zmm19         // sb sum_m accumulator (16 x fp32)

    // ------------------------------------------------------------------
    // First half: n128 = 0 (qs[0..31], scales[0..7], x_q8 blocks 0..3)
    // ------------------------------------------------------------------
    vmovdqu8 ymm1, [rdi + 16]           // q = qs[0..31]

    // === Pair (shift=0, shift=2): Q8_1 blocks 0 & 1, scales[0..3] ===
    vpandd  ymm2, ymm1, ymm17           // q2 for block 0
    vpsrlw  ymm3, ymm1, 2
    vpandd  ymm3, ymm3, ymm17           // q2 for block 1
    vinserti64x4 zmm2, zmm2, ymm3, 1    // zmm2 = [q2_blk0 | q2_blk1]

    vmovdqu8 ymm4, [rsi + 4]            // x_q8 block 0
    vmovdqu8 ymm5, [rsi + 40]           // x_q8 block 1
    vinserti64x4 zmm4, zmm4, ymm5, 1    // zmm4 = [x_blk0 | x_blk1]

    vxorps  zmm6, zmm6, zmm6
    vpdpbusd zmm6, zmm2, zmm4           // 16 int32 dot lanes
    vxorps  zmm7, zmm7, zmm7
    vpdpbusd zmm7, zmm16, zmm4          // 16 int32 xsum lanes

    // Build sc (zmm8) and m (zmm9) broadcast 4 lanes per sub-block
    mov     eax, [rdi + 0]              // scales[0..3]
    mov     ecx, eax
    and     ecx, 0x0F0F0F0F             // sc0..sc3 packed bytes
    vmovd   xmm8, ecx
    vpmovzxbd xmm8, xmm8                // 4 x int32 (sc0, sc1, sc2, sc3)
    shr     eax, 4
    and     eax, 0x0F0F0F0F             // m0..m3 packed bytes
    vmovd   xmm9, eax
    vpmovzxbd xmm9, xmm9                // 4 x int32 (m0, m1, m2, m3)

    vpermd  zmm8, zmm11, zmm8           // [sc0 x4, sc1 x4, sc2 x4, sc3 x4]
    vpermd  zmm9, zmm11, zmm9           // [m0  x4, m1  x4, m2  x4, m3  x4]

    vpmulld zmm6, zmm6, zmm8
    vpmulld zmm7, zmm7, zmm9
    vcvtdq2ps zmm6, zmm6
    vcvtdq2ps zmm7, zmm7

    // Load d_x0, d_x1 (FP16 -> FP32), broadcast 8 lanes each into zmm10
    movzx   eax, word ptr [rsi + 0]
    vmovd   xmm10, eax
    vcvtph2ps xmm10, xmm10
    vbroadcastss ymm10, xmm10           // lanes 0..7 = d_x0
    movzx   eax, word ptr [rsi + 36]
    vmovd   xmm12, eax
    vcvtph2ps xmm12, xmm12
    vbroadcastss ymm12, xmm12           // lanes 8..15 = d_x1
    vinsertf64x4 zmm10, zmm10, ymm12, 1

    vfmadd231ps zmm18, zmm6, zmm10
    vfmadd231ps zmm19, zmm7, zmm10

    // === Pair (shift=4, shift=6): Q8_1 blocks 2 & 3, scales[4..7] ===
    vpsrlw  ymm2, ymm1, 4
    vpandd  ymm2, ymm2, ymm17           // q2 for block 2
    vpsrlw  ymm3, ymm1, 6
    vpandd  ymm3, ymm3, ymm17           // q2 for block 3
    vinserti64x4 zmm2, zmm2, ymm3, 1

    vmovdqu8 ymm4, [rsi + 76]           // x_q8 block 2 (2*36+4)
    vmovdqu8 ymm5, [rsi + 112]          // x_q8 block 3 (3*36+4)
    vinserti64x4 zmm4, zmm4, ymm5, 1

    vxorps  zmm6, zmm6, zmm6
    vpdpbusd zmm6, zmm2, zmm4
    vxorps  zmm7, zmm7, zmm7
    vpdpbusd zmm7, zmm16, zmm4

    mov     eax, [rdi + 4]              // scales[4..7]
    mov     ecx, eax
    and     ecx, 0x0F0F0F0F
    vmovd   xmm8, ecx
    vpmovzxbd xmm8, xmm8
    shr     eax, 4
    and     eax, 0x0F0F0F0F
    vmovd   xmm9, eax
    vpmovzxbd xmm9, xmm9

    vpermd  zmm8, zmm11, zmm8
    vpermd  zmm9, zmm11, zmm9

    vpmulld zmm6, zmm6, zmm8
    vpmulld zmm7, zmm7, zmm9
    vcvtdq2ps zmm6, zmm6
    vcvtdq2ps zmm7, zmm7

    movzx   eax, word ptr [rsi + 72]
    vmovd   xmm10, eax
    vcvtph2ps xmm10, xmm10
    vbroadcastss ymm10, xmm10
    movzx   eax, word ptr [rsi + 108]
    vmovd   xmm12, eax
    vcvtph2ps xmm12, xmm12
    vbroadcastss ymm12, xmm12
    vinsertf64x4 zmm10, zmm10, ymm12, 1

    vfmadd231ps zmm18, zmm6, zmm10
    vfmadd231ps zmm19, zmm7, zmm10

    // ------------------------------------------------------------------
    // Second half: n128 = 128 (qs[32..63], scales[8..15], x_q8 blocks 4..7)
    // ------------------------------------------------------------------
    vmovdqu8 ymm1, [rdi + 48]           // q = qs[32..63]

    // === Pair (shift=0, shift=2): Q8_1 blocks 4 & 5, scales[8..11] ===
    vpandd  ymm2, ymm1, ymm17
    vpsrlw  ymm3, ymm1, 2
    vpandd  ymm3, ymm3, ymm17
    vinserti64x4 zmm2, zmm2, ymm3, 1

    vmovdqu8 ymm4, [rsi + 148]          // x_q8 block 4 (4*36+4)
    vmovdqu8 ymm5, [rsi + 184]          // x_q8 block 5 (5*36+4)
    vinserti64x4 zmm4, zmm4, ymm5, 1

    vxorps  zmm6, zmm6, zmm6
    vpdpbusd zmm6, zmm2, zmm4
    vxorps  zmm7, zmm7, zmm7
    vpdpbusd zmm7, zmm16, zmm4

    mov     eax, [rdi + 8]              // scales[8..11]
    mov     ecx, eax
    and     ecx, 0x0F0F0F0F
    vmovd   xmm8, ecx
    vpmovzxbd xmm8, xmm8
    shr     eax, 4
    and     eax, 0x0F0F0F0F
    vmovd   xmm9, eax
    vpmovzxbd xmm9, xmm9

    vpermd  zmm8, zmm11, zmm8
    vpermd  zmm9, zmm11, zmm9

    vpmulld zmm6, zmm6, zmm8
    vpmulld zmm7, zmm7, zmm9
    vcvtdq2ps zmm6, zmm6
    vcvtdq2ps zmm7, zmm7

    movzx   eax, word ptr [rsi + 144]
    vmovd   xmm10, eax
    vcvtph2ps xmm10, xmm10
    vbroadcastss ymm10, xmm10
    movzx   eax, word ptr [rsi + 180]
    vmovd   xmm12, eax
    vcvtph2ps xmm12, xmm12
    vbroadcastss ymm12, xmm12
    vinsertf64x4 zmm10, zmm10, ymm12, 1

    vfmadd231ps zmm18, zmm6, zmm10
    vfmadd231ps zmm19, zmm7, zmm10

    // === Pair (shift=4, shift=6): Q8_1 blocks 6 & 7, scales[12..15] ===
    vpsrlw  ymm2, ymm1, 4
    vpandd  ymm2, ymm2, ymm17
    vpsrlw  ymm3, ymm1, 6
    vpandd  ymm3, ymm3, ymm17
    vinserti64x4 zmm2, zmm2, ymm3, 1

    vmovdqu8 ymm4, [rsi + 220]          // x_q8 block 6 (6*36+4)
    vmovdqu8 ymm5, [rsi + 256]          // x_q8 block 7 (7*36+4)
    vinserti64x4 zmm4, zmm4, ymm5, 1

    vxorps  zmm6, zmm6, zmm6
    vpdpbusd zmm6, zmm2, zmm4
    vxorps  zmm7, zmm7, zmm7
    vpdpbusd zmm7, zmm16, zmm4

    mov     eax, [rdi + 12]             // scales[12..15]
    mov     ecx, eax
    and     ecx, 0x0F0F0F0F
    vmovd   xmm8, ecx
    vpmovzxbd xmm8, xmm8
    shr     eax, 4
    and     eax, 0x0F0F0F0F
    vmovd   xmm9, eax
    vpmovzxbd xmm9, xmm9

    vpermd  zmm8, zmm11, zmm8
    vpermd  zmm9, zmm11, zmm9

    vpmulld zmm6, zmm6, zmm8
    vpmulld zmm7, zmm7, zmm9
    vcvtdq2ps zmm6, zmm6
    vcvtdq2ps zmm7, zmm7

    movzx   eax, word ptr [rsi + 216]
    vmovd   xmm10, eax
    vcvtph2ps xmm10, xmm10
    vbroadcastss ymm10, xmm10
    movzx   eax, word ptr [rsi + 252]
    vmovd   xmm12, eax
    vcvtph2ps xmm12, xmm12
    vbroadcastss ymm12, xmm12
    vinsertf64x4 zmm10, zmm10, ymm12, 1

    vfmadd231ps zmm18, zmm6, zmm10
    vfmadd231ps zmm19, zmm7, zmm10

    // ------------------------------------------------------------------
    // Superblock finalize: zmm0 += d_w * sum_d - dmin_w * sum_m
    // ------------------------------------------------------------------
    movzx   eax, word ptr [rdi + 80]    // d_fp16
    vmovd   xmm13, eax
    vcvtph2ps xmm13, xmm13
    vbroadcastss zmm13, xmm13

    movzx   eax, word ptr [rdi + 82]    // dmin_fp16
    vmovd   xmm14, eax
    vcvtph2ps xmm14, xmm14
    vbroadcastss zmm14, xmm14

    vfmadd231ps zmm0, zmm18, zmm13
    vfnmadd231ps zmm0, zmm19, zmm14

    add     rdi, 84
    add     rsi, 288
    dec     rdx
    jnz     .Lq2k_loop

    // Horizontal sum of 16 FP32 lanes in zmm0 -> xmm0
    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0xB1
    vaddss  xmm0, xmm0, xmm1

    vzeroupper
    ret

.Lq2k_zero:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    ret


// ============================================================================
// float glimmer_asm_iq3_grid_q8_dot_avx512(const void* w_iq3,
//                                          const void* x_q8_blocks,
//                                          const uint8_t* mag_lut_256x4,
//                                          size_t n_superblocks)
//
// System V AMD64 ABI:
//   rdi = w_iq3          (98 bytes per 256-weight superblock:
//                           +0:  uint16_t d_fp16
//                           +2:  uint8_t qs[64]
//                           +66: uint8_t signs_scales[32] -> 8 x uint32_t aux32)
//   rsi = x_q8_blocks    (8 x 36 = 288 bytes per superblock)
//   rdx = mag_lut_256x4  (256 * 4 = 1024 bytes, entries in {1,3,5,7})
//   rcx = n_superblocks
//   returns xmm0 = float dot product
//
// Strategy:
//   Processes 2 sub-blocks (64 weights = 2 Q8_1 blocks) per ZMM iteration:
//     - Unpacks 16 grid bytes x 4 bytes from mag_lut_256x4 into aligned 64B
//       stack buffer -> vmovdqu8 zmm1, [rsp]
//     - Expands 28-bit sign masks into 64-bit k1 opmask and negates x_q8
//       in-place with a single masked vpsubb zmm2{k1}, zmm_zero, zmm2
//     - Computes signed dot product via vpdpbusd(mag_u8, x_signed_i8)
//     - Scales lanes [0..7] by d_x0*sc0 and [8..15] by d_x1*sc1 into zmm18
// ============================================================================
.p2align 5
.globl glimmer_asm_iq3_grid_q8_dot_avx512
.type glimmer_asm_iq3_grid_q8_dot_avx512, @function
glimmer_asm_iq3_grid_q8_dot_avx512:
    test    rcx, rcx
    jz      .Liq3_zero

    push    rbp
    mov     rbp, rsp
    and     rsp, -64
    sub     rsp, 64                     // 64-byte aligned magnitude scratch

    vxorps  zmm0, zmm0, zmm0            // global FP32 accumulator
    vpxord  zmm16, zmm16, zmm16         // zero vector for masked negate

.p2align 4
.Liq3_sb_loop:
    vxorps  zmm18, zmm18, zmm18         // per-superblock FP32 accumulator

    lea     r8, [rdi + 2]               // qs pointer (advances +16 per pair)
    lea     r9, [rdi + 66]              // signs_scales pointer (+8 per pair)
    mov     r10, rsi                    // x_q8 sub-block pointer (+72 per pair)
    mov     r11d, 4                     // 4 pairs x 2 sub-blocks = 8 sub-blocks

.p2align 4
.Liq3_pair_loop:
    // 1. Expand 16 grid bytes -> 64 magnitude bytes on stack [rsp..rsp+63]
    movzx   eax, byte ptr [r8 + 0]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 0], eax
    movzx   eax, byte ptr [r8 + 1]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 4], eax
    movzx   eax, byte ptr [r8 + 2]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 8], eax
    movzx   eax, byte ptr [r8 + 3]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 12], eax
    movzx   eax, byte ptr [r8 + 4]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 16], eax
    movzx   eax, byte ptr [r8 + 5]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 20], eax
    movzx   eax, byte ptr [r8 + 6]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 24], eax
    movzx   eax, byte ptr [r8 + 7]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 28], eax

    movzx   eax, byte ptr [r8 + 8]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 32], eax
    movzx   eax, byte ptr [r8 + 9]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 36], eax
    movzx   eax, byte ptr [r8 + 10]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 40], eax
    movzx   eax, byte ptr [r8 + 11]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 44], eax
    movzx   eax, byte ptr [r8 + 12]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 48], eax
    movzx   eax, byte ptr [r8 + 13]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 52], eax
    movzx   eax, byte ptr [r8 + 14]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 56], eax
    movzx   eax, byte ptr [r8 + 15]
    mov     eax, dword ptr [rdx + rax*4]
    mov     dword ptr [rsp + 60], eax

    vmovdqu8 zmm1, [rsp]                // 64 unsigned magnitudes in {1,3,5,7}

    // 2. Load 64 signed int8 activations for the 2 Q8_1 blocks
    vmovdqu8 ymm2, [r10 + 4]
    vmovdqu8 ymm3, [r10 + 40]
    vinserti64x4 zmm2, zmm2, ymm3, 1

    // 3. Unpack aux32[0] -> sc0 * d_x0
    mov     eax, dword ptr [r9 + 0]
    shr     eax, 28
    lea     eax, [rax*2 + 1]            // sc0 in [1..31]
    vcvtsi2ss xmm4, xmm4, eax           // (float)sc0
    movzx   eax, word ptr [r10 + 0]     // d_x0 fp16
    vmovd   xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmulss  xmm4, xmm4, xmm5            // d_x0 * sc0
    vbroadcastss ymm4, xmm4             // lanes 0..7

    // Unpack aux32[1] -> sc1 * d_x1
    mov     eax, dword ptr [r9 + 4]
    shr     eax, 28
    lea     eax, [rax*2 + 1]            // sc1 in [1..31]
    vcvtsi2ss xmm6, xmm6, eax           // (float)sc1
    movzx   eax, word ptr [r10 + 36]    // d_x1 fp16
    vmovd   xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmulss  xmm6, xmm6, xmm5            // d_x1 * sc1
    vbroadcastss ymm6, xmm6             // lanes 8..15
    vinsertf64x4 zmm4, zmm4, ymm6, 1

    // Build 32-bit sign masks for sub-block 0 and sub-block 1 into k1 & k2
    mov     eax, dword ptr [r9 + 0]
    and     eax, 0x0FFFFFFF
    kmovd   k1, eax
    mov     eax, dword ptr [r9 + 0]
    shl     eax, 28
    kmovd   k2, eax
    kord    k1, k1, k2                  // k1 = 32-bit sign_mask0

    mov     eax, dword ptr [r9 + 4]
    and     eax, 0x0FFFFFFF
    kmovd   k2, eax
    mov     eax, dword ptr [r9 + 4]
    shl     eax, 28
    kmovd   k3, eax
    kord    k2, k2, k3                  // k2 = 32-bit sign_mask1

    kunpckdq k1, k2, k1                 // k1 = [sign_mask1 (hi32) | sign_mask0 (lo32)]

    // 4. Apply all 64 sign bits in 1 instruction & compute dot via vpdpbusd
    vpsubb  zmm2{k1}, zmm16, zmm2
    vxorps  zmm7, zmm7, zmm7
    vpdpbusd zmm7, zmm1, zmm2
    vcvtdq2ps zmm7, zmm7
    vfmadd231ps zmm18, zmm7, zmm4

    add     r8, 16
    add     r9, 8
    add     r10, 72
    dec     r11d
    jnz     .Liq3_pair_loop

    // Superblock finalize: zmm0 += d_w * zmm18
    movzx   eax, word ptr [rdi + 0]     // d_fp16
    vmovd   xmm13, eax
    vcvtph2ps xmm13, xmm13
    vbroadcastss zmm13, xmm13
    vfmadd231ps zmm0, zmm18, zmm13

    add     rdi, 98
    add     rsi, 288
    dec     rcx
    jnz     .Liq3_sb_loop

    // Horizontal sum of 16 FP32 lanes in zmm0 -> xmm0
    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0xB1
    vaddss  xmm0, xmm0, xmm1

    mov     rsp, rbp
    pop     rbp
    vzeroupper
    ret

.Liq3_zero:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    ret


// ============================================================================
// Constants (64-byte aligned read-only data)
// ============================================================================
.section .rodata
.p2align 6
.Lsc4_idx:
    .long 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3

.section .note.GNU-stack,"",@progbits

#endif
