// ============================================================================
// GGML Q8_K Superblock Quantization & Dot Product — x86-64 AVX-512F+BW+VNNI
// Syntax: AT&T (GAS) | ABI: System V AMD64 | Model-agnostic (no fixed dims)
// Uses only AVX-512F + AVX-512BW + AVX-512VNNI (all 128/256-bit VEX ops use
// xmm0..xmm15 / ymm0..ymm15 so AVX-512VL is NOT required).
//
// BlockQ8K layout (292 bytes, 256 weights):
//   +0   float    d           (4 B)
//   +4   int8_t   qs[256]     (256 B)
//   +260 int16_t  bsums[16]   (32 B, bsums[g] = sum_{k=0..15} qs[g*16 + k])
// ============================================================================

.section .rodata
.p2align 4
.Lbsums_shuf_mask:
    .byte 0, 1, 4, 5, 8, 9, 12, 13
    .byte 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80

.text

// ----------------------------------------------------------------------------
// void glimmer_asm_quantize_q8k_avx512(const float* src,
//                                      void*        dst_q8k,
//                                      size_t       n_superblocks)
//   %rdi = src
//   %rsi = dst_q8k
//   %rdx = n_superblocks
// ----------------------------------------------------------------------------
.globl glimmer_asm_quantize_q8k_avx512
.type glimmer_asm_quantize_q8k_avx512, @function
.p2align 5
glimmer_asm_quantize_q8k_avx512:
    testq   %rdx, %rdx
    jz      .Lquant_done

    // Constants live in zmm8..zmm15 (all < 16, safe for VEX xmm/ymm ops)
    movl    $0x7fffffff, %eax
    vpbroadcastd %eax, %zmm10            // abs mask for float32

    movl    $0x42fe0000, %eax            // 127.0f
    vmovd   %eax, %xmm11

    movl    $-127, %eax
    vpbroadcastd %eax, %zmm12            // int32 min clamp (-127)

    movl    $127, %eax
    vpbroadcastd %eax, %zmm13            // int32 max clamp (+127)

    movl    $0x80808080, %eax
    vpbroadcastd %eax, %zmm14            // byte sign-flip (add 128 mod 256)

    movl    $2048, %eax
    vpbroadcastq %rax, %zmm15            // 16 * 128 bias to subtract from bsums

    vpxord  %zmm9, %zmm9, %zmm9          // zero vector
    vmovdqu .Lbsums_shuf_mask(%rip), %xmm8

.p2align 5
.Lquant_loop:
    // Load all 256 floats (1024 bytes) into zmm16..zmm31 (512-bit EVEX only)
    vmovups 0(%rdi),   %zmm16
    vmovups 64(%rdi),  %zmm17
    vmovups 128(%rdi), %zmm18
    vmovups 192(%rdi), %zmm19
    vmovups 256(%rdi), %zmm20
    vmovups 320(%rdi), %zmm21
    vmovups 384(%rdi), %zmm22
    vmovups 448(%rdi), %zmm23
    vmovups 512(%rdi), %zmm24
    vmovups 576(%rdi), %zmm25
    vmovups 640(%rdi), %zmm26
    vmovups 704(%rdi), %zmm27
    vmovups 768(%rdi), %zmm28
    vmovups 832(%rdi), %zmm29
    vmovups 896(%rdi), %zmm30
    vmovups 960(%rdi), %zmm31

    // Compute absmax across all 16 ZMM registers into zmm0..zmm7
    vpandd  %zmm10, %zmm16, %zmm0
    vpandd  %zmm10, %zmm24, %zmm7
    vmaxps  %zmm7,  %zmm0,  %zmm0

    vpandd  %zmm10, %zmm17, %zmm1
    vpandd  %zmm10, %zmm25, %zmm7
    vmaxps  %zmm7,  %zmm1,  %zmm1

    vpandd  %zmm10, %zmm18, %zmm2
    vpandd  %zmm10, %zmm26, %zmm7
    vmaxps  %zmm7,  %zmm2,  %zmm2

    vpandd  %zmm10, %zmm19, %zmm3
    vpandd  %zmm10, %zmm27, %zmm7
    vmaxps  %zmm7,  %zmm3,  %zmm3

    vpandd  %zmm10, %zmm20, %zmm4
    vpandd  %zmm10, %zmm28, %zmm7
    vmaxps  %zmm7,  %zmm4,  %zmm4

    vpandd  %zmm10, %zmm21, %zmm5
    vpandd  %zmm10, %zmm29, %zmm7
    vmaxps  %zmm7,  %zmm5,  %zmm5

    vpandd  %zmm10, %zmm22, %zmm6
    vpandd  %zmm10, %zmm30, %zmm7
    vmaxps  %zmm7,  %zmm6,  %zmm6

    vpandd  %zmm10, %zmm23, %zmm7
    vmaxps  %zmm7,  %zmm6,  %zmm6
    vpandd  %zmm10, %zmm31, %zmm7
    vmaxps  %zmm7,  %zmm6,  %zmm6

    // Tree reduce zmm0..zmm6 -> zmm0
    vmaxps  %zmm4, %zmm0, %zmm0
    vmaxps  %zmm5, %zmm1, %zmm1
    vmaxps  %zmm6, %zmm2, %zmm2
    vmaxps  %zmm3, %zmm0, %zmm0
    vmaxps  %zmm2, %zmm1, %zmm1
    vmaxps  %zmm1, %zmm0, %zmm0

    // Horizontal max of 16 floats in zmm0 -> xmm0[0] (all low regs for VEX)
    vextractf64x4 $1, %zmm0, %ymm1
    vmaxps  %ymm1, %ymm0, %ymm0
    vextractf128 $1, %ymm0, %xmm1
    vmaxps  %xmm1, %xmm0, %xmm0
    vshufps $0x0e, %xmm0, %xmm0, %xmm1
    vmaxps  %xmm1, %xmm0, %xmm0
    vshufps $0x01, %xmm0, %xmm0, %xmm1
    vmaxss  %xmm1, %xmm0, %xmm0

    // If max_abs == 0.0f, write zero block
    vxorps  %xmm1, %xmm1, %xmm1
    vucomiss %xmm1, %xmm0
    je      .Lquant_zero_block

    // d = max_abs / 127.0f; iscale = 127.0f / max_abs
    vdivss  %xmm11, %xmm0, %xmm1         // d
    vmovss  %xmm1, 0(%rsi)
    vdivss  %xmm0, %xmm11, %xmm0         // iscale
    vbroadcastss %xmm0, %zmm0

    // Macro to quantize 4 groups of 16 floats (64 weights) into 64 int8 + 4 int16 bsums
    .macro QUANT4 z0, z1, z2, z3, qs_off, bs_off
        vmulps   %zmm0, \z0, %zmm1
        vcvtps2dq %zmm1, %zmm1
        vpmaxsd  %zmm12, %zmm1, %zmm1
        vpminsd  %zmm13, %zmm1, %zmm1
        vpmovsdb %zmm1, %xmm1

        vmulps   %zmm0, \z1, %zmm2
        vcvtps2dq %zmm2, %zmm2
        vpmaxsd  %zmm12, %zmm2, %zmm2
        vpminsd  %zmm13, %zmm2, %zmm2
        vpmovsdb %zmm2, %xmm2

        vmulps   %zmm0, \z2, %zmm3
        vcvtps2dq %zmm3, %zmm3
        vpmaxsd  %zmm12, %zmm3, %zmm3
        vpminsd  %zmm13, %zmm3, %zmm3
        vpmovsdb %zmm3, %xmm3

        vmulps   %zmm0, \z3, %zmm4
        vcvtps2dq %zmm4, %zmm4
        vpmaxsd  %zmm12, %zmm4, %zmm4
        vpminsd  %zmm13, %zmm4, %zmm4
        vpmovsdb %zmm4, %xmm4

        // Pack 4x16 int8 into one zmm (64 bytes) and store
        vinserti32x4 $1, %xmm2, %ymm1, %ymm1
        vinserti32x4 $1, %xmm4, %ymm3, %ymm3
        vinserti64x4 $1, %ymm3, %zmm1, %zmm1
        vmovdqu64 %zmm1, \qs_off(%rsi)

        // Compute 4 group sums (16 int8 each) via sign-flip + vpsadbw
        vpxord   %zmm14, %zmm1, %zmm1       // u = q + 128
        vpsadbw  %zmm9,  %zmm1, %zmm1       // 8 uint64 sums of 8 bytes
        vpshufd  $0x4e,  %zmm1, %zmm2       // swap 64-bit halves in each 128-bit lane
        vpaddq   %zmm2,  %zmm1, %zmm1       // qword 0,2,4,6 hold sum(group) + 2048
        vpsubq   %zmm15, %zmm1, %zmm1       // subtract 2048
        vpmovqw  %zmm1,  %xmm1              // words [g0,g0,g1,g1,g2,g2,g3,g3]
        vpshufb  %xmm8,  %xmm1, %xmm1       // words [g0,g1,g2,g3, 0,0,0,0]
        vmovq    %xmm1,  \bs_off(%rsi)
    .endm

    QUANT4 %zmm16, %zmm17, %zmm18, %zmm19,   4, 260
    QUANT4 %zmm20, %zmm21, %zmm22, %zmm23,  68, 268
    QUANT4 %zmm24, %zmm25, %zmm26, %zmm27, 132, 276
    QUANT4 %zmm28, %zmm29, %zmm30, %zmm31, 196, 284

    addq    $1024, %rdi
    addq    $292,  %rsi
    decq    %rdx
    jnz     .Lquant_loop
    jmp     .Lquant_exit

.p2align 4
.Lquant_zero_block:
    movl    $0, 0(%rsi)
    vmovdqu64 %zmm9, 4(%rsi)
    vmovdqu64 %zmm9, 68(%rsi)
    vmovdqu64 %zmm9, 132(%rsi)
    vmovdqu64 %zmm9, 196(%rsi)
    vmovdqu   %ymm9, 260(%rsi)

    addq    $1024, %rdi
    addq    $292,  %rsi
    decq    %rdx
    jnz     .Lquant_loop

.Lquant_exit:
    vzeroupper
.Lquant_done:
    ret
.size glimmer_asm_quantize_q8k_avx512, .-glimmer_asm_quantize_q8k_avx512


// ----------------------------------------------------------------------------
// float glimmer_asm_q8k_dot_avx512(const void* a_q8k,
//                                  const void* b_q8k,
//                                  size_t      n_superblocks)
//   %rdi = a_q8k
//   %rsi = b_q8k
//   %rdx = n_superblocks
//   returns float in %xmm0
// ----------------------------------------------------------------------------
.globl glimmer_asm_q8k_dot_avx512
.type glimmer_asm_q8k_dot_avx512, @function
.p2align 5
glimmer_asm_q8k_dot_avx512:
    vxorpd  %xmm0, %xmm0, %xmm0          // double accumulator
    testq   %rdx, %rdx
    jz      .Ldot_done

    movl    $0x80808080, %eax
    vpbroadcastd %eax, %zmm8             // byte sign-flip mask (a.qs + 128)

.p2align 5
.Ldot_loop:
    vpxord  %zmm9, %zmm9, %zmm9          // int32 VNNI accumulator (16 lanes)

    // Chunk 0: bytes 4..67
    vmovdqu64 4(%rdi), %zmm1
    vpxord    %zmm8, %zmm1, %zmm1
    vmovdqu64 4(%rsi), %zmm2
    vpdpbusd  %zmm2, %zmm1, %zmm9        // AT&T: dst += u8(zmm1) * s8(zmm2)

    // Chunk 1: bytes 68..131
    vmovdqu64 68(%rdi), %zmm3
    vpxord    %zmm8, %zmm3, %zmm3
    vmovdqu64 68(%rsi), %zmm4
    vpdpbusd  %zmm4, %zmm3, %zmm9

    // Chunk 2: bytes 132..195
    vmovdqu64 132(%rdi), %zmm5
    vpxord    %zmm8, %zmm5, %zmm5
    vmovdqu64 132(%rsi), %zmm6
    vpdpbusd  %zmm6, %zmm5, %zmm9

    // Chunk 3: bytes 196..259
    vmovdqu64 196(%rdi), %zmm1
    vpxord    %zmm8, %zmm1, %zmm1
    vmovdqu64 196(%rsi), %zmm2
    vpdpbusd  %zmm2, %zmm1, %zmm9

    // Subtract 128 * b.bsums[0..15] lane-by-lane before horizontal reduction
    vpmovsxwd 260(%rsi), %zmm3
    vpslld    $7, %zmm3, %zmm3
    vpsubd    %zmm3, %zmm9, %zmm9

    // Horizontal sum of 16 int32 lanes in zmm9 -> eax
    vextracti64x4 $1, %zmm9, %ymm10
    vpaddd    %ymm10, %ymm9, %ymm9
    vextracti128 $1, %ymm9, %xmm10
    vpaddd    %xmm10, %xmm9, %xmm9
    vpshufd   $0x4e, %xmm9, %xmm10
    vpaddd    %xmm10, %xmm9, %xmm9
    vpshufd   $0xb1, %xmm9, %xmm10
    vpaddd    %xmm10, %xmm9, %xmm9
    vmovd     %xmm9, %eax

    // acc += (double)a.d * (double)b.d * (double)sumi
    vcvtss2sd 0(%rdi), %xmm1, %xmm1
    vcvtss2sd 0(%rsi), %xmm2, %xmm2
    vmulsd    %xmm2, %xmm1, %xmm1
    vcvtsi2sd %eax, %xmm3, %xmm3
    vfmadd231sd %xmm3, %xmm1, %xmm0

    addq    $292, %rdi
    addq    $292, %rsi
    decq    %rdx
    jnz     .Ldot_loop

    vcvtsd2ss %xmm0, %xmm0, %xmm0
    vzeroupper
.Ldot_done:
    ret
.size glimmer_asm_q8k_dot_avx512, .-glimmer_asm_q8k_dot_avx512

.section .note.GNU-stack,"",@progbits
