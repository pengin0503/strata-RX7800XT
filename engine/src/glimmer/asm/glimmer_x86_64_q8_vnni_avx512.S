#if defined(__x86_64__) && !defined(_WIN32)
.intel_syntax noprefix
.text

// ============================================================================
// Meta Muse Glimmer 1.5 30B — Hand-Written x86-64 AVX-512F/BW/VNNI GAS Kernels
//
// System V AMD64 ABI:
//   1. float glimmer_asm_q8_0_q8_1_dot_avx512vnni(
//          const void* w_q8_0,   // rdi (34B blocks: fp16 d @ +0, int8 qs[32] @ +2)
//          const void* x_q8_1,   // rsi (36B blocks: fp16 d @ +0, fp16 s @ +2, int8 qs[32] @ +4)
//          size_t n_blocks);     // rdx
//
//   2. float glimmer_asm_vec_dot_f32_avx512(
//          const float* a,       // rdi
//          const float* b,       // rsi
//          size_t n);            // rdx
//
//   3. void glimmer_asm_rmsnorm_f32_avx512(
//          const float* x,       // rdi
//          const float* w,       // rsi
//          float* out,           // rdx
//          size_t n,             // rcx
//          float eps,            // xmm0
//          float weight_offset); // xmm1
//
// All routines call vzeroupper before returning to avoid AVX->SSE transition
// penalties. Requires AVX-512F + AVX-512BW + AVX-512VNNI + F16C (OS XCR0 0xE6).
// ============================================================================

// ============================================================================
// 1. Q8_0 x Q8_1 Dot Product — AVX-512 VNNI (vpdpbusd), 2 blocks (64 i8) / iter
// ============================================================================
.globl glimmer_asm_q8_0_q8_1_dot_avx512vnni
.type glimmer_asm_q8_0_q8_1_dot_avx512vnni, @function
.p2align 5
glimmer_asm_q8_0_q8_1_dot_avx512vnni:
    vxorps  zmm0, zmm0, zmm0            // 16-lane f32 accumulator
    test    rdx, rdx
    jz      .Lq8_done

    mov     rcx, rdx
    shr     rcx, 1                      // rcx = n_blocks / 2 (pairs of blocks)
    jz      .Lq8_tail_check

.p2align 5
.Lq8_loop_2blk:
    // Load 2x32B int8 weights (Block 0 @ +2, Block 1 @ +36)
    vmovdqu ymm1, [rdi + 2]
    vmovdqu ymm2, [rdi + 36]
    // Load 2x32B int8 activations (Block 0 @ +4, Block 1 @ +40)
    vmovdqu ymm3, [rsi + 4]
    vmovdqu ymm4, [rsi + 40]

    // Convert signed*signed int8 -> unsigned*signed for vpdpbusd:
    //   abs(w)      = vpsignb(w, w)  (u8; -128 -> 0x80 = +128u)
    //   sign(x, w)  = vpsignb(x, w)  (i8; exact for symmetric Q8_1 in [-127, 127])
    vpsignb ymm5, ymm1, ymm1            // abs(w0) -> u8
    vpsignb ymm6, ymm2, ymm2            // abs(w1) -> u8
    vpsignb ymm3, ymm3, ymm1            // sign(x0, w0) -> i8
    vpsignb ymm4, ymm4, ymm2            // sign(x1, w1) -> i8

    // Pack two 32-byte blocks into a single 512-bit ZMM register
    vinserti64x4 zmm5, zmm5, ymm6, 1    // zmm5 = [abs(w0) | abs(w1)]
    vinserti64x4 zmm3, zmm3, ymm4, 1    // zmm3 = [sign(x0,w0) | sign(x1,w1)]

    // Single ZMM AVX-512 VNNI dot product across 64 int8 elements -> 16 i32 lanes
    vpxord   zmm7, zmm7, zmm7
    vpdpbusd zmm7, zmm5, zmm3

    // Load fp16 scales: dw0 @ [rdi+0], dw1 @ [rdi+34]; dx0 @ [rsi+0], dx1 @ [rsi+36]
    movzx   eax, word ptr [rdi]
    vpinsrw xmm8, xmm8, eax, 0
    movzx   eax, word ptr [rdi + 34]
    vpinsrw xmm8, xmm8, eax, 1

    movzx   eax, word ptr [rsi]
    vpinsrw xmm9, xmm9, eax, 0
    movzx   eax, word ptr [rsi + 36]
    vpinsrw xmm9, xmm9, eax, 1

    // Convert fp16 scales -> fp32 and multiply (dw0*dx0, dw1*dx1)
    vcvtph2ps xmm8, xmm8
    vcvtph2ps xmm9, xmm9
    vmulps    xmm8, xmm8, xmm9          // xmm8 = [s0, s1, ?, ?]

    // Broadcast s0 to low 8 lanes, s1 to high 8 lanes of zmm10
    vpshufd      xmm9, xmm8, 0x55       // xmm9[0] = s1
    vbroadcastss ymm10, xmm8            // ymm10 = [s0 x 8]
    vbroadcastss ymm9, xmm9             // ymm9  = [s1 x 8]
    vinsertf64x4 zmm10, zmm10, ymm9, 1  // zmm10 = [s0 x 8 | s1 x 8]

    // Accumulate scaled block dot products into zmm0
    vcvtdq2ps   zmm7, zmm7
    vfmadd231ps zmm0, zmm7, zmm10

    add     rdi, 68                     // 2 * 34 bytes
    add     rsi, 72                     // 2 * 36 bytes
    dec     rcx
    jnz     .Lq8_loop_2blk

.Lq8_tail_check:
    test    rdx, 1
    jz      .Lq8_reduce

    // Odd 1-block tail (32 int8 elements)
    vmovdqu ymm1, [rdi + 2]
    vmovdqu ymm3, [rsi + 4]
    vpsignb ymm5, ymm1, ymm1            // upper 256b zeroed by VEX
    vpsignb ymm3, ymm3, ymm1            // upper 256b zeroed by VEX

    vpxord   zmm7, zmm7, zmm7
    vpdpbusd zmm7, zmm5, zmm3

    movzx   eax, word ptr [rdi]
    vmovd   xmm8, eax
    movzx   eax, word ptr [rsi]
    vmovd   xmm9, eax
    vcvtph2ps xmm8, xmm8
    vcvtph2ps xmm9, xmm9
    vmulss    xmm8, xmm8, xmm9

    vbroadcastss ymm10, xmm8            // upper 256b zeroed by VEX
    vcvtdq2ps    zmm7, zmm7
    vfmadd231ps  zmm0, zmm7, zmm10

.Lq8_reduce:
    // Horizontal sum of 16 fp32 lanes in zmm0 -> xmm0
    vextractf32x8 ymm1, zmm0, 1
    vaddps        ymm0, ymm0, ymm1
    vextractf128  xmm1, ymm0, 1
    vaddps        xmm0, xmm0, xmm1
    vmovshdup     xmm1, xmm0
    vaddps        xmm0, xmm0, xmm1
    vmovhlps      xmm1, xmm0, xmm0
    vaddss        xmm0, xmm0, xmm1

.Lq8_done:
    vzeroupper
    ret
.size glimmer_asm_q8_0_q8_1_dot_avx512vnni, .-glimmer_asm_q8_0_q8_1_dot_avx512vnni

// ============================================================================
// 2. FP32 Vector Dot Product — 4-ZMM-accumulator AVX-512F FMA (64 floats/iter)
// ============================================================================
.globl glimmer_asm_vec_dot_f32_avx512
.type glimmer_asm_vec_dot_f32_avx512, @function
.p2align 5
glimmer_asm_vec_dot_f32_avx512:
    vxorps  zmm0, zmm0, zmm0
    test    rdx, rdx
    jz      .Ldot_done

    vxorps  zmm1, zmm1, zmm1
    vxorps  zmm2, zmm2, zmm2
    vxorps  zmm3, zmm3, zmm3

    cmp     rdx, 64
    jb      .Ldot_check_16

.p2align 5
.Ldot_loop_64:
    vmovups     zmm4, [rdi]
    vfmadd231ps zmm0, zmm4, [rsi]
    vmovups     zmm5, [rdi + 64]
    vfmadd231ps zmm1, zmm5, [rsi + 64]
    vmovups     zmm6, [rdi + 128]
    vfmadd231ps zmm2, zmm6, [rsi + 128]
    vmovups     zmm7, [rdi + 192]
    vfmadd231ps zmm3, zmm7, [rsi + 192]
    add         rdi, 256
    add         rsi, 256
    sub         rdx, 64
    cmp         rdx, 64
    jae         .Ldot_loop_64

    vaddps  zmm0, zmm0, zmm1
    vaddps  zmm2, zmm2, zmm3
    vaddps  zmm0, zmm0, zmm2

.Ldot_check_16:
    cmp     rdx, 16
    jb      .Ldot_tail

.p2align 4
.Ldot_loop_16:
    vmovups     zmm4, [rdi]
    vfmadd231ps zmm0, zmm4, [rsi]
    add         rdi, 64
    add         rsi, 64
    sub         rdx, 16
    cmp         rdx, 16
    jae         .Ldot_loop_16

.Ldot_tail:
    test    rdx, rdx
    jz      .Ldot_reduce

    // Masked 1..15 float tail
    mov     eax, 1
    mov     ecx, edx
    shl     eax, cl
    dec     eax
    kmovw   k1, eax
    vmovups     zmm4 {k1}{z}, [rdi]
    vmovups     zmm5 {k1}{z}, [rsi]
    vfmadd231ps zmm0, zmm4, zmm5

.Ldot_reduce:
    vextractf32x8 ymm1, zmm0, 1
    vaddps        ymm0, ymm0, ymm1
    vextractf128  xmm1, ymm0, 1
    vaddps        xmm0, xmm0, xmm1
    vmovshdup     xmm1, xmm0
    vaddps        xmm0, xmm0, xmm1
    vmovhlps      xmm1, xmm0, xmm0
    vaddss        xmm0, xmm0, xmm1

.Ldot_done:
    vzeroupper
    ret
.size glimmer_asm_vec_dot_f32_avx512, .-glimmer_asm_vec_dot_f32_avx512

// ============================================================================
// 3. FP32 RMSNorm — 4-ZMM Pass 1 + ZMM Pass 2 (exact vsqrtss + vdivss)
//    out[i] = x[i] * inv_rms * (w[i] + weight_offset)
// ============================================================================
.globl glimmer_asm_rmsnorm_f32_avx512
.type glimmer_asm_rmsnorm_f32_avx512, @function
.p2align 5
glimmer_asm_rmsnorm_f32_avx512:
    test    rcx, rcx
    jz      .Lrms_done

    mov     r8, rdi                     // save x base pointer
    mov     r9, rcx                     // save n
    vmovss  xmm8, xmm0, xmm0            // save eps
    vbroadcastss zmm9, xmm1             // broadcast weight_offset

    // Pass 1: 4-ZMM-accumulator sum of squares (64 floats/iter)
    vxorps  zmm0, zmm0, zmm0
    vxorps  zmm1, zmm1, zmm1
    vxorps  zmm2, zmm2, zmm2
    vxorps  zmm3, zmm3, zmm3

    cmp     rcx, 64
    jb      .Lrms_p1_check_16

.p2align 5
.Lrms_p1_loop_64:
    vmovups     zmm4, [rdi]
    vfmadd231ps zmm0, zmm4, zmm4
    vmovups     zmm5, [rdi + 64]
    vfmadd231ps zmm1, zmm5, zmm5
    vmovups     zmm6, [rdi + 128]
    vfmadd231ps zmm2, zmm6, zmm6
    vmovups     zmm7, [rdi + 192]
    vfmadd231ps zmm3, zmm7, zmm7
    add         rdi, 256
    sub         rcx, 64
    cmp         rcx, 64
    jae         .Lrms_p1_loop_64

    vaddps  zmm0, zmm0, zmm1
    vaddps  zmm2, zmm2, zmm3
    vaddps  zmm0, zmm0, zmm2

.Lrms_p1_check_16:
    cmp     rcx, 16
    jb      .Lrms_p1_tail

.p2align 4
.Lrms_p1_loop_16:
    vmovups     zmm4, [rdi]
    vfmadd231ps zmm0, zmm4, zmm4
    add         rdi, 64
    sub         rcx, 16
    cmp         rcx, 16
    jae         .Lrms_p1_loop_16

.Lrms_p1_tail:
    test    rcx, rcx
    jz      .Lrms_p1_reduce

    mov     eax, 1
    shl     eax, cl
    dec     eax
    kmovw   k1, eax
    vmovups     zmm4 {k1}{z}, [rdi]
    vfmadd231ps zmm0, zmm4, zmm4

.Lrms_p1_reduce:
    vextractf32x8 ymm1, zmm0, 1
    vaddps        ymm0, ymm0, ymm1
    vextractf128  xmm1, ymm0, 1
    vaddps        xmm0, xmm0, xmm1
    vmovshdup     xmm1, xmm0
    vaddps        xmm0, xmm0, xmm1
    vmovhlps      xmm1, xmm0, xmm0
    vaddss        xmm0, xmm0, xmm1

    // inv_rms = 1.0f / sqrtf(sum_sq / (float)n + eps)
    vxorps    xmm1, xmm1, xmm1
    vcvtsi2ss xmm1, xmm1, r9
    vdivss    xmm0, xmm0, xmm1
    vaddss    xmm0, xmm0, xmm8
    vsqrtss   xmm0, xmm0, xmm0
    mov       eax, 0x3F800000           // 1.0f
    vmovd     xmm1, eax
    vdivss    xmm0, xmm1, xmm0
    vbroadcastss zmm8, xmm0             // zmm8 = inv_rms (16 lanes)

    // Pass 2: out[i] = x[i] * inv_rms * (w[i] + weight_offset)
    mov     rdi, r8
    mov     rcx, r9
    cmp     rcx, 16
    jb      .Lrms_p2_scalar

.p2align 5
.Lrms_p2_loop_16:
    vmovups zmm4, [rdi]
    vmovups zmm5, [rsi]
    vaddps  zmm5, zmm5, zmm9
    vmulps  zmm4, zmm4, zmm8
    vmulps  zmm4, zmm4, zmm5
    vmovups [rdx], zmm4
    add     rdi, 64
    add     rsi, 64
    add     rdx, 64
    sub     rcx, 16
    cmp     rcx, 16
    jae     .Lrms_p2_loop_16

.Lrms_p2_scalar:
    test    rcx, rcx
    jz      .Lrms_done

.p2align 4
.Lrms_p2_scalar_loop:
    vmovss  xmm4, [rdi]
    vmovss  xmm5, [rsi]
    vaddss  xmm5, xmm5, xmm9
    vmulss  xmm4, xmm4, xmm8
    vmulss  xmm4, xmm4, xmm5
    vmovss  [rdx], xmm4
    add     rdi, 4
    add     rsi, 4
    add     rdx, 4
    dec     rcx
    jnz     .Lrms_p2_scalar_loop

.Lrms_done:
    vzeroupper
    ret
.size glimmer_asm_rmsnorm_f32_avx512, .-glimmer_asm_rmsnorm_f32_avx512

.section .note.GNU-stack,"",@progbits
#endif
