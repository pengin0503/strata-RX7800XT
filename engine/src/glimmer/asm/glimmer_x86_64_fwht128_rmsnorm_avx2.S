#if defined(__x86_64__) && !defined(_WIN32)
.intel_syntax noprefix

.section .rodata
.align 4
.L_inv_sqrt_128:
    .long 0x3db504f3  # 0.08838834764831845f = 1.0f / sqrtf(128.0f)
.L_one_f32:
    .long 0x3f800000  # 1.0f

.text

# ----------------------------------------------------------------------------
# Intra-YMM 8-point FWHT butterfly stages (stride = 1, 2, 4)
# Clobbers: \t1, \t2
# ----------------------------------------------------------------------------
.macro FWHT8_INTRA reg, t1, t2
    # Stage h = 1: pairs (0,1), (2,3), (4,5), (6,7)
    vshufps   \t1, \reg, \reg, 0xA0
    vshufps   \t2, \reg, \reg, 0xF5
    vsubps    \reg, \t1, \t2
    vaddps    \t1,  \t1, \t2
    vblendps  \reg, \t1, \reg, 0xAA

    # Stage h = 2: pairs (0,2), (1,3), (4,6), (5,7)
    vshufps   \t1, \reg, \reg, 0x44
    vshufps   \t2, \reg, \reg, 0xEE
    vaddps    \reg, \t1, \t2
    vsubps    \t1,  \t1, \t2
    vblendps  \reg, \reg, \t1, 0xCC

    # Stage h = 4: pairs (lo128, hi128)
    vperm2f128 \t1, \reg, \reg, 0x00
    vperm2f128 \t2, \reg, \reg, 0x11
    vaddps     \reg, \t1, \t2
    vsubps     \t1,  \t1, \t2
    vblendps   \reg, \reg, \t1, 0xF0
.endm

# ----------------------------------------------------------------------------
# Inter-YMM butterfly: (a, b) <- (a + b, a - b)
# Clobbers: \tmp
# ----------------------------------------------------------------------------
.macro FWHT_PAIR a, b, tmp
    vmovaps \tmp, \a
    vaddps  \a, \a, \b
    vsubps  \b, \tmp, \b
.endm

# ============================================================================
# extern "C" void glimmer_asm_fwht128_inplace_avx2(float* x);
#   rdi = float* x (128 floats = 512 bytes)
# Fully register-resident 128-point FWHT in YMM0..YMM15 with minimal spill
# (2 YMM scratch slots on aligned stack). Scaled by 1/sqrt(128).
# ============================================================================
.globl glimmer_asm_fwht128_inplace_avx2
.type glimmer_asm_fwht128_inplace_avx2, @function
glimmer_asm_fwht128_inplace_avx2:
    push    rbp
    mov     rbp, rsp
    and     rsp, -32
    sub     rsp, 64

    # Load all 128 floats into YMM0..YMM15 (safe for unaligned input pointers)
    vmovups ymm0,  [rdi + 0]
    vmovups ymm1,  [rdi + 32]
    vmovups ymm2,  [rdi + 64]
    vmovups ymm3,  [rdi + 96]
    vmovups ymm4,  [rdi + 128]
    vmovups ymm5,  [rdi + 160]
    vmovups ymm6,  [rdi + 192]
    vmovups ymm7,  [rdi + 224]
    vmovups ymm8,  [rdi + 256]
    vmovups ymm9,  [rdi + 288]
    vmovups ymm10, [rdi + 320]
    vmovups ymm11, [rdi + 352]
    vmovups ymm12, [rdi + 384]
    vmovups ymm13, [rdi + 416]
    vmovups ymm14, [rdi + 448]
    vmovups ymm15, [rdi + 480]

    # Stages h = 1, 2, 4 (intra-YMM) on ymm0..ymm13 using ymm14, ymm15 as scratch
    vmovaps [rsp + 0],  ymm14
    vmovaps [rsp + 32], ymm15

    FWHT8_INTRA ymm0,  ymm14, ymm15
    FWHT8_INTRA ymm1,  ymm14, ymm15
    FWHT8_INTRA ymm2,  ymm14, ymm15
    FWHT8_INTRA ymm3,  ymm14, ymm15
    FWHT8_INTRA ymm4,  ymm14, ymm15
    FWHT8_INTRA ymm5,  ymm14, ymm15
    FWHT8_INTRA ymm6,  ymm14, ymm15
    FWHT8_INTRA ymm7,  ymm14, ymm15
    FWHT8_INTRA ymm8,  ymm14, ymm15
    FWHT8_INTRA ymm9,  ymm14, ymm15
    FWHT8_INTRA ymm10, ymm14, ymm15
    FWHT8_INTRA ymm11, ymm14, ymm15
    FWHT8_INTRA ymm12, ymm14, ymm15
    FWHT8_INTRA ymm13, ymm14, ymm15

    vmovaps ymm14, [rsp + 0]
    vmovaps ymm15, [rsp + 32]

    # Stages h = 1, 2, 4 (intra-YMM) on ymm14, ymm15 using ymm0, ymm1 as scratch
    vmovaps [rsp + 0],  ymm0
    vmovaps [rsp + 32], ymm1

    FWHT8_INTRA ymm14, ymm0, ymm1
    FWHT8_INTRA ymm15, ymm0, ymm1

    vmovaps ymm0, [rsp + 0]
    vmovaps ymm1, [rsp + 32]

    # Stage h = 8: pairs (0,1), (2,3), (4,5), (6,7), (8,9), (10,11), (12,13), (14,15)
    vmovaps [rsp + 0], ymm15
    FWHT_PAIR ymm0,  ymm1,  ymm15
    FWHT_PAIR ymm2,  ymm3,  ymm15
    FWHT_PAIR ymm4,  ymm5,  ymm15
    FWHT_PAIR ymm6,  ymm7,  ymm15
    FWHT_PAIR ymm8,  ymm9,  ymm15
    FWHT_PAIR ymm10, ymm11, ymm15
    FWHT_PAIR ymm12, ymm13, ymm15
    vmovaps ymm15, [rsp + 0]

    vmovaps [rsp + 0], ymm0
    FWHT_PAIR ymm14, ymm15, ymm0
    vmovaps ymm0, [rsp + 0]

    # Stage h = 16: pairs (0,2), (1,3), (4,6), (5,7), (8,10), (9,11), (12,14), (13,15)
    vmovaps [rsp + 0], ymm15
    FWHT_PAIR ymm0,  ymm2,  ymm15
    FWHT_PAIR ymm1,  ymm3,  ymm15
    FWHT_PAIR ymm4,  ymm6,  ymm15
    FWHT_PAIR ymm5,  ymm7,  ymm15
    FWHT_PAIR ymm8,  ymm10, ymm15
    FWHT_PAIR ymm9,  ymm11, ymm15
    FWHT_PAIR ymm12, ymm14, ymm15
    vmovaps ymm15, [rsp + 0]

    vmovaps [rsp + 0], ymm0
    FWHT_PAIR ymm13, ymm15, ymm0
    vmovaps ymm0, [rsp + 0]

    # Stage h = 32: pairs (0,4), (1,5), (2,6), (3,7), (8,12), (9,13), (10,14), (11,15)
    vmovaps [rsp + 0], ymm15
    FWHT_PAIR ymm0,  ymm4,  ymm15
    FWHT_PAIR ymm1,  ymm5,  ymm15
    FWHT_PAIR ymm2,  ymm6,  ymm15
    FWHT_PAIR ymm3,  ymm7,  ymm15
    FWHT_PAIR ymm8,  ymm12, ymm15
    FWHT_PAIR ymm9,  ymm13, ymm15
    FWHT_PAIR ymm10, ymm14, ymm15
    vmovaps ymm15, [rsp + 0]

    vmovaps [rsp + 0], ymm0
    FWHT_PAIR ymm11, ymm15, ymm0
    vmovaps ymm0, [rsp + 0]

    # Stage h = 64: pairs (0,8), (1,9), (2,10), (3,11), (4,12), (5,13), (6,14), (7,15)
    vmovaps [rsp + 0], ymm15
    FWHT_PAIR ymm0, ymm8,  ymm15
    FWHT_PAIR ymm1, ymm9,  ymm15
    FWHT_PAIR ymm2, ymm10, ymm15
    FWHT_PAIR ymm3, ymm11, ymm15
    FWHT_PAIR ymm4, ymm12, ymm15
    FWHT_PAIR ymm5, ymm13, ymm15
    FWHT_PAIR ymm6, ymm14, ymm15
    vmovaps ymm15, [rsp + 0]

    vmovaps [rsp + 0], ymm0
    FWHT_PAIR ymm7, ymm15, ymm0
    vmovaps ymm0, [rsp + 0]

    # Scale all 128 elements by 1/sqrt(128) and store back to [rdi]
    vmovaps [rsp + 0], ymm15
    vbroadcastss ymm15, dword ptr [rip + .L_inv_sqrt_128]

    vmulps  ymm0,  ymm0,  ymm15
    vmulps  ymm1,  ymm1,  ymm15
    vmulps  ymm2,  ymm2,  ymm15
    vmulps  ymm3,  ymm3,  ymm15
    vmulps  ymm4,  ymm4,  ymm15
    vmulps  ymm5,  ymm5,  ymm15
    vmulps  ymm6,  ymm6,  ymm15
    vmulps  ymm7,  ymm7,  ymm15
    vmulps  ymm8,  ymm8,  ymm15
    vmulps  ymm9,  ymm9,  ymm15
    vmulps  ymm10, ymm10, ymm15
    vmulps  ymm11, ymm11, ymm15
    vmulps  ymm12, ymm12, ymm15
    vmulps  ymm13, ymm13, ymm15
    vmulps  ymm14, ymm14, ymm15

    vmovups [rdi + 0],   ymm0
    vmovups [rdi + 32],  ymm1
    vmovups [rdi + 64],  ymm2
    vmovups [rdi + 96],  ymm3
    vmovups [rdi + 128], ymm4
    vmovups [rdi + 160], ymm5
    vmovups [rdi + 192], ymm6
    vmovups [rdi + 224], ymm7
    vmovups [rdi + 256], ymm8
    vmovups [rdi + 288], ymm9
    vmovups [rdi + 320], ymm10
    vmovups [rdi + 352], ymm11
    vmovups [rdi + 384], ymm12
    vmovups [rdi + 416], ymm13
    vmovups [rdi + 448], ymm14

    vmovaps ymm14, [rsp + 0]
    vmulps  ymm14, ymm14, ymm15
    vmovups [rdi + 480], ymm14

    vzeroupper
    mov     rsp, rbp
    pop     rbp
    ret
.size glimmer_asm_fwht128_inplace_avx2, .-glimmer_asm_fwht128_inplace_avx2

# ============================================================================
# extern "C" void glimmer_asm_rmsnorm_f32_avx2(
#     const float* x,       // rdi
#     const float* w,       // rsi
#     float* out,           // rdx
#     size_t n,             // rcx
#     float eps,            // xmm0
#     float weight_offset); // xmm1
#
# Pass 1: 4-accumulator AVX2+FMA sum of squares, exact inv_rms via vsqrtss+vdivss.
# Pass 2: out[i] = x[i] * inv_rms * (w[i] + weight_offset), scalar tail for arbitrary n.
# ============================================================================
.globl glimmer_asm_rmsnorm_f32_avx2
.type glimmer_asm_rmsnorm_f32_avx2, @function
glimmer_asm_rmsnorm_f32_avx2:
    test    rcx, rcx
    jz      .L_rms_ret

    # Preserve eps and weight_offset across vector loops
    vmovaps xmm12, xmm0
    vmovaps xmm13, xmm1

    # ---- Pass 1: 4-accumulator sum of squares ----
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3

    mov     r8, rdi         # px = x
    mov     r9, rcx         # rem = n

    cmp     r9, 32
    jb      .L_p1_combine

.L_p1_loop32:
    vmovups     ymm4, [r8 + 0]
    vmovups     ymm5, [r8 + 32]
    vmovups     ymm6, [r8 + 64]
    vmovups     ymm7, [r8 + 96]
    vfmadd231ps ymm0, ymm4, ymm4
    vfmadd231ps ymm1, ymm5, ymm5
    vfmadd231ps ymm2, ymm6, ymm6
    vfmadd231ps ymm3, ymm7, ymm7
    add         r8, 128
    sub         r9, 32
    cmp         r9, 32
    jae         .L_p1_loop32

.L_p1_combine:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2

    cmp     r9, 8
    jb      .L_p1_hsum

.L_p1_loop8:
    vmovups     ymm4, [r8]
    vfmadd231ps ymm0, ymm4, ymm4
    add         r8, 32
    sub         r9, 8
    cmp         r9, 8
    jae         .L_p1_loop8

.L_p1_hsum:
    vextractf128 xmm4, ymm0, 1
    vaddps       xmm0, xmm0, xmm4
    vmovhlps     xmm4, xmm0, xmm0
    vaddps       xmm0, xmm0, xmm4
    vshufps      xmm4, xmm0, xmm0, 1
    vaddss       xmm0, xmm0, xmm4

    test    r9, r9
    jz      .L_p1_invrms

.L_p1_tail:
    vmovss      xmm4, [r8]
    vfmadd231ss xmm0, xmm4, xmm4
    add         r8, 4
    dec         r9
    jnz         .L_p1_tail

.L_p1_invrms:
    # Exact inv_rms = 1.0f / sqrtf(sum_sq / (float)n + eps)
    vxorps    xmm4, xmm4, xmm4
    vcvtsi2ss xmm4, xmm4, rcx
    vdivss    xmm0, xmm0, xmm4
    vaddss    xmm0, xmm0, xmm12
    vsqrtss   xmm0, xmm0, xmm0
    vmovss    xmm4, dword ptr [rip + .L_one_f32]
    vdivss    xmm0, xmm4, xmm0

    # ---- Pass 2: out[i] = x[i] * inv_rms * (w[i] + weight_offset) ----
    vbroadcastss ymm0, xmm0
    vbroadcastss ymm1, xmm13

    mov     r8, rdi         # px = x
    mov     r9, rsi         # pw = w
    mov     r10, rdx        # pout = out
    mov     r11, rcx        # rem = n

    cmp     r11, 32
    jb      .L_p2_check8

.L_p2_loop32:
    vmovups ymm4, [r8 + 0]
    vmovups ymm5, [r9 + 0]
    vaddps  ymm5, ymm5, ymm1
    vmulps  ymm4, ymm4, ymm0
    vmulps  ymm4, ymm4, ymm5
    vmovups [r10 + 0], ymm4

    vmovups ymm4, [r8 + 32]
    vmovups ymm5, [r9 + 32]
    vaddps  ymm5, ymm5, ymm1
    vmulps  ymm4, ymm4, ymm0
    vmulps  ymm4, ymm4, ymm5
    vmovups [r10 + 32], ymm4

    vmovups ymm4, [r8 + 64]
    vmovups ymm5, [r9 + 64]
    vaddps  ymm5, ymm5, ymm1
    vmulps  ymm4, ymm4, ymm0
    vmulps  ymm4, ymm4, ymm5
    vmovups [r10 + 64], ymm4

    vmovups ymm4, [r8 + 96]
    vmovups ymm5, [r9 + 96]
    vaddps  ymm5, ymm5, ymm1
    vmulps  ymm4, ymm4, ymm0
    vmulps  ymm4, ymm4, ymm5
    vmovups [r10 + 96], ymm4

    add     r8,  128
    add     r9,  128
    add     r10, 128
    sub     r11, 32
    cmp     r11, 32
    jae     .L_p2_loop32

.L_p2_check8:
    cmp     r11, 8
    jb      .L_p2_check_tail

.L_p2_loop8:
    vmovups ymm4, [r8]
    vmovups ymm5, [r9]
    vaddps  ymm5, ymm5, ymm1
    vmulps  ymm4, ymm4, ymm0
    vmulps  ymm4, ymm4, ymm5
    vmovups [r10], ymm4
    add     r8,  32
    add     r9,  32
    add     r10, 32
    sub     r11, 8
    cmp     r11, 8
    jae     .L_p2_loop8

.L_p2_check_tail:
    test    r11, r11
    jz      .L_rms_done

.L_p2_tail:
    vmovss  xmm4, [r8]
    vmovss  xmm5, [r9]
    vaddss  xmm5, xmm5, xmm13
    vmulss  xmm4, xmm4, xmm0
    vmulss  xmm4, xmm4, xmm5
    vmovss  [r10], xmm4
    add     r8,  4
    add     r9,  4
    add     r10, 4
    dec     r11
    jnz     .L_p2_tail

.L_rms_done:
    vzeroupper
.L_rms_ret:
    ret
.size glimmer_asm_rmsnorm_f32_avx2, .-glimmer_asm_rmsnorm_f32_avx2

.section .note.GNU-stack,"",@progbits
#endif
