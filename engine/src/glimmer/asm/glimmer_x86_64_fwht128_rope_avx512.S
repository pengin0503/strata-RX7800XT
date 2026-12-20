#if defined(__x86_64__) && !defined(_WIN32)
.intel_syntax noprefix

.section .rodata
.align 4
.Lfwht128_scale:
    .long 0x3db504f3  # 1.0f / sqrtf(128.0f) = 0.08838834764831844f
.Lfp32_one:
    .long 0x3f800000  # 1.0f

.text

# ---------------------------------------------------------------------------
# extern "C" void glimmer_asm_fwht128_inplace_avx512(float* x);
#
# System V AMD64 ABI:
#   rdi = float* x (128 floats = 512 bytes)
#
# 100% ZMM-register-resident 128-point Fast Walsh-Hadamard Transform.
# Loads all 128 floats into zmm0..zmm7, performs all 7 butterfly stages
# entirely in ZMM registers (zero memory spills), scales by 1/sqrt(128),
# and stores back to [rdi].
# ---------------------------------------------------------------------------
.globl glimmer_asm_fwht128_inplace_avx512
.type glimmer_asm_fwht128_inplace_avx512, @function
.align 16
glimmer_asm_fwht128_inplace_avx512:
    # Load 128 floats into zmm0..zmm7
    vmovups zmm0, [rdi + 0]
    vmovups zmm1, [rdi + 64]
    vmovups zmm2, [rdi + 128]
    vmovups zmm3, [rdi + 192]
    vmovups zmm4, [rdi + 256]
    vmovups zmm5, [rdi + 320]
    vmovups zmm6, [rdi + 384]
    vmovups zmm7, [rdi + 448]

    # Stage 0 (stride 1): swap adjacent pairs in each 128-bit lane (0xB1)
    # k1 = 0xAAAA selects odd lanes (where we want partner - self = a - b)
    mov eax, 0xAAAA
    kmovw k1, eax
    vpermilps zmm8,  zmm0, 0xB1
    vpermilps zmm9,  zmm1, 0xB1
    vpermilps zmm10, zmm2, 0xB1
    vpermilps zmm11, zmm3, 0xB1
    vpermilps zmm12, zmm4, 0xB1
    vpermilps zmm13, zmm5, 0xB1
    vpermilps zmm14, zmm6, 0xB1
    vpermilps zmm15, zmm7, 0xB1

    vaddps zmm16, zmm0, zmm8
    vaddps zmm17, zmm1, zmm9
    vaddps zmm18, zmm2, zmm10
    vaddps zmm19, zmm3, zmm11
    vaddps zmm20, zmm4, zmm12
    vaddps zmm21, zmm5, zmm13
    vaddps zmm22, zmm6, zmm14
    vaddps zmm23, zmm7, zmm15

    vsubps zmm16{k1}, zmm8,  zmm0
    vsubps zmm17{k1}, zmm9,  zmm1
    vsubps zmm18{k1}, zmm10, zmm2
    vsubps zmm19{k1}, zmm11, zmm3
    vsubps zmm20{k1}, zmm12, zmm4
    vsubps zmm21{k1}, zmm13, zmm5
    vsubps zmm22{k1}, zmm14, zmm6
    vsubps zmm23{k1}, zmm15, zmm7

    # Stage 1 (stride 2): swap pairs of 2 floats in each 128-bit lane (0x4E)
    # k2 = 0xCCCC selects upper half of each 4-float group
    mov eax, 0xCCCC
    kmovw k2, eax
    vpermilps zmm8,  zmm16, 0x4E
    vpermilps zmm9,  zmm17, 0x4E
    vpermilps zmm10, zmm18, 0x4E
    vpermilps zmm11, zmm19, 0x4E
    vpermilps zmm12, zmm20, 0x4E
    vpermilps zmm13, zmm21, 0x4E
    vpermilps zmm14, zmm22, 0x4E
    vpermilps zmm15, zmm23, 0x4E

    vaddps zmm0, zmm16, zmm8
    vaddps zmm1, zmm17, zmm9
    vaddps zmm2, zmm18, zmm10
    vaddps zmm3, zmm19, zmm11
    vaddps zmm4, zmm20, zmm12
    vaddps zmm5, zmm21, zmm13
    vaddps zmm6, zmm22, zmm14
    vaddps zmm7, zmm23, zmm15

    vsubps zmm0{k2}, zmm8,  zmm16
    vsubps zmm1{k2}, zmm9,  zmm17
    vsubps zmm2{k2}, zmm10, zmm18
    vsubps zmm3{k2}, zmm11, zmm19
    vsubps zmm4{k2}, zmm12, zmm20
    vsubps zmm5{k2}, zmm13, zmm21
    vsubps zmm6{k2}, zmm14, zmm22
    vsubps zmm7{k2}, zmm15, zmm23

    # Stage 2 (stride 4): swap adjacent 128-bit lanes (vshuff32x4 imm8=0xB1)
    # k3 = 0xF0F0 selects 128-bit lanes 1 and 3
    mov eax, 0xF0F0
    kmovw k3, eax
    vshuff32x4 zmm8,  zmm0, zmm0, 0xB1
    vshuff32x4 zmm9,  zmm1, zmm1, 0xB1
    vshuff32x4 zmm10, zmm2, zmm2, 0xB1
    vshuff32x4 zmm11, zmm3, zmm3, 0xB1
    vshuff32x4 zmm12, zmm4, zmm4, 0xB1
    vshuff32x4 zmm13, zmm5, zmm5, 0xB1
    vshuff32x4 zmm14, zmm6, zmm6, 0xB1
    vshuff32x4 zmm15, zmm7, zmm7, 0xB1

    vaddps zmm16, zmm0, zmm8
    vaddps zmm17, zmm1, zmm9
    vaddps zmm18, zmm2, zmm10
    vaddps zmm19, zmm3, zmm11
    vaddps zmm20, zmm4, zmm12
    vaddps zmm21, zmm5, zmm13
    vaddps zmm22, zmm6, zmm14
    vaddps zmm23, zmm7, zmm15

    vsubps zmm16{k3}, zmm8,  zmm0
    vsubps zmm17{k3}, zmm9,  zmm1
    vsubps zmm18{k3}, zmm10, zmm2
    vsubps zmm19{k3}, zmm11, zmm3
    vsubps zmm20{k3}, zmm12, zmm4
    vsubps zmm21{k3}, zmm13, zmm5
    vsubps zmm22{k3}, zmm14, zmm6
    vsubps zmm23{k3}, zmm15, zmm7

    # Stage 3 (stride 8): swap 256-bit halves (vshuff32x4 imm8=0x4E)
    # k4 = 0xFF00 selects upper 8 floats
    mov eax, 0xFF00
    kmovw k4, eax
    vshuff32x4 zmm8,  zmm16, zmm16, 0x4E
    vshuff32x4 zmm9,  zmm17, zmm17, 0x4E
    vshuff32x4 zmm10, zmm18, zmm18, 0x4E
    vshuff32x4 zmm11, zmm19, zmm19, 0x4E
    vshuff32x4 zmm12, zmm20, zmm20, 0x4E
    vshuff32x4 zmm13, zmm21, zmm21, 0x4E
    vshuff32x4 zmm14, zmm22, zmm22, 0x4E
    vshuff32x4 zmm15, zmm23, zmm23, 0x4E

    vaddps zmm0, zmm16, zmm8
    vaddps zmm1, zmm17, zmm9
    vaddps zmm2, zmm18, zmm10
    vaddps zmm3, zmm19, zmm11
    vaddps zmm4, zmm20, zmm12
    vaddps zmm5, zmm21, zmm13
    vaddps zmm6, zmm22, zmm14
    vaddps zmm7, zmm23, zmm15

    vsubps zmm0{k4}, zmm8,  zmm16
    vsubps zmm1{k4}, zmm9,  zmm17
    vsubps zmm2{k4}, zmm10, zmm18
    vsubps zmm3{k4}, zmm11, zmm19
    vsubps zmm4{k4}, zmm12, zmm20
    vsubps zmm5{k4}, zmm13, zmm21
    vsubps zmm6{k4}, zmm14, zmm22
    vsubps zmm7{k4}, zmm15, zmm23

    # Stage 4 (stride 16): inter-ZMM pairs (0,1), (2,3), (4,5), (6,7)
    vaddps zmm16, zmm0, zmm1
    vsubps zmm17, zmm0, zmm1
    vaddps zmm18, zmm2, zmm3
    vsubps zmm19, zmm2, zmm3
    vaddps zmm20, zmm4, zmm5
    vsubps zmm21, zmm4, zmm5
    vaddps zmm22, zmm6, zmm7
    vsubps zmm23, zmm6, zmm7

    # Stage 5 (stride 32): inter-ZMM pairs (0,2), (1,3), (4,6), (5,7)
    vaddps zmm0, zmm16, zmm18
    vsubps zmm2, zmm16, zmm18
    vaddps zmm1, zmm17, zmm19
    vsubps zmm3, zmm17, zmm19
    vaddps zmm4, zmm20, zmm22
    vsubps zmm6, zmm20, zmm22
    vaddps zmm5, zmm21, zmm23
    vsubps zmm7, zmm21, zmm23

    # Stage 6 (stride 64): inter-ZMM pairs (0,4), (1,5), (2,6), (3,7)
    vaddps zmm16, zmm0, zmm4
    vsubps zmm20, zmm0, zmm4
    vaddps zmm17, zmm1, zmm5
    vsubps zmm21, zmm1, zmm5
    vaddps zmm18, zmm2, zmm6
    vsubps zmm22, zmm2, zmm6
    vaddps zmm19, zmm3, zmm7
    vsubps zmm23, zmm3, zmm7

    # Scale by 1 / sqrt(128) and store back to [rdi]
    vbroadcastss zmm8, dword ptr [rip + .Lfwht128_scale]
    vmulps zmm16, zmm16, zmm8
    vmulps zmm17, zmm17, zmm8
    vmulps zmm18, zmm18, zmm8
    vmulps zmm19, zmm19, zmm8
    vmulps zmm20, zmm20, zmm8
    vmulps zmm21, zmm21, zmm8
    vmulps zmm22, zmm22, zmm8
    vmulps zmm23, zmm23, zmm8

    vmovups [rdi + 0],   zmm16
    vmovups [rdi + 64],  zmm17
    vmovups [rdi + 128], zmm18
    vmovups [rdi + 192], zmm19
    vmovups [rdi + 256], zmm20
    vmovups [rdi + 320], zmm21
    vmovups [rdi + 384], zmm22
    vmovups [rdi + 448], zmm23

    vzeroupper
    ret
.size glimmer_asm_fwht128_inplace_avx512, .-glimmer_asm_fwht128_inplace_avx512

# ---------------------------------------------------------------------------
# extern "C" void glimmer_asm_rope_neox_f32_avx512(
#     float* qk, const float* cos_tbl, const float* sin_tbl, size_t half_dim);
#
# System V AMD64 ABI:
#   rdi = qk
#   rsi = cos_tbl
#   rdx = sin_tbl
#   rcx = half_dim
# ---------------------------------------------------------------------------
.globl glimmer_asm_rope_neox_f32_avx512
.type glimmer_asm_rope_neox_f32_avx512, @function
.align 16
glimmer_asm_rope_neox_f32_avx512:
    test rcx, rcx
    jz .Lrope_done

    lea r8, [rdi + rcx*4]

    cmp rcx, 16
    jb .Lrope_scalar_loop

.align 16
.Lrope_vec_loop:
    vmovups zmm0, [rdi]       # x0
    vmovups zmm1, [r8]        # x1
    vmovups zmm2, [rsi]       # cos
    vmovups zmm3, [rdx]       # sin

    # out0 = x0 * cos - x1 * sin
    vmulps      zmm4, zmm1, zmm3
    vfmsub231ps zmm4, zmm0, zmm2

    # out1 = x0 * sin + x1 * cos
    vmulps      zmm5, zmm0, zmm3
    vfmadd231ps zmm5, zmm1, zmm2

    vmovups [rdi], zmm4
    vmovups [r8],  zmm5

    add rdi, 64
    add r8,  64
    add rsi, 64
    add rdx, 64
    sub rcx, 16
    cmp rcx, 16
    jae .Lrope_vec_loop

    test rcx, rcx
    jz .Lrope_done

.align 16
.Lrope_scalar_loop:
    vmovss xmm0, [rdi]        # x0
    vmovss xmm1, [r8]         # x1
    vmovss xmm2, [rsi]        # cos
    vmovss xmm3, [rdx]        # sin

    vmulss      xmm4, xmm1, xmm3
    vfmsub231ss xmm4, xmm0, xmm2

    vmulss      xmm5, xmm0, xmm3
    vfmadd231ss xmm5, xmm1, xmm2

    vmovss [rdi], xmm4
    vmovss [r8],  xmm5

    add rdi, 4
    add r8,  4
    add rsi, 4
    add rdx, 4
    dec rcx
    jnz .Lrope_scalar_loop

.Lrope_done:
    vzeroupper
    ret
.size glimmer_asm_rope_neox_f32_avx512, .-glimmer_asm_rope_neox_f32_avx512

# ---------------------------------------------------------------------------
# extern "C" void glimmer_asm_add_residual_rmsnorm_f32_avx512(
#     float* hidden, const float* residual, const float* norm_w,
#     float* out_norm, size_t n, float eps, float weight_offset);
#
# System V AMD64 ABI:
#   rdi  = hidden
#   rsi  = residual
#   rdx  = norm_w
#   rcx  = out_norm
#   r8   = n
#   xmm0 = eps
#   xmm1 = weight_offset
#
# Fused 2-pass Residual-Add + Centered RMSNorm:
#   Pass 1: hidden[i] += residual[i]; sum_sq += hidden[i]^2
#   Pass 2: out_norm[i] = hidden[i] * inv_rms * (norm_w[i] + weight_offset)
# ---------------------------------------------------------------------------
.globl glimmer_asm_add_residual_rmsnorm_f32_avx512
.type glimmer_asm_add_residual_rmsnorm_f32_avx512, @function
.align 16
glimmer_asm_add_residual_rmsnorm_f32_avx512:
    test r8, r8
    jz .Lrms_done

    mov r9,  rdi   # save hidden base
    mov r10, r8    # save n

    vxorps zmm8,  zmm8,  zmm8
    vxorps zmm9,  zmm9,  zmm9
    vxorps zmm10, zmm10, zmm10
    vxorps zmm11, zmm11, zmm11

    mov r11, r8
    cmp r11, 64
    jb .Lrms_p1_vec16_check

.align 16
.Lrms_p1_vec64:
    vmovups zmm2, [r9 + 0]
    vmovups zmm3, [r9 + 64]
    vmovups zmm4, [r9 + 128]
    vmovups zmm5, [r9 + 192]

    vaddps zmm2, zmm2, [rsi + 0]
    vaddps zmm3, zmm3, [rsi + 64]
    vaddps zmm4, zmm4, [rsi + 128]
    vaddps zmm5, zmm5, [rsi + 192]

    vmovups [r9 + 0],   zmm2
    vmovups [r9 + 64],  zmm3
    vmovups [r9 + 128], zmm4
    vmovups [r9 + 192], zmm5

    vfmadd231ps zmm8,  zmm2, zmm2
    vfmadd231ps zmm9,  zmm3, zmm3
    vfmadd231ps zmm10, zmm4, zmm4
    vfmadd231ps zmm11, zmm5, zmm5

    add r9,  256
    add rsi, 256
    sub r11, 64
    cmp r11, 64
    jae .Lrms_p1_vec64

    vaddps zmm8,  zmm8,  zmm9
    vaddps zmm10, zmm10, zmm11
    vaddps zmm8,  zmm8,  zmm10

.Lrms_p1_vec16_check:
    cmp r11, 16
    jb .Lrms_p1_hsum

.align 16
.Lrms_p1_vec16:
    vmovups zmm2, [r9]
    vaddps  zmm2, zmm2, [rsi]
    vmovups [r9], zmm2
    vfmadd231ps zmm8, zmm2, zmm2

    add r9,  64
    add rsi, 64
    sub r11, 16
    cmp r11, 16
    jae .Lrms_p1_vec16

.Lrms_p1_hsum:
    # Horizontal sum of zmm8 -> xmm8
    vextractf64x4 ymm12, zmm8, 1
    vaddps ymm8, ymm8, ymm12
    vextractf128 xmm12, ymm8, 1
    vaddps xmm8, xmm8, xmm12
    vshufps xmm12, xmm8, xmm8, 0x4E
    vaddps xmm8, xmm8, xmm12
    vshufps xmm12, xmm8, xmm8, 0xB1
    vaddss xmm8, xmm8, xmm12

    test r11, r11
    jz .Lrms_compute_inv

.align 16
.Lrms_p1_scalar:
    vmovss xmm2, [r9]
    vaddss xmm2, xmm2, [rsi]
    vmovss [r9], xmm2
    vfmadd231ss xmm8, xmm2, xmm2

    add r9,  4
    add rsi, 4
    dec r11
    jnz .Lrms_p1_scalar

.Lrms_compute_inv:
    # inv_rms = 1.0f / sqrtf(sum_sq / float(n) + eps)
    vcvtsi2ss xmm2, xmm2, r10
    vdivss    xmm8, xmm8, xmm2
    vaddss    xmm8, xmm8, xmm0
    vsqrtss   xmm8, xmm8, xmm8
    vmovss    xmm2, dword ptr [rip + .Lfp32_one]
    vdivss    xmm8, xmm2, xmm8

    vbroadcastss zmm16, xmm8   # inv_rms
    vbroadcastss zmm17, xmm1   # weight_offset

    # Pass 2: out_norm[i] = hidden[i] * inv_rms * (norm_w[i] + weight_offset)
    mov r9,  rdi
    mov r11, r10

    cmp r11, 64
    jb .Lrms_p2_vec16_check

.align 16
.Lrms_p2_vec64:
    vmulps zmm2, zmm16, [r9 + 0]
    vmulps zmm3, zmm16, [r9 + 64]
    vmulps zmm4, zmm16, [r9 + 128]
    vmulps zmm5, zmm16, [r9 + 192]

    vaddps zmm6,  zmm17, [rdx + 0]
    vaddps zmm7,  zmm17, [rdx + 64]
    vaddps zmm18, zmm17, [rdx + 128]
    vaddps zmm19, zmm17, [rdx + 192]

    vmulps zmm2, zmm2, zmm6
    vmulps zmm3, zmm3, zmm7
    vmulps zmm4, zmm4, zmm18
    vmulps zmm5, zmm5, zmm19

    vmovups [rcx + 0],   zmm2
    vmovups [rcx + 64],  zmm3
    vmovups [rcx + 128], zmm4
    vmovups [rcx + 192], zmm5

    add r9,  256
    add rdx, 256
    add rcx, 256
    sub r11, 64
    cmp r11, 64
    jae .Lrms_p2_vec64

.Lrms_p2_vec16_check:
    cmp r11, 16
    jb .Lrms_p2_scalar_check

.align 16
.Lrms_p2_vec16:
    vmulps zmm2, zmm16, [r9]
    vaddps zmm6, zmm17, [rdx]
    vmulps zmm2, zmm2, zmm6
    vmovups [rcx], zmm2

    add r9,  64
    add rdx, 64
    add rcx, 64
    sub r11, 16
    cmp r11, 16
    jae .Lrms_p2_vec16

.Lrms_p2_scalar_check:
    test r11, r11
    jz .Lrms_done

.align 16
.Lrms_p2_scalar:
    vmulss xmm2, xmm16, [r9]
    vaddss xmm6, xmm17, [rdx]
    vmulss xmm2, xmm2, xmm6
    vmovss [rcx], xmm2

    add r9,  4
    add rdx, 4
    add rcx, 4
    dec r11
    jnz .Lrms_p2_scalar

.Lrms_done:
    vzeroupper
    ret
.size glimmer_asm_add_residual_rmsnorm_f32_avx512, .-glimmer_asm_add_residual_rmsnorm_f32_avx512

#endif /* defined(__x86_64__) && !defined(_WIN32) */
.section .note.GNU-stack,"",@progbits
