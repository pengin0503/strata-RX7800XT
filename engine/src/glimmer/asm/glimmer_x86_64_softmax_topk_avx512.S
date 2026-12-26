#if defined(__x86_64__) && !defined(_WIN32)
.intel_syntax noprefix

# ==============================================================================
# Read-only constants for AVX-512F/BW Softmax & Top-1/Top-2 kernels
# ==============================================================================
.section .rodata
.align 64

.Lconst_neg86:
    .long 0xc2ac0000    # -86.0f
.Lconst_zero:
    .long 0x00000000    #  0.0f
.Lconst_one:
    .long 0x3f800000    #  1.0f
.Lconst_inv_ln2:
    .long 0x3fb8aa3b    #  1.442695022f (1 / ln 2)
.Lconst_ln2_hi:
    .long 0x3f317200    #  0.693145752f (exact high part, low 13 bits = 0)
.Lconst_ln2_lo:
    .long 0x35bfbe8e    #  1.428606765e-6f (low part of ln 2)
.Lconst_c0:
    .long 0x3f800001    #  1.000000119f (Chebyshev minimax deg-5 c0)
.Lconst_c1:
    .long 0x3f800000    #  1.0f
.Lconst_c2:
    .long 0x3efffe85    #  0.499988705f
.Lconst_c3:
    .long 0x3e2aaa3e    #  0.166665047f
.Lconst_c4:
    .long 0x3d2bb1b1    #  0.041917507f
.Lconst_c5:
    .long 0x3c091ec1    #  0.008369149f
.Lconst_neg_inf:
    .long 0xff800000    # -inf
.Lconst_int127:
    .long 127
.Lconst_int16:
    .long 16
.Lconst_int1:
    .long 1
.Lconst_bf16_bias:
    .long 0x00007fff

.align 64
.Lconst_iota16:
    .long 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15

.text

# ==============================================================================
# extern "C" void glimmer_asm_softmax_inplace_avx512(float* logits, size_t n);
#
# System V AMD64 ABI:
#   rdi = float* logits
#   rsi = size_t n
#
# Numerically stable 3-pass AVX-512F Softmax:
#   Pass 1: 4-ZMM unrolled max reduction + 1-ZMM + masked tail
#   Pass 2: exp(clamp(x - max, -86.0f, 0.0f)) via Cody-Waite range reduction
#           and degree-5 Chebyshev minimax polynomial (max rel err ~2.4e-7),
#           stores exp values in-place, accumulates sum
#   Pass 3: 4-ZMM unrolled multiply by (1.0f / sum) + 1-ZMM + masked tail
# ==============================================================================
.globl glimmer_asm_softmax_inplace_avx512
.type glimmer_asm_softmax_inplace_avx512, @function
.align 32
glimmer_asm_softmax_inplace_avx512:
    test rsi, rsi
    jz .Lsm_done

    # --- Pass 1: find max_val in xmm0 ---
    vbroadcastss zmm0, dword ptr [rdi]
    vmovaps zmm1, zmm0
    vmovaps zmm2, zmm0
    vmovaps zmm3, zmm0

    mov rax, rdi
    mov rcx, rsi

    cmp rcx, 64
    jb .Lsm_max_16_check

.Lsm_max_64_loop:
    vmaxps zmm0, zmm0, [rax]
    vmaxps zmm1, zmm1, [rax + 64]
    vmaxps zmm2, zmm2, [rax + 128]
    vmaxps zmm3, zmm3, [rax + 192]
    add rax, 256
    sub rcx, 64
    cmp rcx, 64
    jae .Lsm_max_64_loop

    vmaxps zmm0, zmm0, zmm1
    vmaxps zmm2, zmm2, zmm3
    vmaxps zmm0, zmm0, zmm2

.Lsm_max_16_check:
    cmp rcx, 16
    jb .Lsm_max_tail_check

.Lsm_max_16_loop:
    vmaxps zmm0, zmm0, [rax]
    add rax, 64
    sub rcx, 16
    cmp rcx, 16
    jae .Lsm_max_16_loop

.Lsm_max_tail_check:
    test rcx, rcx
    jz .Lsm_max_reduce

    # Masked load tail (1..15 floats)
    mov r8d, 1
    shl r8d, cl
    dec r8d
    kmovw k1, r8d
    vmovups zmm1{k1}{z}, [rax]
    vmaxps zmm0{k1}, zmm0, zmm1

.Lsm_max_reduce:
    # Horizontal max reduction of zmm0 -> scalar xmm0 (strictly AVX-512F)
    vextractf64x4 ymm1, zmm0, 1
    vmaxps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vmaxps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x4e  # swap high/low 64-bit halves
    vmaxps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x11  # swap lanes within 64-bit halves
    vmaxss xmm0, xmm0, xmm1
    vbroadcastss zmm15, xmm0        # zmm15 = max_val

    # --- Pass 2: exp(clamp(x - max_val, -86.0f, 0.0f)) & accumulate sum ---
    vbroadcastss zmm14, dword ptr [rip + .Lconst_neg86]
    vbroadcastss zmm13, dword ptr [rip + .Lconst_zero]
    vbroadcastss zmm12, dword ptr [rip + .Lconst_inv_ln2]
    vbroadcastss zmm11, dword ptr [rip + .Lconst_ln2_hi]
    vbroadcastss zmm10, dword ptr [rip + .Lconst_ln2_lo]
    vbroadcastss zmm9,  dword ptr [rip + .Lconst_c5]
    vbroadcastss zmm8,  dword ptr [rip + .Lconst_c4]
    vbroadcastss zmm7,  dword ptr [rip + .Lconst_c3]
    vbroadcastss zmm6,  dword ptr [rip + .Lconst_c2]
    vbroadcastss zmm5,  dword ptr [rip + .Lconst_c1]
    vbroadcastss zmm4,  dword ptr [rip + .Lconst_c0]
    vpbroadcastd zmm16, dword ptr [rip + .Lconst_int127]

    vxorps zmm17, zmm17, zmm17      # zmm17 = sum accumulator

    mov rax, rdi
    mov rcx, rsi

    cmp rcx, 16
    jb .Lsm_exp_tail_check

.Lsm_exp_16_loop:
    vmovups zmm0, [rax]
    vsubps zmm0, zmm0, zmm15        # d = x - max_val
    # Clamp d to [-86.0f, 0.0f]
    vmaxps zmm0, zmm0, zmm14
    vminps zmm0, zmm0, zmm13

    # Cody-Waite range reduction: k = round_even(d * INV_LN2)
    vmulps zmm1, zmm0, zmm12
    vrndscaleps zmm1, zmm1, 0       # round to nearest even

    # r = d - k * LN2_HI - k * LN2_LO
    vmovaps zmm2, zmm0
    vfnmadd231ps zmm2, zmm1, zmm11
    vfnmadd231ps zmm2, zmm1, zmm10

    # Degree-5 minimax Horner evaluation
    vmovaps zmm3, zmm9              # p = c5
    vfmadd213ps zmm3, zmm2, zmm8    # p = p * r + c4
    vfmadd213ps zmm3, zmm2, zmm7    # p = p * r + c3
    vfmadd213ps zmm3, zmm2, zmm6    # p = p * r + c2
    vfmadd213ps zmm3, zmm2, zmm5    # p = p * r + c1
    vfmadd213ps zmm3, zmm2, zmm4    # p = p * r + c0

    # scale = 2^k via integer exponent shift
    vcvtps2dq zmm1, zmm1
    vpaddd zmm1, zmm1, zmm16        # k + 127 (always in [3, 127])
    vpslld zmm1, zmm1, 23
    vmulps zmm3, zmm3, zmm1         # exp(d)

    vmovups [rax], zmm3
    vaddps zmm17, zmm17, zmm3

    add rax, 64
    sub rcx, 16
    cmp rcx, 16
    jae .Lsm_exp_16_loop

.Lsm_exp_tail_check:
    test rcx, rcx
    jz .Lsm_sum_reduce

    mov r8d, 1
    shl r8d, cl
    dec r8d
    kmovw k1, r8d

    vmovups zmm0{k1}{z}, [rax]
    vsubps zmm0, zmm0, zmm15
    vmaxps zmm0, zmm0, zmm14
    vminps zmm0, zmm0, zmm13

    vmulps zmm1, zmm0, zmm12
    vrndscaleps zmm1, zmm1, 0

    vmovaps zmm2, zmm0
    vfnmadd231ps zmm2, zmm1, zmm11
    vfnmadd231ps zmm2, zmm1, zmm10

    vmovaps zmm3, zmm9
    vfmadd213ps zmm3, zmm2, zmm8
    vfmadd213ps zmm3, zmm2, zmm7
    vfmadd213ps zmm3, zmm2, zmm6
    vfmadd213ps zmm3, zmm2, zmm5
    vfmadd213ps zmm3, zmm2, zmm4

    vcvtps2dq zmm1, zmm1
    vpaddd zmm1, zmm1, zmm16
    vpslld zmm1, zmm1, 23
    vmulps zmm3, zmm3, zmm1

    vmovups [rax]{k1}, zmm3
    vaddps zmm17{k1}, zmm17, zmm3

.Lsm_sum_reduce:
    # Horizontal sum reduction of zmm17 -> scalar xmm0 (strictly AVX-512F + AVX)
    vmovaps zmm0, zmm17
    vextractf64x4 ymm1, zmm0, 1
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x4e
    vaddps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x11
    vaddss xmm0, xmm0, xmm1

    # inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f
    vxorps xmm2, xmm2, xmm2
    vucomiss xmm0, xmm2
    jbe .Lsm_inv_zero
    jp .Lsm_inv_zero
    vmovss xmm1, dword ptr [rip + .Lconst_one]
    vdivss xmm0, xmm1, xmm0
    jmp .Lsm_inv_bcast
.Lsm_inv_zero:
    vxorps xmm0, xmm0, xmm0
.Lsm_inv_bcast:
    vbroadcastss zmm15, xmm0        # zmm15 = inv_sum

    # --- Pass 3: multiply in-place by inv_sum ---
    mov rax, rdi
    mov rcx, rsi

    cmp rcx, 64
    jb .Lsm_mul_16_check

.Lsm_mul_64_loop:
    vmulps zmm0, zmm15, [rax]
    vmulps zmm1, zmm15, [rax + 64]
    vmulps zmm2, zmm15, [rax + 128]
    vmulps zmm3, zmm15, [rax + 192]
    vmovups [rax], zmm0
    vmovups [rax + 64], zmm1
    vmovups [rax + 128], zmm2
    vmovups [rax + 192], zmm3
    add rax, 256
    sub rcx, 64
    cmp rcx, 64
    jae .Lsm_mul_64_loop

.Lsm_mul_16_check:
    cmp rcx, 16
    jb .Lsm_mul_tail_check

.Lsm_mul_16_loop:
    vmulps zmm0, zmm15, [rax]
    vmovups [rax], zmm0
    add rax, 64
    sub rcx, 16
    cmp rcx, 16
    jae .Lsm_mul_16_loop

.Lsm_mul_tail_check:
    test rcx, rcx
    jz .Lsm_done

    mov r8d, 1
    shl r8d, cl
    dec r8d
    kmovw k1, r8d
    vmovups zmm0{k1}{z}, [rax]
    vmulps zmm0, zmm0, zmm15
    vmovups [rax]{k1}, zmm0

.Lsm_done:
    vzeroupper
    ret
.size glimmer_asm_softmax_inplace_avx512, .-glimmer_asm_softmax_inplace_avx512


# ==============================================================================
# extern "C" void glimmer_asm_top1_top2_margin_avx512(
#     const float* logits, size_t n,
#     int32_t* out_idx1, float* out_val1, float* out_val2);
#
# System V AMD64 ABI:
#   rdi = const float* logits
#   rsi = size_t n
#   rdx = int32_t* out_idx1
#   rcx = float* out_val1
#   r8  = float* out_val2
# ==============================================================================
.globl glimmer_asm_top1_top2_margin_avx512
.type glimmer_asm_top1_top2_margin_avx512, @function
.align 32
glimmer_asm_top1_top2_margin_avx512:
    test rsi, rsi
    jnz .Lt12_nonempty

    # n == 0 edge case
    test rdx, rdx
    jz .Lt12_z1
    mov dword ptr [rdx], -1
.Lt12_z1:
    mov eax, 0xff800000
    test rcx, rcx
    jz .Lt12_z2
    mov dword ptr [rcx], eax
.Lt12_z2:
    test r8, r8
    jz .Lt12_z3
    mov dword ptr [r8], eax
.Lt12_z3:
    vzeroupper
    ret

.Lt12_nonempty:
    push rbp
    mov rbp, rsp
    and rsp, -64
    sub rsp, 192                    # 3 x 64-byte aligned ZMM spill arrays

    vbroadcastss zmm0, dword ptr [rip + .Lconst_neg_inf]   # zmm0 = max1 per lane
    vmovaps zmm1, zmm0                                      # zmm1 = max2 per lane
    vmovdqa32 zmm2, [rip + .Lconst_iota16]                  # zmm2 = cur_idx
    vmovdqa32 zmm3, zmm2                                    # zmm3 = idx1 per lane
    vpbroadcastd zmm4, dword ptr [rip + .Lconst_int16]      # zmm4 = 16

    mov rax, rdi
    mov r9, rsi

    cmp r9, 16
    jb .Lt12_tail_check

.Lt12_vec_loop:
    vmovups zmm5, [rax]
    # k1 = (max1 < val), i.e. val > max1
    vcmpps k1, zmm0, zmm5, 1
    # k2 = ~k1
    knotw k2, k1
    # Update lanes where val > max1: demote old max1 -> max2, set max1 & idx1
    vmovaps zmm1{k1}, zmm0
    vmovaps zmm0{k1}, zmm5
    vmovdqa32 zmm3{k1}, zmm2
    # In remaining lanes (~k1), k2 = (~k1) & (max2 < val)
    vcmpps k2{k2}, zmm1, zmm5, 1
    vmovaps zmm1{k2}, zmm5

    vpaddd zmm2, zmm2, zmm4
    add rax, 64
    sub r9, 16
    cmp r9, 16
    jae .Lt12_vec_loop

.Lt12_tail_check:
    test r9, r9
    jz .Lt12_reduce

    # Masked tail (1..15 floats)
    push rcx
    mov rcx, r9
    mov r10d, 1
    shl r10d, cl
    dec r10d
    kmovw k3, r10d
    pop rcx

    vmovups zmm5{k3}{z}, [rax]
    vcmpps k1{k3}, zmm0, zmm5, 1
    knotw k2, k1
    kandw k2, k2, k3
    vmovaps zmm1{k1}, zmm0
    vmovaps zmm0{k1}, zmm5
    vmovdqa32 zmm3{k1}, zmm2
    vcmpps k2{k2}, zmm1, zmm5, 1
    vmovaps zmm1{k2}, zmm5

.Lt12_reduce:
    # Spill 16-lane state to aligned stack
    vmovaps [rsp], zmm0             # max1[0..15]
    vmovaps [rsp + 64], zmm1        # max2[0..15]
    vmovdqa32 [rsp + 128], zmm3     # idx1[0..15]

    # Scalar reduction across the 16 lanes matching exact lowest-index tie-break
    vmovss xmm0, dword ptr [rip + .Lconst_neg_inf]  # best val1
    vmovaps xmm1, xmm0                              # best val2
    mov r10d, -1                                    # best idx1
    xor r11d, r11d                                  # lane i = 0..15

    # Bound active lanes if n < 16
    mov r9, rsi
    cmp r9, 16
    jbe .Lt12_red_loop
    mov r9d, 16

.Lt12_red_loop:
    vmovss xmm2, dword ptr [rsp + r11*4]        # lane max1
    mov eax, dword ptr [rsp + 128 + r11*4]      # lane idx1
    # Check lane max1 against (best val1, best idx1, best val2)
    vucomiss xmm2, xmm0
    ja .Lt12_new_best1
    je .Lt12_eq_best1
    # lane max1 < best val1 -> test against best val2
    vucomiss xmm2, xmm1
    jbe .Lt12_check_lane_max2
    vmovaps xmm1, xmm2
    jmp .Lt12_check_lane_max2

.Lt12_eq_best1:
    # Tie on val1: keep lower index as idx1, promote other to val2
    cmp eax, r10d
    jge .Lt12_eq_keep_old
    vmovaps xmm1, xmm0
    vmovaps xmm0, xmm2
    mov r10d, eax
    jmp .Lt12_check_lane_max2
.Lt12_eq_keep_old:
    vmovaps xmm1, xmm2
    jmp .Lt12_check_lane_max2

.Lt12_new_best1:
    vmovaps xmm1, xmm0
    vmovaps xmm0, xmm2
    mov r10d, eax

.Lt12_check_lane_max2:
    # Check lane max2 against best val2 (never beats best val1 since max2 <= max1)
    vmovss xmm3, dword ptr [rsp + 64 + r11*4]
    vucomiss xmm3, xmm1
    jbe .Lt12_red_next
    vmovaps xmm1, xmm3

.Lt12_red_next:
    inc r11d
    cmp r11, r9
    jb .Lt12_red_loop

    # Store outputs
    test rdx, rdx
    jz .Lt12_out1
    mov dword ptr [rdx], r10d
.Lt12_out1:
    test rcx, rcx
    jz .Lt12_out2
    vmovss dword ptr [rcx], xmm0
.Lt12_out2:
    test r8, r8
    jz .Lt12_epilogue
    vmovss dword ptr [r8], xmm1

.Lt12_epilogue:
    mov rsp, rbp
    pop rbp
    vzeroupper
    ret
.size glimmer_asm_top1_top2_margin_avx512, .-glimmer_asm_top1_top2_margin_avx512


# ==============================================================================
# extern "C" void glimmer_asm_bf16_to_f32_avx512(
#     const uint16_t* src_bf16, float* dst_f32, size_t n);
#
# System V AMD64 ABI:
#   rdi = const uint16_t* src_bf16
#   rsi = float* dst_f32
#   rdx = size_t n
#
# 32-elem/iter unrolled AVX-512F + 16-elem + scalar tail
# ==============================================================================
.globl glimmer_asm_bf16_to_f32_avx512
.type glimmer_asm_bf16_to_f32_avx512, @function
.align 32
glimmer_asm_bf16_to_f32_avx512:
    test rdx, rdx
    jz .Lb2f_done

    cmp rdx, 32
    jb .Lb2f_16_check

.Lb2f_32_loop:
    vpmovzxwd zmm0, ymmword ptr [rdi]
    vpmovzxwd zmm1, ymmword ptr [rdi + 32]
    vpslld zmm0, zmm0, 16
    vpslld zmm1, zmm1, 16
    vmovups [rsi], zmm0
    vmovups [rsi + 64], zmm1
    add rdi, 64
    add rsi, 128
    sub rdx, 32
    cmp rdx, 32
    jae .Lb2f_32_loop

.Lb2f_16_check:
    cmp rdx, 16
    jb .Lb2f_tail_check

    vpmovzxwd zmm0, ymmword ptr [rdi]
    vpslld zmm0, zmm0, 16
    vmovups [rsi], zmm0
    add rdi, 32
    add rsi, 64
    sub rdx, 16

.Lb2f_tail_check:
    test rdx, rdx
    jz .Lb2f_done

.Lb2f_scalar_loop:
    movzx eax, word ptr [rdi]
    shl eax, 16
    mov dword ptr [rsi], eax
    add rdi, 2
    add rsi, 4
    dec rdx
    jnz .Lb2f_scalar_loop

.Lb2f_done:
    vzeroupper
    ret
.size glimmer_asm_bf16_to_f32_avx512, .-glimmer_asm_bf16_to_f32_avx512


# ==============================================================================
# extern "C" void glimmer_asm_f32_to_bf16_avx512(
#     const float* src_f32, uint16_t* dst_bf16, size_t n);
#
# System V AMD64 ABI:
#   rdi = const float* src_f32
#   rsi = uint16_t* dst_bf16
#   rdx = size_t n
#
# 32-elem/iter unrolled AVX-512F/BW RNE BF16 conversion (no AVX512-BF16):
#   bias = 0x7FFF + ((bits >> 16) & 1)
#   out  = (bits + bias) >> 16
#   packed via vpmovdw ymm, zmm
# ==============================================================================
.globl glimmer_asm_f32_to_bf16_avx512
.type glimmer_asm_f32_to_bf16_avx512, @function
.align 32
glimmer_asm_f32_to_bf16_avx512:
    test rdx, rdx
    jz .Lf2b_done

    vpbroadcastd zmm6, dword ptr [rip + .Lconst_bf16_bias]
    vpbroadcastd zmm7, dword ptr [rip + .Lconst_int1]

    cmp rdx, 32
    jb .Lf2b_16_check

.Lf2b_32_loop:
    vmovdqu32 zmm0, [rdi]
    vmovdqu32 zmm1, [rdi + 64]

    vpsrld zmm2, zmm0, 16
    vpsrld zmm3, zmm1, 16
    vpandd zmm2, zmm2, zmm7
    vpandd zmm3, zmm3, zmm7
    vpaddd zmm2, zmm2, zmm6
    vpaddd zmm3, zmm3, zmm6
    vpaddd zmm0, zmm0, zmm2
    vpaddd zmm1, zmm1, zmm3
    vpsrld zmm0, zmm0, 16
    vpsrld zmm1, zmm1, 16

    vpmovdw ymmword ptr [rsi], zmm0
    vpmovdw ymmword ptr [rsi + 32], zmm1

    add rdi, 128
    add rsi, 64
    sub rdx, 32
    cmp rdx, 32
    jae .Lf2b_32_loop

.Lf2b_16_check:
    cmp rdx, 16
    jb .Lf2b_tail_check

    vmovdqu32 zmm0, [rdi]
    vpsrld zmm2, zmm0, 16
    vpandd zmm2, zmm2, zmm7
    vpaddd zmm2, zmm2, zmm6
    vpaddd zmm0, zmm0, zmm2
    vpsrld zmm0, zmm0, 16
    vpmovdw ymmword ptr [rsi], zmm0

    add rdi, 64
    add rsi, 32
    sub rdx, 16

.Lf2b_tail_check:
    test rdx, rdx
    jz .Lf2b_done

.Lf2b_scalar_loop:
    mov eax, dword ptr [rdi]
    mov ecx, eax
    shr ecx, 16
    and ecx, 1
    add ecx, 0x7fff
    add eax, ecx
    shr eax, 16
    mov word ptr [rsi], ax
    add rdi, 4
    add rsi, 2
    dec rdx
    jnz .Lf2b_scalar_loop

.Lf2b_done:
    vzeroupper
    ret
.size glimmer_asm_f32_to_bf16_avx512, .-glimmer_asm_f32_to_bf16_avx512

.section .note.GNU-stack,"",@progbits
#endif
