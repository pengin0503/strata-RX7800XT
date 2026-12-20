#if defined(__x86_64__) && !defined(_WIN32)

.intel_syntax noprefix
.text

// ============================================================================
// void glimmer_asm_sgemm_6x16_avx512(
//     const float* A,   // rdi
//     size_t lda,       // rsi (elements)
//     const float* B,   // rdx
//     size_t ldb,       // rcx (elements)
//     float* C,         // r8
//     size_t ldc,       // r9  (elements)
//     size_t K          // [rsp + 8] before any pushes
// );
//
// Computes C[0..5, 0..15] += A[0..5, 0..K-1] * B[0..K-1, 0..15]
// 6x16 register-blocked AVX-512F microkernel with K unrolled by 4.
// ============================================================================
.globl glimmer_asm_sgemm_6x16_avx512
.type glimmer_asm_sgemm_6x16_avx512, @function
.align 16
glimmer_asm_sgemm_6x16_avx512:
    mov r10, [rsp + 8]              // Load 7th argument K before any pushes
    test r10, r10
    jz .Lsgemm_empty

    push r12
    push r13
    push r14
    push r15
    push rbx

    // Convert element strides to byte strides
    shl rsi, 2                      // lda_bytes
    shl rcx, 2                      // ldb_bytes
    shl r9, 2                       // ldc_bytes

    // Load C[0..5, 0..15] into zmm0..zmm5
    mov r11, r8
    vmovups zmm0, [r11]
    add r11, r9
    vmovups zmm1, [r11]
    add r11, r9
    vmovups zmm2, [r11]
    add r11, r9
    vmovups zmm3, [r11]
    add r11, r9
    vmovups zmm4, [r11]
    add r11, r9
    vmovups zmm5, [r11]

    // Set up row pointers for A[0..5]
    lea r12, [rdi + rsi]            // A row 1
    lea r13, [r12 + rsi]            // A row 2
    lea r14, [r13 + rsi]            // A row 3
    lea r15, [r14 + rsi]            // A row 4
    lea rbx, [r15 + rsi]            // A row 5

    // Unroll K by 4
    mov r11, r10
    shr r11, 2
    test r11, r11
    jz .Lsgemm_tail_check

.align 16
.Lsgemm_loop4:
    // k + 0
    vmovups zmm6, [rdx]
    vbroadcastss zmm7, dword ptr [rdi]
    vfmadd231ps zmm0, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [r12]
    vfmadd231ps zmm1, zmm6, zmm8
    vbroadcastss zmm7, dword ptr [r13]
    vfmadd231ps zmm2, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [r14]
    vfmadd231ps zmm3, zmm6, zmm8
    vbroadcastss zmm7, dword ptr [r15]
    vfmadd231ps zmm4, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [rbx]
    vfmadd231ps zmm5, zmm6, zmm8
    add rdx, rcx

    // k + 1
    vmovups zmm6, [rdx]
    vbroadcastss zmm7, dword ptr [rdi + 4]
    vfmadd231ps zmm0, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [r12 + 4]
    vfmadd231ps zmm1, zmm6, zmm8
    vbroadcastss zmm7, dword ptr [r13 + 4]
    vfmadd231ps zmm2, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [r14 + 4]
    vfmadd231ps zmm3, zmm6, zmm8
    vbroadcastss zmm7, dword ptr [r15 + 4]
    vfmadd231ps zmm4, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [rbx + 4]
    vfmadd231ps zmm5, zmm6, zmm8
    add rdx, rcx

    // k + 2
    vmovups zmm6, [rdx]
    vbroadcastss zmm7, dword ptr [rdi + 8]
    vfmadd231ps zmm0, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [r12 + 8]
    vfmadd231ps zmm1, zmm6, zmm8
    vbroadcastss zmm7, dword ptr [r13 + 8]
    vfmadd231ps zmm2, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [r14 + 8]
    vfmadd231ps zmm3, zmm6, zmm8
    vbroadcastss zmm7, dword ptr [r15 + 8]
    vfmadd231ps zmm4, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [rbx + 8]
    vfmadd231ps zmm5, zmm6, zmm8
    add rdx, rcx

    // k + 3
    vmovups zmm6, [rdx]
    vbroadcastss zmm7, dword ptr [rdi + 12]
    vfmadd231ps zmm0, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [r12 + 12]
    vfmadd231ps zmm1, zmm6, zmm8
    vbroadcastss zmm7, dword ptr [r13 + 12]
    vfmadd231ps zmm2, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [r14 + 12]
    vfmadd231ps zmm3, zmm6, zmm8
    vbroadcastss zmm7, dword ptr [r15 + 12]
    vfmadd231ps zmm4, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [rbx + 12]
    vfmadd231ps zmm5, zmm6, zmm8
    add rdx, rcx

    add rdi, 16
    add r12, 16
    add r13, 16
    add r14, 16
    add r15, 16
    add rbx, 16

    dec r11
    jnz .Lsgemm_loop4

.Lsgemm_tail_check:
    and r10, 3
    jz .Lsgemm_store

.align 16
.Lsgemm_loop1:
    vmovups zmm6, [rdx]
    vbroadcastss zmm7, dword ptr [rdi]
    vfmadd231ps zmm0, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [r12]
    vfmadd231ps zmm1, zmm6, zmm8
    vbroadcastss zmm7, dword ptr [r13]
    vfmadd231ps zmm2, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [r14]
    vfmadd231ps zmm3, zmm6, zmm8
    vbroadcastss zmm7, dword ptr [r15]
    vfmadd231ps zmm4, zmm6, zmm7
    vbroadcastss zmm8, dword ptr [rbx]
    vfmadd231ps zmm5, zmm6, zmm8

    add rdi, 4
    add r12, 4
    add r13, 4
    add r14, 4
    add r15, 4
    add rbx, 4
    add rdx, rcx

    dec r10
    jnz .Lsgemm_loop1

.Lsgemm_store:
    mov r11, r8
    vmovups [r11], zmm0
    add r11, r9
    vmovups [r11], zmm1
    add r11, r9
    vmovups [r11], zmm2
    add r11, r9
    vmovups [r11], zmm3
    add r11, r9
    vmovups [r11], zmm4
    add r11, r9
    vmovups [r11], zmm5

    pop rbx
    pop r15
    pop r14
    pop r13
    pop r12

.Lsgemm_empty:
    vzeroupper
    ret
.size glimmer_asm_sgemm_6x16_avx512, .-glimmer_asm_sgemm_6x16_avx512


// ============================================================================
// void glimmer_asm_gemv_f32_4row_avx512(
//     const float* W,   // rdi (row-major M x K)
//     const float* x,   // rsi (length K)
//     float* y,         // rdx (length M)
//     size_t M,         // rcx
//     size_t K          // r8
// );
//
// 4-row-simultaneous F32 GEMV reading x only once per 4 rows.
// 16 floats/iter + AVX-512F masked tail + 1-row tail for M % 4 != 0.
// ============================================================================
.globl glimmer_asm_gemv_f32_4row_avx512
.type glimmer_asm_gemv_f32_4row_avx512, @function
.align 16
glimmer_asm_gemv_f32_4row_avx512:
    test rcx, rcx
    jz .Lgemv_empty

    push r12
    push r13
    push r14
    push r15

    mov r9, r8
    shl r9, 2                       // row_bytes = K * 4

    // Precompute tail mask k1 for (K & 15)
    mov r10, r8
    and r10, 15
    test r10, r10
    jz .Lgemv_start
    push rcx
    mov ecx, r10d
    mov eax, 1
    shl eax, cl
    dec eax
    kmovw k1, eax
    pop rcx

.Lgemv_start:
    cmp rcx, 4
    jb .Lgemv_tail_rows

.align 16
.Lgemv_4row_loop:
    mov r10, rdi                    // W row 0
    lea r11, [r10 + r9]             // W row 1
    lea r12, [r11 + r9]             // W row 2
    lea r13, [r12 + r9]             // W row 3
    mov r14, rsi                    // x pointer

    vxorps zmm0, zmm0, zmm0
    vxorps zmm1, zmm1, zmm1
    vxorps zmm2, zmm2, zmm2
    vxorps zmm3, zmm3, zmm3

    mov r15, r8
    shr r15, 4                      // K / 16
    test r15, r15
    jz .Lgemv_4row_ktail

.align 16
.Lgemv_4row_k16:
    vmovups zmm4, [r14]             // x[k..k+15] loaded ONCE
    vmovups zmm5, [r10]
    vfmadd231ps zmm0, zmm5, zmm4
    vmovups zmm5, [r11]
    vfmadd231ps zmm1, zmm5, zmm4
    vmovups zmm5, [r12]
    vfmadd231ps zmm2, zmm5, zmm4
    vmovups zmm5, [r13]
    vfmadd231ps zmm3, zmm5, zmm4

    add r14, 64
    add r10, 64
    add r11, 64
    add r12, 64
    add r13, 64

    dec r15
    jnz .Lgemv_4row_k16

.Lgemv_4row_ktail:
    mov r15, r8
    and r15, 15
    jz .Lgemv_4row_hsum

    vmovups zmm4 {k1}{z}, [r14]
    vmovups zmm5 {k1}{z}, [r10]
    vfmadd231ps zmm0, zmm5, zmm4
    vmovups zmm5 {k1}{z}, [r11]
    vfmadd231ps zmm1, zmm5, zmm4
    vmovups zmm5 {k1}{z}, [r12]
    vfmadd231ps zmm2, zmm5, zmm4
    vmovups zmm5 {k1}{z}, [r13]
    vfmadd231ps zmm3, zmm5, zmm4

.Lgemv_4row_hsum:
    // Horizontal sum zmm0 -> y[0]
    vextractf64x4 ymm5, zmm0, 1
    vaddps ymm0, ymm0, ymm5
    vextractf128 xmm5, ymm0, 1
    vaddps xmm0, xmm0, xmm5
    vmovhlps xmm5, xmm0, xmm0
    vaddps xmm0, xmm0, xmm5
    vshufps xmm5, xmm0, xmm0, 1
    vaddss xmm0, xmm0, xmm5
    vmovss [rdx], xmm0

    // Horizontal sum zmm1 -> y[1]
    vextractf64x4 ymm5, zmm1, 1
    vaddps ymm1, ymm1, ymm5
    vextractf128 xmm5, ymm1, 1
    vaddps xmm1, xmm1, xmm5
    vmovhlps xmm5, xmm1, xmm1
    vaddps xmm1, xmm1, xmm5
    vshufps xmm5, xmm1, xmm1, 1
    vaddss xmm1, xmm1, xmm5
    vmovss [rdx + 4], xmm1

    // Horizontal sum zmm2 -> y[2]
    vextractf64x4 ymm5, zmm2, 1
    vaddps ymm2, ymm2, ymm5
    vextractf128 xmm5, ymm2, 1
    vaddps xmm2, xmm2, xmm5
    vmovhlps xmm5, xmm2, xmm2
    vaddps xmm2, xmm2, xmm5
    vshufps xmm5, xmm2, xmm2, 1
    vaddss xmm2, xmm2, xmm5
    vmovss [rdx + 8], xmm2

    // Horizontal sum zmm3 -> y[3]
    vextractf64x4 ymm5, zmm3, 1
    vaddps ymm3, ymm3, ymm5
    vextractf128 xmm5, ymm3, 1
    vaddps xmm3, xmm3, xmm5
    vmovhlps xmm5, xmm3, xmm3
    vaddps xmm3, xmm3, xmm5
    vshufps xmm5, xmm3, xmm3, 1
    vaddss xmm3, xmm3, xmm5
    vmovss [rdx + 12], xmm3

    // Advance W by 4 rows (r13 is row 3 start? No, r13 was incremented by k16 loop!)
    lea rdi, [rdi + r9 * 4]
    add rdx, 16
    sub rcx, 4
    cmp rcx, 4
    jae .Lgemv_4row_loop

.Lgemv_tail_rows:
    test rcx, rcx
    jz .Lgemv_done

.align 16
.Lgemv_1row_loop:
    mov r10, rdi                    // W row
    mov r14, rsi                    // x pointer
    vxorps zmm0, zmm0, zmm0

    mov r15, r8
    shr r15, 4                      // K / 16
    test r15, r15
    jz .Lgemv_1row_ktail

.align 16
.Lgemv_1row_k16:
    vmovups zmm4, [r14]
    vmovups zmm5, [r10]
    vfmadd231ps zmm0, zmm5, zmm4
    add r14, 64
    add r10, 64
    dec r15
    jnz .Lgemv_1row_k16

.Lgemv_1row_ktail:
    mov r15, r8
    and r15, 15
    jz .Lgemv_1row_hsum

    vmovups zmm4 {k1}{z}, [r14]
    vmovups zmm5 {k1}{z}, [r10]
    vfmadd231ps zmm0, zmm5, zmm4

.Lgemv_1row_hsum:
    vextractf64x4 ymm5, zmm0, 1
    vaddps ymm0, ymm0, ymm5
    vextractf128 xmm5, ymm0, 1
    vaddps xmm0, xmm0, xmm5
    vmovhlps xmm5, xmm0, xmm0
    vaddps xmm0, xmm0, xmm5
    vshufps xmm5, xmm0, xmm0, 1
    vaddss xmm0, xmm0, xmm5
    vmovss [rdx], xmm0

    add rdi, r9
    add rdx, 4
    dec rcx
    jnz .Lgemv_1row_loop

.Lgemv_done:
    pop r15
    pop r14
    pop r13
    pop r12

.Lgemv_empty:
    vzeroupper
    ret
.size glimmer_asm_gemv_f32_4row_avx512, .-glimmer_asm_gemv_f32_4row_avx512

#endif // defined(__x86_64__) && !defined(_WIN32)

.section .note.GNU-stack,"",@progbits
